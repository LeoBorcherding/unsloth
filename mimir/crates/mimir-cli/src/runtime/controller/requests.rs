mod native;
use std::sync::Arc;

use mimir_agent::RunInput;
use mimir_memory::{PromptCommandStatus, SessionAppendItem, SessionAppendParent};
use mimir_plugin::session_control::{Completion, SessionError};
use tokio_util::sync::CancellationToken;

use super::{PromptError, PromptOutcome, SessionController, SessionUpdate};
use crate::session::{QueuedFollowUp, QueuedFollowUpPersistence};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputDelivery {
    Start,
    FollowUp,
    Realtime,
}

pub(crate) struct InputReceipt {
    pub(crate) id: String,
    pub(crate) completion: super::commands::RequestCompletion,
}

impl SessionController {
    pub(crate) fn acquire_prompt(self: &Arc<Self>) -> Result<PromptLease, String> {
        self.acquire_request(format!("prompt-{}", mimir_memory::new_session_id()))
    }

    fn acquire_request(self: &Arc<Self>, id: String) -> Result<PromptLease, String> {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        if self.follow_ups.has_pending() {
            return Err("a follow-up is already queued for this session".into());
        }
        lifecycle.begin_prompt(id.clone())?;
        Ok(self.prompt_lease(id))
    }

    // The caller holds lifecycle admission until the cancellation token is installed.
    pub(super) fn prompt_lease(self: &Arc<Self>, id: String) -> PromptLease {
        self.updates.begin_request(&id);
        let token = CancellationToken::new();
        *self
            .prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned") = token.clone();
        PromptLease {
            actor: self.clone(),
            id,
            token,
            settled: false,
        }
    }

    /// Returns once the request is durable and admitted, before model execution.
    pub(crate) async fn submit(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
    ) -> Result<InputReceipt, SessionError> {
        self.submit_identified(
            input,
            delivery,
            format!("prompt-{}", mimir_memory::new_session_id()),
        )
        .await
    }

    pub(crate) async fn submit_identified(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
        id: String,
    ) -> Result<InputReceipt, SessionError> {
        self.prepare_submission(input, delivery, id)?
            .persist()
            .await
    }

    /// Goal edits are guidance for one exact live root, never fallback prompts.
    pub(super) async fn submit_goal_edit_guidance(
        self: &Arc<Self>,
        root: &str,
        record: &mimir_types::GoalRecord,
    ) -> Result<(), SessionError> {
        let submission = {
            let locked = self.host.lock().await;
            let Some(host) = locked.as_ref() else {
                return Ok(());
            };
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            let current = host.session().goal_record();
            if lifecycle.retiring
                || lifecycle.user_cancellation.is_pending()
                || lifecycle.active_request.as_deref() != Some(root)
                || host.session().active_stream_goal_id() != Some(&record.id)
                || !current.as_ref().is_some_and(|goal| {
                    goal.id == record.id
                        && goal.revision == record.revision
                        && goal.phase == mimir_types::GoalPhase::Active
                })
                || self
                    .prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned")
                    .is_cancelled()
            {
                return Ok(());
            }
            let goal = host
                .session()
                .goal_context()
                .expect("active goal has context");
            let id = format!("prompt-{}", mimir_memory::new_session_id());
            let input = RunInput::new(format!(
                "The user explicitly edited this Goal. Continue only with the new objective: {}",
                record.objective
            ))
            .with_prompt_command_id(&id)
            .realtime_follow_up()
            .with_task_intent(mimir_types::TaskIntent::Goal { goal });
            let completion = self.observe_request_completion(&id);
            // Registration shares lifecycle admission with root settlement. Its
            // queue owner survives the persistence await and is withdrawn at exit.
            self.follow_ups.push(
                QueuedFollowUp::new(id.clone(), input.clone()).with_root_owner(root.to_string()),
            );
            InputSubmission {
                actor: self.clone(),
                id,
                input,
                delivery: InputDelivery::Realtime,
                completion,
                pending: true,
                lease: None,
            }
        };
        submission.persist().await.map(|_| ())
    }

    /// Register an input before yielding to persistence. Frontends use this at
    /// their acceptance boundary so interruption can never miss accepted input.
    pub(crate) fn prepare_submission(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
        id: String,
    ) -> Result<InputSubmission, SessionError> {
        let completion = self.observe_request_completion(&id);
        let mut input = input.with_prompt_command_id(&id);
        if delivery == InputDelivery::Realtime {
            input = input.realtime_follow_up();
            let presentation = self.presentation();
            if let Some(goal) = presentation.goal.as_ref().filter(|goal| {
                goal.controller
                    .snapshot()
                    .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active)
            }) {
                input =
                    input.with_task_intent(mimir_types::TaskIntent::Goal { goal: goal.clone() });
            }
        }
        let lease = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle
                .ensure_active()
                .map_err(|_| SessionError::Closed)?;
            // Inputs accepted after interruption belong to a successor, never
            // to the root currently draining cancellation.
            if lifecycle.user_cancellation.is_pending() && delivery == InputDelivery::Realtime {
                input = input
                    .with_prompt_intent(mimir_types::PromptIntent::Fresh)
                    .with_task_intent(mimir_types::TaskIntent::Task);
            }
            if lifecycle.active_request.is_some()
                || lifecycle.user_cancellation.is_pending()
                || self.follow_ups.has_pending()
            {
                if matches!(delivery, InputDelivery::Start) {
                    return Err(SessionError::Busy(
                        "a prompt is already active for this session; queue a follow-up or steer it"
                            .into(),
                    ));
                }
                self.follow_ups
                    .push(QueuedFollowUp::new(id.clone(), input.clone()));
                None
            } else {
                lifecycle
                    .begin_prompt(id.clone())
                    .map_err(SessionError::Busy)?;
                Some(self.prompt_lease(id.clone()))
            }
        };
        Ok(InputSubmission {
            actor: self.clone(),
            id,
            input,
            delivery,
            completion,
            pending: lease.is_none(),
            lease,
        })
    }

    /// Admits the built input, unless a request saved anywhere in this
    /// conversation already carries `key`; then that request's ID is returned
    /// and nothing new is built or checked. Keyed admissions are serialized so
    /// concurrent deliveries admit once.
    pub(crate) async fn submit_keyed(
        self: &Arc<Self>,
        key: Option<String>,
        delivery: InputDelivery,
        input: impl FnOnce() -> Result<RunInput, SessionError>,
    ) -> Result<String, SessionError> {
        let Some(key) = key else {
            return self
                .submit(input()?, delivery)
                .await
                .map(|receipt| receipt.id);
        };
        let _keyed = self.keyed_admission.lock().await;
        if let Some(id) = self
            .memory
            .submitted_request(&self.session_id, &key)
            .await
            .map_err(|error| SessionError::Failed(format!("failed to read requests: {error}")))?
        {
            return Ok(id);
        }
        self.submit(input()?.with_submission_key(key), delivery)
            .await
            .map(|receipt| receipt.id)
    }

    /// Hand a durable follow-up to its queue, or honour a cancel that arrived
    /// while it was being persisted.
    async fn queue_persisted_follow_up(self: &Arc<Self>, id: &str) -> Result<(), SessionError> {
        match self.follow_ups.mark_persisted(id) {
            Some(QueuedFollowUpPersistence::CancelAfterPersist) => {
                let result = self
                    .flush_cancelled_requests()
                    .await
                    .map_err(SessionError::Failed);
                self.start_next();
                result
            }
            Some(QueuedFollowUpPersistence::Queued) => {
                self.start_next();
                Ok(())
            }
            None => Err(SessionError::Failed(
                "accepted follow-up lost its queue ownership".into(),
            )),
        }
    }

    pub(super) async fn settle_steering(&self, id: &str) -> Result<(), String> {
        let Some(input) = self.follow_ups.mark_applied(id) else {
            return Ok(());
        };
        self.settle_request(
            input.input(),
            &Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
        )
        .await?;
        self.follow_ups.finish_delivery(id);
        self.publish_completion(
            id,
            &Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
            None,
        );
        Ok(())
    }

    pub(super) async fn settle_claimed_steering(
        &self,
        outcome: &Result<PromptOutcome, PromptError>,
    ) -> Result<(), String> {
        for input in self.follow_ups.delivering() {
            let user_interrupted = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned")
                .user_cancellation
                .is_pending();
            // A hard cancellation can end observation after journal insertion
            // but before SteeringApplied is consumed. The durable Started receipt
            // is authoritative too; never replay guidance already inserted.
            let return_unapplied = if user_interrupted && !input.applied() && !input.is_root_owned()
            {
                if let Some(replay) = input.replay_on_interrupt() {
                    replay
                } else {
                    let replay = !self
                        .projection()
                        .await?
                        .prompt_commands
                        .iter()
                        .any(|command| {
                            command.command_id == input.command_id()
                                && matches!(
                                    command.status,
                                    PromptCommandStatus::Started | PromptCommandStatus::Completed
                                )
                        });
                    // Retain the classification before a fallible terminal append
                    // can replace Started in the journal's reduced projection.
                    self.follow_ups
                        .classify_interrupted_claim(input.command_id(), replay);
                    replay
                }
            } else {
                false
            };
            let failed = if input.applied() {
                Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn))
            } else {
                match outcome {
                    Ok(output) if output.stop_reason == mimir_types::StopReason::Cancelled => {
                        Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled))
                    }
                    Err(error) => Err(error.clone()),
                    Ok(_) => Err(PromptError::Failed(
                        "run ended before guidance application".into(),
                    )),
                }
            };
            self.settle_request(input.input(), &failed).await?;
            if let Some(finished) = self.follow_ups.finish_delivery(input.command_id())
                && return_unapplied
            {
                self.follow_ups
                    .return_interrupted_claim(finished.into_input());
            }
            self.publish_completion(input.command_id(), &failed, None);
        }
        Ok(())
    }

    /// Admits the next queued request, or a delivery run for wake notices when
    /// nothing is queued. Every lease release calls this again.
    pub(super) fn start_next(self: &Arc<Self>) {
        let next = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if lifecycle.retiring
                || lifecycle.active_request.is_some()
                || lifecycle.user_cancellation.is_pending()
                || lifecycle.failed_terminal_settlement.is_some()
            {
                return;
            }
            if let Some(follow_up) = self.follow_ups.pop_ready() {
                let id = follow_up.command_id().to_string();
                lifecycle
                    .begin_prompt(id.clone())
                    .expect("idle active session accepts a queued request");
                (self.prompt_lease(id), follow_up.into_input())
            } else if self.notices.waking() > 0 && !lifecycle.configuring {
                let id = format!("prompt-{}", mimir_memory::new_session_id());
                lifecycle
                    .begin_prompt(id.clone())
                    .expect("idle active session accepts a wake run");
                let input = RunInput::boundary_follow_up(Vec::new(), self.notices.take());
                (self.prompt_lease(id), input)
            } else {
                return;
            }
        };
        next.0.spawn(next.1, None, None);
    }

    pub(crate) fn has_queued_inputs(&self) -> bool {
        self.follow_ups.has_pending()
    }

    /// Atomically withdraw the newest ordinary queued input for composer editing.
    /// The owner must await `flush_cancelled_requests` after returning it to the composer.
    pub(crate) fn withdraw_latest_follow_up(self: &Arc<Self>) -> Option<RunInput> {
        let input = {
            let _lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            self.follow_ups.withdraw_latest_follow_up()
        };
        if input.is_some() {
            self.start_next();
        }
        input
    }

    pub(crate) fn cancel_queued_inputs(&self) -> Vec<String> {
        let _lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        let queued = self.follow_ups.drain();
        let ids = queued
            .iter()
            .map(|input| input.command_id().to_string())
            .collect();
        for input in queued {
            self.follow_ups.retain_late_cancelled(input);
        }
        ids
    }

    /// Cancel one admitted request without touching its queued successors.
    pub(crate) async fn cancel_request(&self, id: &str) -> Result<bool, String> {
        let cancelled = {
            // Match native cancellation's lock order. Keep admission locked while
            // stopping children so a successor can never inherit this cancellation.
            let subagents = self
                .subagents
                .lock()
                .expect("Session subagent mutex poisoned");
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle.ensure_active()?;
            if lifecycle.active_request.as_deref() == Some(id) {
                let token = self
                    .prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned");
                if token.is_cancelled() {
                    false
                } else {
                    subagents.stop_all();
                    token.cancel();
                    true
                }
            } else {
                self.follow_ups.cancel_request(id)
            }
        };
        // Retry any previously interrupted flush as well. Unpersisted requests
        // remain retained until their acceptance appends the queued record.
        self.flush_cancelled_requests().await?;
        Ok(cancelled)
    }

    pub(super) fn cancel_requests(&self) {
        let _lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        self.prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned")
            .cancel();
        for follow_up in self.follow_ups.drain() {
            self.follow_ups.retain_late_cancelled(follow_up);
        }
    }

    pub(crate) async fn flush_cancelled_requests(&self) -> Result<(), String> {
        let _serialized = self.cancelled_flush.lock().await;
        let queued = self.follow_ups.cancelled_ready();
        if queued.is_empty() {
            return Ok(());
        }
        let entries = queued
            .iter()
            .map(|follow_up| {
                SessionAppendItem::PromptCommand(
                    follow_up
                        .input()
                        .prompt_command(follow_up.command_id(), PromptCommandStatus::Cancelled),
                )
            })
            .collect::<Vec<_>>();
        if let Err(error) = self
            .memory
            .append_entries(&self.session_id, SessionAppendParent::Active, &entries)
            .await
        {
            return Err(format!("failed to persist cancelled requests: {error}"));
        }
        for follow_up in queued {
            self.follow_ups.remove(follow_up.command_id());
            self.publish_completion(
                follow_up.command_id(),
                &Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
                None,
            );
        }
        self.publish_update(SessionUpdate::State);
        Ok(())
    }

    /// Recover only terminal journal classification, never provider execution.
    pub(super) async fn retry_failed_terminal_settlement(&self) -> Result<(), String> {
        let failed = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .failed_terminal_settlement
            .clone();
        let Some((input, error)) = failed else {
            return Ok(());
        };
        let _commit = self.observation_broker.projection_commit().await;
        let target = self
            .settle_request(&input, &Err(PromptError::Failed(error)))
            .await?;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .failed_terminal_settlement = None;
        self.updates.checkpoint(target);
        Ok(())
    }

    pub(super) async fn persist_request(
        &self,
        input: &RunInput,
        status: PromptCommandStatus,
    ) -> Result<mimir_memory::SessionLeafTarget, String> {
        let id = input
            .prompt_command_id()
            .expect("accepted input carries its request id");
        self.memory
            .append_entries(
                &self.session_id,
                SessionAppendParent::Active,
                &[SessionAppendItem::PromptCommand(
                    input.prompt_command(id, status),
                )],
            )
            .await
            .map(|outcome| {
                mimir_memory::SessionLeafTarget::from_entry_id(outcome.entry_ids.last().cloned())
            })
            .map_err(|error| format!("failed to persist session request: {error}"))
    }

    async fn settle_request(
        &self,
        input: &RunInput,
        outcome: &Result<PromptOutcome, PromptError>,
    ) -> Result<mimir_memory::SessionLeafTarget, String> {
        let id = input
            .prompt_command_id()
            .expect("accepted input carries its request id");
        let projection = self.projection().await?;
        let status = match outcome {
            Ok(output) if output.stop_reason == mimir_types::StopReason::Cancelled => {
                PromptCommandStatus::Cancelled
            }
            Ok(_) => PromptCommandStatus::Completed,
            Err(_) => PromptCommandStatus::Errored,
        };
        if let Some(previous) = projection
            .prompt_commands
            .iter()
            .rev()
            .find(|command| command.command_id == id)
            && previous.submission_key.as_deref() == input.submission_key()
            && (previous.status == status
                || (status == PromptCommandStatus::Completed
                    && matches!(
                        previous.status,
                        PromptCommandStatus::Errored | PromptCommandStatus::Cancelled
                    )))
        {
            return Ok(projection.active_leaf.clone());
        }
        self.persist_request(input, status).await
    }

    fn publish_completion(
        &self,
        id: &str,
        outcome: &Result<PromptOutcome, PromptError>,
        sequence: Option<u64>,
    ) {
        let (reason, error) = match outcome {
            Ok(output) => (
                crate::runtime::host::observation::guest_stop_reason(&output.stop_reason),
                None,
            ),
            Err(error) => ("error", Some(error.to_string())),
        };
        // Settled guidance changes queue admission and durable request state
        // without ending its root. Earlier native observations may already have
        // been read. Root completion holds lifecycle admission, so publish this
        // session-wide wakeup directly rather than reacquiring that lock.
        let _ = self.updates.send((None, SessionUpdate::State));
        self.updates.completed(Completion {
            request_id: id.to_string(),
            stop_reason: reason.to_string(),
            error,
        });
        self.complete_request_observer(id, outcome, sequence);
    }
}

pub(crate) struct PromptLease {
    actor: Arc<SessionController>,
    id: String,
    token: CancellationToken,
    settled: bool,
}

/// A finished request retains admission until its frontend has presented the
/// terminal result. Dropping it delivers completion and admits queued work.
pub(crate) struct PromptCompletion {
    lease: PromptLease,
    pub(crate) outcome: Result<PromptOutcome, PromptError>,
    terminal_update: Option<SessionUpdate>,
    checkpoint: Option<mimir_memory::SessionLeafTarget>,
    projection_commit: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl PromptCompletion {
    /// Admission remains held while the frontend records its terminal result.
    pub(crate) async fn record_run_finished(
        &self,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        let mut host = self.lease.actor.host.lock().await;
        host.as_mut()
            .ok_or_else(|| std::io::Error::other("session is closed"))?
            .record_run_finished(payload)
            .await
    }
}

impl Drop for PromptCompletion {
    fn drop(&mut self) {
        let mut lifecycle = self
            .lease
            .actor
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        self.lease
            .actor
            .stream_control
            .lock()
            .expect("session stream control mutex poisoned")
            .take();
        lifecycle.finish_prompt();
        let terminal = self
            .terminal_update
            .take()
            .unwrap_or_else(|| SessionUpdate::Finished(self.outcome.clone()));
        let sequence = self.lease.actor.updates.settle(
            (Some(self.lease.id.clone()), terminal),
            self.checkpoint.take(),
        );
        self.lease
            .actor
            .publish_completion(&self.lease.id, &self.outcome, Some(sequence));
        drop(self.projection_commit.take());
        self.lease.settled = true;
    }
}

impl PromptLease {
    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) async fn run(self, input: RunInput) -> Result<PromptCompletion, PromptError> {
        // A disconnected waiting frontend cancels its run. The owned driver keeps
        // draining cancellation before it releases admission for another request.
        let _cancel = self.token.clone().drop_guard();
        self.spawn(input, None, None)
            .await
            .map_err(|_| PromptError::Failed("session request driver stopped".into()))
    }

    async fn drain_outcome(
        &self,
        outcome: Result<PromptOutcome, PromptError>,
    ) -> Result<PromptOutcome, PromptError> {
        // Linearize exact cancellation before capturing stopped children. An
        // accepted cancellation has finished stop_all under this lifecycle lock;
        // a later one sees the sealed token and cannot enlarge the drain set.
        // Admission stays held by the lease through cleanup and publication.
        let cancelled = {
            let subagents = self
                .actor
                .subagents
                .lock()
                .expect("Session subagent mutex poisoned");
            let _lifecycle = self
                .actor
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            let cancelled = self.token.is_cancelled();
            // Frontends may cancel this token directly without controller.cancel.
            // Stop their independent child tokens before sealing/snapshotting,
            // using the same subagents -> lifecycle ordering as exact cancel.
            if cancelled {
                subagents.stop_all();
            }
            self.actor.follow_ups.cancel_root_guidance(&self.id);
            self.token.cancel();
            cancelled
        };
        // This also runs after provider errors, early admission failures and
        // cancellation. Withdraw before waiting, so goal children enter the drain.
        let settlement = self.actor.settle_goal_children().await;
        // Persisted, unclaimed guidance has no late-persistence callback left.
        // Settle its receipts here, without relying on a later projection flush.
        let cancellations = self.actor.flush_cancelled_requests().await;

        let mut outcome = match self.actor.subagents().wait_for_stopped().await {
            Ok(()) => outcome,
            Err(error) => Err(PromptError::Failed(error)),
        };
        for result in [settlement, cancellations] {
            outcome = match result {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(match outcome {
                    Ok(_) => error,
                    Err(prior) => format!("{prior}; {error}"),
                })),
            };
        }
        match outcome {
            Ok(_) if cancelled => Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
            other => other,
        }
    }

    pub(crate) fn spawn(
        self,
        input: RunInput,
        configuration: Option<crate::runtime::config::SessionConfigChange>,
        prepared_goal: Option<crate::goal::PreparedGoal>,
    ) -> tokio::sync::oneshot::Receiver<PromptCompletion> {
        let (completed, receiver) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let input = input.with_prompt_command_id(&self.id);
            let outcome = async {
                if let Some(configuration) = configuration {
                    self.actor
                        .configure(configuration)
                        .await
                        .map_err(PromptError::Configuration)?;
                }
                self.actor
                    .run_prompt(input.clone(), &self.token, &self.id, prepared_goal)
                    .await
            }
            .await;
            let outcome = self.drain_outcome(outcome).await;
            let outcome = match self.actor.finish_local_protection(Some(&self.id)).await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(match outcome {
                    Ok(_) => error,
                    Err(prior) => format!("{prior}; {error}"),
                })),
            };
            let outcome = match self.actor.settle_claimed_steering(&outcome).await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(error)),
            };

            // Drain this request before taking the persistence/publication fence:
            // observers may invoke independent tools and must not wait on our guard.
            self.actor.observation_broker.drain().await;
            let projection_commit = self.actor.observation_broker.projection_commit().await;
            let (outcome, checkpoint) = match self.actor.settle_request(&input, &outcome).await {
                Ok(target) => (outcome, Some(target)),
                Err(error) => {
                    // Keep ownership of terminal persistence after the driver
                    // releases root admission. Awaited recovery retries only
                    // classification, never execution; restart remains busy.
                    self.actor
                        .lifecycle
                        .lock()
                        .expect("session lifecycle mutex poisoned")
                        .failed_terminal_settlement = Some((input.clone(), error.clone()));
                    (Err(PromptError::Failed(error)), None)
                }
            };
            // The durable plan lifecycle transition must reach frontends before
            // this request's completion releases admission for successor work.
            self.actor.publish_implementing_plan_lifecycle(&input).await;

            let _ = completed.send(PromptCompletion {
                lease: self,
                outcome,
                checkpoint,
                projection_commit: Some(projection_commit),
                terminal_update: None,
            });
        });
        receiver
    }
}

impl Drop for PromptLease {
    fn drop(&mut self) {
        self.token.cancel();
        if !self.settled {
            let retained = self
                .actor
                .runtime
                .studio_local
                .as_ref()
                .ok()
                .and_then(Option::as_ref)
                .and_then(|studio| {
                    let operation = studio.protection(&self.actor.session_id)?;
                    if operation.request_id != self.id {
                        return None;
                    }
                    studio.close_inference_admission(&self.actor.session_id);
                    Some(operation)
                });
            let current = self.actor.configuration();
            let mut lifecycle = self
                .actor
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if let Some(operation) = retained {
                lifecycle.protection_cleanup_pending = true;
                lifecycle.execution_preparation = Some(
                    mimir_plugin::session_control::ExecutionPreparation {
                        request_id: operation.request_id,
                        configuration: lifecycle.execution_preparation.as_ref().map_or_else(
                            || {
                                super::plugin::configuration(
                                    lifecycle.running_configuration.as_ref().unwrap_or(&current),
                                )
                            },
                            |preparation| preparation.configuration.clone(),
                        ),
                        phase:
                            mimir_plugin::session_control::ExecutionPreparationPhase::CleanupPending,
                        error_code: Some("local_model_cleanup_pending".into()),
                        message: Some(
                            "Native request driver ended without confirmed cleanup; retry cleanup."
                                .into(),
                        ),
                        retryable: true,
                    },
                );
            }
            self.actor
                .stream_control
                .lock()
                .expect("session stream control mutex poisoned")
                .take();
            self.actor.follow_ups.cancel_root_guidance(&self.id);
            lifecycle.finish_prompt();
            self.actor.updates.end_request();
        }
        self.actor.idle.notify_waiters();
        self.actor.start_next();
    }
}

/// Owns synchronous admission through the durable acceptance append.
#[must_use = "retain and persist an accepted submission"]
pub(crate) struct InputSubmission {
    actor: Arc<SessionController>,
    id: String,
    input: RunInput,
    delivery: InputDelivery,
    completion: super::commands::RequestCompletion,
    lease: Option<PromptLease>,
    pending: bool,
}

impl InputSubmission {
    pub(crate) async fn persist(mut self) -> Result<InputReceipt, SessionError> {
        self.actor
            .persist_request(&self.input, PromptCommandStatus::Queued)
            .await
            .map_err(SessionError::Failed)?;
        if self.delivery == InputDelivery::Realtime {
            self.actor.publish_update(SessionUpdate::FollowUpAccepted {
                input: Arc::new(self.input.clone()),
            });
        } else if self.lease.is_none() {
            self.actor.publish_update(SessionUpdate::State);
        }
        if let Some(lease) = self.lease.take() {
            lease.spawn(self.input.clone(), None, None);
        } else {
            self.pending = false;
            self.actor.queue_persisted_follow_up(&self.id).await?;
        }
        self.pending = false;
        Ok(InputReceipt {
            id: self.id.clone(),
            completion: self.completion.clone(),
        })
    }
}

impl Drop for InputSubmission {
    fn drop(&mut self) {
        if self.pending {
            self.actor.follow_ups.remove(&self.id);
            self.actor.start_next();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::controller::view::{Read, Record};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Request completions published to public views after creation, in order.
    struct Completions(crate::runtime::controller::delivery::ViewReader);

    impl Completions {
        fn new(controller: &SessionController) -> Self {
            Self(controller.updates.view_reader_at_head())
        }

        fn try_recv(&mut self) -> Result<Completion, ()> {
            while let Some((_, record)) = self.0.try_read() {
                if let Record::Completed(completion) = record {
                    return Ok(completion);
                }
            }
            Err(())
        }

        async fn recv(&mut self) -> Result<Completion, ()> {
            loop {
                match self.0.read().await {
                    Read::Record(_, Record::Completed(completion)) => return Ok(completion),
                    Read::Record(..) | Read::Reset(..) | Read::Lagged => {}
                    Read::Empty | Read::Closed => return Err(()),
                }
            }
        }
    }

    #[tokio::test]
    async fn exact_cancellation_preserves_other_requests_and_late_persistence() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "exact-cancellation");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let host = crate::runtime::SessionHost::for_test(config);
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let active = controller.acquire_prompt().unwrap();
        let queued = controller
            .submit(RunInput::new("queued"), InputDelivery::FollowUp)
            .await
            .unwrap()
            .id;
        let successor = controller
            .submit(RunInput::new("successor"), InputDelivery::FollowUp)
            .await
            .unwrap()
            .id;
        let mut events = Completions::new(&controller);
        assert!(!controller.cancel_request("unknown").await.unwrap());
        assert!(controller.cancel_request(&queued).await.unwrap());
        assert!(!active.token.is_cancelled());
        assert_eq!(controller.follow_ups.ids(), vec![successor.clone()]);
        assert!(!controller.cancel_request(&queued).await.unwrap());
        let completion = events.try_recv().unwrap();
        assert_eq!(completion.request_id, queued);
        assert_eq!(completion.stop_reason, "cancelled");
        assert!(
            events.try_recv().is_err(),
            "exactly one terminal notification"
        );

        let late = RunInput::new("persisting").with_prompt_command_id("late");
        controller
            .follow_ups
            .push(QueuedFollowUp::new("late".into(), late.clone()));
        assert!(controller.cancel_request("late").await.unwrap());
        assert!(
            events.try_recv().is_err(),
            "no terminal before acceptance persistence"
        );
        controller
            .persist_request(&late, PromptCommandStatus::Queued)
            .await
            .unwrap();
        assert!(matches!(
            controller.follow_ups.mark_persisted("late"),
            Some(QueuedFollowUpPersistence::CancelAfterPersist)
        ));
        controller.flush_cancelled_requests().await.unwrap();
        let completion = events.try_recv().unwrap();
        assert_eq!(completion.request_id, "late");
        assert_eq!(completion.stop_reason, "cancelled");
        assert_eq!(controller.follow_ups.ids(), vec![successor]);
        assert!(controller.cancel_request(active.id()).await.unwrap());
        assert!(active.token.is_cancelled());
        assert!(!controller.cancel_request(active.id()).await.unwrap());
        let old_id = active.id().to_string();
        controller.cancel_queued_inputs();
        controller.flush_cancelled_requests().await.unwrap();
        drop(active);
        let next = controller.acquire_prompt().unwrap();
        assert!(!controller.cancel_request(&old_id).await.unwrap());
        assert!(
            !next.token.is_cancelled(),
            "a stale cancellation must not cancel a successor"
        );
        drop(next);
        controller.retire();
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn exact_active_cancellation_drains_before_starting_an_uncancelled_successor() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "exact-active");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let mut host = crate::runtime::SessionHost::for_test(config.clone());
        let started = Arc::new(tokio::sync::Notify::new());
        let drained = CancellationToken::new();
        host.session.attach_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(WaitingProvider {
                    started: started.clone(),
                    drained: drained.clone(),
                })
                .session_id(&config.id)
                .shared_memory(host.memory.clone())
                .build()
                .unwrap(),
        ));
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let owner = runtime
            .sessions
            .reserve(&config.id)
            .unwrap()
            .attach(controller.clone());
        let mut events = Completions::new(&controller);
        let first = controller
            .submit(RunInput::new("first"), InputDelivery::Start)
            .await
            .unwrap()
            .id;
        tokio::time::timeout(std::time::Duration::from_secs(3), started.notified())
            .await
            .unwrap();
        let next = controller
            .submit(RunInput::new("next"), InputDelivery::FollowUp)
            .await
            .unwrap()
            .id;
        assert!(controller.cancel_request(&first).await.unwrap());
        let completion = tokio::time::timeout(std::time::Duration::from_secs(3), events.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(completion.request_id, first);
        assert_eq!(completion.stop_reason, "cancelled");
        assert!(drained.is_cancelled());
        tokio::time::timeout(std::time::Duration::from_secs(3), started.notified())
            .await
            .unwrap();
        assert_eq!(
            controller
                .lifecycle
                .lock()
                .unwrap()
                .active_request
                .as_deref(),
            Some(next.as_str())
        );
        assert!(!controller.cancel_request(&first).await.unwrap());
        assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
        assert!(controller.cancel_request(&next).await.unwrap());
        owner.release().await.unwrap();
        let projection = controller.projection().await.unwrap();
        for id in [first, next] {
            assert!(
                projection
                    .prompt_commands
                    .iter()
                    .any(|entry| entry.command_id == id
                        && entry.status == PromptCommandStatus::Cancelled)
            );
        }
        runtime.shutdown().await.unwrap();
    }

    fn child_drain_controller(
        temp: &std::path::Path,
    ) -> (Arc<SessionController>, crate::runtime::RuntimeHost) {
        let mut config = crate::session::SessionConfig::with_id(temp, "child-drain");
        config.dir = temp.join("sessions");
        config.agent_dir = temp.join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            crate::runtime::SessionHost::for_test(config),
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        (controller, runtime)
    }

    #[tokio::test]
    async fn failed_terminal_persistence_remains_owned_until_shutdown_classifies_it() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
        let agent = mimir_agent::Agent::builder()
            .provider(GatedAnswerProvider {
                entered,
                release: Arc::new(tokio::sync::Semaphore::new(0)),
                drained: CancellationToken::new(),
            })
            .session_id(&controller.session_id)
            .shared_memory(Arc::new(controller.memory.clone()))
            .build()
            .unwrap();
        controller.attach_test_agent(Arc::new(agent));
        let mut receipt = controller
            .submit(RunInput::new("interrupted root"), InputDelivery::Start)
            .await
            .unwrap();
        requests.recv().await.unwrap();
        let journal = controller.memory.session_path(&controller.session_id);
        let retained = journal.with_extension("retained.jsonl");
        std::fs::rename(&journal, &retained).unwrap();
        std::fs::create_dir(&journal).unwrap();
        assert!(controller.cancel_request(&receipt.id).await.unwrap());
        assert!(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                receipt.completion.outcome(),
            )
            .await
            .unwrap()
            .unwrap()
            .is_err()
        );
        assert!(
            controller.is_busy(),
            "failed settlement outlives the root driver"
        );
        assert!(controller.acquire_prompt().is_err());
        assert!(controller.reserve_runtime_idle().is_err());
        assert!(controller.shutdown().await.is_err());
        std::fs::remove_dir(&journal).unwrap();
        std::fs::rename(&retained, &journal).unwrap();
        controller.shutdown().await.unwrap();
        let projection = controller.projection().await.unwrap();
        assert_eq!(
            projection
                .prompt_commands
                .iter()
                .rev()
                .find(|command| command.command_id == receipt.id)
                .unwrap()
                .status,
            PromptCommandStatus::Errored
        );
        assert!(
            requests.try_recv().is_err(),
            "classification cannot replay inference"
        );
        runtime.shutdown().await.unwrap();
    }

    async fn assert_completed_guidance(
        controller: &SessionController,
        receipt: &mut InputReceipt,
        text: &str,
    ) {
        let outcome = receipt.completion.outcome().await.unwrap().unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::EndTurn);
        let projection = controller.projection().await.unwrap();
        assert_eq!(
            projection
                .prompt_commands
                .iter()
                .filter(|entry| entry.command_id == receipt.id
                    && entry.status == PromptCommandStatus::Completed)
                .count(),
            1
        );
        assert_eq!(
            projection
                .model_messages
                .iter()
                .filter(|message| message.display_text() == text)
                .count(),
            1
        );
    }

    async fn prepare_expiring_goal(controller: &SessionController) {
        let mut locked = controller.host.lock().await;
        let host = locked.as_mut().unwrap();
        let crate::goal::GoalAction::Start(goal) = host
            .session_mut()
            .lower_goal(
                crate::commands::GoalCommand::Start {
                    objective: "expired goal".into(),
                    duration: None,
                },
                Some(RunInput::new("expired goal")),
                Some(std::time::Duration::from_millis(10)),
                None,
            )
            .unwrap()
        else {
            panic!("goal should prepare")
        };
        host.session_mut().commit_goal(goal);
        controller.publish_presentation(host);
    }

    #[tokio::test]
    async fn queued_guidance_after_goal_expiry_reaches_provider_and_preserves_explicit_window() {
        for explicit in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
            let agent = mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered,
                    release: Arc::new(tokio::sync::Semaphore::new(1)),
                    drained: CancellationToken::new(),
                })
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap();
            controller.attach_test_agent(Arc::new(agent));
            prepare_expiring_goal(&controller).await;
            let lease = controller.acquire_prompt().unwrap();
            let window = mimir_agent::ExecutionWindow::new(
                std::time::Duration::from_secs(30),
                mimir_agent::ExecutionBudgetSource::ConfiguredRoot,
            );
            let input = if explicit {
                RunInput::new("deliver after goal expiry").with_execution_window(window.clone())
            } else {
                RunInput::new("deliver after goal expiry")
            };
            let mut receipt = controller
                .submit(input, InputDelivery::Realtime)
                .await
                .unwrap();
            if explicit {
                assert_eq!(
                    controller
                        .follow_ups
                        .front()
                        .unwrap()
                        .input()
                        .execution_window(),
                    Some(&window)
                );
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            drop(lease);
            let request = tokio::time::timeout(std::time::Duration::from_secs(2), requests.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                request
                    .messages
                    .iter()
                    .filter(|message| message.display_text() == "deliver after goal expiry")
                    .count(),
                1
            );
            assert_completed_guidance(&controller, &mut receipt, "deliver after goal expiry").await;
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        }
    }

    #[tokio::test]
    async fn expired_explicit_guidance_window_is_not_removed_with_expired_goal() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
        let agent = mimir_agent::Agent::builder()
            .provider(GatedAnswerProvider {
                entered,
                release: Arc::new(tokio::sync::Semaphore::new(1)),
                drained: CancellationToken::new(),
            })
            .session_id(&controller.session_id)
            .shared_memory(Arc::new(controller.memory.clone()))
            .build()
            .unwrap();
        controller.attach_test_agent(Arc::new(agent));
        prepare_expiring_goal(&controller).await;
        let lease = controller.acquire_prompt().unwrap();
        let window = mimir_agent::ExecutionWindow::new(
            std::time::Duration::from_millis(10),
            mimir_agent::ExecutionBudgetSource::ConfiguredRoot,
        );
        let mut receipt = controller
            .submit(
                RunInput::new("explicit bound").with_execution_window(window.clone()),
                InputDelivery::Realtime,
            )
            .await
            .unwrap();
        assert_eq!(
            controller
                .follow_ups
                .front()
                .unwrap()
                .input()
                .execution_window(),
            Some(&window)
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        drop(lease);
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            receipt.completion.outcome(),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::Deadline);
        assert!(requests.try_recv().is_err());
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    async fn persist_root_owned_guidance(
        controller: &Arc<SessionController>,
        root: &str,
    ) -> InputReceipt {
        let id = "root-owned-guidance".to_string();
        let input = RunInput::new("edited objective")
            .with_prompt_command_id(&id)
            .realtime_follow_up();
        let completion = controller.observe_request_completion(&id);
        controller
            .follow_ups
            .push(QueuedFollowUp::new(id.clone(), input.clone()).with_root_owner(root.to_string()));
        InputSubmission {
            actor: controller.clone(),
            id,
            input,
            delivery: InputDelivery::Realtime,
            completion,
            lease: None,
            pending: true,
        }
        .persist()
        .await
        .unwrap()
    }

    async fn assert_cancelled_root_guidance(
        controller: &SessionController,
        receipt: &mut InputReceipt,
        events: &mut Completions,
    ) {
        // Neither a projection (which itself flushes) nor another command may
        // supply the missing cancellation settlement.
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            receipt.completion.outcome(),
        )
        .await
        .expect("root drain must settle persisted unclaimed guidance")
        .unwrap()
        .unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::Cancelled);
        let notification = events.try_recv().unwrap();
        assert_eq!(notification.request_id, receipt.id);
        assert_eq!(notification.stop_reason, "cancelled");
        assert!(events.try_recv().is_err(), "one terminal notification");
        let target = controller
            .memory
            .active_leaf_target(&controller.session_id)
            .await
            .unwrap();
        let projection = controller.projection_at(target).await.unwrap();
        assert_eq!(
            projection
                .prompt_commands
                .iter()
                .rev()
                .find(|entry| entry.command_id == receipt.id)
                .unwrap()
                .status,
            PromptCommandStatus::Cancelled
        );
        assert!(controller.follow_ups.ids().is_empty());
    }

    #[tokio::test]
    async fn root_drain_settles_persisted_unclaimed_guidance_without_another_command() {
        for stop in ["normal", "cancelled", "error"] {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let lease = controller.acquire_prompt().unwrap();
            let mut events = Completions::new(&controller);
            let mut receipt = persist_root_owned_guidance(&controller, lease.id()).await;
            assert!(futures::poll!(Box::pin(receipt.completion.outcome())).is_pending());
            assert_eq!(controller.follow_ups.ids(), vec![receipt.id.clone()]);
            let outcome = if stop == "error" {
                Err(PromptError::Failed("original provider failure".into()))
            } else {
                Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn))
            };
            if stop == "cancelled" {
                lease.cancellation_token().cancel();
            }
            let outcome = lease.drain_outcome(outcome).await;
            match stop {
                "error" => assert!(
                    outcome
                        .unwrap_err()
                        .to_string()
                        .contains("original provider failure")
                ),
                "cancelled" => assert_eq!(
                    outcome.unwrap().stop_reason,
                    mimir_types::StopReason::Cancelled
                ),
                _ => assert_eq!(
                    outcome.unwrap().stop_reason,
                    mimir_types::StopReason::EndTurn
                ),
            }
            assert_cancelled_root_guidance(&controller, &mut receipt, &mut events).await;
            drop(lease);
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        }
    }

    #[tokio::test]
    async fn root_drain_retains_failed_guidance_settlement_and_prior_error_for_recovery() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let lease = controller.acquire_prompt().unwrap();
        let mut events = Completions::new(&controller);
        let mut receipt = persist_root_owned_guidance(&controller, lease.id()).await;
        let sessions = temp.path().join("sessions");
        let saved = temp.path().join("saved-sessions");
        std::fs::rename(&sessions, &saved).unwrap();
        std::fs::write(&sessions, "not a directory").unwrap();
        lease.cancellation_token().cancel();
        let outcome = lease
            .drain_outcome(Err(PromptError::Failed("original provider failure".into())))
            .await;
        let error = outcome.unwrap_err().to_string();
        assert!(error.contains("original provider failure"));
        assert!(error.contains("failed to persist cancelled requests"));
        assert!(futures::poll!(Box::pin(receipt.completion.outcome())).is_pending());
        assert!(
            events.try_recv().is_err(),
            "no terminal before durable cancellation"
        );
        assert_eq!(controller.follow_ups.cancelled_ready().len(), 1);
        std::fs::remove_file(&sessions).unwrap();
        std::fs::rename(saved, &sessions).unwrap();
        controller.flush_cancelled_requests().await.unwrap();
        assert_cancelled_root_guidance(&controller, &mut receipt, &mut events).await;
        drop(lease);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn root_driver_settles_persisted_unclaimed_guidance_before_completion() {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
            let agent = mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered,
                    release: Arc::new(tokio::sync::Semaphore::new(0)),
                    drained: CancellationToken::new(),
                })
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap();
            controller.attach_test_agent(Arc::new(agent));
            let lease = controller.acquire_prompt().unwrap();
            let root = lease.id().to_string();
            let cancel = lease.cancellation_token();
            let run = lease.spawn(RunInput::new("original"), None, None);
            requests.recv().await.unwrap();
            let mut events = Completions::new(&controller);
            let mut receipt = persist_root_owned_guidance(&controller, &root).await;
            assert!(futures::poll!(Box::pin(receipt.completion.outcome())).is_pending());
            cancel.cancel();
            let completion = run.await.unwrap();
            assert_eq!(
                completion.outcome.as_ref().unwrap().stop_reason,
                mimir_types::StopReason::Cancelled
            );
            assert_cancelled_root_guidance(&controller, &mut receipt, &mut events).await;
            drop(completion);
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        })
        .await
        .unwrap();
    }

    async fn state_before_guidance_completion(
        view: &mut Box<dyn mimir_plugin::session_control::SessionView>,
        guidance: &str,
    ) -> mimir_plugin::session_control::ViewState {
        use mimir_plugin::session_control as api;

        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            let mut latest = None;
            loop {
                match view.next().await.unwrap().item {
                    api::ViewItem::State(state) => latest = Some(state),
                    api::ViewItem::Completed(done) if done.request_id == guidance => {
                        return latest.expect("settled guidance must publish fresh controls before its terminal notification");
                    }
                    _ => {}
                }
            }
        })
        .await
        .unwrap()
    }

    async fn pending_goal_controller(
        temp: &std::path::Path,
    ) -> (Arc<SessionController>, crate::runtime::RuntimeHost, String) {
        let (controller, runtime) = child_drain_controller(temp);
        let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
        controller.attach_test_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered,
                    release: Arc::new(tokio::sync::Semaphore::new(0)),
                    drained: CancellationToken::new(),
                })
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap(),
        ));
        let started = controller
            .execute_goal(
                crate::commands::GoalCommand::Start {
                    objective: "original objective".into(),
                    duration: None,
                },
                Some(RunInput::new("original objective")),
                None,
            )
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), requests.recv())
            .await
            .unwrap()
            .unwrap();
        (controller, runtime, started.request_id.unwrap())
    }

    #[tokio::test]
    async fn existing_view_refreshes_goal_controls_after_edit_guidance_consumption() {
        use mimir_plugin::session_control as api;

        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime, root) = pending_goal_controller(temp.path()).await;
        let mut completion = controller.observe_request_completion(&root);
        let before = controller.view_state().await.unwrap();
        controller
            .execute_goal(
                crate::commands::GoalCommand::Edit {
                    objective: "edited objective".into(),
                },
                None,
                Some(&before.goal_controls.revision),
            )
            .await
            .unwrap();
        let guidance = controller.follow_ups.ids().pop().unwrap();
        let mut view = controller.open_view(api::ViewDetail::Lifecycle).unwrap();
        let api::ViewItem::Start(start) = view.next().await.unwrap().item else {
            panic!("existing view starts with queued edit guidance");
        };
        let queued = start.state;
        assert_eq!(queued.active_request.as_deref(), Some(root.as_str()));
        assert_eq!(queued.goal.as_ref().unwrap().objective, "edited objective");
        assert!(
            queued
                .requests
                .iter()
                .any(|request| request.id == guidance
                    && request.status == api::RequestStatus::Queued)
        );
        // Reproduce the observation/host-consumer race: the preceding model
        // boundary's state has already been read before SteeringApplied settles.
        controller.publish_update(SessionUpdate::State);
        assert!(matches!(
            view.next().await.unwrap().item,
            api::ViewItem::State(_)
        ));
        assert_eq!(controller.follow_ups.claim_realtime().len(), 1);
        controller.settle_steering(&guidance).await.unwrap();
        let fresh = controller.view_state().await.unwrap();
        assert_ne!(fresh.goal_controls.revision, queued.goal_controls.revision);
        assert_eq!(fresh.active_request, queued.active_request);
        assert_eq!(
            fresh.goal.as_ref().unwrap().id,
            queued.goal.as_ref().unwrap().id
        );
        let state = state_before_guidance_completion(&mut view, &guidance).await;
        assert_eq!(state.goal_controls.revision, fresh.goal_controls.revision);
        assert_eq!(state.active_request.as_deref(), Some(root.as_str()));
        for action in [api::GoalAction::Start, api::GoalAction::Resume] {
            let admission = state
                .goal_controls
                .actions
                .iter()
                .find(|item| item.action == action)
                .unwrap();
            assert!(
                !admission.admitted,
                "consumption must not relax busy admission"
            );
            assert_eq!(
                admission.reason.as_deref(),
                Some("A request is active or stopping; wait for awaited cleanup")
            );
        }
        assert!(state.requests.iter().any(
            |request| request.id == guidance && request.status == api::RequestStatus::Completed
        ));
        assert!(
            matches!(controller.execute_goal(crate::commands::GoalCommand::Pause, None, Some(&queued.goal_controls.revision)).await, Err(super::super::goals::GoalCommandError::Invalid(message)) if message.contains("stale"))
        );
        controller
            .execute_goal(
                crate::commands::GoalCommand::Pause,
                None,
                Some(&fresh.goal_controls.revision),
            )
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn existing_view_refreshes_consumed_guidance_on_each_terminal_outcome() {
        use mimir_plugin::session_control as api;

        for expected in [
            api::RequestStatus::Completed,
            api::RequestStatus::Cancelled,
            api::RequestStatus::Failed,
        ] {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime, root) = pending_goal_controller(temp.path()).await;
            let receipt = persist_root_owned_guidance(&controller, &root).await;
            let mut view = controller.open_view(api::ViewDetail::Lifecycle).unwrap();
            let api::ViewItem::Start(start) = view.next().await.unwrap().item else {
                panic!("view starts with queued guidance");
            };
            let queued = start.state.goal_controls.revision;
            assert_eq!(controller.follow_ups.claim_realtime().len(), 1);
            let outcome = match expected {
                api::RequestStatus::Completed => {
                    controller.follow_ups.mark_applied(&receipt.id).unwrap();
                    Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn))
                }
                api::RequestStatus::Cancelled => {
                    Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled))
                }
                _ => Err(PromptError::Failed("guidance delivery failed".into())),
            };
            controller.settle_claimed_steering(&outcome).await.unwrap();
            let fresh = controller.view_state().await.unwrap();
            assert_ne!(queued, fresh.goal_controls.revision);
            let state = state_before_guidance_completion(&mut view, &receipt.id).await;
            assert_eq!(state.goal_controls.revision, fresh.goal_controls.revision);
            assert_eq!(state.active_request.as_deref(), Some(root.as_str()));
            assert!(
                state
                    .requests
                    .iter()
                    .any(|request| request.id == receipt.id && request.status == expected)
            );
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        }
    }

    #[tokio::test]
    async fn realtime_receipts_wait_for_application_and_settle_each_id_once() {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
            let release = Arc::new(tokio::sync::Semaphore::new(0));
            let queue = controller.follow_ups.clone();
            let agent = mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered,
                    release: release.clone(),
                    drained: CancellationToken::new(),
                })
                .boundary_input_source(Arc::new(move || queue.claim_realtime()))
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap();
            controller.attach_test_agent(Arc::new(agent));
            let lease = controller.acquire_prompt().unwrap();
            let root = lease.id().to_string();
            let run = lease.spawn(
                RunInput::new("/goal 30m finish the receipt check"),
                None,
                None,
            );
            requests.recv().await.unwrap();
            let mut first = controller
                .submit(RunInput::new("first guidance"), InputDelivery::Realtime)
                .await
                .unwrap();
            let mut second = controller
                .submit(RunInput::new("second guidance"), InputDelivery::Realtime)
                .await
                .unwrap();
            let cancelled = controller
                .submit(RunInput::new("cancelled guidance"), InputDelivery::Realtime)
                .await
                .unwrap();
            assert!(controller.cancel_request(&cancelled.id).await.unwrap());
            assert!(futures::poll!(Box::pin(first.completion.outcome())).is_pending());
            assert!(futures::poll!(Box::pin(second.completion.outcome())).is_pending());
            let projection = controller.projection().await.unwrap();
            for id in [&first.id, &second.id] {
                assert_eq!(
                    projection
                        .prompt_commands
                        .iter()
                        .rev()
                        .find(|command| &command.command_id == id)
                        .unwrap()
                        .status,
                    PromptCommandStatus::Queued
                );
            }
            release.add_permits(1);
            let next = requests.recv().await.unwrap();
            for text in ["first guidance", "second guidance"] {
                assert_eq!(
                    next.messages
                        .iter()
                        .filter(|message| message.display_text() == text)
                        .count(),
                    1
                );
                assert_eq!(
                    next.messages
                        .iter()
                        .map(mimir_types::Message::model_text)
                        .collect::<String>()
                        .matches(text)
                        .count(),
                    1
                );
            }
            assert!(
                !next
                    .messages
                    .iter()
                    .any(|message| message.model_text().contains("cancelled guidance"))
            );
            for (receipt, text) in [
                (&mut first, "first guidance"),
                (&mut second, "second guidance"),
            ] {
                assert_completed_guidance(&controller, receipt, text).await;
            }
            assert!(controller.cancel_request(&root).await.unwrap());
            let completion = run.await.unwrap();
            assert_eq!(
                completion.outcome.as_ref().unwrap().stop_reason,
                mimir_types::StopReason::Cancelled
            );
            drop(completion);
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn guidance_after_the_last_boundary_remains_queued_until_successor_application() {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
            let release = Arc::new(tokio::sync::Semaphore::new(1));
            let queue = controller.follow_ups.clone();
            controller.attach_test_agent(Arc::new(
                mimir_agent::Agent::builder()
                    .provider(GatedAnswerProvider {
                        entered,
                        release: release.clone(),
                        drained: CancellationToken::new(),
                    })
                    .boundary_input_source(Arc::new(move || queue.claim_realtime()))
                    .session_id(&controller.session_id)
                    .shared_memory(Arc::new(controller.memory.clone()))
                    .build()
                    .unwrap(),
            ));
            let lease = controller.acquire_prompt().unwrap();
            let root = lease.id().to_string();
            let run = lease.spawn(RunInput::new("original"), None, None);
            requests.recv().await.unwrap();
            let completion = run.await.unwrap();
            assert_eq!(
                completion.outcome.as_ref().unwrap().stop_reason,
                mimir_types::StopReason::EndTurn
            );
            let mut guidance = controller
                .submit(RunInput::new("late guidance"), InputDelivery::Realtime)
                .await
                .unwrap();
            assert!(futures::poll!(Box::pin(guidance.completion.outcome())).is_pending());
            assert_eq!(controller.follow_ups.ids(), vec![guidance.id.clone()]);
            drop(completion);
            let successor = requests.recv().await.unwrap();
            assert_eq!(
                successor
                    .messages
                    .iter()
                    .filter(|message| message.display_text() == "late guidance")
                    .count(),
                1
            );
            release.add_permits(1);
            assert_eq!(
                guidance
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::EndTurn
            );
            let projection = controller.projection().await.unwrap();
            for id in [root, guidance.id] {
                assert_eq!(
                    projection
                        .prompt_commands
                        .iter()
                        .rev()
                        .find(|command| command.command_id == id)
                        .unwrap()
                        .status,
                    PromptCommandStatus::Completed
                );
            }
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn failed_delivery_settlement_retains_applied_input_for_retry() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let lease = controller.acquire_prompt().unwrap();
        let mut applied = controller
            .submit(RunInput::new("applied guidance"), InputDelivery::Realtime)
            .await
            .unwrap();
        let mut failed = controller
            .submit(RunInput::new("failed guidance"), InputDelivery::Realtime)
            .await
            .unwrap();
        let claimed = controller.follow_ups.claim_realtime();
        assert_eq!(claimed.len(), 2);
        controller
            .memory
            .append_entries(
                &controller.session_id,
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(mimir_types::Message::user(
                    "applied guidance",
                ))],
            )
            .await
            .unwrap();
        let sessions = temp.path().join("sessions");
        let saved = temp.path().join("saved-sessions");
        std::fs::rename(&sessions, &saved).unwrap();
        std::fs::write(&sessions, "not a directory").unwrap();
        assert!(controller.settle_steering(&applied.id).await.is_err());
        assert!(futures::poll!(Box::pin(applied.completion.outcome())).is_pending());
        assert_eq!(controller.follow_ups.delivering().len(), 2);
        std::fs::remove_file(&sessions).unwrap();
        std::fs::rename(saved, &sessions).unwrap();
        controller
            .settle_claimed_steering(&Err(PromptError::Failed("guidance append failed".into())))
            .await
            .unwrap();
        assert_eq!(
            applied
                .completion
                .outcome()
                .await
                .unwrap()
                .unwrap()
                .stop_reason,
            mimir_types::StopReason::EndTurn
        );
        assert!(failed.completion.outcome().await.unwrap().is_err());
        assert!(controller.follow_ups.delivering().is_empty());
        let projection = controller.projection().await.unwrap();
        for (id, status) in [
            (applied.id, PromptCommandStatus::Completed),
            (failed.id, PromptCommandStatus::Errored),
        ] {
            assert_eq!(
                projection
                    .prompt_commands
                    .iter()
                    .filter(|command| command.command_id == id && command.status == status)
                    .count(),
                1
            );
        }
        drop(lease);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn failed_guidance_persistence_does_not_cancel_parent() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let lease = controller.acquire_prompt().unwrap();
        controller
            .persist_request(
                &RunInput::new("parent").with_prompt_command_id(lease.id()),
                PromptCommandStatus::Queued,
            )
            .await
            .unwrap();
        let sessions = temp.path().join("sessions");
        let saved = temp.path().join("saved-sessions");
        std::fs::rename(&sessions, &saved).unwrap();
        std::fs::write(&sessions, "not a directory").unwrap();
        let result = controller
            .submit(RunInput::new("guidance"), InputDelivery::Realtime)
            .await;
        std::fs::remove_file(&sessions).unwrap();
        std::fs::rename(&saved, &sessions).unwrap();
        assert!(result.is_err());
        assert!(!lease.token.is_cancelled());
        assert!(!controller.has_queued_inputs());
        drop(lease);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[derive(Clone)]
    struct GatedAnswerProvider {
        entered: tokio::sync::mpsc::UnboundedSender<mimir_provider::CompletionRequest>,
        release: Arc<tokio::sync::Semaphore>,
        drained: CancellationToken,
    }

    #[async_trait::async_trait]
    impl mimir_provider::Provider for GatedAnswerProvider {
        fn name(&self) -> &'static str {
            "gated-answer"
        }
        fn context_window(&self, _: &str) -> u64 {
            32_768
        }
        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities::default()
        }
        async fn complete(
            &self,
            request: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            let _drained = self.drained.clone().drop_guard();
            self.entered.send(request.clone()).unwrap();
            self.release.acquire().await.unwrap().forget();
            mimir_provider::Provider::complete(
                &AnswerProvider(Arc::new(AtomicUsize::new(0))),
                request,
            )
            .await
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "steering, waiting, and cleanup barriers are checked across one child lifecycle"
    )]
    async fn steering_preserves_children(waiting_for_results: bool, explicit_stop: bool) {
        use crate::subagents::runs::{CleanupBarrier, SubagentRunStatus, SubagentRuns};
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let runs = SubagentRuns::new("child-drain", 1, |_| {});
            *controller.subagents.lock().unwrap() = runs.clone();
            let (child_tx, mut child_rx) = tokio::sync::mpsc::unbounded_channel();
            let child_release = Arc::new(tokio::sync::Semaphore::new(0));
            let child_drained = CancellationToken::new();
            let provider = GatedAnswerProvider {
                entered: child_tx,
                release: child_release.clone(),
                drained: child_drained.clone(),
            };
            runs.set_builder(move |_| {
                let provider = provider.clone();
                async move {
                    mimir_agent::Agent::builder()
                        .provider(provider)
                        .build()
                        .map(Arc::new)
                        .map_err(|error| error.to_string())
                }
            });
            let cleanup = CleanupBarrier::default();
            cleanup.release.cancel();
            let running = runs.launch_with_cleanup_barrier(cleanup.clone());
            child_rx.recv().await.unwrap(); // Child is inside Provider::complete.
            let queued = runs.launch_with_cleanup_barrier(cleanup);

            let (parent_tx, mut parent_rx) = tokio::sync::mpsc::unbounded_channel();
            let parent_release = Arc::new(tokio::sync::Semaphore::new(usize::from(
                waiting_for_results,
            )));
            let follow_ups = controller.follow_ups.clone();
            let agent = mimir_agent::Agent::builder()
                .boundary_input_source(Arc::new(move || follow_ups.claim_realtime()))
                .provider(GatedAnswerProvider {
                    entered: parent_tx,
                    release: parent_release.clone(),
                    drained: CancellationToken::new(),
                })
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap();
            controller
                .host
                .lock()
                .await
                .as_mut()
                .unwrap()
                .session
                .attach_agent(Arc::new(agent));
            let lease = controller.acquire_prompt().unwrap();
            let id = lease.id.clone();
            let receiver = lease.spawn(RunInput::new("parent"), None, None);
            parent_rx.recv().await.unwrap();
            if waiting_for_results {
                while controller.completion_rx.try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
            }
            let mut guidance = controller
                .submit(RunInput::new("new guidance"), InputDelivery::Realtime)
                .await
                .unwrap();
            if explicit_stop {
                assert!(controller.cancel_request(&id).await.unwrap());
                let completion = receiver.await.unwrap();
                assert_eq!(
                    completion.outcome.as_ref().unwrap().stop_reason,
                    mimir_types::StopReason::Cancelled
                );
                assert_eq!(
                    runs.snapshot(&running).unwrap().status,
                    SubagentRunStatus::Stopped
                );
                assert_eq!(
                    runs.snapshot(&queued).unwrap().status,
                    SubagentRunStatus::Stopped
                );
                controller.cancel_queued_inputs();
                controller.flush_cancelled_requests().await.unwrap();
                drop(completion);
            } else {
                let receiver = if waiting_for_results {
                    let completion = receiver.await.unwrap();
                    assert_eq!(
                        completion.outcome.as_ref().unwrap().stop_reason,
                        mimir_types::StopReason::EndTurn
                    );
                    drop(completion);
                    None
                } else {
                    parent_release.add_permits(1);
                    Some(receiver)
                };
                let request = parent_rx.recv().await.unwrap();
                assert!(format!("{:?}", request.messages).contains("new guidance"));
                assert!(
                    !child_drained.is_cancelled(),
                    "same child provider call survives successor admission"
                );
                assert_eq!(
                    runs.snapshot(&running).unwrap().status,
                    SubagentRunStatus::Running
                );
                assert_eq!(
                    runs.snapshot(&queued).unwrap().status,
                    SubagentRunStatus::Queued
                );
                child_release.add_permits(2);
                for id in [&running, &queued] {
                    while runs.outcome(id).unwrap().is_none() {
                        tokio::task::yield_now().await;
                    }
                    assert_eq!(
                        runs.snapshot(id).unwrap().status,
                        SubagentRunStatus::Completed
                    );
                    runs.claim_completion(id);
                }
                parent_release.add_permits(1);
                assert_eq!(
                    guidance
                        .completion
                        .outcome()
                        .await
                        .unwrap()
                        .unwrap()
                        .stop_reason,
                    mimir_types::StopReason::EndTurn
                );
                if let Some(receiver) = receiver {
                    let completion = receiver.await.unwrap();
                    assert_eq!(
                        completion.outcome.as_ref().unwrap().stop_reason,
                        mimir_types::StopReason::EndTurn
                    );
                    drop(completion);
                }
            }
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        })
        .await
        .unwrap();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one scenario checks admission, cancellation, recovery, durable receipts and successor ordering"
    )]
    async fn interrupt_replay_after_child_settlement(claim_steer: bool) {
        use crate::subagents::runs::CleanupBarrier;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
            let release = Arc::new(tokio::sync::Semaphore::new(0));
            let queue = controller.follow_ups.clone();
            controller.attach_test_agent(Arc::new(
                mimir_agent::Agent::builder()
                    .boundary_input_source(Arc::new(move || queue.claim_realtime()))
                    .provider(GatedAnswerProvider {
                        entered,
                        release: release.clone(),
                        drained: CancellationToken::new(),
                    })
                    .session_id(&controller.session_id)
                    .shared_memory(Arc::new(controller.memory.clone()))
                    .build()
                    .unwrap(),
            ));
            let mut root = controller
                .submit(RunInput::new("root"), InputDelivery::Start)
                .await
                .unwrap();
            requests.recv().await.unwrap();
            let runs = controller.subagents();
            let child_started = Arc::new(tokio::sync::Notify::new());
            let started = child_started.clone();
            runs.set_builder(move |_| {
                let started = started.clone();
                async move {
                    mimir_agent::Agent::builder()
                        .provider(mimir_test_support::PendingProvider::signalling(started))
                        .build()
                        .map(Arc::new)
                        .map_err(|error| error.to_string())
                }
            });
            let barrier = CleanupBarrier::default();
            let _release_on_failure = barrier.release.clone().drop_guard();
            let child = runs.launch_with_cleanup_barrier(barrier.clone());
            child_started.notified().await;
            // Synchronous frontend admission is visible before persistence is even polled.
            let mut steer = Some(
                controller
                    .prepare_submission(
                        RunInput::new("fresh steer"),
                        InputDelivery::Realtime,
                        "old-steer".into(),
                    )
                    .unwrap(),
            );
            let mut saved_steer = None;
            if claim_steer {
                saved_steer = Some(steer.take().unwrap().persist().await.unwrap());
                assert_eq!(controller.follow_ups.claim_realtime().len(), 1);
            }
            let ordinary = controller
                .prepare_submission(
                    RunInput::new("restore ordinary"),
                    InputDelivery::FollowUp,
                    "old-ordinary".into(),
                )
                .unwrap();
            assert_eq!(controller.follow_ups.pending_inputs().len(), 2);
            let mut cancellation = controller.begin_user_cancel().unwrap();
            assert_eq!(
                cancellation.take_queued_inputs()[0].visible_text(),
                "restore ordinary"
            );
            assert!(controller.follow_ups.claim_realtime().is_empty());
            let settling = tokio::spawn(cancellation.settle());
            barrier.entered.cancelled().await;
            let mut original_steer = if let Some(submission) = steer {
                submission.persist().await.unwrap()
            } else {
                saved_steer.unwrap()
            };
            let mut original_ordinary = ordinary.persist().await.unwrap();
            assert!(!settling.is_finished());
            assert!(
                requests.try_recv().is_err(),
                "no replacement model request before recovery"
            );
            assert!(futures::poll!(Box::pin(root.completion.outcome())).is_pending());
            barrier.release.cancel();
            settling.await.unwrap().unwrap();
            runs.claim_completion(&child);
            assert_eq!(
                root.completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            let fresh = requests.recv().await.unwrap();
            let text = fresh
                .messages
                .iter()
                .map(mimir_types::Message::model_text)
                .collect::<String>();
            assert!(
                text.contains("<issue_description>\nfresh steer\n</issue_description>"),
                "{text}"
            );
            assert!(!text.contains("restore ordinary"));
            assert_eq!(
                original_steer
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            assert_eq!(
                original_ordinary
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            release.add_permits(1);
            while controller.is_busy() {
                tokio::task::yield_now().await;
            }
            let projection = controller.projection().await.unwrap();
            let replay = projection
                .prompt_commands
                .iter()
                .find(|command| command.text == "fresh steer" && command.command_id != "old-steer")
                .unwrap();
            assert_eq!(replay.prompt_intent, mimir_types::PromptIntent::Fresh);
            assert!(
                !controller.cancel_request(&root.id).await.unwrap(),
                "old IDs cannot cancel replay"
            );
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        })
        .await
        .expect("interruption and replay must settle");
    }

    #[tokio::test]
    async fn user_interrupt_replays_unclaimed_steers_after_authoritative_child_settlement() {
        interrupt_replay_after_child_settlement(false).await;
    }

    #[tokio::test]
    async fn user_interrupt_replays_claimed_unapplied_steers_after_authoritative_child_settlement()
    {
        interrupt_replay_after_child_settlement(true).await;
    }

    #[tokio::test]
    async fn user_interrupt_never_replays_a_journal_started_claim_without_applied_event() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let root = controller.acquire_prompt().unwrap();
        let receipt = controller
            .submit_identified(
                RunInput::new("already inserted"),
                InputDelivery::Realtime,
                "inserted".into(),
            )
            .await
            .unwrap();
        let claimed = controller.follow_ups.claim_realtime();
        assert_eq!(claimed.len(), 1);
        controller
            .persist_request(&claimed[0], PromptCommandStatus::Started)
            .await
            .unwrap();
        let cancellation = controller.begin_user_cancel().unwrap();
        controller
            .settle_claimed_steering(&Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)))
            .await
            .unwrap();
        assert!(controller.follow_ups.take_interrupted_claims().is_empty());
        drop(root);
        cancellation.settle().await.unwrap();
        assert!(controller.follow_ups.pending_inputs().is_empty());
        assert!(!controller.cancel_request(&receipt.id).await.unwrap());
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one lifecycle regression covers storage failure, retained claims, recovery and exactly-once replay"
    )]
    async fn interrupted_claim_storage_recovery(append_only: bool) {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
            let release = Arc::new(tokio::sync::Semaphore::new(0));
            controller.attach_test_agent(Arc::new(
                mimir_agent::Agent::builder()
                    .provider(GatedAnswerProvider {
                        entered,
                        release: release.clone(),
                        drained: CancellationToken::new(),
                    })
                    .session_id(&controller.session_id)
                    .shared_memory(Arc::new(controller.memory.clone()))
                    .build()
                    .unwrap(),
            ));
            let mut root = controller
                .submit(RunInput::new("root"), InputDelivery::Start)
                .await
                .unwrap();
            requests.recv().await.unwrap();
            let mut inserted = controller
                .submit_identified(
                    RunInput::new("inserted steer"),
                    InputDelivery::Realtime,
                    "inserted-steer".into(),
                )
                .await
                .unwrap();
            let mut unapplied = controller
                .submit_identified(
                    RunInput::new("unapplied steer"),
                    InputDelivery::Realtime,
                    "unapplied-steer".into(),
                )
                .await
                .unwrap();
            let claims = controller.follow_ups.claim_realtime();
            assert_eq!(claims.len(), 2);
            controller
                .persist_request(&claims[0], PromptCommandStatus::Started)
                .await
                .unwrap();
            controller
                .memory
                .append_entries(
                    &controller.session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(mimir_types::Message::user(
                        "inserted steer",
                    ))],
                )
                .await
                .unwrap();
            let sessions = temp.path().join("sessions");
            let saved = temp.path().join("saved-sessions");
            let path = controller.memory.session_path(&controller.session_id);
            let permissions = std::fs::metadata(&path).unwrap().permissions();
            if append_only {
                let mut readonly = permissions.clone();
                readonly.set_readonly(true);
                std::fs::set_permissions(&path, readonly).unwrap();
                assert!(controller.projection().await.is_ok());
            } else {
                std::fs::rename(&sessions, &saved).unwrap();
                std::fs::write(&sessions, "not a directory").unwrap();
                assert!(controller.projection().await.is_err());
            }
            let cancellation = controller.begin_user_cancel().unwrap();
            let failed = cancellation.settle().await;
            let retained = controller.follow_ups.delivering();
            if append_only {
                std::fs::set_permissions(&path, permissions).unwrap();
            } else {
                std::fs::remove_file(&sessions).unwrap();
                std::fs::rename(saved, &sessions).unwrap();
            }
            if append_only {
                // An append can commit before reporting a later storage failure.
                // Its terminal record replaces Started in the reduced projection;
                // the retained claim must remember that delivery was established.
                controller
                    .persist_request(&claims[0], PromptCommandStatus::Cancelled)
                    .await
                    .unwrap();
            }
            let failure = failed.expect_err("unsettled claims must fail cancellation cleanup");
            assert!(
                failure.inputs.is_empty(),
                "unknown journal delivery must not be restored"
            );
            assert_eq!(retained.len(), 2);
            assert_eq!(retained[0].command_id(), inserted.id);
            assert_eq!(retained[1].command_id(), unapplied.id);
            assert!(controller.is_busy(), "unclassified claims retain admission");
            assert!(controller.acquire_prompt().is_err());
            assert!(root.completion.outcome().await.unwrap().is_err());
            assert!(futures::poll!(Box::pin(unapplied.completion.outcome())).is_pending());
            controller
                .begin_user_cancel()
                .expect("failed cancellation is retryable without an active root")
                .settle()
                .await
                .unwrap();
            assert!(controller.follow_ups.delivering().is_empty());
            let fresh = requests.recv().await.unwrap();
            let context = fresh
                .messages
                .iter()
                .map(mimir_types::Message::model_text)
                .collect::<String>();
            assert_eq!(context.matches("unapplied steer").count(), 1, "{context}");
            release.add_permits(1);
            while controller.is_busy() {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                unapplied
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            assert_eq!(
                inserted
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            let projection = controller.projection().await.unwrap();
            // The Started claim was inserted directly into the journal, without
            // a SteeringApplied event. Verify the durable boundary, not the
            // test agent's independent in-memory conversation cache.
            for text in ["unapplied steer", "inserted steer"] {
                assert_eq!(
                    projection
                        .model_messages
                        .iter()
                        .filter(|message| message.display_text() == text)
                        .count(),
                    1,
                    "{text} must be durable exactly once",
                );
            }
            let transcript = controller
                .memory
                .load_transcript(&controller.session_id)
                .await
                .unwrap();
            for id in [&unapplied.id, &inserted.id] {
                assert_eq!(
                    transcript
                        .entries
                        .iter()
                        .filter_map(mimir_memory::SessionEntry::prompt_command)
                        .filter(|command| &command.command_id == id
                            && command.status == PromptCommandStatus::Cancelled)
                        .count(),
                    1,
                    "one durable terminal append for {id}",
                );
            }
            assert_eq!(
                projection
                    .prompt_commands
                    .iter()
                    .filter(|command| command.text == "unapplied steer"
                        && command.command_id != unapplied.id
                        && command.status == PromptCommandStatus::Completed)
                    .count(),
                1
            );
            assert!(
                !projection
                    .prompt_commands
                    .iter()
                    .any(|command| command.text == "inserted steer"
                        && command.command_id != inserted.id)
            );
            assert!(requests.try_recv().is_err());
            controller.shutdown().await.unwrap();
            runtime.shutdown().await.unwrap();
        })
        .await
        .expect("interrupted claim recovery must settle");
    }

    #[tokio::test]
    async fn interrupted_claim_projection_failure_retains_owner_until_recovery() {
        interrupted_claim_storage_recovery(false).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn interrupted_claim_terminal_append_failure_retains_owner_until_recovery() {
        interrupted_claim_storage_recovery(true).await;
    }

    async fn saved_successor_after_unpersisted_head_withdrawal(persist_before_wake: bool) {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
        let release = Arc::new(tokio::sync::Semaphore::new(1));
        controller.attach_test_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered,
                    release,
                    drained: CancellationToken::new(),
                })
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap(),
        ));
        let root = controller.acquire_prompt().unwrap();
        let head = controller
            .prepare_submission(
                RunInput::new("ordinary head"),
                InputDelivery::FollowUp,
                "head".into(),
            )
            .unwrap();
        let mut successor = controller
            .submit_identified(
                RunInput::new("saved steer"),
                InputDelivery::Realtime,
                "successor".into(),
            )
            .await
            .unwrap();
        drop(root);
        assert!(!controller.is_busy());
        let mut head = Some(head);
        let mut persisted_head = None;
        if persist_before_wake {
            // Exercise late acceptance's wakeup independently of the frontend
            // withdrawal wrapper: no executor is waiting on the queue notify.
            assert_eq!(
                controller
                    .follow_ups
                    .withdraw_latest_follow_up()
                    .unwrap()
                    .visible_text(),
                "ordinary head"
            );
            persisted_head = Some(head.take().unwrap().persist().await.unwrap());
        } else {
            assert_eq!(
                controller
                    .withdraw_latest_follow_up()
                    .unwrap()
                    .visible_text(),
                "ordinary head"
            );
        }
        tokio::time::timeout(std::time::Duration::from_secs(1), requests.recv())
            .await
            .expect("withdrawal must admit the saved successor")
            .unwrap();
        assert_eq!(
            successor
                .completion
                .outcome()
                .await
                .unwrap()
                .unwrap()
                .stop_reason,
            mimir_types::StopReason::EndTurn
        );
        let mut head = match persisted_head {
            Some(receipt) => receipt,
            None => head.take().unwrap().persist().await.unwrap(),
        };
        assert_eq!(
            head.completion
                .outcome()
                .await
                .unwrap()
                .unwrap()
                .stop_reason,
            mimir_types::StopReason::Cancelled
        );
        assert!(requests.try_recv().is_err());
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn withdrawing_unpersisted_head_admits_saved_successor_before_late_persistence() {
        saved_successor_after_unpersisted_head_withdrawal(false).await;
    }

    #[tokio::test]
    async fn late_withdrawn_head_persistence_rechecks_saved_successor_admission() {
        saved_successor_after_unpersisted_head_withdrawal(true).await;
    }

    #[tokio::test]
    async fn dropping_interruption_owner_retains_barrier_and_replay_until_retry() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let (entered, mut requests) = tokio::sync::mpsc::unbounded_channel();
        controller.attach_test_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered,
                    release: Arc::new(tokio::sync::Semaphore::new(1)),
                    drained: CancellationToken::new(),
                })
                .session_id(&controller.session_id)
                .shared_memory(Arc::new(controller.memory.clone()))
                .build()
                .unwrap(),
        ));
        let root = controller.acquire_prompt().unwrap();
        let original = controller
            .submit_identified(
                RunInput::new("keep replay"),
                InputDelivery::Realtime,
                "old-steer".into(),
            )
            .await
            .unwrap();
        let cancellation = controller.begin_user_cancel().unwrap();
        drop(cancellation);
        drop(root);
        assert!(controller.is_busy());
        assert!(controller.acquire_prompt().is_err());
        controller
            .begin_user_cancel()
            .unwrap()
            .settle()
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while controller.is_busy() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let projection = controller.projection().await.unwrap();
        assert_eq!(
            projection
                .prompt_commands
                .iter()
                .filter(|command| command.text == "keep replay"
                    && command.command_id != original.id
                    && command.status == PromptCommandStatus::Completed)
                .count(),
            1
        );
        let request = requests.try_recv().unwrap();
        assert!(
            request
                .messages
                .iter()
                .any(|message| message.model_text().contains("keep replay"))
        );
        assert!(requests.try_recv().is_err());
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn shutdown_retries_failed_interruption_classification_without_replaying() {
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            let temp = tempfile::tempdir().unwrap();
            let (controller, runtime) = child_drain_controller(temp.path());
            let root = controller.acquire_prompt().unwrap();
            let mut steer = controller
                .submit_identified(
                    RunInput::new("retained claim"),
                    InputDelivery::Realtime,
                    "claim".into(),
                )
                .await
                .unwrap();
            assert_eq!(controller.follow_ups.claim_realtime().len(), 1);
            let cancellation = controller.begin_user_cancel().unwrap();
            let sessions = temp.path().join("sessions");
            let saved = temp.path().join("saved-sessions");
            std::fs::rename(&sessions, &saved).unwrap();
            std::fs::write(&sessions, "not a directory").unwrap();
            drop(root);
            assert!(cancellation.settle().await.is_err());
            assert!(controller.shutdown().await.is_err());
            assert!(
                controller.begin_user_cancel().is_none(),
                "retirement retains exclusive recovery ownership"
            );
            assert_eq!(controller.follow_ups.delivering().len(), 1);
            assert!(controller.host.lock().await.is_some());
            std::fs::remove_file(&sessions).unwrap();
            std::fs::rename(saved, &sessions).unwrap();
            controller.shutdown().await.unwrap();
            assert!(!controller.is_busy());
            assert!(controller.follow_ups.delivering().is_empty());
            assert!(controller.host.lock().await.is_none());
            assert_eq!(
                steer
                    .completion
                    .outcome()
                    .await
                    .unwrap()
                    .unwrap()
                    .stop_reason,
                mimir_types::StopReason::Cancelled
            );
            let projection = controller.projection().await.unwrap();
            assert_eq!(
                projection
                    .prompt_commands
                    .iter()
                    .filter(|command| command.text == "retained claim"
                        && command.command_id == "claim"
                        && command.status == PromptCommandStatus::Cancelled)
                    .count(),
                1
            );
            assert!(
                !projection.prompt_commands.iter().any(
                    |command| command.text == "retained claim" && command.command_id != "claim"
                )
            );
            runtime.shutdown().await.unwrap();
        })
        .await
        .expect("shutdown must report or settle retained recovery, not hang");
    }

    #[tokio::test]
    async fn interrupted_replay_persistence_failure_returns_owned_payload() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let root = controller.acquire_prompt().unwrap();
        let input = RunInput::new("keep @review").with_skill(mimir_agent::RunSkill::new(
            "@review",
            "review",
            None,
            Some(5..12),
        ));
        let pending = controller
            .prepare_submission(
                input.clone(),
                InputDelivery::Realtime,
                "saving-steer".into(),
            )
            .unwrap();
        let cancellation = controller.begin_user_cancel().unwrap();
        std::fs::write(temp.path().join("sessions"), "not a directory").unwrap();
        assert!(pending.persist().await.is_err());
        drop(root);
        let failure = cancellation.settle().await.unwrap_err();
        assert_eq!(failure.inputs.len(), 1);
        assert_eq!(failure.inputs[0].visible_text(), input.visible_text());
        assert_eq!(failure.inputs[0].skills(), input.skills());
        assert!(!controller.is_busy());
        std::fs::remove_file(temp.path().join("sessions")).unwrap();
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn realtime_boundary_delivery_preserves_running_and_queued_children() {
        steering_preserves_children(false, false).await;
    }

    #[tokio::test]
    async fn realtime_result_wait_delivery_preserves_running_and_queued_children() {
        steering_preserves_children(true, false).await;
    }

    #[tokio::test]
    async fn explicit_cancel_still_stops_parent_and_children_with_pending_guidance() {
        steering_preserves_children(false, true).await;
    }

    async fn child_drain_boundary(cancel_before_seal: bool) {
        use crate::subagents::runs::{CleanupBarrier, SubagentRunStatus};
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let lease = controller.acquire_prompt().unwrap();
        let input = RunInput::new("parent finished").with_prompt_command_id(lease.id());
        controller
            .persist_request(&input, PromptCommandStatus::Queued)
            .await
            .unwrap();
        let started = Arc::new(tokio::sync::Notify::new());
        let child_started = started.clone();
        let runs = controller.subagents();
        runs.set_builder(move |_| {
            let started = child_started.clone();
            async move {
                mimir_agent::Agent::builder()
                    .provider(WaitingProvider {
                        started,
                        drained: CancellationToken::new(),
                    })
                    .build()
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            }
        });
        let barrier = CleanupBarrier::default();
        let _release_on_failure = barrier.release.clone().drop_guard();
        let child = runs.launch_with_cleanup_barrier(barrier.clone());
        tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        if cancel_before_seal {
            assert!(controller.cancel_request(lease.id()).await.unwrap());
        } else {
            runs.stop(&child, 1).unwrap();
        }
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            barrier.entered.cancelled(),
        )
        .await
        .unwrap();
        let mut events = Completions::new(&controller);
        let mut settling =
            Box::pin(lease.drain_outcome(Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn))));
        assert!(futures::poll!(&mut settling).is_pending());
        // The stopped-child set is already captured here. Exact cancellation
        // must not now accept additional stop_all work outside that set.
        assert!(
            !controller.cancel_request(lease.id()).await.unwrap(),
            "cancellation must be sealed before the drain snapshot"
        );
        assert!(
            controller.acquire_prompt().is_err(),
            "child cleanup retains admission"
        );
        assert!(events.try_recv().is_err(), "no early terminal publication");
        assert!(!runs.snapshot(&child).unwrap().status.is_terminal());
        barrier.release.cancel();
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(2), settling)
            .await
            .unwrap();
        assert_eq!(
            runs.snapshot(&child).unwrap().status,
            SubagentRunStatus::Stopped
        );
        assert_eq!(
            outcome.as_ref().unwrap().stop_reason,
            if cancel_before_seal {
                mimir_types::StopReason::Cancelled
            } else {
                mimir_types::StopReason::EndTurn
            }
        );
        let checkpoint = controller.settle_request(&input, &outcome).await.unwrap();
        let old_id = lease.id().to_string();
        drop(PromptCompletion {
            lease,
            outcome,
            terminal_update: None,
            checkpoint: Some(checkpoint),
            projection_commit: None,
        });
        let completion = events.try_recv().unwrap();
        assert_eq!(completion.request_id, old_id);
        assert!(events.try_recv().is_err());
        let successor = controller.acquire_prompt().unwrap();
        assert!(!controller.cancel_request(&old_id).await.unwrap());
        assert!(!successor.token.is_cancelled());
        drop(successor);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn late_exact_cancel_is_sealed_before_blocked_child_drain() {
        child_drain_boundary(false).await;
    }

    #[tokio::test]
    async fn accepted_exact_cancel_drains_child_before_terminal_and_successor() {
        child_drain_boundary(true).await;
    }

    #[tokio::test]
    async fn raw_frontend_cancellation_drains_live_child_before_completion() {
        use crate::subagents::runs::{CleanupBarrier, SubagentRunStatus};
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let parent_started = Arc::new(tokio::sync::Notify::new());
        let agent = mimir_agent::Agent::builder()
            .provider(WaitingProvider {
                started: parent_started.clone(),
                drained: CancellationToken::new(),
            })
            .session_id(&controller.session_id)
            .shared_memory(Arc::new(controller.memory.clone()))
            .build()
            .unwrap();
        controller
            .host
            .lock()
            .await
            .as_mut()
            .unwrap()
            .session
            .attach_agent(Arc::new(agent));
        let request = controller
            .prepare_frontend_input(RunInput::new("parent with live child"))
            .unwrap();
        let token = request.cancellation_token();
        let (output, _updates) = tokio::sync::mpsc::unbounded_channel();
        let mut running = tokio::spawn(request.run(output));
        tokio::time::timeout(std::time::Duration::from_secs(2), parent_started.notified())
            .await
            .unwrap();
        let runs = controller.subagents();
        let child_started = Arc::new(tokio::sync::Notify::new());
        let started = child_started.clone();
        runs.set_builder(move |_| {
            let started = started.clone();
            async move {
                mimir_agent::Agent::builder()
                    .provider(WaitingProvider {
                        started,
                        drained: CancellationToken::new(),
                    })
                    .build()
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            }
        });
        let barrier = CleanupBarrier::default();
        let _release_on_failure = barrier.release.clone().drop_guard();
        let child = runs.launch_with_cleanup_barrier(barrier.clone());
        tokio::time::timeout(std::time::Duration::from_secs(2), child_started.notified())
            .await
            .unwrap();
        let mut events = Completions::new(&controller);
        // This is the exact frontend Ctrl+C/disconnect path: no controller cancel.
        token.cancel();
        tokio::select! {
            () = barrier.entered.cancelled() => {},
            result = &mut running => panic!("parent completed before stopping live child: {}", result.is_ok()),
            () = tokio::time::sleep(std::time::Duration::from_secs(2)) => panic!("child cancellation did not reach cleanup"),
        }
        assert!(!running.is_finished());
        assert!(controller.acquire_prompt().is_err());
        assert!(!runs.snapshot(&child).unwrap().status.is_terminal());
        assert!(
            events.try_recv().is_err(),
            "no terminal before child cleanup"
        );
        barrier.release.cancel();
        let completion = tokio::time::timeout(std::time::Duration::from_secs(2), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            runs.snapshot(&child).unwrap().status,
            SubagentRunStatus::Stopped
        );
        assert_eq!(
            completion.outcome.as_ref().unwrap().stop_reason,
            mimir_types::StopReason::Cancelled
        );
        let id = completion.id.clone();
        drop(completion);
        let terminal = events.try_recv().unwrap();
        assert_eq!(terminal.request_id, id);
        assert_eq!(terminal.stop_reason, "cancelled");
        assert!(events.try_recv().is_err());
        let successor = controller.acquire_prompt().unwrap();
        token.cancel();
        assert!(!controller.cancel_request(&id).await.unwrap());
        assert!(!successor.token.is_cancelled());
        drop(successor);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn cancellation_preserves_run_cleanup_failure_in_terminal_completion() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let lease = controller.acquire_prompt().unwrap();
        let id = lease.id().to_owned();
        assert!(controller.cancel_request(&id).await.unwrap());
        let outcome = super::super::run_failure_outcome(
            true,
            "terminal cleanup failed".into(),
            mimir_types::FailureDiagnostic::Io,
        );
        let outcome = lease.drain_outcome(outcome).await;
        assert!(
            outcome.is_err(),
            "a requested Stop must not erase cleanup failures"
        );
        let mut events = Completions::new(&controller);
        controller.publish_completion(&id, &outcome, None);
        let terminal = events.try_recv().unwrap();
        assert_eq!(terminal.request_id, id);
        assert_eq!(terminal.stop_reason, "error");
        assert_eq!(terminal.error.as_deref(), Some("terminal cleanup failed"));
        // A genuine cancellation remains clean, unlike a concurrent runtime failure.
        let cancelled = super::super::run_failure_outcome(
            true,
            mimir_types::MimirError::Cancelled.to_string(),
            mimir_types::FailureDiagnostic::from(&mimir_types::MimirError::Cancelled),
        )
        .unwrap();
        assert_eq!(cancelled.stop_reason, mimir_types::StopReason::Cancelled);
        assert!(
            super::super::run_failure_outcome(
                true,
                "Cancelled".into(),
                mimir_types::FailureDiagnostic::Internal
            )
            .is_err(),
            "private error text cannot impersonate native cancellation"
        );
        drop(lease);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    struct WaitingProvider {
        started: Arc<tokio::sync::Notify>,
        drained: CancellationToken,
    }

    #[async_trait::async_trait]
    impl mimir_provider::Provider for WaitingProvider {
        fn name(&self) -> &'static str {
            "waiting"
        }
        fn context_window(&self, _: &str) -> u64 {
            32_768
        }
        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities::default()
        }
        async fn complete(
            &self,
            _: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            let _drained = self.drained.clone().drop_guard();
            self.started.notify_one();
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn streaming_releases_host_access_and_shutdown_joins_the_owned_driver() {
        let temp = tempfile::tempdir().unwrap();
        let mut config =
            crate::session::SessionConfig::with_id(temp.path(), "responsive-controller");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let mut host = crate::runtime::SessionHost::for_test(config.clone());
        let started = Arc::new(tokio::sync::Notify::new());
        let drained = CancellationToken::new();
        host.session.attach_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(WaitingProvider {
                    started: started.clone(),
                    drained: drained.clone(),
                })
                .session_id(&config.id)
                .shared_memory(host.memory.clone())
                .build()
                .unwrap(),
        ));
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let attachment = runtime
            .sessions
            .reserve(&config.id)
            .unwrap()
            .attach(controller.clone());
        let mut events = Completions::new(&controller);
        let id = controller
            .submit(RunInput::new("wait for cancellation"), InputDelivery::Start)
            .await
            .unwrap()
            .id;
        tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        let host = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            controller.host.lock(),
        )
        .await
        .unwrap();
        assert!(host.as_ref().unwrap().session().is_streaming());
        drop(host);
        tokio::time::timeout(std::time::Duration::from_secs(5), attachment.release())
            .await
            .unwrap()
            .unwrap();
        assert!(drained.is_cancelled());
        assert!(controller.host.lock().await.is_none());
        let completion = events.recv().await.unwrap();
        assert_eq!(completion.request_id, id);
        assert_eq!(completion.stop_reason, "cancelled");
        assert!(completion.error.is_none());
        let projection = controller.projection().await.unwrap();
        assert!(
            projection
                .prompt_commands
                .iter()
                .any(|command| command.command_id == id
                    && command.status == PromptCommandStatus::Cancelled)
        );
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn dropping_a_cancelled_request_flush_preserves_it_until_saved() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "cancelled-flush");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let host = crate::runtime::SessionHost::for_test(config);
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let occupied = controller.acquire_prompt().unwrap();
        let id = controller
            .submit(RunInput::new("queued work"), InputDelivery::FollowUp)
            .await
            .unwrap()
            .id;
        controller.cancel_queued_inputs();
        let mut events = Completions::new(&controller);
        let mut flush = Box::pin(controller.flush_cancelled_requests());
        assert!(futures::poll!(&mut flush).is_pending());
        drop(flush);
        assert_eq!(controller.follow_ups.late_cancelled_count(), 1);
        controller.flush_cancelled_requests().await.unwrap();
        assert_eq!(controller.follow_ups.late_cancelled_count(), 0);
        let completion = events.try_recv().unwrap();
        assert_eq!(completion.request_id, id);
        assert_eq!(completion.stop_reason, "cancelled");
        let projection = controller.projection().await.unwrap();
        assert!(
            projection
                .prompt_commands
                .iter()
                .any(|command| command.command_id == id
                    && command.status == PromptCommandStatus::Cancelled)
        );
        assert!(
            events.try_recv().is_err(),
            "retry must not redeliver completion"
        );
        drop(occupied);
        controller.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn completion_survives_delayed_out_of_order_receipts_and_broadcast_lag() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "receipt-boundaries");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let mut host = crate::runtime::SessionHost::for_test(config.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        host.session.attach_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(AnswerProvider(calls.clone()))
                .session_id(&config.id)
                .shared_memory(host.memory.clone())
                .build()
                .unwrap(),
        ));
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let active = controller.acquire_prompt().unwrap();
        let mut updates = controller.subscribe();
        let mut b = controller
            .submit(RunInput::new("only-b"), InputDelivery::FollowUp)
            .await
            .unwrap();
        let mut c = controller
            .submit(RunInput::new("only-c"), InputDelivery::FollowUp)
            .await
            .unwrap();
        assert_ne!(b.id, c.id);
        assert_eq!(
            controller.follow_ups.ids(),
            vec![b.id.clone(), c.id.clone()]
        );
        drop(active);
        // Await C first: retaining B's receipt must not hold controller admission.
        tokio::time::timeout(std::time::Duration::from_secs(5), c.completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        for _ in 0..300 {
            let _ = controller
                .updates
                .send((Some(c.id.clone()), SessionUpdate::State));
        }
        let outcome = b.completion.outcome().await.unwrap().unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::EndTurn);
        assert!(matches!(
            updates.try_recv(),
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_))
        ));
        while let Ok((id, _)) = updates.try_recv() {
            assert_eq!(
                id.as_deref(),
                Some(c.id.as_str()),
                "retained successor updates keep their own identity"
            );
        }
        let projection = controller.projection().await.unwrap();
        let text = format!("{:?}", projection.model_messages);
        assert!(text.contains("only-b"));
        assert!(text.contains("only-c"));
        assert!(controller.follow_ups.ids().is_empty());
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    struct AnswerProvider(Arc<AtomicUsize>);

    #[async_trait::async_trait]
    impl mimir_provider::Provider for AnswerProvider {
        fn name(&self) -> &'static str {
            "answer"
        }
        fn context_window(&self, _: &str) -> u64 {
            32_768
        }
        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities::default()
        }
        async fn complete(
            &self,
            _: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let (sender, receiver) = tokio::sync::mpsc::channel(8);
            for event in [
                mimir_types::StreamEvent::MessageStart {
                    id: "answer".into(),
                    model: "model".into(),
                },
                mimir_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".into(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                mimir_types::StreamEvent::TextDelta {
                    index: 0,
                    text: "Done".into(),
                },
                mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(mimir_types::StopReason::EndTurn),
                    usage: Some(mimir_types::Usage::default()),
                },
                mimir_types::StreamEvent::MessageStop,
            ] {
                sender.send(event).await.unwrap();
            }
            Ok(mimir_provider::CompletionStream::new(receiver))
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "navigation error regression includes the persisted branches and ordered frontend assertions"
    )]
    async fn navigation_publishes_committed_messages_when_saved_model_is_unavailable() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "navigation-error");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let mut host = crate::runtime::SessionHost::for_test(config.clone());
        let target = host
            .memory
            .append_entries(
                &config.id,
                SessionAppendParent::Target(mimir_memory::SessionLeafTarget::Root),
                &[
                    SessionAppendItem::BranchState(mimir_types::SessionBranchState {
                        provider: "removed-provider".into(),
                        model: "removed-model".into(),
                        reasoning: None,
                    }),
                    SessionAppendItem::Message(mimir_types::Message::assistant("destination")),
                ],
            )
            .await
            .unwrap()
            .entry_ids
            .pop()
            .unwrap();
        host.memory
            .append_entries(
                &config.id,
                SessionAppendParent::Target(mimir_memory::SessionLeafTarget::Root),
                &[SessionAppendItem::Message(mimir_types::Message::assistant(
                    "source",
                ))],
            )
            .await
            .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        host.session.attach_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(AnswerProvider(calls.clone()))
                .session_id(&config.id)
                .shared_memory(host.memory.clone())
                .build()
                .unwrap(),
        ));
        let controller = Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let mut updates = controller.subscribe();
        controller
            .navigate_tree(mimir_agent::TreeNavigationRequest {
                target: mimir_agent::TreeNavigationTarget::Selection(target),
                from: None,
                summary: mimir_agent::TreeSummaryMode::None,
            })
            .unwrap();
        let mut saw_destination = false;
        loop {
            match updates.recv().await.unwrap().1 {
                SessionUpdate::Event { event, .. } => {
                    if let mimir_agent::SessionEvent::Tree(
                        mimir_agent::TreeEvent::NavigationFinished(
                            mimir_agent::TreeNavigationOutcome::Succeeded { projection, .. },
                        ),
                    ) = event.as_ref()
                    {
                        assert_eq!(
                            projection.model_messages.last().unwrap().display_text(),
                            "destination"
                        );
                        saw_destination = true;
                    }
                }
                SessionUpdate::Finished(result) => {
                    assert!(
                        saw_destination,
                        "the committed branch must arrive before its configuration error"
                    );
                    let state = controller.view_state().await.unwrap();
                    assert_eq!(
                        state.configuration.provider.as_deref(),
                        Some("removed-provider")
                    );
                    assert_eq!(state.configuration.model.as_deref(), Some("removed-model"));
                    assert!(state.selection_unavailable.is_some());
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains("provider is unavailable"), "{error}");
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(
            controller
                .projection()
                .await
                .unwrap()
                .model_messages
                .last()
                .unwrap()
                .display_text(),
            "destination"
        );
        for input in ["Do not fall back to the source model", "/compress"] {
            let completion = controller
                .acquire_prompt()
                .unwrap()
                .run(RunInput::new(input))
                .await
                .unwrap();
            let error = completion.outcome.as_ref().unwrap_err().to_string();
            assert!(error.contains("unavailable"), "{error}");
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        controller.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn terminal_record_retains_admission_without_cancelling_plugin_follow_up() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "retained-headless");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        config.trace.enabled = true;
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Headless,
        );
        let mut host = crate::runtime::SessionHost::for_test(config.clone());
        host.trace_recorder = crate::observability::AgentTraceRecorder::start(&config).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        host.session.attach_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(AnswerProvider(calls.clone()))
                .model("model")
                .session_id(&config.id)
                .shared_memory(host.memory.clone())
                .working_dir(temp.path())
                .build()
                .unwrap(),
        ));
        let opening = runtime.sessions.reserve(&config.id).unwrap();
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(CancellationToken::new())),
        ));
        let frontend = opening.attach(controller.clone());
        let plugin = runtime.sessions.get(&config.id).unwrap();
        let mut events = Completions::new(&controller);
        let lease = controller.acquire_prompt().unwrap();
        let queued = controller
            .submit(RunInput::new("plugin follow-up"), InputDelivery::FollowUp)
            .await
            .unwrap()
            .id;
        let completed = lease.run(RunInput::new("headless request")).await.unwrap();
        assert!(completed.outcome.is_ok());
        assert!(
            !controller
                .cancel_request(completed.lease.id())
                .await
                .unwrap(),
            "terminal persistence has sealed the request even while publication retains admission"
        );
        assert_eq!(controller.follow_ups.ids(), vec![queued.clone()]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        frontend.release().await.unwrap();
        completed
            .record_run_finished(
                &serde_json::json!({ "request_id": completed.lease.id, "outcome": "completed" }),
            )
            .await
            .unwrap();
        assert!(controller.acquire_prompt().is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        drop(completed);
        let completion = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                let completion = events.recv().await.unwrap();
                if completion.request_id == queued {
                    break completion;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(completion.stop_reason, "end_turn");
        assert_eq!(completion.error, None);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let projection = controller.projection().await.unwrap();
        assert!(
            projection
                .prompt_commands
                .iter()
                .all(|command| command.status == PromptCommandStatus::Completed)
        );
        plugin.release().await.unwrap();
        let trace = std::fs::read_to_string(config.trace_path()).unwrap();
        assert_eq!(
            trace
                .lines()
                .filter(
                    |line| serde_json::from_str::<serde_json::Value>(line).unwrap()["event"]
                        == "run_finished"
                )
                .count(),
            1
        );
    }
}
