mod native;
use std::sync::Arc;

use mimir_agent::RunInput;
use mimir_memory::{PromptCommandStatus, SessionAppendItem, SessionAppendParent};
use mimir_plugin::session_control::{Completion, Event};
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
    fn prompt_lease(self: &Arc<Self>, id: String) -> PromptLease {
        let token = CancellationToken::new();
        *self
            .prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned") = token.clone();
        let preempt = CancellationToken::new();
        *self
            .parent_preempt
            .lock()
            .expect("parent preemption mutex poisoned") = preempt.clone();
        PromptLease {
            actor: self.clone(),
            id,
            token,
            preempt,
            settled: false,
        }
    }

    /// Returns once the request is durable and admitted, before model execution.
    pub(crate) async fn submit(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
    ) -> Result<InputReceipt, String> {
        self.submit_observed(input, delivery, None).await
    }

    pub(super) async fn submit_observed(
        self: &Arc<Self>,
        input: RunInput,
        delivery: InputDelivery,
        observer: Option<&super::commands::RequestObserver>,
    ) -> Result<InputReceipt, String> {
        let id = format!("prompt-{}", mimir_memory::new_session_id());
        let completion = self.observe_request_completion(&id);
        let mut input = input.with_prompt_command_id(&id);
        let mut captured_preempt = None;
        let mut steered = false;
        let realtime_host = if delivery == InputDelivery::Realtime {
            Some(self.host.lock().await)
        } else {
            None
        };
        let lease = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle.ensure_active()?;
            if lifecycle.active_request.is_some() || self.follow_ups.has_pending() {
                if matches!(delivery, InputDelivery::Start) {
                    return Err("a prompt is already active for this session; queue a follow-up or steer it".into());
                }
                if delivery == InputDelivery::Realtime {
                    if let Some(host) = realtime_host.as_ref().and_then(|host| host.as_ref())
                        && host.session().has_active_goal()
                        && host.session().steer_active(input.clone())
                    {
                        input = host.session().preserve_active_goal(input);
                        steered = true;
                    } else {
                        input = input.realtime_follow_up();
                        captured_preempt = lifecycle.active_request.as_ref().map(|_| {
                            self.parent_preempt
                                .lock()
                                .expect("parent preemption mutex poisoned")
                                .clone()
                        });
                    }
                }
                if !steered {
                    self.follow_ups
                        .push(QueuedFollowUp::new(id.clone(), input.clone()));
                }
                None
            } else {
                lifecycle.begin_prompt(id.clone())?;
                Some(self.prompt_lease(id.clone()))
            }
        };
        drop(realtime_host);
        if steered {
            self.complete_steered_request(&id, &input).await?;
            return Ok(InputReceipt { id, completion });
        }
        let mut acceptance = QueuedAcceptance {
            actor: self.clone(),
            id: id.clone(),
            pending: lease.is_none(),
        };
        if let Err(error) = self
            .persist_request(&input, PromptCommandStatus::Queued)
            .await
        {
            self.follow_ups.remove(&id);
            return Err(error);
        }
        if delivery == InputDelivery::Realtime {
            self.publish_update(SessionUpdate::FollowUpAccepted {
                input: Arc::new(input.clone()),
                steered: false,
            });
        }
        if let Some(observer) = observer {
            observer(id.clone(), completion.clone());
        }
        if let Some(lease) = lease {
            lease.spawn(input, None, None);
        } else {
            acceptance.pending = false;
            match self.follow_ups.mark_persisted(&id) {
                Some(QueuedFollowUpPersistence::CancelAfterPersist) => {
                    self.flush_cancelled_requests().await?;
                }
                Some(QueuedFollowUpPersistence::Queued) => self.start_next(),
                None => return Err("accepted follow-up lost its queue ownership".into()),
            }
        }
        // Signal only the captured request, after durability and queue readiness.
        // A successor installs a fresh signal under lifecycle admission.
        if let Some(captured) = captured_preempt {
            captured.cancel();
        }
        acceptance.pending = false;
        Ok(InputReceipt { id, completion })
    }

    async fn complete_steered_request(&self, id: &str, input: &RunInput) -> Result<(), String> {
        self.persist_request(input, PromptCommandStatus::Completed)
            .await?;
        self.publish_update(SessionUpdate::FollowUpAccepted {
            input: Arc::new(input.clone()),
            steered: true,
        });
        self.publish_completion(
            id,
            &Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
            None,
        );
        Ok(())
    }

    fn start_next(self: &Arc<Self>) {
        let next = {
            let mut lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if lifecycle.retiring || lifecycle.active_request.is_some() {
                return;
            }
            let Some(follow_up) = self.follow_ups.pop_ready() else {
                return;
            };
            let id = follow_up.command_id().to_string();
            lifecycle
                .begin_prompt(id.clone())
                .expect("idle active session accepts a queued request");
            (self.prompt_lease(id), follow_up.into_input())
        };
        next.0.spawn(next.1, None, None);
    }

    pub(crate) fn has_queued_inputs(&self) -> bool {
        self.follow_ups.has_pending()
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
            self.end_request_observer(follow_up.command_id(), self.request_boundary().await?);
            self.follow_ups.remove(follow_up.command_id());
            self.publish_completion(
                follow_up.command_id(),
                &Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
                None,
            );
        }
        Ok(())
    }

    pub(super) async fn persist_request(
        &self,
        input: &RunInput,
        status: PromptCommandStatus,
    ) -> Result<(), String> {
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
            .map(|_| ())
            .map_err(|error| format!("failed to persist session request: {error}"))
    }

    async fn settle_request(
        &self,
        input: &RunInput,
        outcome: &Result<PromptOutcome, PromptError>,
    ) -> Result<(), String> {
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
            && (previous.status == status
                || (status == PromptCommandStatus::Completed
                    && matches!(
                        previous.status,
                        PromptCommandStatus::Errored | PromptCommandStatus::Cancelled
                    )))
        {
            return Ok(());
        }
        self.persist_request(input, status).await
    }

    fn publish_completion(
        &self,
        id: &str,
        outcome: &Result<PromptOutcome, PromptError>,
        terminal_update: Option<SessionUpdate>,
    ) {
        let (reason, error) = match outcome {
            Ok(output) => (
                crate::runtime::host::observation::guest_stop_reason(&output.stop_reason),
                None,
            ),
            Err(error) => ("error", Some(error.to_string())),
        };
        if let Some(update) = terminal_update {
            self.updates.send((Some(id.to_string()), update));
        }
        let _ = self.api_updates.send(Event::Completed(Completion {
            request_id: id.to_string(),
            stop_reason: reason.to_string(),
            error,
        }));
        self.complete_request_observer(id, outcome);
    }
}

pub(crate) struct PromptLease {
    actor: Arc<SessionController>,
    id: String,
    token: CancellationToken,
    preempt: CancellationToken,
    settled: bool,
}

/// A finished request retains admission until its frontend has presented the
/// terminal result. Dropping it delivers completion and admits queued work.
pub(crate) struct PromptCompletion {
    lease: PromptLease,
    pub(crate) outcome: Result<PromptOutcome, PromptError>,
    terminal_update: Option<SessionUpdate>,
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
        self.lease.actor.publish_completion(
            &self.lease.id,
            &self.outcome,
            Some(
                self.terminal_update
                    .take()
                    .unwrap_or_else(|| SessionUpdate::Finished(self.outcome.clone())),
            ),
        );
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
            self.token.cancel();
            cancelled
        };
        let outcome = match self.actor.subagents().wait_for_stopped().await {
            Ok(()) => outcome,
            Err(error) => Err(PromptError::Failed(error)),
        };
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
                let boundary = self
                    .actor
                    .request_boundary()
                    .await
                    .map_err(PromptError::Failed)?;
                self.actor.start_request_observer(&self.id, boundary);
                if let Some(configuration) = configuration {
                    self.actor
                        .configure(configuration)
                        .await
                        .map_err(PromptError::InvalidState)?;
                }
                self.actor
                    .run_prompt(
                        input.clone(),
                        &self.token,
                        &self.preempt,
                        &self.id,
                        prepared_goal,
                    )
                    .await
            }
            .await;
            let outcome = self.drain_outcome(outcome).await;

            let outcome = match self.actor.settle_request(&input, &outcome).await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(error)),
            };
            let outcome = match self.actor.request_boundary().await {
                Ok(boundary) => {
                    self.actor.end_request_observer(&self.id, boundary);
                    outcome
                }
                Err(error) => Err(PromptError::Failed(error)),
            };
            // Deliver accepted tool observations before the request's completion.
            self.actor
                .observation_broker
                .clone()
                .enqueue_after_drain(move || {
                    let _ = completed.send(PromptCompletion {
                        lease: self,
                        outcome,
                        terminal_update: None,
                    });
                });
        });
        receiver
    }
}

impl Drop for PromptLease {
    fn drop(&mut self) {
        self.token.cancel();
        if !self.settled {
            let mut lifecycle = self
                .actor
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            self.actor
                .stream_control
                .lock()
                .expect("session stream control mutex poisoned")
                .take();
            lifecycle.finish_prompt();
        }
        self.actor.idle.notify_waiters();
        self.actor.start_next();
    }
}

// Cancelling acceptance cannot leave an unpersisted queue head blocking later work.
struct QueuedAcceptance {
    actor: Arc<SessionController>,
    id: String,
    pending: bool,
}

impl Drop for QueuedAcceptance {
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
    use std::sync::atomic::{AtomicUsize, Ordering};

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
        let mut events = controller.api_updates.subscribe();
        assert!(!controller.cancel_request("unknown").await.unwrap());
        assert!(controller.cancel_request(&queued).await.unwrap());
        assert!(!active.token.is_cancelled());
        assert_eq!(controller.follow_ups.ids(), vec![successor.clone()]);
        assert!(!controller.cancel_request(&queued).await.unwrap());
        let Event::Completed(completion) = events.try_recv().unwrap() else {
            panic!("terminal cancellation");
        };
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
        let Event::Completed(completion) = events.try_recv().unwrap() else {
            panic!("late terminal cancellation");
        };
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
        let mut events = controller.api_updates.subscribe();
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
        let completion = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Event::Completed(completion) = events.recv().await.unwrap() {
                    break completion;
                }
            }
        })
        .await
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
    async fn realtime_guidance_does_not_cancel_the_session_token() {
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let lease = controller.acquire_prompt().unwrap();
        controller
            .submit(RunInput::new("guidance"), InputDelivery::Realtime)
            .await
            .unwrap();
        assert!(
            !lease.token.is_cancelled(),
            "guidance must preempt only the parent, not cancel independent children"
        );
        controller.cancel_queued_inputs();
        controller.flush_cancelled_requests().await.unwrap();
        drop(lease);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn failed_guidance_persistence_does_not_preempt_parent() {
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
        assert!(!lease.preempt.is_cancelled());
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

    async fn steering_preserves_children(waiting_for_results: bool, explicit_stop: bool) {
        use crate::subagents::runs::{CleanupBarrier, SubagentRuns, SubagentStatus};
        let temp = tempfile::tempdir().unwrap();
        let (controller, runtime) = child_drain_controller(temp.path());
        let (finished_tx, mut finished_rx) = tokio::sync::mpsc::unbounded_channel();
        let runs = SubagentRuns::new("child-drain", 1, move |completion| {
            finished_tx.send(completion).unwrap();
        });
        *controller.subagents.lock().unwrap() = runs.clone();
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let child_release = release.clone();
        let (child_entered_tx, mut child_entered_rx) = tokio::sync::mpsc::unbounded_channel();
        let child_drained = CancellationToken::new();
        let child_provider = GatedAnswerProvider {
            entered: child_entered_tx,
            release: child_release,
            drained: child_drained.clone(),
        };
        let child_agents = Arc::new(std::sync::Mutex::new(Vec::new()));
        let built_agents = child_agents.clone();
        runs.set_builder(move |request| {
            let started = started_tx.clone();
            let provider = child_provider.clone();
            let built_agents = built_agents.clone();
            async move {
                started.send(request).unwrap();
                let agent = Arc::new(
                    mimir_agent::Agent::builder()
                        .provider(provider)
                        .with_messages(vec![
                            mimir_types::Message::user("child-only prior context"),
                            mimir_types::Message::assistant("retained child finding"),
                        ])
                        .build()
                        .map_err(|error| error.to_string())?,
                );
                built_agents.lock().unwrap().push(agent.clone());
                Ok(agent)
            }
        });
        let cleanup = CleanupBarrier::default();
        cleanup.release.cancel();
        let running = runs.launch_with_cleanup_barrier(cleanup.clone());
        let first_build = started_rx.recv().await.unwrap();
        let child_request =
            tokio::time::timeout(std::time::Duration::from_secs(3), child_entered_rx.recv())
                .await
                .unwrap()
                .unwrap();
        assert!(!format!("{:?}", child_request.messages).contains("guidance"));
        assert!(format!("{:?}", child_request.messages).contains("retained child finding"));
        let running_agent = child_agents.lock().unwrap()[0].clone();
        let history_before = serde_json::to_value(running_agent.messages()).unwrap();
        let running_before = format!("{:?}", runs.snapshot(&running).unwrap());
        let queued = runs.launch_with_cleanup_barrier(cleanup);
        assert_eq!(
            runs.snapshot(&queued).unwrap().status,
            SubagentStatus::Queued
        );
        let before = format!("{:?}", runs.snapshot(&queued).unwrap());
        let parent_started = Arc::new(tokio::sync::Notify::new());
        let builder = mimir_agent::Agent::builder();
        let builder = if waiting_for_results {
            builder.provider(AnswerProvider(Arc::new(AtomicUsize::new(0))))
        } else {
            builder.provider(WaitingProvider {
                started: parent_started.clone(),
                drained: CancellationToken::new(),
            })
        };
        let agent = builder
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
        let stale_preempt = lease.preempt.clone();
        let receiver = lease.spawn(RunInput::new("parent"), None, None);
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            if waiting_for_results {
                while controller.completion_rx.try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
            } else {
                parent_started.notified().await;
            }
        })
        .await
        .unwrap();
        let mut receipts = Vec::new();
        for guidance in ["first guidance", "second guidance"] {
            receipts.push(
                controller
                    .submit(RunInput::new(guidance), InputDelivery::Realtime)
                    .await
                    .unwrap(),
            );
            if explicit_stop {
                // On this current-thread runtime, cancel immediately after signaling,
                // before yielding to the preempted driver and its admission seal.
                assert!(controller.cancel_request(&id).await.unwrap());
                break;
            }
        }
        let completion = tokio::time::timeout(std::time::Duration::from_secs(3), receiver)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            completion.outcome.as_ref().unwrap().stop_reason,
            mimir_types::StopReason::Cancelled
        );
        assert!(
            controller.acquire_prompt().is_err(),
            "completion retains admission"
        );
        let mut completion = Some(completion);
        if explicit_stop {
            assert_eq!(
                runs.snapshot(&running).unwrap().status,
                SubagentStatus::Stopped
            );
            assert_eq!(
                runs.snapshot(&queued).unwrap().status,
                SubagentStatus::Stopped
            );
        } else {
            assert!(
                !child_drained.is_cancelled(),
                "child remains inside the same provider call"
            );
            assert_eq!(
                format!("{:?}", runs.snapshot(&running).unwrap()),
                running_before
            );
            let (successor_tx, mut successor_rx) = tokio::sync::mpsc::unbounded_channel();
            let successor_release = Arc::new(tokio::sync::Semaphore::new(0));
            let successor_agent = mimir_agent::Agent::builder()
                .provider(GatedAnswerProvider {
                    entered: successor_tx,
                    release: successor_release.clone(),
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
                .attach_agent(Arc::new(successor_agent));
            drop(completion.take());
            let successor_request =
                tokio::time::timeout(std::time::Duration::from_secs(3), successor_rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
            assert!(format!("{:?}", successor_request.messages).contains("first guidance"));
            assert_eq!(
                controller
                    .lifecycle
                    .lock()
                    .unwrap()
                    .active_request
                    .as_deref(),
                Some(receipts[0].id.as_str())
            );
            stale_preempt.cancel();
            assert!(!controller.parent_preempt.lock().unwrap().is_cancelled());
            assert!(!child_drained.is_cancelled());
            assert_eq!(
                format!("{:?}", runs.snapshot(&running).unwrap()),
                running_before
            );
            assert_eq!(
                serde_json::to_value(running_agent.messages()).unwrap(),
                history_before
            );
            assert!(!runs.snapshot(&running).unwrap().status.is_terminal());
            assert_eq!(format!("{:?}", runs.snapshot(&queued).unwrap()), before);
            assert_eq!(first_build.run_id, running);
            assert!(
                !format!("{:?}", first_build.launch.attempt.parent_context).contains("guidance")
            );
            release.add_permits(1);
            let second_build =
                tokio::time::timeout(std::time::Duration::from_secs(3), started_rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
            assert_eq!(second_build.run_id, queued);
            assert!(
                !format!("{:?}", second_build.launch.attempt.parent_context).contains("guidance")
            );
            release.add_permits(1);
            for expected in [&running, &queued] {
                let finished =
                    tokio::time::timeout(std::time::Duration::from_secs(3), finished_rx.recv())
                        .await
                        .unwrap()
                        .unwrap();
                assert_eq!(&finished.run_id, expected);
                assert_eq!(
                    runs.snapshot(expected).unwrap().status,
                    SubagentStatus::Completed
                );
                assert!(runs.claim_completion(expected));
                assert!(!runs.claim_completion(expected));
            }
            assert!(finished_rx.try_recv().is_err());
            let history_after = running_agent.messages();
            assert_eq!(
                serde_json::to_value(&history_after[..history_before.as_array().unwrap().len()])
                    .unwrap(),
                history_before
            );
            assert!(!format!("{history_after:?}").contains("guidance"));
            successor_release.add_permits(2);
            for receipt in &mut receipts {
                let outcome = tokio::time::timeout(
                    std::time::Duration::from_secs(3),
                    receipt.completion.outcome(),
                )
                .await
                .unwrap()
                .unwrap()
                .unwrap();
                assert_eq!(outcome.stop_reason, mimir_types::StopReason::EndTurn);
            }
            let second_request =
                tokio::time::timeout(std::time::Duration::from_secs(3), successor_rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
            assert!(format!("{:?}", second_request.messages).contains("second guidance"));
            assert!(
                child_entered_rx.try_recv().is_ok(),
                "queued child reached provider execution"
            );
            assert!(
                child_entered_rx.try_recv().is_err(),
                "running child was not restarted"
            );
        }
        controller.cancel_queued_inputs();
        controller.flush_cancelled_requests().await.unwrap();
        drop(completion);
        let successor = controller.acquire_prompt().unwrap();
        stale_preempt.cancel();
        assert!(!successor.preempt.is_cancelled());
        assert!(!successor.token.is_cancelled());
        drop(successor);
        controller.shutdown().await.unwrap();
        runtime.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn realtime_stream_preemption_preserves_running_and_queued_children() {
        steering_preserves_children(false, false).await;
    }

    #[tokio::test]
    async fn realtime_result_wait_preemption_preserves_running_and_queued_children() {
        steering_preserves_children(true, false).await;
    }

    #[tokio::test]
    async fn explicit_cancel_dominates_parent_preemption() {
        steering_preserves_children(false, true).await;
    }

    async fn child_drain_boundary(cancel_before_seal: bool) {
        use crate::subagents::runs::{CleanupBarrier, SubagentStatus};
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
            runs.stop(&child).unwrap();
        }
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            barrier.entered.cancelled(),
        )
        .await
        .unwrap();
        let mut events = controller.api_updates.subscribe();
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
            SubagentStatus::Stopped
        );
        assert_eq!(
            outcome.as_ref().unwrap().stop_reason,
            if cancel_before_seal {
                mimir_types::StopReason::Cancelled
            } else {
                mimir_types::StopReason::EndTurn
            }
        );
        controller.settle_request(&input, &outcome).await.unwrap();
        let old_id = lease.id().to_string();
        drop(PromptCompletion {
            lease,
            outcome,
            terminal_update: None,
        });
        let Event::Completed(completion) = events.try_recv().unwrap() else {
            panic!("terminal event");
        };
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
        use crate::subagents::runs::{CleanupBarrier, SubagentStatus};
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
        let mut events = controller.api_updates.subscribe();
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
        while let Ok(event) = events.try_recv() {
            assert!(
                !matches!(event, Event::Completed(_)),
                "no terminal before child cleanup"
            );
        }
        barrier.release.cancel();
        let completion = tokio::time::timeout(std::time::Duration::from_secs(2), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            runs.snapshot(&child).unwrap().status,
            SubagentStatus::Stopped
        );
        assert_eq!(
            completion.outcome.as_ref().unwrap().stop_reason,
            mimir_types::StopReason::Cancelled
        );
        let id = completion.id.clone();
        drop(completion);
        let terminal = loop {
            if let Event::Completed(completion) = events.try_recv().unwrap() {
                break completion;
            }
        };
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
        let mut events = controller.api_updates.subscribe();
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
        let completion = loop {
            if let Event::Completed(completion) = events.recv().await.unwrap() {
                break completion;
            }
        };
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
        let mut events = controller.api_updates.subscribe();
        let mut flush = Box::pin(controller.flush_cancelled_requests());
        assert!(futures::poll!(&mut flush).is_pending());
        drop(flush);
        assert_eq!(controller.follow_ups.late_cancelled_count(), 1);
        controller.flush_cancelled_requests().await.unwrap();
        assert_eq!(controller.follow_ups.late_cancelled_count(), 0);
        let Event::Completed(completion) = events.try_recv().unwrap() else {
            panic!("cancellation must be delivered after persistence");
        };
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
    async fn retained_boundaries_survive_delayed_out_of_order_receipts_and_semantic_lag() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "receipt-boundaries");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            crate::runtime::SessionFrontend::Acp,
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
        let receipts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = receipts.clone();
        let observer: super::super::commands::RequestObserver = Arc::new(move |id, receipt| {
            assert!(
                receipt.snapshot().start.is_none(),
                "registered before execution"
            );
            captured.lock().unwrap().push((id, receipt));
        });
        let mut b = controller
            .submit_observed(
                RunInput::new("only-b"),
                InputDelivery::FollowUp,
                Some(&observer),
            )
            .await
            .unwrap();
        let mut c = controller
            .submit_observed(
                RunInput::new("only-c"),
                InputDelivery::FollowUp,
                Some(&observer),
            )
            .await
            .unwrap();
        assert!(
            b.completion.snapshot().start.is_none(),
            "queue acceptance is not execution start"
        );
        assert_eq!(receipts.lock().unwrap().len(), 2);
        drop(active);
        // Await C first: retaining B's receipt must not hold controller admission.
        tokio::time::timeout(std::time::Duration::from_secs(5), c.completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        for _ in 0..300 {
            controller
                .updates
                .send((Some(c.id.clone()), SessionUpdate::State));
        }
        let outcome = b.completion.outcome().await.unwrap().unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::EndTurn);
        let b_state = b.completion.snapshot();
        let start = b_state.start.unwrap();
        let end = b_state.end.unwrap();
        assert!(start.sequence < end.sequence);
        assert!(end.sequence <= c.completion.snapshot().start.unwrap().sequence);
        let batch = controller.updates_through(start.sequence, end.sequence);
        assert!(batch.reconcile, "forced 256-entry semantic eviction");
        assert_eq!(batch.sequence, end.sequence);
        assert!(
            batch.entries.is_empty(),
            "successor updates cannot leak into B"
        );
        let before = controller.projection_at(start.target).await.unwrap();
        let completed = controller.projection_at(end.target.clone()).await.unwrap();
        let before_text = format!("{:?}", before.model_messages);
        let completed_text = format!("{:?}", completed.model_messages);
        assert!(!before_text.contains("only-b"));
        assert!(completed_text.contains("only-b"));
        assert!(!completed_text.contains("only-c"));
        assert!(
            format!(
                "{:?}",
                controller.projection().await.unwrap().model_messages
            )
            .contains("only-c")
        );
        assert_eq!(b.completion.snapshot().end.unwrap().target, end.target);
        receipts.lock().unwrap().clear();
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
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("provider is unavailable")
                    );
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
        let mut events = controller.api_updates.subscribe();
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
                if let Event::Completed(completion) = events.recv().await.unwrap()
                    && completion.request_id == queued
                {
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
