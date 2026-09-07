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
    ) -> Result<InputReceipt, String> {
        let id = format!("prompt-{}", mimir_memory::new_session_id());
        let mut input = input.with_prompt_command_id(&id);
        let mut captured_cancel = None;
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
                        && host.session().steer_active(input.visible_text())
                    {
                        input = host.session().preserve_active_goal(input);
                        steered = true;
                    } else {
                        input = input.realtime_follow_up();
                        captured_cancel = lifecycle.active_request.as_ref().map(|_| {
                            self.prompt_cancel
                                .lock()
                                .expect("prompt cancellation mutex poisoned")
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
            self.persist_request(&input, PromptCommandStatus::Completed)
                .await?;
            self.publish_update(SessionUpdate::FollowUpAccepted {
                input: Arc::new(input.clone()),
                steered: true,
            });
            self.publish_completion(
                &id,
                &Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
                None,
            );
            return Ok(InputReceipt { id });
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
        if let Some(captured) = captured_cancel {
            captured.cancel();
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
        acceptance.pending = false;
        Ok(InputReceipt { id })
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
            let _ = self.updates.send((Some(id.to_string()), update));
        }
        let _ = self.api_updates.send(Event::Completed(Completion {
            request_id: id.to_string(),
            stop_reason: reason.to_string(),
            error,
        }));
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
    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub(crate) async fn run(self, input: RunInput) -> Result<PromptCompletion, PromptError> {
        // A disconnected waiting frontend cancels its run. The owned driver keeps
        // draining cancellation before it releases admission for another request.
        let _cancel = self.token.clone().drop_guard();
        self.spawn(input, None, None)
            .await
            .map_err(|_| PromptError::Failed("session request driver stopped".into()))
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
                        .map_err(PromptError::InvalidState)?;
                }
                self.actor
                    .run_prompt(input.clone(), &self.token, &self.id, prepared_goal)
                    .await
            }
            .await;
            let outcome = match self.actor.subagents().wait_for_stopped().await {
                Ok(()) => outcome,
                Err(error) => Err(PromptError::Failed(error)),
            };
            let outcome = match self.actor.settle_request(&input, &outcome).await {
                Ok(()) => outcome,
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
            let (sender, receiver) = tokio::sync::mpsc::channel(4);
            for event in [
                mimir_types::StreamEvent::MessageStart {
                    id: "answer".into(),
                    model: "model".into(),
                },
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
