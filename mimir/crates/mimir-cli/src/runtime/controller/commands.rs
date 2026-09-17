//! Human commands are control-plane work, not owners of the model prompt lease.
#[cfg(test)]
mod tests;

use std::sync::Arc;

use base64::Engine as _;
use mimir_agent::{RunImage, RunInput};
use mimir_plugin::session_control as api;
use tokio_util::sync::CancellationToken;

use super::SessionController;
use crate::commands::{AcceptedCommand, CommandOutcome};

#[derive(Debug)]
pub(crate) enum SessionCommandAction {
    ReloadPlugins,
    Compress,
    Goal {
        command: crate::commands::GoalCommand,
        input: Option<RunInput>,
    },
    SetMode(mimir_agent::SessionMode),
    Start {
        mode: mimir_agent::SessionMode,
        input: RunInput,
    },
}

/// Lower native session commands once while retaining frontend-authored attachments.
pub(crate) fn lower_session_command(
    command: crate::commands::SessionCommand,
    input: RunInput,
) -> SessionCommandAction {
    match command {
        crate::commands::SessionCommand::PluginsReload => SessionCommandAction::ReloadPlugins,
        crate::commands::SessionCommand::Compress => SessionCommandAction::Compress,
        crate::commands::SessionCommand::Goal(command) => {
            let start = command
                .start_objective()
                .map(|objective| input.with_visible_text(objective));
            SessionCommandAction::Goal {
                command,
                input: start,
            }
        }
        crate::commands::SessionCommand::Plan { task: None } => {
            SessionCommandAction::SetMode(mimir_agent::SessionMode::Plan)
        }
        crate::commands::SessionCommand::Plan { task: Some(task) } => SessionCommandAction::Start {
            mode: mimir_agent::SessionMode::Plan,
            input: input.with_visible_text(task),
        },
        crate::commands::SessionCommand::Init { focus } => {
            let expanded = crate::commands::init_run_input(focus.as_deref());
            let input = if input
                .visible_text()
                .starts_with("## [INIT] Project Guidelines")
            {
                input.with_task_intent(mimir_agent::TaskIntent::CodeTask)
            } else {
                expanded
            };
            SessionCommandAction::Start {
                mode: mimir_agent::SessionMode::Build,
                input,
            }
        }
    }
}

#[derive(Debug)]
pub(crate) enum SessionCommandCompletion {
    Reloaded(String),
    CompressionStarted {
        request_id: String,
        cancellation: CancellationToken,
    },
    Goal {
        record: Option<mimir_types::GoalRecord>,
        started: bool,
        show: bool,
    },
    ModeChanged(mimir_agent::SessionMode),
    Submitted {
        mode: mimir_agent::SessionMode,
        input: RunInput,
    },
    NoAgent {
        mode: Option<mimir_agent::SessionMode>,
        input: Option<RunInput>,
    },
}

#[derive(Debug)]
pub(crate) enum CommandCompletion {
    Handled,
    Display(String),
    Submitted {
        id: String,
        updates: tokio::sync::broadcast::Receiver<(Option<String>, super::SessionUpdate)>,
        completion: RequestCompletion,
    },
}

type RequestOutcome = Result<super::PromptOutcome, super::PromptError>;
pub(super) type RequestCompletions =
    std::collections::HashMap<String, tokio::sync::watch::Sender<RequestObservation>>;

#[derive(Clone, Debug)]
pub(crate) struct RequestBoundary {
    pub(crate) target: mimir_memory::SessionLeafTarget,
    pub(crate) sequence: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RequestObservation {
    pub(crate) start: Option<RequestBoundary>,
    pub(crate) end: Option<RequestBoundary>,
    pub(crate) outcome: Option<RequestOutcome>,
}

/// Retained observation is non-owning: dropping it never cancels accepted work.
#[derive(Clone, Debug)]
pub(crate) struct RequestCompletion {
    controller: std::sync::Weak<SessionController>,
    id: String,
    receiver: tokio::sync::watch::Receiver<RequestObservation>,
}

impl RequestCompletion {
    pub(crate) fn snapshot(&self) -> RequestObservation {
        self.receiver.borrow().clone()
    }

    pub(crate) async fn outcome(&mut self) -> Result<RequestOutcome, String> {
        loop {
            if let Some(outcome) = self.receiver.borrow_and_update().outcome.clone() {
                return Ok(outcome);
            }
            self.receiver
                .changed()
                .await
                .map_err(|_| "request completion publisher stopped".to_string())?;
        }
    }
}

impl Drop for RequestCompletion {
    fn drop(&mut self) {
        if let Some(controller) = self.controller.upgrade() {
            let mut observers = controller
                .request_completions
                .lock()
                .expect("request completions mutex poisoned");
            if observers
                .get(&self.id)
                .is_some_and(|sender| sender.receiver_count() == 1)
            {
                observers.remove(&self.id);
            }
        }
    }
}

pub(super) type RequestObserverCallback = dyn Fn(String, RequestCompletion) + Send + Sync;
pub(crate) type RequestObserver = Arc<RequestObserverCallback>;

impl SessionController {
    /// Observe model intervals regardless of which frontend or plugin admitted them.
    /// Keeping the returned callback alive retains observation, never session ownership.
    pub(crate) fn observe_model_requests(&self, observer: RequestObserver) -> RequestObserver {
        let mut observers = self
            .model_observers
            .lock()
            .expect("model observers mutex poisoned");
        observers.retain(|observer| observer.strong_count() != 0);
        observers.push(Arc::downgrade(&observer));
        observer
    }

    pub(super) fn observe_request_completion(self: &Arc<Self>, id: &str) -> RequestCompletion {
        let mut observers = self
            .request_completions
            .lock()
            .expect("request completions mutex poisoned");
        let receiver = observers
            .entry(id.to_string())
            .or_insert_with(|| tokio::sync::watch::channel(RequestObservation::default()).0)
            .subscribe();
        RequestCompletion {
            controller: Arc::downgrade(self),
            id: id.to_string(),
            receiver,
        }
    }

    pub(crate) async fn request_boundary(&self) -> Result<RequestBoundary, String> {
        let target = self
            .memory
            .active_leaf_target(&self.session_id)
            .await
            .map_err(|error| format!("failed to capture request boundary: {error}"))?;
        Ok(RequestBoundary {
            target,
            sequence: *self.updates.observe().borrow(),
        })
    }

    pub(super) fn start_request_observer(self: &Arc<Self>, id: &str, boundary: RequestBoundary) {
        let observers = {
            let mut observers = self
                .model_observers
                .lock()
                .expect("model observers mutex poisoned");
            observers.retain(|observer| observer.strong_count() != 0);
            observers
                .iter()
                .filter_map(std::sync::Weak::upgrade)
                .collect::<Vec<_>>()
        };
        // Retain the receipt before publishing its start, even when the plugin
        // discards its own acceptance receipt. Callbacks run without controller locks.
        let receipt = self.observe_request_completion(id);
        if let Some(sender) = self
            .request_completions
            .lock()
            .expect("request completions mutex poisoned")
            .get(id)
        {
            sender.send_modify(|state| state.start = Some(boundary));
        }
        for observer in observers {
            observer(id.to_string(), receipt.clone());
        }
    }

    pub(super) fn end_request_observer(&self, id: &str, boundary: RequestBoundary) {
        if let Some(sender) = self
            .request_completions
            .lock()
            .expect("request completions mutex poisoned")
            .get(id)
        {
            sender.send_modify(|state| state.end = Some(boundary));
        }
    }

    pub(super) fn complete_request_observer(&self, id: &str, outcome: &RequestOutcome) {
        if let Some(sender) = self
            .request_completions
            .lock()
            .expect("request completions mutex poisoned")
            .remove(id)
        {
            sender.send_modify(|state| {
                if let Some(end) = &mut state.end {
                    end.sequence = *self.updates.observe().borrow();
                }
                state.outcome = Some(outcome.clone());
            });
            self.updates.wake();
        }
    }
}

pub(crate) fn plugin_input(input: api::Input) -> Result<RunInput, String> {
    if input.text.trim().is_empty() && input.images.is_empty() {
        return Err("prompt is empty".into());
    }
    let skills = input
        .skills
        .into_iter()
        .map(|selection| super::plugin::selected_skill_from_selection(&input.text, selection))
        .collect::<Result<Vec<_>, _>>()?;
    let images = input.images.into_iter().enumerate().map(|(index, image)| {
        RunImage::new(
            format!("[Image #{}]", index + 1),
            mimir_types::ImageSource::base64(
                image.media_type,
                base64::engine::general_purpose::STANDARD.encode(image.data),
                None,
            ),
        )
    });
    Ok(RunInput::new(input.text)
        .with_images(images)
        .with_skills(skills))
}

impl SessionController {
    pub(crate) fn command_token(&self) -> CancellationToken {
        let token = self
            .command_lifetime
            .lock()
            .expect("command lifetime mutex poisoned")
            .child_token();
        if self.is_retiring() {
            token.cancel();
        }
        token
    }

    pub(crate) async fn execute_session_action(
        self: &Arc<Self>,
        action: SessionCommandAction,
    ) -> Result<SessionCommandCompletion, String> {
        match action {
            SessionCommandAction::ReloadPlugins => self
                .reload_plugins()
                .await
                .map(SessionCommandCompletion::Reloaded),
            SessionCommandAction::Compress => {
                let connected = self
                    .host
                    .lock()
                    .await
                    .as_ref()
                    .is_some_and(|host| host.session().agent().is_some());
                if !connected {
                    return Ok(SessionCommandCompletion::NoAgent {
                        mode: None,
                        input: None,
                    });
                }
                let lease = self.acquire_prompt()?;
                let request_id = lease.id().to_string();
                let cancellation = CancellationToken::new();
                lease.spawn_compression(cancellation.clone());
                Ok(SessionCommandCompletion::CompressionStarted {
                    request_id,
                    cancellation,
                })
            }
            SessionCommandAction::Goal { command, input } => {
                let started = matches!(
                    command,
                    crate::commands::GoalCommand::Start { .. }
                        | crate::commands::GoalCommand::Resume { .. }
                );
                let show = command == crate::commands::GoalCommand::Show;
                if started
                    && !self
                        .host
                        .lock()
                        .await
                        .as_ref()
                        .is_some_and(|host| host.session().agent().is_some())
                {
                    return Ok(SessionCommandCompletion::NoAgent { mode: None, input });
                }
                let record = self.execute_goal(command, input).await?;
                Ok(SessionCommandCompletion::Goal {
                    record,
                    started,
                    show,
                })
            }
            SessionCommandAction::SetMode(mode) => {
                self.ensure_mode_available(mode).await?;
                self.configure(crate::runtime::config::SessionConfigChange {
                    mode: Some(mode),
                    ..Default::default()
                })
                .await
                .map_err(|error| error.to_string())?;
                Ok(SessionCommandCompletion::ModeChanged(mode))
            }
            SessionCommandAction::Start { mode, input } => {
                self.ensure_mode_available(mode).await?;
                self.configure(crate::runtime::config::SessionConfigChange {
                    mode: Some(mode),
                    ..Default::default()
                })
                .await
                .map_err(|error| error.to_string())?;
                let connected = self
                    .host
                    .lock()
                    .await
                    .as_ref()
                    .is_some_and(|host| host.session().agent().is_some());
                if !connected {
                    return Ok(SessionCommandCompletion::NoAgent {
                        mode: Some(mode),
                        input: Some(input),
                    });
                }
                self.submit(input.clone(), super::InputDelivery::Start)
                    .await?;
                Ok(SessionCommandCompletion::Submitted { mode, input })
            }
        }
    }

    pub(super) async fn ensure_mode_available(
        &self,
        mode: mimir_agent::SessionMode,
    ) -> Result<(), String> {
        if mode == mimir_agent::SessionMode::Plan
            && self
                .host
                .lock()
                .await
                .as_ref()
                .is_some_and(|host| host.session().has_active_goal())
        {
            Err("Clear the active goal with /goal clear before entering Plan mode.".into())
        } else {
            Ok(())
        }
    }

    pub(crate) async fn execute_human_command(
        self: &Arc<Self>,
        command: AcceptedCommand,
        token: &CancellationToken,
        window: Option<mimir_agent::ExecutionWindow>,
    ) -> Result<CommandCompletion, String> {
        self.execute_observed_command(command, token, window, None)
            .await
    }

    async fn execute_observed_command(
        self: &Arc<Self>,
        command: AcceptedCommand,
        token: &CancellationToken,
        window: Option<mimir_agent::ExecutionWindow>,
        observer: Option<&RequestObserver>,
    ) -> Result<CommandCompletion, String> {
        // Native session controls retain their action-specific admission rules.
        // Plugin availability is enforced here for every frontend, immediately
        // before invoking the exact accepted command generation.
        if !command.is_native() && !command.is_available(self.is_busy()) {
            return Err(
                "This command requires an idle session. Finish or cancel the active task first."
                    .into(),
            );
        }

        let deadline = window.as_ref().map(mimir_agent::ExecutionWindow::deadline);
        let outcome = tokio::select! {
            biased;
            () = token.cancelled() => return Err("command cancelled".into()),
            outcome = command.dispatch_with_deadline(deadline) => outcome?,
        };
        if token.is_cancelled() || self.is_retiring() {
            return Err("command cancelled".into());
        }
        match outcome {
            CommandOutcome::Handled => Ok(CommandCompletion::Handled),
            CommandOutcome::Display(message) => Ok(CommandCompletion::Display(message)),
            CommandOutcome::Submit { input, delivery } => {
                let (_, supports_images) = self.input_context()?;
                if !supports_images && !input.images().is_empty() {
                    return Err("selected model does not accept image input".into());
                }
                // Once admission starts, preserve durable session ownership even
                // if the invoking frontend disappears before receiving the receipt.
                let updates = self.subscribe();
                let input = if let Some(window) = window {
                    input.with_execution_window(window)
                } else {
                    *input
                };
                let receipt = self.submit_observed(input, delivery, observer).await?;
                Ok(CommandCompletion::Submitted {
                    id: receipt.id,
                    updates,
                    completion: receipt.completion,
                })
            }
            CommandOutcome::Native(crate::commands::TuiCommand::Session(
                crate::commands::SessionCommand::PluginsReload,
            )) => Ok(CommandCompletion::Display(self.reload_plugins().await?)),

            CommandOutcome::Native(crate::commands::TuiCommand::Session(
                crate::commands::SessionCommand::Goal(command),
            )) if !matches!(
                command,
                crate::commands::GoalCommand::Start { .. }
                    | crate::commands::GoalCommand::Resume { .. }
            ) =>
            {
                let record = self.execute_goal(command, None).await?;
                Ok(CommandCompletion::Display(record.as_ref().map_or_else(
                    || "No goal exists in this session.".to_string(),
                    crate::goal::render,
                )))
            }

            CommandOutcome::Native(_) => Err("native action returned by a guest command".into()),
        }
    }
}

/// A frontend request pins command acceptance before attempting model admission.
/// Its driver forwards only the submitted request's events, including events
/// published before the acceptance receipt reaches the frontend.
pub(crate) struct FrontendRequest {
    controller: Arc<SessionController>,
    input: RunInput,
    command: Option<AcceptedCommand>,
    lease: Option<super::PromptLease>,
    token: CancellationToken,
    observer: Option<RequestObserver>,
}

pub(crate) struct FrontendCompletion {
    pub(crate) id: String,
    pub(crate) outcome: Result<super::PromptOutcome, super::PromptError>,
    prompt: Option<super::requests::PromptCompletion>,
    submitted_controller: Option<Arc<SessionController>>,
}

impl FrontendCompletion {
    pub(crate) async fn record_run_finished(
        &self,
        payload: &serde_json::Value,
    ) -> std::io::Result<()> {
        if let Some(prompt) = &self.prompt {
            prompt.record_run_finished(payload).await
        } else if let Some(controller) = &self.submitted_controller {
            let host = controller.host.lock().await;
            host.as_ref()
                .ok_or_else(|| std::io::Error::other("session is closed"))?
                .record_run_finished(payload)
                .await
        } else {
            Ok(())
        }
    }
}

impl SessionController {
    pub(crate) fn prepare_frontend_input(
        self: &Arc<Self>,
        input: RunInput,
    ) -> Result<FrontendRequest, String> {
        let command = self
            .command_snapshot()?
            .accept(input.visible_text())
            .transpose()
            .map_err(|error| error.to_string())?
            .filter(|command| {
                !command.is_native() || command.is_goal_control() || command.is_host_control()
            });
        let lease = if command.is_none() {
            Some(self.acquire_prompt()?)
        } else {
            None
        };
        let token = lease.as_ref().map_or_else(
            || self.command_token(),
            super::PromptLease::cancellation_token,
        );
        Ok(FrontendRequest {
            controller: self.clone(),
            input,
            command,
            lease,
            token,
            observer: None,
        })
    }
}

/// Shared forwarding mechanics; each driver retains its own ownership predicate
/// and decides how channel closure affects the work it owns.
struct UpdateForwarder<'a, Accepts> {
    updates: &'a mut tokio::sync::broadcast::Receiver<(Option<String>, super::SessionUpdate)>,
    output: &'a tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    accepts: Accepts,
}

impl<Accepts: Fn(Option<&str>) -> bool> UpdateForwarder<'_, Accepts> {
    fn forward(&self, request: Option<&str>, update: super::SessionUpdate) {
        if (self.accepts)(request) {
            let _ = self.output.send(update);
        }
    }

    async fn forward_next(&mut self) -> Result<(), tokio::sync::broadcast::error::RecvError> {
        match self.updates.recv().await {
            Ok((request, update)) => self.forward(request.as_deref(), update),
            // Presentation can lag; authoritative completion lives in the receipt.
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
            Err(error) => return Err(error),
        }
        Ok(())
    }

    fn drain_retained(&mut self) {
        // Completion can win select before its presentation events. Bound the
        // drain to the retained tail, never wait for future activity.
        for _ in 0..self.updates.len() {
            match self.updates.try_recv() {
                Ok((request, update)) => self.forward(request.as_deref(), update),
                Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(_) => break,
            }
        }
    }
}

impl FrontendRequest {
    /// Registration runs synchronously before either direct or submitted work can start.
    pub(crate) fn observe_requests(mut self, observer: RequestObserver) -> Self {
        if let Some(lease) = &self.lease {
            observer(
                lease.id().to_string(),
                self.controller.observe_request_completion(lease.id()),
            );
        }
        self.observer = Some(observer);
        self
    }

    pub(crate) fn is_command(&self) -> bool {
        self.command.is_some()
    }

    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub(crate) async fn run(
        self,
        output: tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<FrontendCompletion, super::PromptError> {
        let _cancel = self.token.clone().drop_guard();
        tokio::spawn(self.drive(output)).await.map_err(|error| {
            super::PromptError::Failed(format!("frontend request driver stopped: {error}"))
        })?
    }

    async fn drive_prompt(
        lease: super::PromptLease,
        input: RunInput,
        mut updates: tokio::sync::broadcast::Receiver<(Option<String>, super::SessionUpdate)>,
        output: tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
        observed: bool,
    ) -> Result<FrontendCompletion, super::PromptError> {
        let id = lease.id().to_string();
        let token = lease.cancellation_token();
        let run = lease.run(input);
        tokio::pin!(run);
        let mut forwarding = UpdateForwarder {
            updates: &mut updates,
            output: &output,
            accepts: |request: Option<&str>| request.is_none_or(|request| request == id),
        };
        let completed = loop {
            tokio::select! {
                update = forwarding.forward_next() => if let Err(error) = update {
                    token.cancel();
                    let _ = run.await;
                    return Err(super::PromptError::Failed(error.to_string()));
                },
                result = &mut run => break result?,
            }
        };
        forwarding.drain_retained();
        if observed {
            let outcome = completed.outcome.clone();
            drop(completed);
            return Ok(FrontendCompletion {
                id,
                outcome,
                prompt: None,
                submitted_controller: None,
            });
        }
        Ok(FrontendCompletion {
            id,
            outcome: completed.outcome.clone(),
            prompt: Some(completed),
            submitted_controller: None,
        })
    }

    async fn drive_command(
        &self,
        command: crate::commands::AcceptedCommand,
        updates: &mut tokio::sync::broadcast::Receiver<(Option<String>, super::SessionUpdate)>,
        output: &tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<CommandCompletion, String> {
        let invocation_id = command.invocation_id().to_string();
        let run = async {
            let completion = self
                .controller
                .execute_observed_command(
                    command,
                    &self.token,
                    self.input.execution_window().cloned(),
                    self.observer.as_ref(),
                )
                .await;
            // Tool finalization queues observations. Settle their delivery before
            // the frontend drops its command-scoped subscription or shows display.
            self.controller.observation_broker.drain().await;
            completion
        };
        tokio::pin!(run);
        let mut forwarding = UpdateForwarder {
            updates,
            output,
            accepts: |request: Option<&str>| request == Some(invocation_id.as_str()),
        };
        let completion = loop {
            tokio::select! {
                result = &mut run => break result,
                update = forwarding.forward_next() => if let Err(error) = update {
                    return Err(error.to_string());
                },
            }
        };
        forwarding.drain_retained();
        completion
    }

    async fn drive(
        self,
        output: tokio::sync::mpsc::UnboundedSender<super::SessionUpdate>,
    ) -> Result<FrontendCompletion, super::PromptError> {
        use super::{PromptError, PromptOutcome, SessionUpdate};
        let mut updates = self.controller.subscribe();
        if let Some(lease) = self.lease {
            return Self::drive_prompt(lease, self.input, updates, output, self.observer.is_some())
                .await;
        }
        let command = self
            .command
            .clone()
            .expect("frontend request has a command or prompt lease");
        let completion = self.drive_command(command, &mut updates, &output).await;
        let (id, mut completion) = match completion {
            Ok(CommandCompletion::Submitted {
                id,
                updates: submitted_updates,
                completion,
            }) => {
                updates = submitted_updates;
                (id, completion)
            }
            Ok(CommandCompletion::Display(message)) => {
                let _ = output.send(SessionUpdate::Display(message));
                return Ok(FrontendCompletion {
                    id: String::new(),
                    outcome: Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
                    prompt: None,
                    submitted_controller: None,
                });
            }
            Ok(CommandCompletion::Handled) => {
                return Ok(FrontendCompletion {
                    id: String::new(),
                    outcome: Ok(PromptOutcome::new(mimir_types::StopReason::EndTurn)),
                    prompt: None,
                    submitted_controller: None,
                });
            }
            Err(_) if self.token.is_cancelled() => {
                return Ok(FrontendCompletion {
                    id: String::new(),
                    outcome: Ok(PromptOutcome::new(mimir_types::StopReason::Cancelled)),
                    prompt: None,
                    submitted_controller: None,
                });
            }
            Err(error) => return Err(PromptError::InvalidInput(error)),
        };
        let mut forwarding = UpdateForwarder {
            updates: &mut updates,
            output: &output,
            accepts: |request: Option<&str>| {
                self.observer.is_none() && request == Some(id.as_str())
            },
        };
        let mut cancelled = false;
        loop {
            tokio::select! {
                () = self.token.cancelled(), if !cancelled => {
                    cancelled = true;
                    self.controller.cancel_request(&id).await.map_err(PromptError::Failed)?;
                }
                update = forwarding.forward_next() => if let Err(error) = update {
                    return Err(PromptError::Failed(error.to_string()));
                },
                outcome = completion.outcome() => {
                    let outcome = outcome.map_err(|_| PromptError::Failed("request completion publisher stopped".into()))?;
                    forwarding.drain_retained();
                    return Ok(FrontendCompletion {
                        id, outcome, prompt: None,
                        submitted_controller: Some(self.controller),
                    });
                }
            }
        }
    }
}
