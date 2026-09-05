use std::{
    sync::{Arc, Mutex as StdMutex},
    time::Duration,
};

use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        PromptRequest, PromptResponse, SessionConfigOption, SessionId, SessionNotification,
        SetSessionConfigOptionRequest, SetSessionConfigOptionResponse, StopReason,
    },
};
use mimir_agent::{
    RunInput, SessionMode,
    events::{RunEvent, SessionEvent, StreamEvent, ToolEvent},
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::runtime::{RuntimeHost, SessionHost, SessionHostFollowUp};

use super::{
    config::ConfigState,
    content::{prompt_input, send_agent_text},
    error::{internal, invalid_params, invalid_request},
    events::EventTranslator,
};

use super::terminal::AcpTerminalRuntime;

const CANCEL_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct ActorLifecycle {
    retiring: bool,
    prompt_active: bool,
}

impl ActorLifecycle {
    fn begin_prompt(&mut self) -> agent_client_protocol::Result<()> {
        if self.retiring {
            return Err(invalid_request("session is retiring"));
        }
        if self.prompt_active {
            return Err(invalid_request(
                "a prompt is already active for this session",
            ));
        }
        self.prompt_active = true;
        Ok(())
    }
    fn ensure_active(&self) -> agent_client_protocol::Result<()> {
        if self.retiring {
            Err(invalid_request("session is retiring"))
        } else {
            Ok(())
        }
    }

    fn check_config(&self) -> agent_client_protocol::Result<bool> {
        if self.retiring {
            Err(invalid_request("session is retiring"))
        } else {
            Ok(self.prompt_active)
        }
    }

    fn retire(&mut self) {
        self.retiring = true;
    }

    fn finish_prompt(&mut self) {
        self.prompt_active = false;
    }
}

pub(super) struct SessionActor {
    runtime: RuntimeHost,
    host: Mutex<Option<SessionHost>>,
    lifecycle: StdMutex<ActorLifecycle>,
    host_operation: Mutex<()>,
    prompt_cancel: Arc<StdMutex<CancellationToken>>,
    config: StdMutex<ConfigState>,
    config_pending: StdMutex<Option<ConfigState>>,
    memory: mimir_memory::JsonlSessionStore,
    session_id: String,

    activity: StdMutex<EventTranslator>,

    subagents: StdMutex<crate::subagents::runs::SubagentRuns>,
    terminal: Option<AcpTerminalRuntime>,
    goal: StdMutex<crate::goal::GoalRuntime>,
}

impl SessionActor {
    #[expect(
        clippy::result_large_err,
        reason = "failure returns the complete owned outcome for diagnostics or rollback without an additional error-path allocation"
    )]
    pub(super) fn new(
        runtime: RuntimeHost,
        host: SessionHost,
        prompt_cancel: Arc<StdMutex<CancellationToken>>,

        terminal: Option<AcpTerminalRuntime>,
        restored_projection: Option<&mimir_memory::SessionProjectionSnapshot>,
    ) -> Result<Self, (agent_client_protocol::Error, SessionHost)> {
        let mut config = ConfigState::from_host(&host, SessionMode::Build);
        if let Some(projection) = restored_projection
            && let Err(error) = config.restore_projection(projection)
        {
            return Err((error, host));
        }

        let subagents = host.subagents().clone();
        let memory = host.memory().clone();
        let session_id = host.config().id.clone();

        let mut goal = crate::goal::GoalRuntime::default();
        goal.restore_projection(restored_projection.and_then(|projection| projection.goal.clone()));

        let activity = EventTranslator::new(
            host.config().cwd.clone(),
            host.connection().context_window(),
        );
        Ok(Self {
            runtime,
            host: Mutex::new(Some(host)),
            lifecycle: StdMutex::new(ActorLifecycle::default()),
            host_operation: Mutex::new(()),
            prompt_cancel,
            config_pending: StdMutex::new(restored_projection.is_some().then(|| config.clone())),
            config: StdMutex::new(config),
            memory,
            session_id,

            activity: StdMutex::new(activity),
            subagents: StdMutex::new(subagents),

            goal: StdMutex::new(goal),

            terminal,
        })
    }

    pub(super) fn config_options(&self) -> Vec<SessionConfigOption> {
        self.config
            .lock()
            .expect("ACP config mutex poisoned")
            .options()
    }

    pub(super) async fn command_snapshot(
        &self,
    ) -> agent_client_protocol::Result<crate::commands::CommandSnapshot> {
        self.host
            .lock()
            .await
            .as_ref()
            .map(crate::runtime::SessionHost::command_snapshot)
            .ok_or_else(|| invalid_request("session is closed"))
    }

    pub(super) async fn command_updates(
        &self,
    ) -> agent_client_protocol::Result<tokio::sync::watch::Receiver<u64>> {
        self.host
            .lock()
            .await
            .as_ref()
            .map(crate::runtime::SessionHost::command_updates)
            .ok_or_else(|| invalid_request("session is closed"))
    }

    pub(super) async fn set_config_option(
        &self,
        request: &SetSessionConfigOptionRequest,
    ) -> agent_client_protocol::Result<SetSessionConfigOptionResponse> {
        let _serialized = self.host_operation.lock().await;
        let prompt_active = self
            .lifecycle
            .lock()
            .expect("ACP lifecycle mutex poisoned")
            .check_config()?;
        let mut next = self
            .config_pending
            .lock()
            .expect("ACP pending config mutex poisoned")
            .clone()
            .unwrap_or_else(|| {
                self.config
                    .lock()
                    .expect("ACP config mutex poisoned")
                    .clone()
            });
        let response = next.set(request)?;
        if prompt_active {
            let entries = next.effective().persistence_entries();
            self.memory
                .append_entries(
                    &self.session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &entries,
                )
                .await
                .map_err(|error| {
                    internal(format!("failed to persist pending ACP config: {error}"))
                })?;
            *self
                .config_pending
                .lock()
                .expect("ACP pending config mutex poisoned") = Some(next);
            return Ok(response);
        }
        self.rebuild_host(&next, true, None).await?;
        *self
            .config_pending
            .lock()
            .expect("ACP pending config mutex poisoned") = None;
        Ok(response)
    }

    async fn rebuild_host(
        &self,
        selected: &ConfigState,
        persist: bool,
        prompt_cancel: Option<&CancellationToken>,
    ) -> agent_client_protocol::Result<()> {
        self.ensure_rebuild_allowed(prompt_cancel)?;

        let effective = selected.effective();
        let mut locked = self.host.lock().await;
        let current = locked
            .as_mut()
            .ok_or_else(|| invalid_request("session is closed"))?;
        let session_id = current.config().id.clone();
        let mut next_config = current.config().clone();
        next_config.default_provider = Some(effective.provider.clone());
        next_config.default_model = Some(effective.model.clone());
        next_config.thinking_effort = effective.reasoning;
        let (next_config, connection, agent, staged_subagents, mut warnings) = current
            .prepare_agent_generation(&self.runtime, next_config, effective.mode, false)
            .await
            .map_err(|error| {
                invalid_request(format!("selected ACP config is unavailable: {error}"))
            })?;
        if connection.provider_id() != effective.provider || connection.model() != effective.model {
            return Err(invalid_request(
                "selected ACP provider/model did not resolve exactly",
            ));
        }

        current
            .restore_agent_generation(&agent, mimir_memory::SessionLeafTarget::Default)
            .await
            .map_err(|error| {
                internal(format!(
                    "failed to restore rebuilt ACP agent generation: {error}"
                ))
            })?;
        self.ensure_rebuild_allowed(prompt_cancel)?;

        if persist {
            let entries = effective.persistence_entries();
            current
                .memory()
                .append_entries(
                    &session_id,
                    mimir_memory::SessionAppendParent::Active,
                    &entries,
                )
                .await
                .map_err(|error| internal(format!("failed to persist ACP config: {error}")))?;
        }
        warnings.extend(current.commit_agent_generation_context(
            &self.runtime,
            &next_config,
            Some(&connection),
            false,
            &staged_subagents,
        ));

        for warning in warnings {
            eprintln!("ACP config rebuild warning: {warning}");
        }

        let retired_agent = current.session.agent();

        let context_window = connection.context_window();
        current.subagents().install_runtime_from(&staged_subagents);

        current.session_config = next_config;
        current.mode = effective.mode;
        current.connected_model_supports_thinking = connection.model_supports_thinking();
        current.connected_provider = Some(connection);
        current.session.attach_agent(Arc::new(agent));
        current.session.set_mode(effective.mode);

        current.refresh_persistence_context();

        if let Some(retired_agent) = retired_agent
            && !current.retire_agent_generation(retired_agent).await
        {
            eprintln!("ACP config rebuild warning: prior agent generation is still retiring");
        }
        *self.config.lock().expect("ACP config mutex poisoned") = selected.clone();
        self.activity
            .lock()
            .expect("ACP activity mutex poisoned")
            .set_context_size(context_window);
        Ok(())
    }

    fn ensure_rebuild_allowed(
        &self,
        prompt_cancel: Option<&CancellationToken>,
    ) -> agent_client_protocol::Result<()> {
        self.lifecycle
            .lock()
            .expect("ACP lifecycle mutex poisoned")
            .ensure_active()?;
        if prompt_cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(invalid_request(
                "prompt was cancelled before configuration applied",
            ));
        }
        Ok(())
    }

    async fn recover_after_hard_cancel(&self) -> agent_client_protocol::Result<()> {
        let _host_operation = self.host_operation.lock().await;
        let pending = self
            .config_pending
            .lock()
            .expect("ACP pending config mutex poisoned")
            .clone();
        let selected = pending.clone().unwrap_or_else(|| {
            self.config
                .lock()
                .expect("ACP config mutex poisoned")
                .clone()
        });
        self.rebuild_host(&selected, false, None).await?;
        if pending.is_some() {
            *self
                .config_pending
                .lock()
                .expect("ACP pending config mutex poisoned") = None;
        }
        Ok(())
    }

    pub(super) fn acquire_prompt(self: &Arc<Self>) -> agent_client_protocol::Result<PromptLease> {
        let token = CancellationToken::new();
        self.lifecycle
            .lock()
            .expect("ACP lifecycle mutex poisoned")
            .begin_prompt()?;
        *self
            .prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned") = token.clone();
        Ok(PromptLease {
            actor: Arc::clone(self),
            token,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "ACP prompt handling keeps command routing, execution, and response settlement together"
    )]
    async fn run_prompt(
        &self,
        request: PromptRequest,
        connection: ConnectionTo<Client>,
        token: &CancellationToken,
    ) -> agent_client_protocol::Result<PromptResponse> {
        let host_boundary = self.host_operation.lock().await;
        if token.is_cancelled() {
            return Ok(PromptResponse::new(StopReason::Cancelled));
        }

        let pending = self
            .config_pending
            .lock()
            .expect("ACP pending config mutex poisoned")
            .clone();
        if let Some(selected) = pending {
            if let Err(error) = self.rebuild_host(&selected, false, Some(token)).await {
                if token.is_cancelled() {
                    return Ok(PromptResponse::new(StopReason::Cancelled));
                }
                return Err(error);
            }
            *self
                .config_pending
                .lock()
                .expect("ACP pending config mutex poisoned") = None;
        }
        let input = {
            let locked = self.host.lock().await;
            let host = locked
                .as_ref()
                .ok_or_else(|| invalid_request("session is closed"))?;
            prompt_input(
                &host.config().cwd,
                &request.prompt,
                host.connection().model_supports_image_input(),
            )?
        };
        let mut input = input;
        let mut command_mode = None;

        let mut pending_goal = None;
        let accepted = {
            let locked = self.host.lock().await;
            let host = locked
                .as_ref()
                .ok_or_else(|| invalid_request("session is closed"))?;
            host.command_snapshot().accept(input.visible_text())
        };
        let mut ordinary_prompt = accepted.is_none();
        if let Some(accepted) = accepted {
            let accepted = accepted.map_err(|error| invalid_params(error.to_string()))?;
            let outcome = tokio::select! {
                biased;
                () = token.cancelled() => {
                    return Ok(PromptResponse::new(StopReason::Cancelled));
                }
                outcome = accepted.dispatch() => {
                    outcome.map_err(invalid_params)?
                }
            };
            match outcome {
                crate::commands::CommandOutcome::Display(message) => {
                    send_agent_text(&connection, &request.session_id, &message)?;
                    return Ok(PromptResponse::new(StopReason::EndTurn));
                }
                crate::commands::CommandOutcome::Prompt(prompt) => {
                    input = RunInput::new(prompt);
                    ordinary_prompt = true;
                }
                crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
                    command,
                )) => match command {
                    crate::commands::SessionCommand::Compress => {
                        let locked = self.host.lock().await;
                        let host = locked
                            .as_ref()
                            .ok_or_else(|| invalid_request("session is closed"))?;
                        let result = host.session().compress_context(token).await;
                        return if token.is_cancelled() {
                            Ok(PromptResponse::new(StopReason::Cancelled))
                        } else {
                            result
                                .map_err(|error| {
                                    internal(format!("failed to compress context: {error}"))
                                })
                                .and_then(|outcome| {
                                    send_agent_text(
                                        &connection,
                                        &request.session_id,
                                        compression_message(&outcome),
                                    )?;
                                    Ok(PromptResponse::new(StopReason::EndTurn))
                                })
                        };
                    }

                    crate::commands::SessionCommand::Goal(command) => {
                        let start_input = command.start_objective().map(RunInput::new);
                        let action = crate::goal::lower(
                            &mut self.goal.lock().expect("ACP goal mutex poisoned"),
                            command,
                            start_input,
                            None,
                        )
                        .map_err(invalid_request)?;
                        match action {
                            crate::goal::GoalAction::Start(goal)
                            | crate::goal::GoalAction::Resume(goal) => {
                                command_mode = Some(SessionMode::Build);
                                input = goal.input();
                                pending_goal = Some(goal);
                            }
                            crate::goal::GoalAction::Show(record) => {
                                let text = record.as_ref().map_or_else(
                                    || "No goal exists in this session.".to_string(),
                                    crate::goal::render,
                                );
                                send_agent_text(&connection, &request.session_id, &text)?;
                                return Ok(PromptResponse::new(StopReason::EndTurn));
                            }
                            crate::goal::GoalAction::Changed(record) => {
                                self.persist_goal_changes().await?;

                                self.settle_stopped_goal_children();
                                send_agent_text(
                                    &connection,
                                    &request.session_id,
                                    crate::goal::render(&record),
                                )?;
                                return if crate::goal::interaction(&record).is_some() {
                                    Ok(interaction_required_response(&record))
                                } else {
                                    Ok(PromptResponse::new(StopReason::EndTurn))
                                };
                            }
                            crate::goal::GoalAction::Cleared(record) => {
                                self.persist_goal_changes().await?;
                                self.settle_terminal_goal();
                                send_agent_text(
                                    &connection,
                                    &request.session_id,
                                    crate::goal::render(&record),
                                )?;
                                return Ok(PromptResponse::new(StopReason::EndTurn));
                            }
                        }
                    }
                    crate::commands::SessionCommand::Plan { task } => {
                        command_mode = Some(SessionMode::Plan);
                        let Some(task) = task else {
                            let selected = self
                                .config
                                .lock()
                                .expect("ACP config mutex poisoned")
                                .clone()
                                .with_mode(SessionMode::Plan);
                            self.rebuild_host(&selected, true, Some(token)).await?;
                            send_agent_text(
                                &connection,
                                &request.session_id,
                                "Plan mode enabled.",
                            )?;
                            return Ok(PromptResponse::new(StopReason::EndTurn));
                        };
                        input = RunInput::new(task);
                    }
                    crate::commands::SessionCommand::Init { focus } => {
                        command_mode = Some(SessionMode::Build);
                        input = crate::commands::init_run_input(focus.as_deref());
                    }
                },
                crate::commands::CommandOutcome::Native(_) => {
                    return Err(internal("frontend-specific command reached ACP dispatch"));
                }
            }
        }
        if ordinary_prompt {
            input = self
                .goal
                .lock()
                .expect("ACP goal mutex poisoned")
                .route_prompt(input);
        }

        if let Some(mode) = command_mode {
            let selected = self
                .config
                .lock()
                .expect("ACP config mutex poisoned")
                .clone()
                .with_mode(mode);
            self.rebuild_host(&selected, true, Some(token)).await?;
        }
        let prompt_mode = self
            .config
            .lock()
            .expect("ACP config mutex poisoned")
            .effective()
            .mode;
        let root_goal_id = match input.task_intent() {
            mimir_types::TaskIntent::Goal { goal } => Some(goal.id.clone()),
            _ => None,
        };

        drop(host_boundary);
        let mut locked = self.host.lock().await;
        let host = locked
            .as_mut()
            .ok_or_else(|| invalid_request("session is closed"))?;
        {
            let lifecycle = self.lifecycle.lock().expect("ACP lifecycle mutex poisoned");
            lifecycle.ensure_active()?;
            if token.is_cancelled() {
                self.settle_terminal_goal();
                return Ok(PromptResponse::new(StopReason::Cancelled));
            }
            host.start(input, None)
                .map_err(|error| invalid_request(format!("prompt could not start: {error}")))?;
        }

        if let Some(goal) = pending_goal {
            self.goal
                .lock()
                .expect("ACP goal mutex poisoned")
                .commit(goal);
        }

        self.activity
            .lock()
            .expect("ACP activity mutex poisoned")
            .set_context_size(host.connection().context_window());
        let mut hard_cancelled = false;
        let result: agent_client_protocol::Result<PromptResponse> = async {
            let mut cancel_deadline = None;
            let mut streamed = false;

            let mut streamed_text = String::new();

            let mut attempt_text = String::new();
            loop {
                let event = if let Some(deadline) = cancel_deadline {
                    if let Ok(event) = tokio::time::timeout_at(deadline, host.next_event()).await { event } else {
                        hard_cancelled = true;
                        host.session_mut().hard_cancel();
                        return Ok(PromptResponse::new(StopReason::Cancelled));
                    }
                } else {
                    tokio::select! {
                        biased;
                        () = token.cancelled() => {
                            host.session_mut().cancel();
                            cancel_deadline = Some(tokio::time::Instant::now() + CANCEL_DRAIN_TIMEOUT);
                            continue;
                        }
                        event = host.next_event() => event,
                    }
                };
                let Some(event) = event else {
                    return if cancel_deadline.is_some() {
                        Ok(PromptResponse::new(StopReason::Cancelled))
                    } else {
                        Err(internal("Mimir event stream ended without completion"))
                    };
                };
                if let SessionEvent::Plan(
                    mimir_agent::events::PlanEvent::Submitted { id, .. }
                    | mimir_agent::events::PlanEvent::Updated { id, .. },
                ) = &event
                {
                    host.observed_plan_document(id).await;
                }
                match &event {
                    SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) => {
                        attempt_text.push_str(text);
                    }
                    SessionEvent::Turn(mimir_agent::TurnEvent::ModelResponseStarted { .. })
                    | SessionEvent::Run(RunEvent::ModelAttemptReset(_)) => attempt_text.clear(),
                    SessionEvent::Turn(mimir_agent::TurnEvent::Completed { .. })
                        if !attempt_text.is_empty() =>
                    {
                        send_agent_text(&connection, &request.session_id, &attempt_text)?;
                        streamed = true;
                        streamed_text.push_str(&attempt_text);
                        attempt_text.clear();
                    }
                    _ => {}
                }
                let mut updates = if matches!(event, SessionEvent::Stream(StreamEvent::TextDelta { .. })) {
                    Vec::new()
                } else {
                    self.activity
                        .lock()
                        .expect("ACP activity mutex poisoned")
                        .translate(&event)
                };
                updates.extend(
                    self.activity
                        .lock()
                        .expect("ACP activity mutex poisoned")
                        .sync_subagents(host.subagents()),
                );
                for update in updates {
                    connection.send_notification(SessionNotification::new(
                        request.session_id.clone(),
                        update,
                    ))?;
                }
                if let SessionEvent::Tool(ToolEvent::Finished(tool)) = &event
                    && let Some(terminal) = &self.terminal
                {
                    let retained = tool
                        .details
                        .get("sessionId")
                        .is_some_and(|session_id| !session_id.is_null());
                    terminal.finish_tool(&tool.id, retained).await;
                }



                match event {
                    SessionEvent::Run(RunEvent::Complete(output)) => {
                        if output.goal_completion.is_some() {
                            if !streamed_text.ends_with(output.text()) {
                                send_agent_text(
                                    &connection,
                                    &request.session_id,
                                    output.text(),
                                )?;
                            }
                        } else if !streamed && !output.text().is_empty() {
                            send_agent_text(&connection, &request.session_id, output.text())?;
                        }
                        if cancel_deadline.is_some() {
                            return Ok(PromptResponse::new(StopReason::Cancelled));
                        }

                        self.settle_stopped_goal_children();

                        if let Some(record) = self
                            .goal
                            .lock()
                            .expect("ACP goal mutex poisoned")
                            .record()
                            .filter(|record| {
                                crate::goal::interaction(record).is_some()
                            })
                        {
                            return Ok(interaction_required_response(&record));
                        }
                        let stop_reason = if output.goal_completion.is_some() {
                            StopReason::EndTurn
                        } else {
                            map_stop_reason(&output.stop_reason, prompt_mode)?
                        };

                        if output.goal_completion.is_some() {
                            return Ok(PromptResponse::new(stop_reason));
                        }

                        if prompt_mode == SessionMode::Plan {
                            host.finish_plan_turn().await.map_err(|error| {
                                internal(format!("failed to finish ACP plan turn: {error}"))
                            })?;
                            return Ok(PromptResponse::new(stop_reason));
                        }
                        if root_goal_id
                            .as_ref()
                            .is_some_and(|goal_id| !self.goal_is_active(goal_id))
                        {
                            return Ok(PromptResponse::new(stop_reason));
                        }

                        let follow_up = tokio::select! {
                            biased;
                            () = token.cancelled() => {
                                host.session_mut().cancel();
                                return Ok(PromptResponse::new(StopReason::Cancelled));
                            }
                            follow_up = host.next_subagent_follow_up(None) => follow_up,
                        };

                        let subagent_updates = self
                            .activity
                            .lock()
                            .expect("ACP activity mutex poisoned")
                            .sync_subagents(host.subagents());
                        for update in subagent_updates {
                            connection.send_notification(SessionNotification::new(
                                request.session_id.clone(),
                                update,
                            ))?;
                        }
                        match follow_up {
                            SessionHostFollowUp::Ready(completions) if !completions.is_empty() => {
                                host.start(
                                    RunInput::subagent_completion_follow_up(completions),
                                    None,
                                )
                                .map_err(|error| {
                                    internal(format!(
                                        "failed to integrate subagent completion: {error}"
                                    ))
                                })?;
                                streamed = false;

                                streamed_text.clear();
                            }
                            SessionHostFollowUp::Ready(_) | SessionHostFollowUp::Finished => {
                                return Ok(PromptResponse::new(stop_reason));
                            }
                        }
                    }
                    SessionEvent::Run(RunEvent::Error(error)) => {
                        return if cancel_deadline.is_some() {
                            Ok(PromptResponse::new(StopReason::Cancelled))
                        } else {
                            Err(internal(format!("Mimir prompt failed: {error}")))
                        };
                    }
                    _ => {}
                }
            }
        }
        .await;
        drop(locked);

        self.settle_terminal_goal();

        let reason = match &result {
            Ok(response) if matches!(&response.stop_reason, StopReason::Cancelled) => {
                "Cancelled by the client."
            }
            Ok(_) => "Prompt ended before activity completed.",
            Err(_) => "Prompt failed before activity completed.",
        };
        let cleanup = self.finalize_prompt_activity(&connection, &request.session_id, reason);
        if hard_cancelled {
            self.recover_after_hard_cancel().await?;
        }
        match result {
            Ok(response) => {
                cleanup?;
                Ok(response)
            }
            Err(error) => Err(error),
        }
    }

    pub(super) async fn persist_goal_changes(&self) -> agent_client_protocol::Result<()> {
        let Some(context) = self.goal.lock().expect("ACP goal mutex poisoned").context() else {
            return Ok(());
        };
        crate::goal::persist_changes(&self.memory, &self.session_id, &context)
            .await
            .map_err(|error| internal(format!("failed to persist goal command: {error}")))
    }

    fn settle_stopped_goal_children(&self) {
        let goal_id = self
            .goal
            .lock()
            .expect("ACP goal mutex poisoned")
            .record()
            .filter(|record| crate::goal::phase_stops_children(record.phase))
            .map(|record| record.id);
        if let Some(goal_id) = goal_id {
            self.subagents
                .lock()
                .expect("ACP subagent mutex poisoned")
                .settle_goal(&goal_id);
        }
    }

    fn goal_is_active(&self, goal_id: &mimir_types::GoalId) -> bool {
        self.goal
            .lock()
            .expect("ACP goal mutex poisoned")
            .record()
            .is_some_and(|record| {
                &record.id == goal_id && record.phase == mimir_types::GoalPhase::Active
            })
    }

    fn settle_terminal_goal(&self) {
        let goal_id = self.goal.lock().expect("ACP goal mutex poisoned").finish();
        if let Some(goal_id) = goal_id {
            self.subagents
                .lock()
                .expect("ACP subagent mutex poisoned")
                .settle_goal(&goal_id);
        }
    }

    fn finalize_prompt_activity(
        &self,
        connection: &ConnectionTo<Client>,
        session_id: &SessionId,
        reason: &str,
    ) -> agent_client_protocol::Result<()> {
        let updates = self
            .activity
            .lock()
            .expect("ACP activity mutex poisoned")
            .finalize_active(reason);
        for update in updates {
            connection.send_notification(SessionNotification::new(session_id.clone(), update))?;
        }
        Ok(())
    }

    pub(super) fn retire(&self) {
        self.lifecycle
            .lock()
            .expect("ACP lifecycle mutex poisoned")
            .retire();
        self.cancel();
    }

    pub(super) fn cancel(&self) {
        let subagents = self.subagents.lock().expect("ACP subagent mutex poisoned");
        for snapshot in subagents.snapshots() {
            let _ = subagents.stop(&snapshot.id);
        }
        self.prompt_cancel
            .lock()
            .expect("prompt cancellation mutex poisoned")
            .cancel();
    }

    pub(super) async fn projection(
        &self,
    ) -> agent_client_protocol::Result<mimir_memory::SessionProjectionSnapshot> {
        let locked = self.host.lock().await;
        let host = locked
            .as_ref()
            .ok_or_else(|| invalid_request("session is closed"))?;
        host.restore(mimir_memory::SessionLeafTarget::Default)
            .await
            .map_err(|error| internal(format!("failed to project session replay: {error}")))
    }

    pub(super) async fn rollback_persisted_creation(&self) -> agent_client_protocol::Result<()> {
        self.memory
            .delete_session(&self.session_id)
            .await
            .map_err(|error| internal(format!("failed to roll back unactivated session: {error}")))
    }

    pub(super) async fn shutdown(&self) -> agent_client_protocol::Result<()> {
        let _host_operation = self.host_operation.lock().await;
        let active_completed = {
            let mut locked = self.host.lock().await;
            match locked.as_mut() {
                Some(host) => self.runtime.close_session(host).await.completed(),
                None => true,
            }
        };

        if let Some(terminal) = &self.terminal {
            terminal.shutdown().await;
        }
        if !active_completed {
            return Err(internal("session cleanup did not settle"));
        }
        Ok(())
    }
}

pub(super) struct PromptLease {
    actor: Arc<SessionActor>,
    token: CancellationToken,
}

impl PromptLease {
    pub(super) async fn run(
        self,
        request: PromptRequest,
        connection: ConnectionTo<Client>,
    ) -> agent_client_protocol::Result<PromptResponse> {
        self.actor
            .run_prompt(request, connection, &self.token)
            .await
    }
}

impl Drop for PromptLease {
    fn drop(&mut self) {
        self.actor
            .lifecycle
            .lock()
            .expect("ACP lifecycle mutex poisoned")
            .finish_prompt();
    }
}

fn compression_message(outcome: &mimir_agent::HistoryCompressionOutcome) -> &'static str {
    match outcome {
        mimir_agent::HistoryCompressionOutcome::Applied { .. } => "Context compressed.",
        mimir_agent::HistoryCompressionOutcome::NoCompletedHistory => {
            "There is no completed history to compress."
        }
        mimir_agent::HistoryCompressionOutcome::TimeUnavailable => {
            "Not enough execution time remains to compress context."
        }
        mimir_agent::HistoryCompressionOutcome::SessionChanged => {
            "Session changed while compressing context."
        }
    }
}
fn interaction_required_response(record: &mimir_types::GoalRecord) -> PromptResponse {
    let (kind, question) = crate::goal::interaction(record).unwrap_or(("goal-resume", None));
    let mut meta = serde_json::Map::new();
    meta.insert(
        "mimir".to_string(),
        serde_json::json!({
            "outcome": "interaction-required",
            "interaction": {
                "kind": kind,
                "question": question,
                "goalId": record.id.as_str(),
                "phase": crate::goal::phase_label(record.phase),
                "cause": crate::goal::cause_label(record.cause),
                "reason": record.reason,
                "workTurns": record.work_rounds_started,
                "timing": record.requested_duration.map_or_else(
                    || serde_json::json!({"kind": "unbounded"}),
                    |duration| serde_json::json!({
                        "kind": "bounded",
                        "requestedSeconds": duration.seconds()
                    }),
                ),
                "command": "/goal resume"
            }
        }),
    );
    PromptResponse::new(StopReason::EndTurn).meta(meta)
}

fn map_stop_reason(
    reason: &mimir_types::StopReason,
    mode: SessionMode,
) -> agent_client_protocol::Result<StopReason> {
    match reason {
        mimir_types::StopReason::EndTurn | mimir_types::StopReason::StopSequence => {
            Ok(StopReason::EndTurn)
        }
        mimir_types::StopReason::ToolUse if mode == SessionMode::Plan => Ok(StopReason::EndTurn),
        mimir_types::StopReason::MaxTokens => Ok(StopReason::MaxTokens),
        mimir_types::StopReason::ContentFilter => Ok(StopReason::Refusal),
        mimir_types::StopReason::Cancelled => Ok(StopReason::Cancelled),
        mimir_types::StopReason::Deadline => Ok(StopReason::MaxTurnRequests),
        mimir_types::StopReason::ToolUse | mimir_types::StopReason::Error => Err(internal(
            "Mimir ended in an impossible terminal tool/error state",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_reports_active_prompt_for_pending_config_and_rejects_retirement() {
        let mut lifecycle = ActorLifecycle::default();
        lifecycle.begin_prompt().expect("prompt acquisition");
        assert!(lifecycle.check_config().expect("config acquisition"));
        lifecycle.retire();
        assert!(lifecycle.check_config().is_err());
        lifecycle.finish_prompt();
        assert!(lifecycle.begin_prompt().is_err());

        for (input, expected) in [
            (mimir_types::StopReason::EndTurn, StopReason::EndTurn),
            (mimir_types::StopReason::StopSequence, StopReason::EndTurn),
            (mimir_types::StopReason::MaxTokens, StopReason::MaxTokens),
            (mimir_types::StopReason::ContentFilter, StopReason::Refusal),
            (mimir_types::StopReason::Cancelled, StopReason::Cancelled),
            (
                mimir_types::StopReason::Deadline,
                StopReason::MaxTurnRequests,
            ),
        ] {
            assert_eq!(
                map_stop_reason(&input, SessionMode::Build).expect("mapped reason"),
                expected
            );
        }
        assert_eq!(
            map_stop_reason(&mimir_types::StopReason::ToolUse, SessionMode::Plan)
                .expect("submitted Plan tool use is terminal success"),
            StopReason::EndTurn
        );
        assert!(map_stop_reason(&mimir_types::StopReason::ToolUse, SessionMode::Build).is_err());
        assert!(map_stop_reason(&mimir_types::StopReason::Error, SessionMode::Plan).is_err());
    }

    #[test]
    fn compression_outcomes_have_distinct_user_messages() {
        use mimir_agent::HistoryCompressionOutcome;

        let projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
            "session",
            0,
            &mimir_memory::SessionTranscript::default(),
            &mimir_memory::SessionLeafTarget::Default,
        )
        .expect("empty projection");
        assert_eq!(
            compression_message(&HistoryCompressionOutcome::Applied {
                projection: projection.into(),
                used_prompt_tokens: 1,
            }),
            "Context compressed."
        );
        assert_eq!(
            compression_message(&HistoryCompressionOutcome::NoCompletedHistory),
            "There is no completed history to compress."
        );
        assert_eq!(
            compression_message(&HistoryCompressionOutcome::TimeUnavailable),
            "Not enough execution time remains to compress context."
        );
        assert_eq!(
            compression_message(&HistoryCompressionOutcome::SessionChanged),
            "Session changed while compressing context."
        );
    }

    #[test]
    fn config_persistence_batches_branch_state_and_selected_mode() {
        let effective = super::super::config::EffectiveConfig {
            mode: SessionMode::Plan,
            provider: "provider-a".into(),
            model: "model-a".into(),
            reasoning: crate::session::ThinkingEffort::Low,
        };
        let entries = effective.persistence_entries();
        assert_eq!(entries.len(), 2);
        let mimir_memory::SessionAppendItem::BranchState(branch) = &entries[0] else {
            panic!("first config entry must be branch state");
        };
        assert_eq!(branch.provider, "provider-a");
        assert_eq!(branch.model, "model-a");
        assert_eq!(branch.reasoning.as_deref(), Some("low"));
        let mimir_memory::SessionAppendItem::SelectedMode(selected) = &entries[1] else {
            panic!("second config entry must be selected mode");
        };
        assert_eq!(selected.mode(), mimir_agent::turn_mode::TurnMode::Plan);
        assert_eq!(
            selected.origin(),
            mimir_agent::turn_mode::ModeSelectionOrigin::Requested
        );
    }

    #[test]
    fn interaction_metadata_exposes_semantic_goal_details_without_revision() {
        let response = interaction_required_response(&mimir_types::GoalRecord {
            id: mimir_types::GoalId::new("goal-acp-detail"),
            revision: 12,
            objective: "Inspect adapters".to_string(),
            phase: mimir_types::GoalPhase::Paused,
            cause: mimir_types::GoalCause::TimeLimit,
            reason: Some("Time expired".to_string()),
            check_feedback: None,
            work_rounds_started: 4,
            proposal: None,
            completion: None,
            requested_duration: mimir_types::GoalDuration::from_seconds(900),
        });
        let value = serde_json::to_value(response).expect("ACP response should serialize");
        let interaction = &value["_meta"]["mimir"]["interaction"];

        assert_eq!(interaction["phase"], "Paused");
        assert_eq!(interaction["cause"], "Time limit reached");
        assert_eq!(interaction["reason"], "Time expired");
        assert_eq!(interaction["workTurns"], 4);
        assert_eq!(interaction["timing"]["kind"], "bounded");
        assert_eq!(interaction["timing"]["requestedSeconds"], 900);
        assert!(value.get("revision").is_none());
    }
}
