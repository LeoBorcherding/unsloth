use crate::app::events::AppEvent;
use crate::commands::{
    AcceptedCommand, CommandOutcome, McpCommand, SessionCommand, TuiCommand, init_run_input,
};
use crate::state::{InputMode, SubmittedPrompt, TextPart};
use std::fmt::Write as _;

use crate::session::ThinkingEffort;

use super::{AgentTurnInterruption, App};

impl App {
    pub(super) async fn submit_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.pending_compression.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.state.set_status("Waiting for context compression...");
            return;
        }

        if self.pending_transition.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.transition_pending();
            return;
        }
        if !self.prompt_images_supported(&prompt) {
            return;
        }

        if let Some(command) = self
            .controller()
            .command_snapshot()
            .expect("attached TUI session is active")
            .accept(prompt.text())
        {
            match command {
                Ok(command) => self.execute_accepted_command(command, Some(prompt)).await,
                Err(error) => {
                    self.state.push_system(error.to_string());
                    self.state.set_status("Command rejected");
                }
            }
            return;
        }

        if self.controller().is_busy() {
            self.enqueue_realtime_follow_up(prompt);
        } else {
            self.start_agent_prompt(prompt);
        }
    }
    pub(super) fn prompt_images_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        let Some(connection) = self.session.connection.as_ref() else {
            return true;
        };
        if connection.model_supports_image_input() {
            return true;
        }

        let message = format!(
            "Model {} does not support image inputs. Remove images or switch models.",
            connection.display_label()
        );
        self.state.push_system(message);
        self.state.set_status("Image input not supported");
        false
    }

    pub(super) fn start_agent_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.should_reload_plan_before_prompt() && !self.reload_current_plan() {
            return;
        }
        let input = self.agent_input_for_current_mode(prompt);
        self.start_agent_input(input);
    }

    pub(super) fn start_agent_input(&mut self, input: mimir_agent::RunInput) -> bool {
        self.start_agent_input_with_user_echo(input, true)
    }

    fn start_agent_input_with_user_echo(
        &mut self,
        input: mimir_agent::RunInput,
        echo_user: bool,
    ) -> bool {
        self.clear_stream_control();
        if echo_user {
            let prompt = TextPart::new(
                input.visible_text(),
                input.selected_mention_ranges().cloned(),
            );
            self.state.push_user(prompt.clone());
            self.pending_turn_input_echo = Some(prompt);
        }
        if self.session.runtime_state.is_none() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return false;
        }
        let lease = match self.controller().acquire_prompt() {
            Ok(lease) => lease,
            Err(error) => {
                self.state.fail_stream(error);
                return false;
            }
        };
        lease.spawn(input, None, None);
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        if self.state.is_plan_mode() {
            self.state.plan.mark_submit_pending();
        }
        self.state.begin_parent_agent_execution();
        self.state.begin_stream();
        true
    }

    pub(super) fn enqueue_realtime_follow_up(&mut self, prompt: SubmittedPrompt) {
        if self.should_reload_plan_before_prompt() {
            let _ = self.reload_current_plan();
        }
        let input = self.agent_input_for_current_mode(prompt);
        let controller = self.controller().clone();
        tokio::spawn(async move {
            if let Err(error) = controller
                .submit(input, crate::runtime::controller::InputDelivery::Realtime)
                .await
            {
                controller.display(format!("Follow-up not saved: {error}"));
            }
        });
    }

    pub(super) fn handle_follow_up_accepted(
        &mut self,
        input: &mimir_agent::RunInput,
        steered: bool,
    ) {
        let text = TextPart::new(
            input.visible_text(),
            input.selected_mention_ranges().cloned(),
        );
        if steered {
            let id = input.prompt_command_id().expect("accepted input has an id");
            if !self.applied_steering_before_receipt.remove(id) {
                self.state.push_optimistic_user(id, text);
                self.state.set_status("Goal steering queued");
            }
        } else {
            if self.session.stream_kind == Some(crate::session::ActiveStreamKind::AgentTurn) {
                self.active_agent_turn_interruption = AgentTurnInterruption::LiveSteering;
                self.state.clear_active_user_requests();
                self.state.view.clear_model_retry();
            }
            self.state.push_optimistic_user(
                input
                    .prompt_command_id()
                    .expect("accepted input has an id")
                    .to_string(),
                text,
            );
            self.state.set_status("Updating request");
        }
    }

    pub(super) fn handle_steering_applied(&mut self, command_id: Option<&str>, visible_text: &str) {
        let Some(id) = command_id else {
            return;
        };
        // This event follows the preceding model/tool work and durable history insertion.
        if self.state.transcript.commit_assistant() {
            self.state.stats.record_assistant_turn();
        }
        if !self.state.promote_optimistic_user(id) {
            self.state.push_user(visible_text);
            self.applied_steering_before_receipt.insert(id.to_string());
        }
        self.state.set_status("Guidance applied");
    }

    pub(super) async fn cancel_pending_follow_ups(&mut self) {
        for id in self.controller().cancel_queued_inputs() {
            self.state.discard_optimistic_user(&id);
        }
        if let Err(error) = self.controller().flush_cancelled_requests().await {
            self.state.push_system(error);
            self.state.set_status("Follow-up cancel not saved");
        }
    }

    pub(super) fn refresh_subagent_waiting(&mut self) {
        let eligible = self.subagent_wait_eligible
            && self.session.stream_kind.is_none()
            && self.controller().is_busy()
            && self.session.runtime_state.is_some()
            && self.pending_transition.is_none()
            && self.pending_compression.is_none()
            && !self.stream_control_blocks_idle_work()
            && !self.controller().has_queued_inputs()
            && self
                .goal_record()
                .is_none_or(|record| record.phase == mimir_types::GoalPhase::Active)
            && !self.state.plan.lifecycle().is_some_and(|lifecycle| {
                lifecycle.status == mimir_memory::PlanLifecycleStatus::ReviewPending
            });
        let remaining = if eligible {
            self.subagents
                .snapshots()
                .iter()
                .filter(|worker| worker.background && !worker.status.is_terminal())
                .count()
        } else {
            0
        };
        self.state.transcript.set_subagent_waiting(remaining);
    }

    pub(super) fn handle_subagent_completed(&mut self, run_id: &str) {
        if !self.subagents.completion_is_pending(run_id) {
            return;
        }
        let Ok(Some(outcome)) = self.subagents.outcome(run_id) else {
            return;
        };

        let Some(completion) = crate::subagents::runs::completion_context(
            &outcome,
            crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
        ) else {
            return;
        };
        self.state
            .transcript
            .record_subagent_completion(completion, false);
        self.state.request_redraw();
    }

    fn should_reload_plan_before_prompt(&self) -> bool {
        self.session.runtime_state.is_some()
            && self.state.is_plan_mode()
            && self.state.plan.has_document()
            && !self.state.plan.is_implementing()
    }

    pub(super) fn queue_context_compression(&mut self) {
        if self.session.runtime_state.is_none() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }
        if self.controller().is_busy() {
            self.state
                .push_system("Finish or cancel the active task before compressing context.");
            self.state.set_status("Compression not started");
            return;
        }
        if self.pending_compression.is_some() {
            self.state
                .set_status("Context compression is already running");
            return;
        }
        let lease = match self.controller().acquire_prompt() {
            Ok(lease) => lease,
            Err(error) => {
                self.state.push_system(error);
                return;
            }
        };
        let request_id = lease.id().to_string();
        let session_id = self.session.config.id.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        self.pending_compression = Some(super::PendingCompression {
            request_id,
            session_id: session_id.clone(),
            cancellation: cancellation.clone(),
            started_at: std::time::Instant::now(),
        });
        self.state.set_status("Compressing…");
        lease.spawn_compression(cancellation);
    }

    pub(super) fn handle_compression_finished(
        &mut self,
        request_id: &str,
        session_id: &str,
        result: Result<mimir_agent::HistoryCompressionOutcome, String>,
    ) {
        if !matches!(
            self.pending_compression.as_ref(),
            Some(pending)
                if pending.request_id == request_id && pending.session_id == session_id
        ) {
            return;
        }
        self.pending_compression = None;
        if session_id != self.session.config.id {
            return;
        }
        match result {
            Ok(mimir_agent::HistoryCompressionOutcome::Applied {
                projection,
                used_prompt_tokens,
            }) => {
                let usage = mimir_agent::context_analyzer::reconcile_projected_prompt_tokens(
                    &projection.model_messages,
                );
                debug_assert_eq!(usage.used_prompt_tokens, used_prompt_tokens);
                self.apply_live_session_projection(
                    &projection,
                    &usage,
                    self.state.stats.context_window,
                );
                self.state.set_status("The context has been compressed!");
            }
            Ok(mimir_agent::HistoryCompressionOutcome::NoCompletedHistory) => {
                self.state
                    .set_status("There is no completed history to compress");
            }
            Ok(mimir_agent::HistoryCompressionOutcome::TimeUnavailable) => {
                self.state
                    .set_status("Not enough execution time remains to compress context");
            }

            Ok(mimir_agent::HistoryCompressionOutcome::SessionChanged) => {
                self.state
                    .set_status("Session changed while compressing context");
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error compressing context: {error}"));
                self.state.set_status("Compression failed");
            }
        }
    }

    pub(super) fn agent_input_for_current_mode(
        &self,
        prompt: SubmittedPrompt,
    ) -> mimir_agent::RunInput {
        let input = prompt.into_agent_input();
        let Some(plan) = self.state.plan.document() else {
            return input;
        };

        let artifact = self
            .state
            .plan
            .lifecycle()
            .map_or_else(|| plan.identity(), |lifecycle| lifecycle.artifact.clone());
        if self.state.is_plan_mode() {
            let default_new = self.state.plan.lifecycle().is_some_and(|lifecycle| {
                !matches!(
                    lifecycle.status,
                    mimir_memory::PlanLifecycleStatus::Drafting
                        | mimir_memory::PlanLifecycleStatus::ReviewPending
                )
            });
            input
                .with_task_intent(mimir_agent::TaskIntent::PlanRefine {
                    artifact,
                    default_new,
                })
                .with_prompt_intent(mimir_agent::PromptIntent::Continue)
                .with_plan_markdown(plan.markdown.as_str())
        } else {
            input
        }
    }

    pub(super) async fn execute_accepted_command(
        &mut self,
        command: AcceptedCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        self.sync_tui_input();
        if !command.is_native() {
            let controller = self.controller().clone();
            let session = std::sync::Arc::downgrade(&controller);
            let token = controller.command_token();
            let id = mimir_memory::new_session_id();
            self.pending_human_commands
                .insert(id.clone(), token.clone().drop_guard());
            let sender = self.events.sender();
            tokio::spawn(async move {
                let result = controller
                    .execute_human_command(command, &token, None)
                    .await;
                let _ = sender.send(super::Event::App(AppEvent::HumanCommandFinished {
                    id,
                    session,
                    result,
                }));
            });
            return;
        }

        match command.dispatch().await {
            Ok(CommandOutcome::Native(command)) => {
                let allowed_while_streaming = matches!(
                    command,
                    TuiCommand::Session(SessionCommand::Goal(_) | SessionCommand::Plan { .. })
                            if self.has_active_goal()
                );
                // Only session commands can become queued agent input. Frontend actions
                // retain their native behavior regardless of who started the active turn.
                if matches!(command, TuiCommand::Session(_))
                    && self.controller().is_busy()
                    && !allowed_while_streaming
                {
                    if let Some(prompt) = prompt {
                        self.enqueue_realtime_follow_up(prompt);
                    } else {
                        self.execute_tui_command(command, None).await;
                    }
                } else {
                    self.execute_tui_command(command, prompt).await;
                }
            }
            Ok(CommandOutcome::Display(message)) => {
                self.state.push_system(message);
                self.state.set_status("Command completed");
            }
            Ok(CommandOutcome::Handled) => {}
            Ok(CommandOutcome::Submit { .. }) => {
                self.state
                    .push_system("Native command returned a guest submission");
            }
            Err(message) => {
                self.state.push_system(message);
                self.state.set_status("Command rejected");
            }
        }
    }

    pub(super) fn finish_human_command(
        &mut self,
        id: &str,
        session: &std::sync::Weak<crate::runtime::controller::SessionController>,
        result: Result<crate::runtime::controller::CommandCompletion, String>,
    ) {
        use crate::runtime::controller::CommandCompletion;
        let Some(guard) = self.pending_human_commands.remove(id) else {
            return;
        };
        drop(guard);
        if !session
            .upgrade()
            .is_some_and(|session| std::sync::Arc::ptr_eq(&session, self.controller()))
        {
            return;
        }
        match result {
            Ok(CommandCompletion::Handled) => {}
            Ok(CommandCompletion::Display(message)) => {
                self.state.push_system(message);
                self.state.set_status("Command completed");
            }
            Ok(CommandCompletion::Submitted { id, .. }) => {
                self.state.set_status(format!("Command submitted: {id}"));
            }
            Err(message) => {
                self.state.push_system(message);
                self.state.set_status("Command rejected");
            }
        }
    }

    pub(super) async fn execute_tui_command(
        &mut self,
        command: TuiCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command {
            TuiCommand::Model => self.open_model_settings(),
            TuiCommand::Settings => self.open_settings(),
            TuiCommand::Session(command) => self.execute_session_command(command, prompt).await,
            TuiCommand::New => self.events.send(AppEvent::NewSession),
            TuiCommand::Sessions => self.open_sessions(),
            TuiCommand::Agents => self.open_agents(),
            TuiCommand::Tree => self.events.send(AppEvent::OpenTree),

            TuiCommand::Stats => self.open_stats(),
            TuiCommand::Ps => self.show_retained_terminals(),
            TuiCommand::Mcp(command) => self.run_mcp_command(command),
            TuiCommand::Effort(effort) => {
                self.handle_thinking_effort_command(effort.as_deref().unwrap_or_default());
            }
            TuiCommand::Quit => self.events.send(AppEvent::Quit),
        }
    }

    pub(super) async fn execute_session_command(
        &mut self,
        command: SessionCommand,
        prompt: Option<SubmittedPrompt>,
    ) {
        match command {
            SessionCommand::Compress => self.queue_context_compression(),

            SessionCommand::Goal(command) => {
                let input = command.start_objective().map(|objective| {
                    prompt
                        .expect("inline goal start has a submitted prompt")
                        .lower_command_argument(objective, "")
                        .expect("parsed goal objective is the submitted prompt suffix")
                        .into_agent_input()
                });
                let starts = matches!(
                    command,
                    crate::commands::GoalCommand::Start { .. }
                        | crate::commands::GoalCommand::Resume { .. }
                );
                if starts && self.session.runtime_state.is_none() {
                    if let Some(input) = input {
                        self.start_agent_input(input);
                    } else {
                        self.state
                            .push_system("No agent is connected yet. Type / and choose /model.");
                        self.state.set_status("No agent attached");
                    }
                    return;
                }
                let show = command == crate::commands::GoalCommand::Show;
                match self.controller().execute_goal(command, input).await {
                    Ok(record) if starts => {
                        self.close_goal_view();
                        self.state.set_input_mode(InputMode::Chat);
                        self.state.set_status_items(Vec::new());
                        self.state.set_status("Starting goal");
                        let _ = record;
                    }
                    Ok(Some(record)) if show => self.open_goal_view(record),
                    Ok(Some(record)) => {
                        self.state.push_system(crate::goal::render(&record));
                        self.state.set_status("Goal updated");
                    }
                    Ok(None) => {
                        self.state.push_system("No goal exists in this session.");
                        self.state.set_status("No goal");
                    }
                    Err(error) => {
                        self.state.push_system(error);
                        self.state.set_status("Command rejected");
                    }
                }
            }

            SessionCommand::Init { focus } => {
                let input = if let Some(focus) = focus {
                    let template = init_run_input(Some(&focus));
                    let prefix = template
                        .visible_text()
                        .strip_suffix(&focus)
                        .expect("init template ends with user focus");
                    prompt
                        .expect("inline init focus has a submitted prompt")
                        .lower_command_argument(&focus, prefix)
                        .expect("parsed init focus is the submitted prompt suffix")
                        .into_agent_input()
                        .with_task_intent(mimir_agent::TaskIntent::CodeTask)
                } else {
                    init_run_input(None)
                };
                self.submit_init_input(input).await;
            }
            SessionCommand::Plan { task } => {
                if self.has_active_goal() {
                    self.state.push_system(
                        "Clear the active goal with /goal clear before entering Plan mode.",
                    );
                    self.state.set_status("Command rejected");
                    return;
                }
                if task.is_some() {
                    self.set_input_mode(InputMode::Plan).await;
                } else {
                    self.state.set_input_mode(InputMode::Plan);
                    self.configure_mode_in_background();
                }
                if !self.state.plan.review_is_pending() {
                    self.state.plan.begin_planning();
                }
                if let Some(task) = task {
                    let prompt = prompt
                        .expect("inline plan task has a submitted prompt")
                        .lower_command_argument(&task, "")
                        .expect("parsed plan task is the submitted prompt suffix");
                    self.start_agent_prompt(prompt);
                }
            }
        }
    }

    fn run_mcp_command(&mut self, command: McpCommand) {
        let request_id = self.next_background_request_id();
        let session_id = self.session.config.id.clone();
        self.pending_mcp_command = Some(super::PendingMcpCommand {
            request_id,
            session_id: session_id.clone(),
        });
        let mcp = self.controller().mcp.clone();
        let sender = self.events.sender();
        self.state.set_status("MCP");
        tokio::spawn(async move {
            let (action, reload_catalog, warnings, result) = match command {
                McpCommand::Status => ("MCP status", false, Vec::new(), Ok(mcp.status())),
                McpCommand::Reload => {
                    let warnings = mcp.reload().await;
                    ("MCP reloaded", true, warnings, Ok(mcp.status()))
                }
                McpCommand::Reconnect(server) => (
                    "MCP reconnected",
                    false,
                    Vec::new(),
                    mcp.reconnect(server.as_deref()).await,
                ),
            };
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::McpCommandFinished {
                    request_id,
                    session_id,
                    action,
                    reload_catalog,
                    warnings,
                    result,
                },
            ));
        });
    }

    pub(super) fn handle_mcp_command_finished(
        &mut self,
        request_id: u64,
        session_id: &str,
        action: &'static str,
        reload_catalog: bool,
        warnings: &[String],
        result: Result<Vec<crate::mcp::McpServerStatus>, String>,
    ) {
        let current = self.pending_mcp_command.as_ref().is_some_and(|pending| {
            pending.request_id == request_id && pending.session_id == session_id
        });
        if !current || self.session.config.id != session_id {
            return;
        }
        self.pending_mcp_command = None;
        self.refresh_startup_splash_integrations();
        if reload_catalog {
            self.controller().refresh_capabilities();
        }
        match result {
            Ok(statuses) => {
                let mut message = format_mcp_statuses(&statuses);
                if !warnings.is_empty() {
                    let _ = write!(message, "\nWarnings:\n• {}", warnings.join("\n• "));
                }
                self.state.push_system(message);
                self.state.set_status(action);
            }
            Err(error) => {
                self.state.push_system(format!("{action} failed: {error}"));
                self.state.set_status("MCP command failed");
            }
        }
    }

    fn handle_thinking_effort_command(&mut self, effort: &str) {
        let effort = effort.trim();
        if effort.is_empty() {
            self.cycle_thinking_effort_from_command();
            return;
        }

        let Some(requested) = ThinkingEffort::parse(effort) else {
            let message =
                "Unknown thinking effort. Use off, minimal, low, medium, high, xhigh, or max.";
            self.state.push_system(message);
            self.state.set_status(message);
            return;
        };

        self.set_thinking_effort_from_command(requested);
    }

    fn cycle_thinking_effort_from_command(&mut self) {
        let effort = self.next_thinking_effort_for_current_model();
        self.set_thinking_effort_from_command(effort);
    }

    fn set_thinking_effort_from_command(&mut self, requested: ThinkingEffort) {
        let effort = self.clamp_thinking_effort_for_current_model(requested);
        let message = thinking_effort_command_message(requested, effort);
        self.set_thinking_effort(effort, Some(message));
    }

    fn next_thinking_effort_for_current_model(&self) -> ThinkingEffort {
        let current = self.session.config.thinking_effort;
        let Some(connection) = self.session.connection.as_ref() else {
            return current.next();
        };
        current.next_for_model(
            connection.model_supports_thinking(),
            connection
                .resolved()
                .and_then(|resolved| resolved.model.thinking_level_map.as_ref()),
        )
    }

    fn clamp_thinking_effort_for_current_model(&self, effort: ThinkingEffort) -> ThinkingEffort {
        let Some(connection) = self.session.connection.as_ref() else {
            return effort;
        };
        effort.clamp_for_model(
            connection.model_supports_thinking(),
            connection
                .resolved()
                .and_then(|resolved| resolved.model.thinking_level_map.as_ref()),
        )
    }

    async fn submit_init_input(&mut self, input: mimir_agent::RunInput) {
        self.set_input_mode(InputMode::Chat).await;
        self.state.plan.finish_planning();
        self.start_agent_input(input);
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        if self.transition_pending() {
            return;
        }
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.state.request_redraw();
        self.configure_mode_in_background();
        match mode {
            InputMode::Plan => self.state.plan.begin_planning(),
            InputMode::Chat | InputMode::Shell => self.state.plan.finish_planning(),
        }
        self.refresh_plan_status();
    }

    fn configure_mode_in_background(&mut self) {
        self.configure_in_background(
            crate::runtime::config::SessionConfigChange {
                mode: Some(self.session_mode()),
                ..Default::default()
            },
            "Ready".to_string(),
            false,
        );
    }

    pub(super) async fn set_input_mode(&mut self, mode: InputMode) {
        self.state.set_input_mode(mode);
        self.sync_agent_mode().await;
        self.refresh_plan_status();
    }

    pub(super) async fn sync_agent_mode(&mut self) {
        if let Err(error) = self
            .controller()
            .configure(crate::runtime::config::SessionConfigChange {
                mode: Some(self.session_mode()),
                ..Default::default()
            })
            .await
        {
            self.state.push_system(error);
            self.state.set_status("Mode change failed");
        }
    }

    pub(super) fn session_mode(&self) -> mimir_agent::SessionMode {
        if self.state.is_plan_mode() {
            mimir_agent::SessionMode::Plan
        } else {
            mimir_agent::SessionMode::Build
        }
    }
}

fn format_mcp_statuses(statuses: &[crate::mcp::McpServerStatus]) -> String {
    if statuses.is_empty() {
        return "MCP: no servers configured".to_string();
    }
    let lines = statuses
        .iter()
        .map(|status| {
            let mut line = format!(
                "• {}: {} · {}",
                status.name,
                status.state.as_str(),
                status.transport
            );
            if let Some(tool_count) = status.tool_count {
                let _ = write!(line, " · {tool_count} tools");
            }
            if let Some(error) = &status.error {
                let _ = write!(line, " · {error}");
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("MCP servers\n{lines}")
}

#[cfg(test)]
fn init_prompt_text(focus: &str) -> String {
    init_run_input((!focus.trim().is_empty()).then_some(focus))
        .visible_text()
        .to_string()
}

fn thinking_effort_command_message(requested: ThinkingEffort, effective: ThinkingEffort) -> String {
    if requested == effective {
        return format!("Thinking effort switched to {}", effective.as_str());
    }
    format!(
        "Thinking effort switched to {} (mapped from {})",
        effective.as_str(),
        requested.as_str()
    )
}

#[cfg(test)]
mod tests {
    use super::{format_mcp_statuses, init_prompt_text};

    #[test]
    fn init_prompt_adds_trimmed_focus_to_project_guidelines() {
        let prompt = init_prompt_text("  api docs  ");

        assert!(prompt.starts_with("## [INIT] Project Guidelines"));
        assert!(prompt.ends_with("## User Focus\napi docs"));
    }

    #[test]
    fn mcp_status_format_is_compact_and_includes_failures() {
        let statuses = [crate::mcp::McpServerStatus {
            name: "docs".to_string(),
            transport: "http",
            state: crate::mcp::McpConnectionState::Failed,
            tool_count: Some(3),
            error: Some("request timed out".to_string()),
        }];

        let message = format_mcp_statuses(&statuses);

        assert_eq!(
            message,
            "MCP servers\n• docs: failed · http · 3 tools · request timed out"
        );
        assert_eq!(format_mcp_statuses(&[]), "MCP: no servers configured");
    }
}
