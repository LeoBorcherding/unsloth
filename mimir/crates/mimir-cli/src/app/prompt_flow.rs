use crate::app::events::AppEvent;
use crate::commands::{
    CommandId, McpCommand, inline_command_id, parse_mcp_command, slash_command_tail_for_id,
};
use crate::state::{InputMode, SubmittedPrompt};
use std::fmt::Write as _;

use crate::session::{QueuedFollowUp, QueuedFollowUpPersistence, ThinkingEffort};

use super::{AgentTurnInterruption, App};

const INIT_PROMPT: &str = r#"## [INIT] Project Guidelines

## Objective
- Create a project-root `AGENTS.md` file that gives future coding agents concise, durable context for working in this repository.

## Preflight
- Check whether `AGENTS.md` already exists in the current working directory.
- If it exists, do not modify it. Report that it already exists and stop.

## Repository Investigation
- Inspect the repository before writing.
- Use evidence from manifests, README files, source layout, tests, configuration, scripts, and existing conventions.
- Include concrete commands, paths, and naming patterns only when verified.
- Omit unknown details instead of guessing.

## Document Requirements
- Title the document `Repository Guidelines`.
- Use Markdown headings and short, direct bullets.
- Aim for 200-500 words unless the repository clearly needs more.
- Keep guidance durable: avoid current session state, active plans, chat history, and speculation.
- Modify only the project-root `AGENTS.md`.

## Recommended Sections
Adapt or omit sections based on what the repository contains:
- Project Structure & Module Organization
- Build, Test, and Development Commands
- Coding Style & Naming Conventions
- Testing Guidelines
- Architecture or Implementation Notes
- Security & Configuration Notes
- Agent Workflow Notes

## Completion
- After writing `AGENTS.md`, summarize what was created and mention important unknowns that were intentionally left out.
"#;

impl App {
    pub(super) fn submit_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.pending_compression.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.state.set_status("Waiting for context compression...");
            return;
        }

        if self.pending_session_resume.is_some() {
            self.state.restore_prompt_submission(&prompt);
            self.state.set_status("Resuming session...");
            return;
        }
        if !self.prompt_images_supported(&prompt) {
            return;
        }

        if self.handle_inline_command(prompt.text()) {
            return;
        }

        self.start_agent_prompt(prompt);
    }
    pub(super) fn prompt_images_supported(&mut self, prompt: &SubmittedPrompt) -> bool {
        if !prompt.has_images() {
            return true;
        }
        let Some(connection) = self.connected_provider.as_ref() else {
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

    pub(super) fn start_agent_input(&mut self, input: cersei_agent::RunInput) {
        self.start_agent_input_with_user_echo(input, true);
    }

    fn start_agent_input_with_user_echo(&mut self, input: cersei_agent::RunInput, echo_user: bool) {
        self.clear_stream_control();
        let input = if input.prompt_intent() == cersei_types::PromptIntent::RealtimeFollowUp {
            input.with_active_subagents(self.subagents.active_background_presentations())
        } else {
            input
        };
        if echo_user {
            let prompt = input.visible_text().to_string();
            self.state.push_user(&prompt);
        }
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }

        self.session.set_mode(self.session_mode());
        if let Err(error) = self.session.start(input) {
            self.state.fail_stream(error.to_string());
            return;
        }

        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        if self.state.is_plan_mode() {
            self.state.plan.mark_submit_pending();
        }
        self.state.begin_stream();
    }

    pub(super) fn enqueue_realtime_follow_up(&mut self, prompt: SubmittedPrompt) {
        if self.should_reload_plan_before_prompt() {
            let _ = self.reload_current_plan();
        }
        let request_id = self.next_background_request_id();
        let command_id = format!("prompt-{request_id}");
        let session_id = self.session_config.id.clone();
        let input = self
            .agent_input_for_current_mode(prompt)
            .realtime_follow_up()
            .with_prompt_command_id(command_id.clone());
        let Some(agent) = self.session.agent() else {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        };

        self.state
            .push_optimistic_user(command_id.clone(), input.visible_text());
        self.session.push_follow_up(QueuedFollowUp::new(
            session_id.clone(),
            command_id.clone(),
            input.clone(),
        ));
        self.active_agent_turn_interruption = if matches!(
            self.session.active_stream_kind(),
            Some(crate::session::ActiveStreamKind::AgentTurn)
        ) {
            AgentTurnInterruption::LiveSteering
        } else {
            AgentTurnInterruption::None
        };
        self.session.cancel();
        self.state.cancel_stream();
        self.state.set_status("Follow-up queued");

        let command = input.prompt_command(
            command_id.clone(),
            cersei_memory::PromptCommandStatus::Queued,
        );
        let sender = self.events.sender();
        tokio::spawn(async move {
            let event_agent = agent.clone();

            let result = agent
                .append_prompt_command(command)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::FollowUpPromptPersisted {
                    request_id,
                    session_id,
                    command_id,
                    agent: crate::app::events::FollowUpPromptAgent(event_agent),
                    result,
                },
            ));
        });
    }
    pub(super) fn handle_follow_up_prompt_persisted(
        &mut self,
        session_id: &str,
        command_id: &str,
        agent: std::sync::Arc<cersei_agent::Agent>,
        result: Result<String, String>,
    ) {
        let is_current_session = session_id == self.session_config.id;
        match result {
            Ok(entry_id) => {
                if let Some(persistence) = self.session.mark_follow_up_persisted(command_id) {
                    match persistence {
                        QueuedFollowUpPersistence::Queued if is_current_session => {
                            self.state.set_status("Follow-up queued");
                            if !self.state.view.is_streaming
                                && !self.session.is_streaming()
                                && self.pending_agent_rebuild.is_none()
                            {
                                self.start_next_follow_up_if_idle();
                            }
                        }
                        QueuedFollowUpPersistence::Queued => {}
                        QueuedFollowUpPersistence::CancelAfterPersist(follow_up) => {
                            self.spawn_persist_follow_up_status(
                                *follow_up,
                                cersei_memory::PromptCommandStatus::Cancelled,
                                cersei_memory::SessionAppendParent::Target(
                                    cersei_memory::SessionLeafTarget::Entry(entry_id),
                                ),
                                Some(agent),
                            );
                        }
                    }
                }
            }
            Err(error) => {
                let removed = self.session.remove_follow_up(command_id).is_some();
                if is_current_session {
                    if removed {
                        self.state.discard_optimistic_user(command_id);
                    }
                    self.state
                        .push_system(format!("Error saving follow-up prompt: {error}"));
                    self.state.set_status("Follow-up not saved");
                    if !self.state.view.is_streaming
                        && !self.session.is_streaming()
                        && self.pending_agent_rebuild.is_none()
                    {
                        self.start_next_follow_up_if_idle();
                    }
                }
            }
        }
    }
    pub(super) async fn cancel_pending_follow_ups(&mut self) {
        let queued = self.drain_pending_follow_ups_for_cancel();
        for follow_up in queued {
            if !follow_up.persisted() {
                self.session.retain_late_cancelled_follow_up(follow_up);
                continue;
            }

            if let Err(error) = self
                .persist_follow_up_status(&follow_up, cersei_memory::PromptCommandStatus::Cancelled)
                .await
            {
                self.state
                    .push_system(format!("Error cancelling follow-up prompt: {error}"));
                self.state.set_status("Follow-up cancel not saved");
            }
        }
    }

    pub(super) fn cancel_pending_follow_ups_for_transition(&mut self) {
        let queued = self.drain_pending_follow_ups_for_cancel();
        for follow_up in queued {
            if follow_up.persisted() {
                self.spawn_persist_follow_up_status(
                    follow_up,
                    cersei_memory::PromptCommandStatus::Cancelled,
                    cersei_memory::SessionAppendParent::Active,
                    None,
                );
            } else {
                self.session.retain_late_cancelled_follow_up(follow_up);
            }
        }
    }

    pub(super) fn handle_follow_up_status_persisted(
        &mut self,
        session_id: &str,
        command_id: &str,
        result: Result<(), String>,
    ) {
        if result.is_ok() {
            return;
        }
        self.session.remove_follow_up(command_id);
        if session_id != self.session_config.id {
            return;
        }
        let error = result.expect_err("error branch should carry message");
        self.state
            .push_system(format!("Error cancelling follow-up prompt: {error}"));
        self.state.set_status("Follow-up cancel not saved");
    }

    fn drain_pending_follow_ups_for_cancel(&mut self) -> Vec<QueuedFollowUp> {
        let queued = self.session.drain_follow_ups_for_cancel();
        for follow_up in &queued {
            if follow_up.displayed() {
                self.state.discard_optimistic_user(follow_up.command_id());
            }
        }
        queued
    }

    fn spawn_persist_follow_up_status(
        &mut self,
        follow_up: QueuedFollowUp,
        status: cersei_memory::PromptCommandStatus,
        parent: cersei_memory::SessionAppendParent,
        agent: Option<std::sync::Arc<cersei_agent::Agent>>,
    ) {
        let request_id = self.next_background_request_id();
        let session_id = follow_up.session_id().to_string();
        let command_id = follow_up.command_id().to_string();
        let agent = agent.or_else(|| {
            (self.session_config.id == session_id)
                .then(|| self.session.agent())
                .flatten()
        });
        let memory = self.memory.clone();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result =
                persist_follow_up_status_with_store(&memory, agent, &follow_up, status, parent)
                    .await
                    .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::FollowUpPromptStatusPersisted {
                    request_id,
                    session_id,
                    command_id,
                    result,
                },
            ));
        });
    }
    pub(super) fn start_next_follow_up_if_idle(&mut self) {
        if self.pending_session_resume.is_some()
            || self.pending_compression.is_some()
            || self.session.is_streaming()
            || self.stream_control_blocks_idle_work()
            || !self.session.has_agent()
        {
            return;
        }
        if let Some(follow_up) = self.session.pop_next_ready_follow_up() {
            let echo_user = if follow_up.displayed() {
                !self.state.promote_optimistic_user(follow_up.command_id())
            } else {
                true
            };
            let input = self.refresh_follow_up_plan_markdown(follow_up.into_input());
            self.start_agent_input_with_user_echo(input, echo_user);
            return;
        }
        if self.session.has_pending_follow_ups() {
            return;
        }
        while !self.pending_subagent_completions.is_empty() {
            let batch_len = self
                .pending_subagent_completions
                .len()
                .min(crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS);
            let run_ids = self
                .pending_subagent_completions
                .drain(..batch_len)
                .collect::<Vec<_>>();
            let completions = run_ids
                .into_iter()
                .filter(|run_id| self.subagents.claim_completion(run_id))
                .filter_map(|run_id| self.subagents.outcome(&run_id).ok().flatten())
                .filter_map(|outcome| {
                    crate::subagents::runs::completion_context(
                        &outcome,
                        crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
                    )
                })
                .collect::<Vec<_>>();
            if completions.is_empty() {
                continue;
            }
            self.start_agent_input_with_user_echo(
                cersei_agent::RunInput::subagent_completion_follow_up(completions),
                false,
            );
            return;
        }
    }

    pub(super) fn handle_subagent_completed(&mut self, session_id: &str, run_id: &str) {
        if session_id != self.session_config.id {
            return;
        }
        if !self.subagents.completion_is_pending(run_id)
            || self
                .pending_subagent_completions
                .iter()
                .any(|pending| pending == run_id)
        {
            return;
        }
        let Ok(Some(outcome)) = self.subagents.outcome(run_id) else {
            return;
        };

        if let Some(tool_call_id) = outcome.snapshot.parent_tool_call_id.as_deref() {
            self.state.update_agent_launch(
                tool_call_id,
                crate::ui::subagents::inline_progress(&outcome.snapshot, false),
                outcome.snapshot.presentation(),
            );
        }
        let Some(completion) = crate::subagents::runs::completion_context(
            &outcome,
            crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
        ) else {
            return;
        };
        let persisted_completion = completion.clone();
        self.state.push_subagent_completion(persisted_completion);
        self.pending_subagent_completions.push(run_id.to_string());
        self.events.send(AppEvent::StartSubagentFollowUp);
    }

    fn should_reload_plan_before_prompt(&self) -> bool {
        self.session.has_agent()
            && self.state.is_plan_mode()
            && self.state.plan.has_document()
            && !self.state.plan.is_implementing()
    }

    fn refresh_follow_up_plan_markdown(
        &mut self,
        input: cersei_agent::RunInput,
    ) -> cersei_agent::RunInput {
        if self.should_reload_plan_before_prompt() {
            let _ = self.reload_current_plan();
        }
        self.input_with_current_plan_markdown(input)
    }

    fn input_with_current_plan_markdown(
        &self,
        input: cersei_agent::RunInput,
    ) -> cersei_agent::RunInput {
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        let matches_plan = match input.task_intent() {
            cersei_agent::TaskIntent::PlanRefine { artifact }
            | cersei_agent::TaskIntent::PlanImplement { artifact, .. } => {
                artifact.slug == plan.slug && artifact.path == plan.path
            }
            _ => false,
        };
        if matches_plan {
            input.with_plan_markdown(plan.markdown.clone())
        } else {
            input
        }
    }

    async fn persist_follow_up_status(
        &self,
        follow_up: &QueuedFollowUp,
        status: cersei_memory::PromptCommandStatus,
    ) -> color_eyre::Result<()> {
        let agent = (self.session_config.id == follow_up.session_id())
            .then(|| self.session.agent())
            .flatten();
        persist_follow_up_status_with_store(
            &self.memory,
            agent,
            follow_up,
            status,
            cersei_memory::SessionAppendParent::Active,
        )
        .await
    }
    pub(super) fn queue_context_compression(&mut self) {
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }
        if self.session.is_streaming() {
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
        let Some(agent) = self.session.agent() else {
            return;
        };
        let request_id = self.next_background_request_id();
        let session_id = self.session_config.id.clone();
        let cancellation = tokio_util::sync::CancellationToken::new();
        self.pending_compression = Some(super::PendingCompression {
            request_id,
            session_id: session_id.clone(),
            cancellation: cancellation.clone(),
        });
        self.state.set_status("Compressing context...");
        let sender = self.events.sender();

        tokio::spawn(async move {
            let result = agent
                .compress_history(&cancellation)
                .await
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::CompressionFinished {
                    request_id,
                    session_id,
                    result,
                },
            ));
        });
    }

    pub(super) fn handle_compression_finished(
        &mut self,
        request_id: u64,
        session_id: &str,
        result: Result<cersei_agent::HistoryCompressionOutcome, String>,
    ) {
        if !matches!(
            self.pending_compression.as_ref(),
            Some(pending)
                if pending.request_id == request_id && pending.session_id == session_id
        ) {
            return;
        }
        self.pending_compression = None;
        if session_id != self.session_config.id {
            return;
        }
        match result {
            Ok(cersei_agent::HistoryCompressionOutcome::Applied(projection)) => {
                self.apply_live_session_projection(&projection);
                self.state.set_status("The context has been compressed!");
            }
            Ok(cersei_agent::HistoryCompressionOutcome::NoCompletedHistory) => {
                self.state
                    .set_status("There is no completed history to compress");
            }
            Ok(cersei_agent::HistoryCompressionOutcome::TimeUnavailable) => {
                self.state
                    .set_status("Not enough execution time remains to compress context");
            }

            Ok(cersei_agent::HistoryCompressionOutcome::SessionChanged) => {
                self.state
                    .set_status("Session changed while compressing context");
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error compressing context: {error}"));
                self.state.set_status("Compression failed");
            }
        }
        self.start_next_follow_up_if_idle();
    }

    fn agent_input_for_current_mode(&self, prompt: SubmittedPrompt) -> cersei_agent::RunInput {
        let input = prompt.into_agent_input();
        let Some(plan) = self.state.plan.document() else {
            return input;
        };

        let artifact = cersei_agent::PlanArtifactRef::new(
            plan.slug.clone(),
            plan.path.clone(),
            plan.slug.clone(),
            plan.display_name(),
        );
        if self.state.plan.is_implementing() {
            input
                .with_task_intent(cersei_agent::TaskIntent::PlanImplement {
                    artifact,
                    context: cersei_agent::AcceptedPlanContext::CurrentSession,
                })
                .with_plan_markdown(plan.markdown.as_str())
        } else if self.state.is_plan_mode() {
            input
                .with_task_intent(cersei_agent::TaskIntent::PlanRefine { artifact })
                .with_plan_markdown(plan.markdown.as_str())
        } else {
            input
        }
    }

    fn handle_inline_command(&mut self, prompt: &str) -> bool {
        let trimmed = prompt.trim();
        let Some(command) = inline_command_id(trimmed) else {
            return false;
        };

        match command {
            CommandId::New => self.events.send(AppEvent::NewSession),
            CommandId::Sessions => self.open_sessions(),
            CommandId::Agents => self.open_agents(),
            CommandId::Tree => self.events.send(AppEvent::OpenTree),
            CommandId::Compress => {
                let arguments =
                    slash_command_tail_for_id(trimmed, CommandId::Compress).unwrap_or_default();
                if arguments.is_empty() {
                    self.queue_context_compression();
                } else {
                    self.state
                        .push_system("Usage: /compress (this command takes no arguments)");
                    self.state.set_status("Compression not queued");
                }
            }
            CommandId::Quit => self.events.send(AppEvent::Quit),
            CommandId::Init => {
                let focus = slash_command_tail_for_id(trimmed, CommandId::Init).unwrap_or_default();
                self.submit_init_prompt(focus);
            }
            CommandId::Memory => {
                let command =
                    slash_command_tail_for_id(trimmed, CommandId::Memory).unwrap_or_default();
                self.handle_memory_command(command);
            }
            CommandId::Mcp => {
                let command =
                    slash_command_tail_for_id(trimmed, CommandId::Mcp).unwrap_or_default();
                self.handle_mcp_command(command);
            }
            CommandId::Plan => {
                let plan_prompt =
                    slash_command_tail_for_id(trimmed, CommandId::Plan).unwrap_or_default();
                if plan_prompt.is_empty() {
                    self.toggle_plan_mode();
                } else {
                    self.set_input_mode(InputMode::Plan);
                    if !self.state.plan.review_is_pending() {
                        self.state.plan.begin_planning();
                    }
                    self.start_agent_prompt(SubmittedPrompt::new(
                        plan_prompt.to_string(),
                        Vec::new(),
                        Vec::new(),
                    ));
                }
            }
            CommandId::Effort => {
                let effort =
                    slash_command_tail_for_id(trimmed, CommandId::Effort).unwrap_or_default();
                self.handle_thinking_effort_command(effort);
            }
            CommandId::Model | CommandId::Settings | CommandId::Help => {
                return false;
            }
        }
        true
    }

    fn handle_mcp_command(&mut self, command: &str) {
        let command = match parse_mcp_command(command) {
            Ok(command) => command,
            Err(message) => {
                self.state.push_system(message);
                self.state.set_status("MCP command rejected");
                return;
            }
        };
        let request_id = self.next_background_request_id();
        let session_id = self.session_config.id.clone();
        self.pending_mcp_command = Some(super::PendingMcpCommand {
            request_id,
            session_id: session_id.clone(),
        });
        let mcp = self.mcp.clone();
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
        mut warnings: Vec<String>,
        result: Result<Vec<crate::mcp::McpServerStatus>, String>,
    ) {
        let current = self.pending_mcp_command.as_ref().is_some_and(|pending| {
            pending.request_id == request_id && pending.session_id == session_id
        });
        if !current || self.session_config.id != session_id {
            return;
        }
        self.pending_mcp_command = None;
        self.startup_splash
            .set_mcp_server_names(self.mcp.configured_names());
        if reload_catalog && let Some(subagent_warnings) = self.reconfigure_subagents() {
            warnings.extend(subagent_warnings);
        }
        match result {
            Ok(statuses) => {
                let mut message = format_mcp_statuses(&statuses);
                if !warnings.is_empty() {
                    let _ = write!(message, "\n\nWarnings:\n- {}", warnings.join("\n- "));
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
        self.set_thinking_effort(effort);
        let message = thinking_effort_command_message(requested, effort);
        self.state.push_system(message.clone());
        if !self.state.view.status.contains("save error") {
            self.state.set_status(message);
        }
    }

    fn next_thinking_effort_for_current_model(&self) -> ThinkingEffort {
        let current = self.session_config.thinking_effort;
        let Some(connection) = self.connected_provider.as_ref() else {
            return current.next();
        };
        current.next_for_model(
            connection.model_supports_thinking(),
            connection.resolved().model.thinking_level_map.as_ref(),
        )
    }

    fn clamp_thinking_effort_for_current_model(&self, effort: ThinkingEffort) -> ThinkingEffort {
        let Some(connection) = self.connected_provider.as_ref() else {
            return effort;
        };
        effort.clamp_for_model(
            connection.model_supports_thinking(),
            connection.resolved().model.thinking_level_map.as_ref(),
        )
    }

    fn handle_memory_command(&mut self, command: &str) {
        let command = command.trim();
        if command.is_empty() || command == "stats" {
            match self.mimir_memory.stats() {
                Ok(stats) => self.state.push_system(format!(
                    "Memory: {} long-term blocks · {} daily log blocks",
                    stats.long_term_blocks, stats.daily_blocks
                )),
                Err(error) => self
                    .state
                    .push_system(format!("Memory stats error: {error}")),
            }
            self.state.set_status("Memory stats");
            return;
        }

        let (verb, tail) = command
            .split_once(char::is_whitespace)
            .map_or((command, ""), |(verb, tail)| (verb, tail.trim()));
        match verb {
            "search" => self.memory_search_command(tail),
            _ => self
                .state
                .push_system("Usage: /memory [stats] | /memory search <query>"),
        }
    }

    fn memory_search_command(&mut self, query: &str) {
        if query.trim().is_empty() {
            self.state.push_system("Usage: /memory search <query>");
            return;
        }
        let project = cersei_memory::ProjectIdentity::for_cwd(&self.session_config.cwd);
        match self.mimir_memory.search(
            query,
            10,
            Some(&project),
            self.session_config.project_trusted,
        ) {
            Ok(hits) if hits.is_empty() => self.state.push_system("No matching memory found."),
            Ok(hits) => {
                let mut text = String::from("Memory retrieval diagnostics:");
                for hit in hits {
                    let _ = write!(text, "\n{}: {}", hit.title, hit.content);
                }
                self.state.push_system(text);
            }
            Err(error) => self
                .state
                .push_system(format!("Memory search error: {error}")),
        }
        self.state.set_status("Memory search");
    }

    pub(super) fn submit_init_prompt(&mut self, focus: &str) {
        if self.state.is_plan_mode() {
            self.toggle_plan_mode();
        } else if self.state.is_shell_mode() {
            self.set_input_mode(InputMode::Chat);
        }
        self.start_agent_input(init_run_input(focus));
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.state.request_redraw();
        self.sync_agent_mode();
        match mode {
            InputMode::Plan => {
                self.state.plan.begin_planning();
                self.state.set_status("Plan Mode");
            }
            InputMode::Chat | InputMode::Shell => {
                self.state.plan.finish_planning();
                self.state.set_status("Chat Mode");
            }
        }
    }

    pub(super) fn set_input_mode(&mut self, mode: InputMode) {
        self.state.set_input_mode(mode);
        self.sync_agent_mode();
        match mode {
            InputMode::Chat => self.state.set_status("Chat Mode"),
            InputMode::Plan => self.state.set_status("Plan Mode"),
            InputMode::Shell => self.state.set_status("Shell Mode"),
        }
    }

    pub(super) fn sync_agent_mode(&self) {
        self.session.set_mode(self.session_mode());
    }

    pub(super) fn session_mode(&self) -> cersei_agent::SessionMode {
        if self.state.is_plan_mode() {
            cersei_agent::SessionMode::Plan
        } else {
            cersei_agent::SessionMode::Build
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
                "- {}: {} · {}",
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

async fn persist_follow_up_status_with_store(
    memory: &cersei_memory::JsonlSessionStore,
    agent: Option<std::sync::Arc<cersei_agent::Agent>>,
    follow_up: &QueuedFollowUp,
    status: cersei_memory::PromptCommandStatus,
    parent: cersei_memory::SessionAppendParent,
) -> color_eyre::Result<()> {
    let command = follow_up
        .input()
        .prompt_command(follow_up.command_id().to_string(), status);
    if let Some(agent) = agent {
        agent.append_prompt_command(command).await?;
        return Ok(());
    }

    memory
        .append_entries(
            follow_up.session_id(),
            parent,
            &[cersei_memory::SessionAppendItem::PromptCommand(command)],
        )
        .await
        .map_err(color_eyre::Report::from)?;
    Ok(())
}

fn init_prompt_text(focus: &str) -> String {
    let focus = focus.trim();
    if focus.is_empty() {
        return INIT_PROMPT.trim_end().to_string();
    }
    format!("{}\n\n## User Focus\n{focus}", INIT_PROMPT.trim_end())
}

fn init_run_input(focus: &str) -> cersei_agent::RunInput {
    cersei_agent::RunInput::code_task(init_prompt_text(focus))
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
            "MCP servers\n- docs: failed · http · 3 tools · request timed out"
        );
        assert_eq!(format_mcp_statuses(&[]), "MCP: no servers configured");
    }
}
