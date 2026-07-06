use std::fmt::Write as _;

use crate::app::events::AppEvent;
use crate::commands::{CommandId, inline_command_id, slash_command_tail_for_id};
use crate::plan::PlanDocument;
use crate::state::{InputMode, PlanAction, PlanCompactionState, PlanControlFocus, SubmittedPrompt};

use crate::session::{QueuedFollowUp, QueuedFollowUpPersistence};

use super::{AgentTurnInterruption, App, session_flow::MEMORY_WORKER_HANDOFF_TIMEOUT};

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
        if self.pending_session_resume.is_some() {
            self.state.restore_prompt_text(prompt.text());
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
        if connection.model_supports_vision() {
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
        let input = self.agent_input_for_current_mode(prompt);
        self.start_agent_input(input);
    }

    pub(super) fn start_agent_input(&mut self, input: cersei_agent::RunInput) {
        self.start_agent_input_with_user_echo(input, true);
    }

    fn start_agent_input_with_user_echo(&mut self, input: cersei_agent::RunInput, echo_user: bool) {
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
            || self.session.is_streaming()
            || !self.session.has_agent()
        {
            return;
        }
        let Some(follow_up) = self.session.pop_next_ready_follow_up() else {
            return;
        };
        let echo_user = if follow_up.displayed() {
            !self.state.promote_optimistic_user(follow_up.command_id())
        } else {
            true
        };
        self.start_agent_input_with_user_echo(follow_up.into_input(), echo_user);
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
    pub(super) fn start_context_compaction_with_custom_instructions(
        &mut self,
        custom_instructions: Option<String>,
    ) {
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }

        let instructions = self.context_compaction_instructions(custom_instructions);
        if let Err(error) = self.session.compact_context_with_instructions(instructions) {
            self.state.fail_stream(error.to_string());
            return;
        }

        self.state.begin_context_compaction();
    }

    fn context_compaction_instructions(
        &self,
        custom_instructions: Option<String>,
    ) -> Option<String> {
        let custom_instructions = custom_instructions
            .map(|instructions| instructions.trim().to_string())
            .filter(|instructions| !instructions.is_empty());
        match (self.compaction_plan_mode_context(), custom_instructions) {
            (Some(plan_context), Some(custom_instructions)) => Some(format!(
                "{plan_context}\n\n[USER_COMPACTION_INSTRUCTIONS]\n{custom_instructions}"
            )),
            (Some(plan_context), None) => Some(plan_context),
            (None, Some(custom_instructions)) => Some(custom_instructions),
            (None, None) => None,
        }
    }

    pub(super) fn compaction_plan_mode_context(&self) -> Option<String> {
        let plan = self.compaction_plan_document();
        let mut context = String::from(
            "[CURRENT_PLAN_MODE_STATE]\n- This is state metadata for compaction, not a user request.\n",
        );
        match self.state.plan.workflow().compaction_state(plan.as_ref()) {
            PlanCompactionState::ReviewPending { chooser, .. } => {
                let selected_action = plan_action_label(chooser.selected_action());
                let focus = match self.state.plan.control_focus() {
                    PlanControlFocus::Actions => {
                        "action list; Enter activates the highlighted action"
                    }
                    PlanControlFocus::Prompt => {
                        "refinement prompt; non-empty Enter submits plan feedback, empty Enter activates the highlighted action"
                    }
                };
                context.push_str("- State: submitted plan pending user review.\n");
                context.push_str("- The user has not accepted this plan for implementation.\n");
                writeln!(
                    &mut context,
                    "- Highlighted action: {selected_action} (UI selection only; not activated by compaction)."
                )
                .expect("writing to String should not fail");
                writeln!(&mut context, "- Current focus: {focus}.")
                    .expect("writing to String should not fail");
            }
            PlanCompactionState::Accepted { document, .. } => {
                let plan = document?;
                context.push_str(
                    "- State: accepted plan file is present, but no plan implementation stream is active.\n",
                );
                writeln!(&mut context, "- Plan name: {}", plan.display_name())
                    .expect("writing to String should not fail");
                writeln!(
                    &mut context,
                    "- Plan artifact path: {}",
                    plan.path.display()
                )
                .expect("writing to String should not fail");
                context.push_str(
                    "- Plan body omitted because this is not an active plan review or accepted implementation.\n",
                );
                return Some(context);
            }

            PlanCompactionState::Implementing { document } => {
                context
                    .push_str("- State: plan implementation has started after user acceptance.\n");
                if document.is_none() {
                    context.push_str(
                        "- Accepted plan file was not available for compaction context.\n",
                    );
                }
            }
            PlanCompactionState::Drafting => {
                context.push_str(
                    "- State: plan mode is still drafting; no plan action has been accepted.\n",
                );
            }
            PlanCompactionState::SubmitPending => {
                context.push_str(
                    "- State: plan submission is in progress; no plan action has been accepted.\n",
                );
            }
            PlanCompactionState::Idle { document } => {
                let plan = document?;
                context.push_str(
                    "- State: saved plan is present, but plan mode is idle and chat is active.\n",
                );
                context.push_str("- The user has not accepted this plan for implementation.\n");
                writeln!(&mut context, "- Plan name: {}", plan.display_name())
                    .expect("writing to String should not fail");
                writeln!(
                    &mut context,
                    "- Plan artifact path: {}",
                    plan.path.display()
                )
                .expect("writing to String should not fail");
                context.push_str(
                    "- Plan body omitted because this is not an active plan review or accepted implementation.\n",
                );
                return Some(context);
            }
        }
        if let Some(plan) = plan {
            context.push_str(
                "- Plan routing: implementation follow-ups attach the full accepted plan; refinement feedback attaches the current plan.\n",
            );
            writeln!(&mut context, "- Plan name: {}", plan.display_name())
                .expect("writing to String should not fail");
            writeln!(
                &mut context,
                "- Plan artifact path: {}",
                plan.path.display()
            )
            .expect("writing to String should not fail");
            context.push_str("\n[CURRENT_SESSION_PLAN]\n");
            context.push_str(&plan.markdown);
        }
        Some(context)
    }

    fn compaction_plan_document(&self) -> Option<PlanDocument> {
        if let Some(plan) = self.state.plan.document() {
            return Some(plan.clone());
        }

        None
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
            CommandId::Tree => self.events.send(AppEvent::OpenTree),
            CommandId::Compact => {
                let instructions =
                    slash_command_tail_for_id(trimmed, CommandId::Compact).unwrap_or_default();
                self.start_context_compaction_with_custom_instructions(non_empty_tail(
                    instructions,
                ));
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
            CommandId::Plan => {
                let plan_prompt =
                    slash_command_tail_for_id(trimmed, CommandId::Plan).unwrap_or_default();
                if plan_prompt.is_empty() {
                    self.toggle_plan_mode();
                } else {
                    self.set_input_mode(InputMode::Plan);
                    self.state.plan.begin_planning();
                    self.start_agent_prompt(SubmittedPrompt::new(
                        plan_prompt.to_string(),
                        Vec::new(),
                        Vec::new(),
                    ));
                }
            }
            CommandId::Effort => self.cycle_thinking_effort_from_command(),
            CommandId::Model | CommandId::Settings | CommandId::Help => {
                return false;
            }
        }
        true
    }

    fn cycle_thinking_effort_from_command(&mut self) {
        let mut model = self.session_config.model.clone();
        model.thinking_effort = model.thinking_effort.next();
        let effort = model.thinking_effort.as_str().to_string();
        self.set_model_settings(model);
        let message = format!("Thinking effort switched to {effort}");
        self.state.push_system(message.clone());
        if !self.state.view.status.contains("save error") {
            self.state.set_status(message);
        }
    }

    fn handle_memory_command(&mut self, command: &str) {
        let command = command.trim();
        if command.is_empty() || command == "stats" {
            match self.mimir_memory.stats() {
                Ok(stats) => self.state.push_system(format!(
                    "Memory: {} long-term blocks · {} daily summaries · {} open scratchpad items · {} tombstones · {} pending summaries",
                    stats.long_term_blocks,
                    stats.daily_blocks,
                    stats.scratchpad_items,
                    stats.tombstones,
                    stats.pending_jobs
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
            "remember" => self.remember_memory_command(tail),
            "forget" => self.forget_memory_command(tail),
            "summarize" => self.summarize_memory_command(),
            _ => self.state.push_system(
                "Usage: /memory [stats] | /memory search <query> | /memory remember [project] <text> | /memory forget <key-or-id> | /memory summarize",
            ),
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

    fn remember_memory_command(&mut self, tail: &str) {
        let (scope, value) = tail
            .strip_prefix("project ")
            .map_or((cersei_memory::MemoryScope::Global, tail.trim()), |value| {
                (cersei_memory::MemoryScope::Project, value.trim())
            });
        if value.is_empty() {
            self.state
                .push_system("Usage: /memory remember [project] <text>");
            return;
        }
        let project = (scope == cersei_memory::MemoryScope::Project)
            .then(|| cersei_memory::ProjectIdentity::for_cwd(&self.session_config.cwd));
        let key = format!(
            "user.note.{}",
            chrono::Utc::now().timestamp_millis().unsigned_abs()
        );
        match self
            .mimir_memory
            .write_memory(cersei_memory::MemoryWriteRequest::user(
                key,
                value,
                scope,
                project,
                Some(self.session_config.id.clone()),
            )) {
            Ok(cersei_memory::MemoryWriteOutcome::Created { .. }) => {
                self.state.push_system("Memory saved for future sessions.");
                self.state.set_status("Memory saved");
            }
            Ok(cersei_memory::MemoryWriteOutcome::Rejected { reason }) => {
                self.state
                    .push_system(format!("Memory not saved: {reason}"));
                self.state.set_status("Memory rejected");
            }
            Err(error) => {
                self.state
                    .push_system(format!("Memory save error: {error}"));
                self.state.set_status("Memory error");
            }
        }
    }

    fn forget_memory_command(&mut self, target: &str) {
        if target.trim().is_empty() {
            self.state.push_system("Usage: /memory forget <key-or-id>");
            return;
        }
        match self.mimir_memory.forget(cersei_memory::ForgetMemory {
            target: target.trim().to_string(),
            scope: None,
            project: None,
            reason: Some("user command".to_string()),
            authoring_session_id: Some(self.session_config.id.clone()),
        }) {
            Ok(count) => {
                self.state.push_system(format!(
                    "Memory forget recorded ({count} matching Markdown blocks)."
                ));
                self.state.set_status("Memory forgotten");
            }
            Err(error) => {
                self.state
                    .push_system(format!("Memory forget error: {error}"));
                self.state.set_status("Memory error");
            }
        }
    }

    fn summarize_memory_command(&mut self) {
        let Some(agent) = self.session.agent() else {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        };
        let Some((provider_id, model)) = self.connected_provider.as_ref().map(|connection| {
            (
                connection.provider_id().to_string(),
                connection.model().to_string(),
            )
        }) else {
            self.state
                .push_system("No model connection is available for memory summary.");
            self.state.set_status("Memory summary skipped");
            return;
        };

        let request_id = self.next_background_request_id();
        let session_id = self.session_config.id.clone();
        let cwd = self.session_config.cwd.clone();
        let project_trusted = self.session_config.project_trusted;
        let sender = self.events.sender();
        self.state.set_status("Memory summary saving...");
        tokio::spawn(async move {
            let result = async {
                let record = cersei_agent::session_memory::enqueue_summary(
                    &agent,
                    cersei_memory::SummarySource::Manual,
                    2,
                )
                .await?;
                if record.job_id.is_empty() {
                    return Ok::<_, cersei_types::CerseiError>(record);
                }
                let args = crate::headless::MemoryWorkerArgs {
                    session_id: session_id.clone(),
                    cwd,
                    project_trusted,
                    job_id: record.job_id.clone(),
                    ack_file: crate::headless::memory_worker_ack_file(&session_id, request_id),
                    provider_id,
                    model,
                };
                crate::headless::spawn_memory_worker(&args, MEMORY_WORKER_HANDOFF_TIMEOUT)
                    .await
                    .map_err(|error| cersei_types::CerseiError::Config(error.to_string()))?;
                Ok(record)
            }
            .await
            .map(|record| match record.status.as_str() {
                "pending" => "Memory summary handed off.".to_string(),
                "skipped_low_activity" => {
                    "Memory summary skipped: fewer than 2 new user messages since the last high-water.".to_string()
                }
                "skipped_untrusted" => {
                    "Memory summary skipped because this project is untrusted. Use /memory remember for explicit writes.".to_string()
                }
                status => format!("Memory summary skipped: {status}."),
            })
            .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::MemorySummaryDrained {
                    request_id,
                    session_id,
                    result,
                },
            ));
        });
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

fn non_empty_tail(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

const fn plan_action_label(action: PlanAction) -> &'static str {
    match action {
        PlanAction::Implement => "Implement",
        PlanAction::SaveAndStop => "Save and Stop",
        PlanAction::ViewPlan => "View Plan",
    }
}

#[cfg(test)]
mod tests {
    use super::init_prompt_text;

    #[test]
    fn init_prompt_adds_trimmed_focus_to_project_guidelines() {
        let prompt = init_prompt_text("  api docs  ");

        assert!(prompt.starts_with("## [INIT] Project Guidelines"));
        assert!(prompt.ends_with("## User Focus\napi docs"));
    }
}
