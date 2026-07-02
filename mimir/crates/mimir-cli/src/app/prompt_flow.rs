use std::fmt::Write as _;

use crate::app::events::AppEvent;
use crate::commands::slash_command_tail;
use crate::plan::PlanDocument;
use crate::state::{InputMode, PlanAction, PlanCompactionState, PlanControlFocus, SubmittedPrompt};

use crate::session::{QueuedFollowUp, QueuedFollowUpPersistence};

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
        if self.pending_session_resume.is_some() {
            self.state.restore_prompt_text(prompt.text());
            self.state.set_status("Resuming session...");
            return;
        }
        if self.handle_inline_command(prompt.text()) {
            return;
        }

        self.start_agent_prompt(prompt);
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
        let command_id = format!("prompt-{}", self.next_background_request_id());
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
            self.session_config.id.clone(),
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
            let result = agent
                .append_prompt_command(command)
                .await
                .map(|_| ())
                .map_err(|error| error.to_string());
            let _ = sender.send(crate::app::events::Event::App(
                AppEvent::FollowUpPromptPersisted { command_id, result },
            ));
        });
    }

    pub(super) async fn handle_follow_up_prompt_persisted(
        &mut self,
        command_id: &str,
        result: Result<(), String>,
    ) {
        match result {
            Ok(()) => match self.session.mark_follow_up_persisted(command_id) {
                Some(QueuedFollowUpPersistence::Queued) => {
                    self.state.set_status("Follow-up queued");
                    if !self.state.view.is_streaming
                        && !self.session.is_streaming()
                        && self.pending_agent_rebuild.is_none()
                    {
                        self.start_next_follow_up_if_idle();
                    }
                }
                Some(QueuedFollowUpPersistence::CancelAfterPersist(follow_up)) => {
                    if let Err(error) = self
                        .persist_follow_up_status(
                            follow_up.as_ref(),
                            cersei_memory::PromptCommandStatus::Cancelled,
                        )
                        .await
                    {
                        self.state
                            .push_system(format!("Error cancelling follow-up prompt: {error}"));
                        self.state.set_status("Follow-up cancel not saved");
                    }
                }
                None => {}
            },
            Err(error) => {
                if self.session.remove_follow_up(command_id).is_some() {
                    self.state.discard_optimistic_user(command_id);
                }
                self.state
                    .push_system(format!("Error saving follow-up prompt: {error}"));
                self.state.set_status("Follow-up not saved");
            }
        }
    }

    pub(super) async fn cancel_pending_follow_ups(&mut self) {
        let queued = self.session.drain_follow_ups_for_cancel();
        for follow_up in queued {
            if follow_up.displayed() {
                self.state.discard_optimistic_user(follow_up.command_id());
            }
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
        let command_id = follow_up.command_id().to_string();
        let command = follow_up.input().prompt_command(command_id, status);
        if self.session_config.id == follow_up.session_id() && self.session.has_agent() {
            self.session.append_prompt_command(command).await?;
        } else {
            self.memory
                .append_entries(
                    follow_up.session_id(),
                    cersei_memory::SessionAppendParent::Active,
                    &[cersei_memory::SessionAppendItem::PromptCommand(command)],
                )
                .await
                .map_err(color_eyre::Report::from)?;
        }
        Ok(())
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
        let mut context = String::from("[CURRENT_PLAN_MODE_STATE]\n");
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
        let visible_text = input.visible_text().to_string();
        let references = input.references().to_vec();
        let skills = input.skills().to_vec();

        let artifact = cersei_agent::PlanArtifactRef::new(
            plan.slug.clone(),
            plan.path.clone(),
            plan.slug.clone(),
            plan.display_name(),
        );
        let input = if self.state.plan.is_implementing() {
            cersei_agent::RunInput::plan_implementation_artifact(
                visible_text,
                plan.markdown.as_str(),
                cersei_agent::AcceptedPlanContext::CurrentSession,
                artifact,
            )
        } else if self.state.is_plan_mode() {
            cersei_agent::RunInput::plan_refinement_artifact(
                visible_text,
                plan.markdown.as_str(),
                artifact,
            )
        } else {
            return input;
        };
        input.with_references(references).with_skills(skills)
    }

    fn handle_inline_command(&mut self, prompt: &str) -> bool {
        let trimmed = prompt.trim();
        if trimmed == "/new" {
            self.events.send(AppEvent::NewSession);
            return true;
        }
        if trimmed == "/tree" {
            self.events.send(AppEvent::OpenTree);
            return true;
        }
        if let Some(instructions) = slash_command_tail(trimmed, "/compact") {
            self.start_context_compaction_with_custom_instructions(non_empty_tail(instructions));
            return true;
        }
        if trimmed == "/quit" {
            self.state.quit();
            return true;
        }

        if let Some(focus) = slash_command_tail(trimmed, "/init") {
            self.submit_init_prompt(focus);
            return true;
        }

        let Some(plan_prompt) = slash_command_tail(trimmed, "/plan") else {
            return false;
        };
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
        true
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
