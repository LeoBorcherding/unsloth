use std::fmt::Write as _;

use crate::app::events::AppEvent;
use crate::commands::slash_command_tail;
use crate::plan::{PlanDocument, PlanStatus};
use crate::state::{InputMode, PlanAction, PlanControlFocus, PlanProtocolState, SubmittedPrompt};

use super::App;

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
        if self.handle_inline_command(prompt.text()) {
            return;
        }
        if self.handle_plan_review_approval(prompt.text()) {
            return;
        }

        self.start_agent_prompt(prompt);
    }

    pub(super) fn start_agent_prompt(&mut self, prompt: SubmittedPrompt) {
        let input = self.agent_input_for_current_mode(prompt);
        self.start_agent_input(input);
    }

    pub(super) fn start_agent_input(&mut self, input: cersei_agent::RunInput) {
        let prompt = input.visible_text().to_string();
        self.state.push_user(&prompt);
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

        if self.state.is_plan_mode() {
            self.state.plan.mark_submit_pending();
        }
        self.state.begin_stream();
    }

    pub(super) fn start_context_compaction(&mut self) {
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }

        if let Err(error) = self
            .session
            .compact_context_with_instructions(self.compaction_plan_mode_context())
        {
            self.state.fail_stream(error.to_string());
            return;
        }

        self.state.begin_context_compaction();
    }

    pub(super) fn compaction_plan_mode_context(&self) -> Option<String> {
        let plan = self.compaction_plan_document();
        let mut context = String::from("[CURRENT_PLAN_MODE_STATE]\n");
        match self.state.plan.protocol_state() {
            PlanProtocolState::ReviewPending { chooser } => {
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
            PlanProtocolState::Accepted { action } => {
                let action = plan_action_label(*action);
                writeln!(
                    &mut context,
                    "- State: user accepted the `{action}` plan action before compaction."
                )
                .expect("writing to String should not fail");
            }
            PlanProtocolState::Implementing => {
                context
                    .push_str("- State: plan implementation has started after user acceptance.\n");
                if plan.is_none() {
                    context.push_str(
                        "- Accepted plan file was not available for compaction context.\n",
                    );
                }
            }
            PlanProtocolState::Planning => {
                context.push_str(
                    "- State: plan mode is still drafting; no plan action has been accepted.\n",
                );
            }
            PlanProtocolState::SubmitPending => {
                context.push_str(
                    "- State: plan submission is in progress; no plan action has been accepted.\n",
                );
            }
            PlanProtocolState::Idle => {
                let plan = plan?;
                if plan.status == PlanStatus::Accepted {
                    context.push_str(
                        "- State: accepted plan file is present, but no plan implementation stream is active.\n",
                    );
                } else {
                    context.push_str(
                        "- State: saved plan is present, but plan mode is idle and chat is active.\n",
                    );
                    context.push_str("- The user has not accepted this plan for implementation.\n");
                }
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
                "- Future behavior: choosing Implement must attach the full plan via accepted-plan run intent; refinement feedback must attach the full plan via refinement run intent.\n",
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

        if matches!(
            self.state.plan.protocol_state(),
            PlanProtocolState::Implementing
        ) {
            return self
                .plan_store
                .latest_accepted_for_session(&self.session_config.id)
                .ok()
                .flatten();
        }

        None
    }

    fn agent_input_for_current_mode(&self, prompt: SubmittedPrompt) -> cersei_agent::RunInput {
        let input = prompt.into_agent_input();
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        if !self.state.is_plan_mode() {
            return input;
        }

        input.with_plan_intent(cersei_agent::PlanRunIntent::refinement_artifact(
            plan.markdown.as_str(),
            plan.path.clone(),
            Some(plan.display_name()),
        ))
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
        if trimmed == "/compact" {
            self.start_context_compaction();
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
        } else if self.state.is_bash_mode() {
            self.set_input_mode(InputMode::Chat);
        }
        self.start_agent_prompt(SubmittedPrompt::new(
            init_prompt_text(focus),
            Vec::new(),
            Vec::new(),
        ));
    }

    fn handle_plan_review_approval(&mut self, prompt: &str) -> bool {
        if !self.state.is_plan_mode() || !self.state.plan.has_document() {
            return false;
        }
        if !is_plan_approval_prompt(prompt) {
            return false;
        }

        self.implement_current_plan();
        true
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
            InputMode::Chat | InputMode::Bash => {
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
            InputMode::Bash => self.state.set_status("Bash Mode"),
        }
    }

    pub(super) fn sync_agent_mode(&self) {
        self.session.set_mode(self.session_mode());
    }

    fn session_mode(&self) -> cersei_agent::SessionMode {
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

const fn plan_action_label(action: PlanAction) -> &'static str {
    match action {
        PlanAction::Implement => "Implement",
        PlanAction::SaveAndStop => "Save and Stop",
        PlanAction::ViewPlan => "View Plan",
    }
}

fn is_plan_approval_prompt(prompt: &str) -> bool {
    if prompt.contains('?') {
        return false;
    }

    let normalized = normalize_plan_review_prompt(prompt);
    if contains_plan_refinement_marker(&normalized) {
        return false;
    }

    matches!(
        normalized.as_str(),
        "approve"
            | "approved"
            | "yes"
            | "yes please"
            | "ok"
            | "okay"
            | "sure"
            | "sure go ahead"
            | "go ahead"
            | "go for it"
            | "do it"
            | "do that"
            | "implement"
            | "implement it"
            | "proceed"
            | "looks good"
            | "looks good proceed"
            | "sounds good"
            | "lgtm"
            | "that works"
            | "works for me"
            | "ship it"
            | "👍"
            | "✅"
    )
}

fn normalize_plan_review_prompt(prompt: &str) -> String {
    prompt
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_punctuation() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn contains_plan_refinement_marker(normalized: &str) -> bool {
    normalized.contains("can you")
        || normalized.contains("what about")
        || normalized.split_whitespace().any(|word| {
            matches!(
                word,
                "but" | "except" | "however" | "change" | "add" | "remove"
            )
        })
}

#[cfg(test)]
mod tests {
    use super::{init_prompt_text, is_plan_approval_prompt};

    #[test]
    fn approval_prompt_requires_explicit_approval() {
        assert!(is_plan_approval_prompt("go ahead"));
        assert!(is_plan_approval_prompt("Looks good."));
        assert!(is_plan_approval_prompt("implement it"));
        assert!(is_plan_approval_prompt("sure"));
        assert!(is_plan_approval_prompt("sure, go ahead"));
        assert!(is_plan_approval_prompt("yes please"));
        assert!(is_plan_approval_prompt("sounds good"));
        assert!(is_plan_approval_prompt("LGTM"));
        assert!(is_plan_approval_prompt("go for it"));
        assert!(is_plan_approval_prompt("do that"));
        assert!(is_plan_approval_prompt("that works"));
        assert!(is_plan_approval_prompt("works for me"));
        assert!(is_plan_approval_prompt("👍"));
        assert!(is_plan_approval_prompt("✅"));

        assert!(!is_plan_approval_prompt("looks good, but add tests"));
        assert!(!is_plan_approval_prompt("yes except skip docs"));
        assert!(!is_plan_approval_prompt("sounds good however change tests"));
        assert!(!is_plan_approval_prompt("can you explain the plan?"));
        assert!(!is_plan_approval_prompt("what about the API?"));
        assert!(!is_plan_approval_prompt("go ahead?"));
        assert!(!is_plan_approval_prompt("remove the migration step"));
        assert!(!is_plan_approval_prompt("not yet"));
    }

    #[test]
    fn init_prompt_adds_focus_without_sidecar_terms() {
        let prompt = init_prompt_text("api docs");

        assert!(prompt.contains("## [INIT] Project Guidelines"));
        assert!(prompt.contains("## User Focus\napi docs"));
        assert!(!prompt.contains(".mimir"));
        assert!(!prompt.contains("playbook"));
        assert!(!prompt.contains("@include"));
        assert!(!prompt.to_ascii_lowercase().contains("global"));
    }

    #[test]
    fn init_prompt_classifies_as_code() {
        let result = cersei_agent::turn_mode::heuristics::classify(
            cersei_agent::SessionMode::Build,
            &init_prompt_text(""),
        );

        assert_eq!(
            result.classification.mode,
            cersei_agent::turn_mode::TurnMode::Build(cersei_agent::turn_mode::BuildSubmode::Code)
        );
        assert_eq!(
            result.confidence,
            cersei_agent::turn_mode::heuristics::HeuristicConfidence::Deterministic
        );
    }
}
