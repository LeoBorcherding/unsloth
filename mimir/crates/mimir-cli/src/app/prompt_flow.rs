use crate::state::{InputMode, SubmittedPrompt};

use super::App;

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

    pub(super) fn start_agent_input(&mut self, input: cersei::RunInput) {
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

    fn agent_input_for_current_mode(&self, prompt: SubmittedPrompt) -> cersei::RunInput {
        let input = prompt.into_agent_input();
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        if !self.state.is_plan_mode() {
            return input;
        }

        input.with_plan_intent(cersei::PlanRunIntent::refinement_artifact(
            plan.markdown.as_str(),
            plan.path.clone(),
            Some(plan.display_name()),
        ))
    }

    fn handle_inline_command(&mut self, prompt: &str) -> bool {
        let trimmed = prompt.trim();
        let Some(rest) = trimmed.strip_prefix("/plan") else {
            return false;
        };
        if !rest.is_empty() && !rest.chars().next().is_some_and(char::is_whitespace) {
            return false;
        }

        let plan_prompt = rest.trim();
        if plan_prompt.is_empty() {
            self.toggle_plan_mode();
        } else {
            self.set_input_mode(InputMode::Plan);
            self.state.plan.begin_planning();
            self.start_agent_prompt(SubmittedPrompt::new(plan_prompt.to_string(), Vec::new()));
        }
        true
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

    fn session_mode(&self) -> cersei::SessionMode {
        if self.state.is_plan_mode() {
            cersei::SessionMode::Plan
        } else {
            cersei::SessionMode::Build
        }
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
    use super::is_plan_approval_prompt;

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
}
