use crate::plan::slug_for_prompt;
use crate::state::InputMode;

use super::App;

impl App {
    pub(super) fn submit_prompt(&mut self, prompt: &str) {
        if self.handle_inline_command(prompt) {
            return;
        }

        self.start_agent_prompt(prompt);
    }

    pub(super) fn start_agent_prompt(&mut self, prompt: &str) {
        let input = self.agent_input_for_current_mode(prompt);
        self.start_agent_input(input);
    }

    pub(super) fn start_agent_input(&mut self, input: cersei::RunInput) {
        let prompt = input.visible_text().to_string();
        self.state.push_user(&prompt);
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /login.");
            self.state.set_status("No agent attached");
            return;
        }

        if let Err(error) = self.session.start(input) {
            self.state.fail_stream(error.to_string());
            return;
        }

        if self.state.is_plan_mode() {
            if self.state.plan.artifact_slug().is_none() {
                self.state
                    .plan
                    .track_artifact(slug_for_prompt(&prompt), None);
            }
            self.state.plan.mark_submit_pending();
        }
        self.state.begin_stream();
    }

    fn agent_input_for_current_mode(&self, prompt: &str) -> cersei::RunInput {
        let input = cersei::RunInput::new(prompt);
        let Some(plan) = self.state.plan.document() else {
            return input;
        };
        if !self.state.is_plan_mode() {
            return input;
        }

        cersei::RunInput::plan_refinement(prompt, plan.markdown.as_str())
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
            self.state
                .plan
                .track_artifact(slug_for_prompt(plan_prompt), None);
            self.start_agent_prompt(plan_prompt);
        }
        true
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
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
        let mode = if self.state.is_plan_mode() {
            cersei::SessionMode::Plan
        } else {
            cersei::SessionMode::Build
        };
        self.session.set_mode(mode);
    }
}
