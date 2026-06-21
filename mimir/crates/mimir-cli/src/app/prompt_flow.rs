use crate::state::{InputMode, SubmittedPrompt};

use super::App;

impl App {
    pub(super) fn submit_prompt(&mut self, prompt: SubmittedPrompt) {
        if self.handle_inline_command(prompt.text()) {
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

        input.with_plan_intent(cersei::PlanRunIntent::refinement(plan.markdown.as_str()))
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
