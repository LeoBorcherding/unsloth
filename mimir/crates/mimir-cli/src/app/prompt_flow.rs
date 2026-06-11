use crate::plan::slug_for_prompt;
use crate::state::PromptMode;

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
        if self.state.is_plan_mode() && self.current_plan_slug.is_none() {
            self.current_plan_slug = Some(slug_for_prompt(&prompt));
        }
        self.structured_plan_submitted_this_turn = false;

        self.state.push_user(&prompt);
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /login.");
            self.state.set_status("No agent attached");
            return;
        }

        self.state.begin_stream();
        if let Err(error) = self.session.start(input) {
            self.state.fail_stream(error.to_string());
        }
    }

    fn agent_input_for_current_mode(&self, prompt: &str) -> cersei::RunInput {
        let input = cersei::RunInput::new(prompt);
        let Some(plan) = self.state.plan.document.as_ref() else {
            return input;
        };
        if !self.state.is_plan_mode() {
            return input;
        }

        input.with_transient_guidance(format!(
            concat!(
                "[system] The visible user turn is feedback on the current saved plan. ",
                "Revise the plan in place: preserve valid decisions, apply the feedback, ",
                "and call SubmitPlan with one complete replacement plan.\n\n",
                "Current saved plan:\n{plan}"
            ),
            plan = plan.markdown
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
            self.set_prompt_mode(PromptMode::Plan);
            self.current_plan_slug = Some(slug_for_prompt(plan_prompt));
            self.start_agent_prompt(plan_prompt);
        }
        true
    }

    pub(super) fn toggle_plan_mode(&mut self) {
        let mode = self.state.toggle_plan_mode();
        self.state.plan.close_view();
        self.sync_agent_mode();
        match mode {
            PromptMode::Plan => self.state.set_status("Plan Mode"),
            PromptMode::Chat | PromptMode::Bash => {
                self.state.plan.close_actions();
                self.state.set_status("Chat Mode");
            }
        }
    }

    pub(super) fn set_prompt_mode(&mut self, mode: PromptMode) {
        self.state.set_prompt_mode(mode);
        self.sync_agent_mode();
        match mode {
            PromptMode::Chat => self.state.set_status("Chat Mode"),
            PromptMode::Plan => self.state.set_status("Plan Mode"),
            PromptMode::Bash => self.state.set_status("Bash Mode"),
        }
    }

    pub(super) fn sync_agent_mode(&self) {
        let mode = if self.state.is_plan_mode() {
            cersei::SessionMode::Plan
        } else {
            cersei::SessionMode::Default
        };
        self.session.set_mode(mode);
    }
}
