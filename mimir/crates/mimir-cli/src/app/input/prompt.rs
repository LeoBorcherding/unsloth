use crate::state::{InputMode, prompt::TextEdit};

use super::super::App;
use super::super::events::AppEvent;
use super::super::ui_action::UiAction;

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "prompt actions can run user bash while owning TUI state"
    )]
    pub(super) async fn handle_prompt_action(&mut self, action: UiAction) {
        match action {
            UiAction::OpenCommandMenu
                if !self.state.view.is_streaming && self.state.input_is_empty() =>
            {
                self.disarm_quit();
                self.open_command_menu();
            }
            UiAction::EnterBashMode
                if !self.state.view.is_streaming
                    && self.state.input_is_empty()
                    && !self.state.is_bash_mode() =>
            {
                self.disarm_quit();
                self.state.enter_bash_mode();
                self.state.set_status("Bash Mode");
            }
            UiAction::Back | UiAction::Interrupt if self.state.view.is_streaming => {
                self.disarm_quit();
                self.events.send(AppEvent::Cancel);
            }
            UiAction::Interrupt if self.state.input_is_empty() => {
                self.arm_quit();
            }
            UiAction::Interrupt | UiAction::ClearInput => {
                self.disarm_quit();
                self.state.clear_input();
            }
            UiAction::OpenLatestTranscript => {
                self.disarm_quit();
                self.state.open_latest_assistant_transcript();
                self.state.scroll_to_bottom();
            }
            UiAction::InsertNewline if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.insert_prompt_newline();
            }
            UiAction::Submit if !self.state.view.is_streaming => {
                self.submit_current_input().await;
            }
            UiAction::Previous
                if !self.state.view.is_streaming && self.state.can_browse_input_history() =>
            {
                self.disarm_quit();
                self.state.history_previous();
            }
            UiAction::Next
                if !self.state.view.is_streaming && self.state.is_browsing_input_history() =>
            {
                self.disarm_quit();
                self.state.history_next();
            }
            UiAction::Previous if self.state.view.is_streaming || self.state.input_is_empty() => {
                self.disarm_quit();
                self.state.scroll_up(1);
            }
            UiAction::Next if self.state.view.is_streaming || self.state.input_is_empty() => {
                self.disarm_quit();
                self.state.scroll_down(1);
            }
            UiAction::PageUp => {
                self.disarm_quit();
                self.state.scroll_up(10);
            }
            UiAction::PageDown => {
                self.disarm_quit();
                self.state.scroll_down(10);
            }
            UiAction::Home => {
                self.disarm_quit();
                self.state.scroll_to_top();
            }
            UiAction::End => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
            }
            UiAction::BackTab if !self.state.view.is_streaming => {
                self.handle_prompt_backtab();
            }
            UiAction::OpenCommandMenu if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.apply_prompt_edit(TextEdit::plain_char('/'));
            }
            UiAction::EnterBashMode if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.apply_prompt_edit(TextEdit::plain_char('!'));
            }
            UiAction::EditText(edit) if !self.state.view.is_streaming => {
                self.disarm_quit();
                self.state.apply_prompt_edit(edit);
            }
            UiAction::Back if !self.state.view.is_streaming => {
                self.disarm_quit();
            }
            _ => {}
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "submitting input can run user bash while owning TUI state"
    )]
    async fn submit_current_input(&mut self) {
        self.disarm_quit();
        if let Some(prompt) = self.state.submit_input() {
            if self.state.is_bash_mode() {
                self.run_user_bash(&prompt).await;
            } else {
                self.events.send(AppEvent::SubmitInput(prompt));
            }
        } else if self.state.is_bash_mode() {
            self.run_user_bash("").await;
        }
    }

    fn handle_prompt_backtab(&mut self) {
        if !self.state.view.is_streaming {
            self.disarm_quit();
            if self.state.is_bash_mode() {
                self.set_input_mode(InputMode::Chat);
                self.state.clear_input();
            } else {
                self.toggle_plan_mode();
            }
        }
    }
}
