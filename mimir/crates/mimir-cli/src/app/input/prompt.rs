use crate::state::{AppState, InputMode, prompt::TextEdit};

use super::super::App;
use super::super::events::AppEvent;
use super::super::ui_action::UiAction;

impl App {
    #[expect(
        clippy::future_not_send,
        reason = "prompt actions can run user bash while owning TUI state"
    )]
    pub(super) async fn handle_prompt_action(&mut self, action: UiAction) {
        let effect = prompt_effect(DispatchState::from_app_state(&self.state), action);
        self.apply_prompt_effect(effect).await;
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

    #[expect(
        clippy::future_not_send,
        reason = "prompt effects can submit user bash while owning TUI state"
    )]
    async fn apply_prompt_effect(&mut self, effect: Effect) {
        match effect {
            Effect::Ignore => {}
            Effect::DisarmQuit => self.disarm_quit(),
            Effect::OpenCommandMenu => {
                self.disarm_quit();
                self.open_command_menu();
            }
            Effect::EnterBashMode => {
                self.disarm_quit();
                self.state.enter_bash_mode();
                self.state.set_status("Bash Mode");
            }
            Effect::CancelStream => {
                self.disarm_quit();
                self.events.send(AppEvent::Cancel);
            }
            Effect::ArmQuit => self.arm_quit(),
            Effect::ClearInput => {
                self.disarm_quit();
                self.state.clear_input();
            }
            Effect::OpenLatestTranscript => {
                self.disarm_quit();
                self.state.open_latest_assistant_transcript();
                self.state.scroll_to_bottom();
            }
            Effect::InsertNewline => {
                self.disarm_quit();
                self.state.insert_prompt_newline();
            }
            Effect::Submit => self.submit_current_input().await,
            Effect::HistoryPrevious => {
                self.disarm_quit();
                self.state.history_previous();
            }
            Effect::HistoryNext => {
                self.disarm_quit();
                self.state.history_next();
            }
            Effect::ScrollUp(rows) => {
                self.disarm_quit();
                self.state.scroll_up(rows);
            }
            Effect::ScrollDown(rows) => {
                self.disarm_quit();
                self.state.scroll_down(rows);
            }
            Effect::ScrollToTop => {
                self.disarm_quit();
                self.state.scroll_to_top();
            }
            Effect::ScrollToBottom => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
            }
            Effect::BackTab => self.handle_prompt_backtab(),
            Effect::ApplyEdit(edit) => {
                self.disarm_quit();
                self.state.apply_prompt_edit(edit);
            }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DispatchState {
    activity: Activity,
    text: PromptText,
    history: HistoryAccess,
    mode: InputMode,
}

impl DispatchState {
    fn from_app_state(state: &AppState) -> Self {
        let history = if state.is_browsing_input_history() {
            HistoryAccess::Browsing
        } else if state.can_browse_input_history() {
            HistoryAccess::Available
        } else {
            HistoryAccess::Unavailable
        };

        Self {
            activity: if state.view.is_streaming {
                Activity::Streaming
            } else {
                Activity::Idle
            },
            text: if state.input_is_empty() {
                PromptText::Empty
            } else {
                PromptText::Present
            },
            history,
            mode: state.input_mode(),
        }
    }

    const fn can_edit_prompt(self) -> bool {
        matches!(self.activity, Activity::Idle)
    }

    const fn prompt_is_empty(self) -> bool {
        matches!(self.text, PromptText::Empty)
    }

    const fn is_bash_mode(self) -> bool {
        matches!(self.mode, InputMode::Bash)
    }

    const fn can_browse_history(self) -> bool {
        matches!(
            self.history,
            HistoryAccess::Available | HistoryAccess::Browsing
        )
    }

    const fn is_browsing_history(self) -> bool {
        matches!(self.history, HistoryAccess::Browsing)
    }

    const fn scrolls_with_line_navigation(self) -> bool {
        matches!(self.activity, Activity::Streaming) || self.prompt_is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Activity {
    Idle,
    Streaming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptText {
    Empty,
    Present,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HistoryAccess {
    Unavailable,
    Available,
    Browsing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    ApplyEdit(TextEdit),
    ArmQuit,
    BackTab,
    CancelStream,
    ClearInput,
    DisarmQuit,
    EnterBashMode,
    HistoryNext,
    HistoryPrevious,
    Ignore,
    InsertNewline,
    OpenCommandMenu,
    OpenLatestTranscript,
    ScrollDown(u16),
    ScrollToBottom,
    ScrollToTop,
    ScrollUp(u16),
    Submit,
}

fn prompt_effect(state: DispatchState, action: UiAction) -> Effect {
    match action {
        UiAction::OpenCommandMenu => command_menu_effect(state),
        UiAction::EnterBashMode => bash_mode_effect(state),
        UiAction::Back | UiAction::Interrupt if matches!(state.activity, Activity::Streaming) => {
            Effect::CancelStream
        }
        UiAction::Interrupt if state.prompt_is_empty() => Effect::ArmQuit,
        UiAction::Interrupt | UiAction::ClearInput => Effect::ClearInput,
        UiAction::OpenLatestTranscript => Effect::OpenLatestTranscript,
        UiAction::InsertNewline if state.can_edit_prompt() => Effect::InsertNewline,
        UiAction::Submit if state.can_edit_prompt() => Effect::Submit,
        UiAction::Previous if state.can_edit_prompt() && state.can_browse_history() => {
            Effect::HistoryPrevious
        }
        UiAction::Next if state.can_edit_prompt() && state.is_browsing_history() => {
            Effect::HistoryNext
        }
        UiAction::Previous if state.scrolls_with_line_navigation() => Effect::ScrollUp(1),
        UiAction::Next if state.scrolls_with_line_navigation() => Effect::ScrollDown(1),
        UiAction::PageUp => Effect::ScrollUp(10),
        UiAction::PageDown => Effect::ScrollDown(10),
        UiAction::Home => Effect::ScrollToTop,
        UiAction::End => Effect::ScrollToBottom,
        UiAction::BackTab if state.can_edit_prompt() => Effect::BackTab,
        UiAction::EditText(edit) if state.can_edit_prompt() => Effect::ApplyEdit(edit),
        UiAction::Back if state.can_edit_prompt() => Effect::DisarmQuit,
        _ => Effect::Ignore,
    }
}

fn command_menu_effect(state: DispatchState) -> Effect {
    if !state.can_edit_prompt() {
        return Effect::Ignore;
    }
    if state.prompt_is_empty() {
        Effect::OpenCommandMenu
    } else {
        Effect::ApplyEdit(TextEdit::plain_char('/'))
    }
}

fn bash_mode_effect(state: DispatchState) -> Effect {
    if !state.can_edit_prompt() {
        return Effect::Ignore;
    }
    if state.prompt_is_empty() && !state.is_bash_mode() {
        Effect::EnterBashMode
    } else {
        Effect::ApplyEdit(TextEdit::plain_char('!'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn state(
        activity: Activity,
        text: PromptText,
        history: HistoryAccess,
        mode: InputMode,
    ) -> DispatchState {
        DispatchState {
            activity,
            text,
            history,
            mode,
        }
    }

    const fn idle_empty() -> DispatchState {
        state(
            Activity::Idle,
            PromptText::Empty,
            HistoryAccess::Unavailable,
            InputMode::Chat,
        )
    }

    const fn idle_with_text() -> DispatchState {
        state(
            Activity::Idle,
            PromptText::Present,
            HistoryAccess::Unavailable,
            InputMode::Chat,
        )
    }

    const fn streaming_empty() -> DispatchState {
        state(
            Activity::Streaming,
            PromptText::Empty,
            HistoryAccess::Unavailable,
            InputMode::Chat,
        )
    }

    #[test]
    fn command_menu_only_opens_from_empty_editable_prompt() {
        assert_eq!(
            prompt_effect(idle_empty(), UiAction::OpenCommandMenu),
            Effect::OpenCommandMenu
        );
        assert_eq!(
            prompt_effect(idle_with_text(), UiAction::OpenCommandMenu),
            Effect::ApplyEdit(TextEdit::plain_char('/'))
        );
        assert_eq!(
            prompt_effect(streaming_empty(), UiAction::OpenCommandMenu),
            Effect::Ignore
        );
    }

    #[test]
    fn bash_mode_enters_only_from_empty_non_bash_prompt() {
        assert_eq!(
            prompt_effect(idle_empty(), UiAction::EnterBashMode),
            Effect::EnterBashMode
        );
        assert_eq!(
            prompt_effect(idle_with_text(), UiAction::EnterBashMode),
            Effect::ApplyEdit(TextEdit::plain_char('!'))
        );
        assert_eq!(
            prompt_effect(
                state(
                    Activity::Idle,
                    PromptText::Empty,
                    HistoryAccess::Unavailable,
                    InputMode::Bash,
                ),
                UiAction::EnterBashMode,
            ),
            Effect::ApplyEdit(TextEdit::plain_char('!'))
        );
        assert_eq!(
            prompt_effect(streaming_empty(), UiAction::EnterBashMode),
            Effect::Ignore
        );
    }

    #[test]
    fn streaming_back_and_interrupt_cancel_but_clear_input_still_clears() {
        assert_eq!(
            prompt_effect(streaming_empty(), UiAction::Back),
            Effect::CancelStream
        );
        assert_eq!(
            prompt_effect(streaming_empty(), UiAction::Interrupt),
            Effect::CancelStream
        );
        assert_eq!(
            prompt_effect(streaming_empty(), UiAction::ClearInput),
            Effect::ClearInput
        );
    }

    #[test]
    fn history_navigation_precedes_transcript_scroll() {
        assert_eq!(
            prompt_effect(
                state(
                    Activity::Idle,
                    PromptText::Empty,
                    HistoryAccess::Available,
                    InputMode::Chat,
                ),
                UiAction::Previous,
            ),
            Effect::HistoryPrevious
        );
        assert_eq!(
            prompt_effect(
                state(
                    Activity::Idle,
                    PromptText::Present,
                    HistoryAccess::Browsing,
                    InputMode::Chat,
                ),
                UiAction::Next,
            ),
            Effect::HistoryNext
        );
        assert_eq!(
            prompt_effect(idle_empty(), UiAction::Previous),
            Effect::ScrollUp(1)
        );
        assert_eq!(
            prompt_effect(idle_with_text(), UiAction::Previous),
            Effect::Ignore
        );
    }

    #[test]
    fn prompt_edits_and_submit_are_ignored_while_streaming() {
        assert_eq!(
            prompt_effect(streaming_empty(), UiAction::Submit),
            Effect::Ignore
        );
        assert_eq!(
            prompt_effect(
                streaming_empty(),
                UiAction::EditText(TextEdit::plain_char('x')),
            ),
            Effect::Ignore
        );
    }
}
