use super::super::App;
use super::super::ui_action::UiAction;

impl App {
    pub(super) fn handle_transcript_expansion_action(&mut self, action: UiAction) -> bool {
        match action {
            UiAction::Interrupt if self.state.view.is_streaming => false,
            UiAction::Back => {
                self.disarm_quit();
                self.state.close_transcript_expansion();
                true
            }
            UiAction::ShowFullTranscript => {
                self.disarm_quit();
                self.state.show_full_session_transcript();
                self.state.scroll_to_bottom();
                true
            }
            UiAction::Previous => {
                self.disarm_quit();
                self.state.scroll_up(1);
                true
            }
            UiAction::Next => {
                self.disarm_quit();
                self.state.scroll_down(1);
                true
            }
            UiAction::PageUp => {
                self.disarm_quit();
                self.state.scroll_up(10);
                true
            }
            UiAction::PageDown => {
                self.disarm_quit();
                self.state.scroll_down(10);
                true
            }
            UiAction::Home => {
                self.disarm_quit();
                self.state.scroll_to_top();
                true
            }
            UiAction::End => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
                true
            }
            UiAction::BackTab => false,
            _ => true,
        }
    }
}
