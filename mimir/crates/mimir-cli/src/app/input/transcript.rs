use super::super::App;
use super::super::ui_action::{PromptInputAction, TranscriptExpansionInputAction};

impl App {
    pub(super) fn handle_transcript_expansion_action(
        &mut self,
        action: TranscriptExpansionInputAction,
    ) -> Option<PromptInputAction> {
        match action {
            TranscriptExpansionInputAction::Interrupt if self.state.view.is_streaming => {
                Some(PromptInputAction::Interrupt)
            }
            TranscriptExpansionInputAction::Interrupt => None,
            TranscriptExpansionInputAction::Back => {
                self.disarm_quit();
                self.state.view.text_selection.clear();
                self.state.close_transcript_expansion();
                None
            }
            TranscriptExpansionInputAction::ShowFullTranscript => {
                self.disarm_quit();
                self.state.show_full_session_transcript();
                self.state.scroll_to_bottom();
                None
            }
            TranscriptExpansionInputAction::Previous => {
                self.disarm_quit();
                self.state.scroll_up(1);
                None
            }
            TranscriptExpansionInputAction::Next => {
                self.disarm_quit();
                self.state.scroll_down(1);
                None
            }
            TranscriptExpansionInputAction::PageUp => {
                self.disarm_quit();
                self.state.scroll_up(10);
                None
            }
            TranscriptExpansionInputAction::PageDown => {
                self.disarm_quit();
                self.state.scroll_down(10);
                None
            }
            TranscriptExpansionInputAction::Home => {
                self.disarm_quit();
                self.state.scroll_to_top();
                None
            }
            TranscriptExpansionInputAction::End => {
                self.disarm_quit();
                self.state.scroll_to_bottom();
                None
            }
            TranscriptExpansionInputAction::BackTab => Some(PromptInputAction::BackTab),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{app::events::EventHandler, state::SelectionPoint};
    use ratatui::termina::event::{KeyCode, KeyEvent, Modifiers};

    #[tokio::test]
    async fn escape_closes_scrolled_expansion_even_with_a_selection() {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.begin_stream();
        app.state.open_latest_assistant_transcript();
        app.state.update_transcript_scroll_dimensions(100, 10);
        app.state.scroll_up(5);
        app.state
            .view
            .text_selection
            .begin(SelectionPoint::new(2, 2));

        app.handle_key_events(KeyEvent::new(KeyCode::Escape, Modifiers::NONE))
            .await
            .unwrap();

        assert!(!app.state.transcript_expansion_is_open());
        assert!(!app.state.view.text_selection.is_active());
        assert!(app.state.view.is_streaming);
        assert!(!app.state.view.is_cancelling_stream());
    }
}
