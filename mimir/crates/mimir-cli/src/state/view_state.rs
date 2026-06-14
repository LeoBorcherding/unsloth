use std::time::Instant;

use ratatui::layout::Rect;

use super::overlay::Overlay;

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI view state keeps independent render, cursor, and lifecycle flags"
)]
pub struct ViewState {
    pub overlay: Overlay,
    pub is_streaming: bool,
    pub status: String,
    pub cursor_visible: bool,
    pub should_quit: bool,
    pub dirty: bool,
    pub messages_area: Option<Rect>,
    pub compacting_context: bool,
    pub(crate) stream_started_at: Option<Instant>,
}

impl Default for ViewState {
    fn default() -> Self {
        Self {
            overlay: Overlay::None,
            is_streaming: false,
            status: "Ready".to_string(),
            cursor_visible: true,
            should_quit: false,
            dirty: true,
            messages_area: None,
            compacting_context: false,
            stream_started_at: None,
        }
    }
}
