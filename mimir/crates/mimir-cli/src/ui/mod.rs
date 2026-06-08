mod highlight;
mod layout;
mod markdown;
mod overlays;
mod prompt;
mod status;
pub(crate) mod terminal;
mod text;
mod theme;
mod transcript;

use ratatui::{
    buffer::Buffer,
    layout::{Constraint, Layout, Rect},
    style::Style,
    widgets::{Paragraph, Widget},
};

use crate::app::App;

use self::layout::{PROMPT_BOTTOM_PADDING, PROMPT_HEIGHT, PROMPT_STATUS_GAP};
use self::overlays::render_overlay;
use self::prompt::render_prompt_area;
use self::status::render_status_area;
use self::theme::{APP_BG, SURFACE_BG, TEXT};
use self::transcript::{scroll, transcript_lines, transcript_lines_after};

pub(crate) struct AppView<'a> {
    app: &'a App,
    emitted_turns: usize,
}

pub(crate) const fn app_view(app: &App, emitted_turns: usize) -> AppView<'_> {
    AppView { app, emitted_turns }
}

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        render_app(self, area, buf, 0);
    }
}

impl Widget for AppView<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        render_app(self.app, area, buf, self.emitted_turns);
    }
}

fn render_app(app: &App, area: Rect, buf: &mut Buffer, emitted_turns: usize) {
    buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

    let chunks = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(PROMPT_HEIGHT),
        Constraint::Length(PROMPT_STATUS_GAP),
        Constraint::Length(1),
        Constraint::Length(PROMPT_BOTTOM_PADDING),
    ])
    .split(area);
    let messages_area = chunks[0];
    let input_area = chunks[1];
    let status_area = chunks[3];

    let messages = if emitted_turns == 0 {
        transcript_lines(app, messages_area.width)
    } else {
        transcript_lines_after(app, messages_area.width, emitted_turns)
    };
    let content_height = scroll::visual_height(&messages, messages_area.width);
    let scroll_offset = scroll::effective_offset(
        content_height,
        messages_area.height,
        app.state.sticky_bottom,
        app.state.scroll_from_bottom,
        app.state.scroll_offset,
    );
    Paragraph::new(messages)
        .style(Style::default().fg(TEXT).bg(SURFACE_BG))
        .scroll((scroll_offset, 0))
        .render(messages_area, buf);

    render_prompt_area(app, input_area, buf);
    render_status_area(app, status_area, buf);
    render_overlay(&app.state.overlay, area, app.state.cursor_visible, buf);
}
