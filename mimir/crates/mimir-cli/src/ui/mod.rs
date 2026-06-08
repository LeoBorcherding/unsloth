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

use self::layout::{PROMPT_HEIGHT, PROMPT_STATUS_GAP, inset_x};
use self::overlays::render_overlay;
use self::prompt::render_prompt_area;
use self::status::render_status_area;
use self::theme::{APP_BG, SURFACE_BG, TEXT};
use self::transcript::{TranscriptRenderCache, scroll, transcript_lines};

pub(crate) struct AppView<'a> {
    app: &'a App,
    transcript_cache: &'a mut TranscriptRenderCache,
}

pub(crate) fn app_view<'a>(
    app: &'a App,
    transcript_cache: &'a mut TranscriptRenderCache,
) -> AppView<'a> {
    AppView {
        app,
        transcript_cache,
    }
}

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let mut transcript_cache = TranscriptRenderCache::default();
        render_app(self, area, buf, &mut transcript_cache);
    }
}

impl Widget for AppView<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        render_app(self.app, area, buf, self.transcript_cache);
    }
}

fn render_app(
    app: &App,
    area: Rect,
    buf: &mut Buffer,
    transcript_cache: &mut TranscriptRenderCache,
) {
    buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

    let chunks = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(PROMPT_HEIGHT),
        Constraint::Length(PROMPT_STATUS_GAP),
    ])
    .split(area);
    let messages_area = inset_x(chunks[0], 1);
    let input_area = inset_x(chunks[1], 1);
    let status_area = inset_x(chunks[2], 1);

    let messages = transcript_lines(app, messages_area.width, transcript_cache);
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
    render_overlay(
        &app.state.overlay,
        area,
        input_area,
        app.state.cursor_visible,
        buf,
    );
}
