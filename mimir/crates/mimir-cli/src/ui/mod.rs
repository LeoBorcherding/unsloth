mod highlight;
mod hyperlink;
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
    text::Line,
    widgets::{Paragraph, Widget},
};

use crate::app::App;

use self::layout::{PROMPT_HEIGHT, STATUS_HEIGHT, inset_x};
use self::overlays::render_overlay;
use self::prompt::render_prompt_area;
use self::status::render_status_area;
use self::theme::{APP_BG, TEXT};
use self::transcript::{TranscriptRenderCache, transcript_lines, visible_transcript_lines};

pub(crate) struct AppView<'a> {
    app: &'a mut App,
    transcript_cache: &'a mut TranscriptRenderCache,
}

pub(crate) fn app_view<'a>(
    app: &'a mut App,
    transcript_cache: &'a mut TranscriptRenderCache,
) -> AppView<'a> {
    AppView {
        app,
        transcript_cache,
    }
}

#[derive(Debug, Clone, Copy)]
struct AppAreas {
    root: Rect,
    messages: Rect,
    input: Rect,
    status: Rect,
}

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let mut transcript_cache = TranscriptRenderCache::default();
        render_app_readonly(self, area, buf, &mut transcript_cache);
    }
}

impl Widget for AppView<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        render_app(self.app, area, buf, self.transcript_cache);
    }
}

fn render_app(
    app: &mut App,
    area: Rect,
    buf: &mut Buffer,
    transcript_cache: &mut TranscriptRenderCache,
) {
    buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

    let areas = app_areas(area);

    let messages = transcript_lines(app, areas.messages.width, transcript_cache);
    let content_height = messages.len();
    app.state
        .update_transcript_scroll_dimensions(content_height, areas.messages.height);
    let scroll_offset = app.state.transcript.transcript_scroll_offset();
    let visible_messages =
        visible_transcript_lines(&messages, scroll_offset, areas.messages.height);
    render_app_parts(app, visible_messages, areas, buf);
}

fn render_app_readonly(
    app: &App,
    area: Rect,
    buf: &mut Buffer,
    transcript_cache: &mut TranscriptRenderCache,
) {
    buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

    let areas = app_areas(area);

    let messages = transcript_lines(app, areas.messages.width, transcript_cache);
    let scroll_offset = app
        .state
        .transcript
        .transcript_scroll_offset_for_dimensions(messages.len(), areas.messages.height);
    let visible_messages =
        visible_transcript_lines(&messages, scroll_offset, areas.messages.height);
    render_app_parts(app, visible_messages, areas, buf);
}

fn render_app_parts(app: &App, messages: Vec<Line<'static>>, areas: AppAreas, buf: &mut Buffer) {
    Paragraph::new(messages)
        .style(Style::default().fg(TEXT).bg(APP_BG))
        .render(areas.messages, buf);
    hyperlink::linkify_visible_urls(buf, areas.messages);

    render_prompt_area(app, areas.input, buf);
    render_status_area(app, areas.status, buf);
    render_overlay(
        &app.state.view.overlay,
        areas.root,
        areas.input,
        app.state.view.cursor_visible,
        buf,
    );
}

fn app_areas(area: Rect) -> AppAreas {
    let chunks = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(PROMPT_HEIGHT),
        Constraint::Length(STATUS_HEIGHT),
    ])
    .split(area);
    AppAreas {
        root: area,
        messages: inset_x(chunks[0], 1),
        input: inset_x(chunks[1], 1),
        status: inset_x(chunks[2], 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn render_app_paints_every_root_cell_with_app_background() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 40, 8);
        let mut buffer = Buffer::empty(area);

        render_app(&mut app, area, &mut buffer, &mut cache);

        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg == APP_BG || cell.bg == theme::ACCENT)
        );
    }
}
