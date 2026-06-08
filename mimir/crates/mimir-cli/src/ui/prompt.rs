use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::Span,
    widgets::{Paragraph, Widget},
};

use crate::app::App;

use super::{
    layout::prompt_layout,
    theme::{PROMPT_BG, SUBTLE_TEXT, TEXT, cursor_style, prompt_marker_style, prompt_style},
};

const PROMPT_PLACEHOLDER: &str = "Type a prompt and press Enter";

pub(super) fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    let (_, editor_area) = prompt_layout(area, app.state.prompt.line_count());
    render_prompt_border(area, buf);

    if app.state.is_streaming {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style)).render(editor_area, buf);
        return;
    }

    let cursor_visible = app.state.cursor_visible && !app.state.overlay.is_open();
    if app.state.prompt.is_empty() {
        render_empty_prompt(editor_area, cursor_visible, buf);
        return;
    }

    let mut prompt = app.state.prompt.textarea().clone();
    prompt.set_style(prompt_style.fg(TEXT));
    if !cursor_visible {
        prompt.set_cursor_style(Style::default().fg(PROMPT_BG).bg(PROMPT_BG));
    }
    (&prompt).render(editor_area, buf);
}

fn render_prompt_border(area: Rect, buf: &mut Buffer) {
    for row in area.y..area.bottom() {
        Paragraph::new(Span::styled("▌", prompt_marker_style()))
            .render(Rect::new(area.x, row, 1, 1), buf);
    }
}

fn render_empty_prompt(area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    Paragraph::new(Span::styled(
        PROMPT_PLACEHOLDER,
        prompt_style().fg(SUBTLE_TEXT),
    ))
    .render(
        Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(1),
            1,
        ),
        buf,
    );
}
