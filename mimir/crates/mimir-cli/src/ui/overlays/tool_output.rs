use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

use crate::state::ToolOutputOverlay;

use super::super::{
    layout::centered_rect,
    theme::{MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{COMMAND_HEADER_RUNES, render_dialog_header, render_modal_frame};

const TOOL_OUTPUT_DIALOG_WIDTH: u16 = 92;
const TOOL_OUTPUT_DIALOG_HEIGHT: u16 = 26;
const TOOL_OUTPUT_HEADER_LABEL: &str = "Tool Output";
const CONTENT_INSET_X: u16 = 2;
const BODY_TOP_OFFSET: u16 = 2;
const BODY_BOTTOM_RESERVED_ROWS: u16 = 2;

pub(super) fn render_tool_output_overlay(output: &ToolOutputOverlay, area: Rect, buf: &mut Buffer) {
    let modal = centered_rect(area, TOOL_OUTPUT_DIALOG_WIDTH, TOOL_OUTPUT_DIALOG_HEIGHT);
    let inner = render_modal_frame(modal, buf);
    render_dialog_header(
        TOOL_OUTPUT_HEADER_LABEL,
        COMMAND_HEADER_RUNES,
        content_row(inner, 0),
        buf,
    );

    let body = Rect::new(
        inner.x.saturating_add(CONTENT_INSET_X),
        inner.y.saturating_add(BODY_TOP_OFFSET),
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        inner
            .height
            .saturating_sub(BODY_BOTTOM_RESERVED_ROWS + BODY_TOP_OFFSET),
    );
    Paragraph::new(output_lines(output))
        .style(Style::default().fg(TEXT).bg(MODAL_BG))
        .wrap(Wrap { trim: false })
        .scroll((output.scroll_offset, 0))
        .render(body, buf);

    Paragraph::new(Span::styled(
        "↑/↓ scroll · esc close",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(footer_row(inner), buf);
}

fn output_lines(output: &ToolOutputOverlay) -> Vec<Line<'static>> {
    let title = Line::from(Span::styled(
        output.title.clone(),
        Style::default().fg(TEXT).bg(MODAL_BG),
    ));
    let mut lines = vec![title, Line::default()];

    if output.content.is_empty() {
        lines.push(Line::from(Span::styled(
            "No output",
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        )));
        return lines;
    }

    lines.extend(output.content.lines().map(|line| {
        Line::from(Span::styled(
            line.to_string(),
            Style::default().fg(TEXT).bg(MODAL_BG),
        ))
    }));
    lines
}

fn content_row(inner: Rect, row: u16) -> Rect {
    Rect::new(
        inner.x.saturating_add(CONTENT_INSET_X),
        inner.y.saturating_add(row),
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        1,
    )
}

fn footer_row(inner: Rect) -> Rect {
    Rect::new(
        inner.x.saturating_add(CONTENT_INSET_X),
        inner.bottom().saturating_sub(1),
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        1,
    )
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use super::super::shell::test_support::buffer_text;
    use super::*;

    #[test]
    fn tool_output_overlay_renders_content_and_footer() {
        let output = ToolOutputOverlay::new("Bash output".to_string(), "line one".to_string());
        let area = Rect::new(0, 0, 100, 30);
        let mut buffer = Buffer::empty(area);

        render_tool_output_overlay(&output, area, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains(TOOL_OUTPUT_HEADER_LABEL));
        assert!(text.contains("Bash output"));
        assert!(text.contains("line one"));
        assert!(text.contains("esc close"));
    }
}
