use ratatui::{
    buffer::Buffer,
    layout::{Constraint, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Paragraph, Widget, Wrap},
};

use crate::app::App;
use crate::markdown;
use crate::state::{ToolCall, ToolStatus, TurnRole};

const PROMPT_GUTTER_WIDTH: u16 = 2;
const PROMPT_HEIGHT: u16 = 3;

const APP_BG: Color = Color::Rgb(46, 52, 64);
const SURFACE_BG: Color = Color::Rgb(46, 52, 64);
const PROMPT_BG: Color = Color::Rgb(59, 66, 82);
const TEXT: Color = Color::Rgb(236, 239, 244);
const MUTED_TEXT: Color = Color::Rgb(216, 222, 233);
const SUBTLE_TEXT: Color = Color::Rgb(76, 86, 106);
const ACCENT: Color = Color::Rgb(136, 192, 208);
const SECONDARY: Color = Color::Rgb(129, 161, 193);
const ERROR: Color = Color::Rgb(191, 97, 106);
const WARNING: Color = Color::Rgb(235, 203, 139);
const SUCCESS: Color = Color::Rgb(163, 190, 140);

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

        let chunks = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(PROMPT_HEIGHT),
        ])
        .split(area);
        let messages_area = chunks[0];
        let status_area = chunks[1];
        let input_area = chunks[2];

        let messages = conversation_lines(self, messages_area.width.saturating_sub(4));
        let scroll_offset = effective_scroll_offset(
            messages.len(),
            messages_area.height,
            self.state.sticky_bottom,
            self.state.scroll_from_bottom,
            self.state.scroll_offset,
        );
        Paragraph::new(messages)
            .block(
                Block::default()
                    .title("mimir")
                    .title_alignment(ratatui::layout::Alignment::Center)
                    .borders(Borders::ALL)
                    .border_type(BorderType::Rounded)
                    .border_style(Style::default().fg(SUBTLE_TEXT))
                    .title_style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
            )
            .style(Style::default().fg(TEXT).bg(SURFACE_BG))
            .wrap(Wrap { trim: false })
            .scroll((scroll_offset, 0))
            .render(messages_area, buf);

        let status = format!(
            "{} · turns {} · tools {} · in {} / out {} · ${:.4}",
            self.state.status,
            self.state.turn_count,
            self.state.tool_count,
            self.state.input_tokens,
            self.state.output_tokens,
            self.state.cost_usd,
        );
        Paragraph::new(status)
            .style(Style::default().fg(MUTED_TEXT).bg(APP_BG))
            .render(status_area, buf);

        render_prompt_area(self, input_area, buf);
    }
}

fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    let (marker_y, editor_area) = prompt_layout(area, app.state.prompt.line_count());
    Paragraph::new(Span::styled(">", prompt_marker_style()))
        .render(Rect::new(area.x, marker_y, PROMPT_GUTTER_WIDTH, 1), buf);

    if app.state.is_streaming {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style)).render(editor_area, buf);
        return;
    }

    let mut prompt = app.state.prompt.textarea().clone();
    prompt.set_style(prompt_style);
    (&prompt).render(editor_area, buf);
}

fn prompt_layout(area: Rect, line_count: usize) -> (u16, Rect) {
    let visible_height = line_count.max(1).min(usize::from(area.height)) as u16;
    let y = area.y + area.height.saturating_sub(visible_height) / 2;
    let marker_y = area.y + area.height.saturating_sub(1) / 2;
    let editor_area = Rect::new(
        area.x.saturating_add(PROMPT_GUTTER_WIDTH),
        y,
        area.width.saturating_sub(PROMPT_GUTTER_WIDTH),
        visible_height,
    );
    (marker_y, editor_area)
}

fn prompt_style() -> Style {
    Style::default().fg(TEXT).bg(PROMPT_BG)
}

fn prompt_marker_style() -> Style {
    Style::default()
        .fg(ACCENT)
        .bg(PROMPT_BG)
        .add_modifier(Modifier::BOLD)
}

fn effective_scroll_offset(
    content_height: usize,
    viewport_height: u16,
    sticky_bottom: bool,
    scroll_from_bottom: Option<u16>,
    scroll_offset: u16,
) -> u16 {
    let bottom_offset = content_height.saturating_sub(usize::from(viewport_height)) as u16;
    if sticky_bottom {
        return bottom_offset;
    }

    if let Some(rows_from_bottom) = scroll_from_bottom {
        return bottom_offset.saturating_sub(rows_from_bottom);
    }

    scroll_offset.min(bottom_offset)
}

fn conversation_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    if app.state.turns.is_empty() && !app.state.is_streaming {
        lines.push(Line::from(Span::styled(
            "No conversation yet. Type a prompt and press Enter.",
            Style::default().fg(MUTED_TEXT),
        )));
        return lines;
    }

    for turn in &app.state.turns {
        let style = match turn.role {
            TurnRole::User => Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            TurnRole::Assistant => Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            TurnRole::System => Style::default().fg(WARNING).add_modifier(Modifier::BOLD),
        };
        lines.push(Line::from(Span::styled(role_label(turn.role), style)));
        push_markdown(&mut lines, &turn.content, width);
        for tool in &turn.tools {
            lines.push(tool_line(tool));
        }
        lines.push(Line::default());
    }

    if app.state.is_streaming {
        for tool in &app.state.active_tools {
            lines.push(tool_line(tool));
        }
        if !app.state.streaming_thinking.is_empty() {
            lines.push(Line::from(Span::styled(
                "  thinking...",
                Style::default().fg(SECONDARY),
            )));
        }
        push_markdown(&mut lines, &app.state.streaming_text, width);
    }

    lines
}

fn push_markdown(lines: &mut Vec<Line<'static>>, content: &str, width: u16) {
    if content.is_empty() {
        return;
    }
    for line in markdown::render_markdown(content, width) {
        let mut spans = vec![Span::raw("  ")];
        spans.extend(line.spans);
        lines.push(Line::from(spans));
    }
}

fn role_label(role: TurnRole) -> &'static str {
    match role {
        TurnRole::User => "user",
        TurnRole::Assistant => "assistant",
        TurnRole::System => "system",
    }
}

fn tool_line(tool: &ToolCall) -> Line<'static> {
    let marker = match tool.status {
        ToolStatus::Running => "…",
        ToolStatus::Done => "✓",
        ToolStatus::Error => "✗",
    };
    let style = match tool.status {
        ToolStatus::Running => Style::default().fg(SECONDARY),
        ToolStatus::Done => Style::default().fg(SUCCESS),
        ToolStatus::Error => Style::default().fg(ERROR),
    };
    let suffix = tool
        .output_preview
        .as_ref()
        .map(|preview| format!(" — {preview}"))
        .unwrap_or_default();
    Line::from(vec![
        Span::raw("  tool "),
        Span::styled(format!("{} {marker}", tool.name), style),
        Span::raw(suffix),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sticky_bottom_uses_bottom_offset() {
        assert_eq!(effective_scroll_offset(20, 5, true, None, 0), 15);
    }

    #[test]
    fn bottom_relative_scroll_moves_up_from_bottom() {
        assert_eq!(effective_scroll_offset(20, 5, false, Some(1), 0), 14);
    }

    #[test]
    fn top_offset_scroll_clamps_to_bottom_offset() {
        assert_eq!(effective_scroll_offset(20, 5, false, None, u16::MAX), 15);
    }

    #[test]
    fn prompt_layout_centers_single_line() {
        let area = Rect::new(0, 10, 80, 3);

        let (marker_y, editor_area) = prompt_layout(area, 1);

        assert_eq!(marker_y, 11);
        assert_eq!(editor_area, Rect::new(2, 11, 78, 1));
    }

    #[test]
    fn prompt_layout_expands_multiline_within_bounds() {
        let area = Rect::new(4, 10, 80, 3);

        let (marker_y, editor_area) = prompt_layout(area, 3);

        assert_eq!(marker_y, 11);
        assert_eq!(editor_area, Rect::new(6, 10, 78, 3));
    }

    #[test]
    fn prompt_layout_reserves_left_gutter() {
        let area = Rect::new(7, 0, 20, 3);

        let (_, editor_area) = prompt_layout(area, 1);

        assert_eq!(editor_area.x, 9);
        assert_eq!(editor_area.width, 18);
    }
}
