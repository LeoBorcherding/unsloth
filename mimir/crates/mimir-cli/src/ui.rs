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

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let chunks = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(3),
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
                    .border_type(BorderType::Rounded),
            )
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
            .style(Style::default().fg(Color::DarkGray))
            .render(status_area, buf);

        let input = if self.state.is_streaming {
            "Ctrl-C to cancel".to_string()
        } else {
            format!("> {}", self.state.input)
        };
        Paragraph::new(input)
            .block(Block::default().borders(Borders::ALL).title("input"))
            .wrap(Wrap { trim: false })
            .render(input_area, buf);
    }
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
            Style::default().fg(Color::DarkGray),
        )));
        return lines;
    }

    for turn in &app.state.turns {
        let style = match turn.role {
            TurnRole::User => Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
            TurnRole::Assistant => Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
            TurnRole::System => Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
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
                Style::default().fg(Color::Magenta),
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
        ToolStatus::Running => Style::default().fg(Color::Blue),
        ToolStatus::Done => Style::default().fg(Color::Green),
        ToolStatus::Error => Style::default().fg(Color::Red),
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
}
