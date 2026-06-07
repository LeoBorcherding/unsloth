use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::{
    app::App,
    state::{ToolCall, ToolStatus, TurnRole},
};

use super::{
    layout::pad_to_width,
    markdown,
    theme::{ACCENT, ERROR, FIELD_BG, INFO, SECONDARY, SUCCESS, TEXT, WARNING},
};

pub(super) fn conversation_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    for turn in &app.state.turns {
        push_turn_content(&mut lines, turn.role, &turn.content, width);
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
        push_turn_content(
            &mut lines,
            TurnRole::Assistant,
            &app.state.streaming_text,
            width,
        );
    }

    lines
}

fn push_turn_content(lines: &mut Vec<Line<'static>>, role: TurnRole, content: &str, width: u16) {
    if content.is_empty() {
        return;
    }

    match role {
        TurnRole::User => push_user_message(lines, content, width),
        TurnRole::Assistant => push_assistant_message(lines, content, width),
        TurnRole::System => push_system_message(lines, content, width),
    }
}

fn push_user_message(lines: &mut Vec<Line<'static>>, content: &str, width: u16) {
    let user_style = Style::default().fg(TEXT).bg(FIELD_BG);
    for line in markdown::render_markdown(content, width.saturating_sub(4)) {
        let mut text = line_plain_text(&line);
        text = format!("  {text}");
        lines.push(Line::from(Span::styled(
            pad_to_width(text, width),
            user_style,
        )));
    }
}

fn push_assistant_message(lines: &mut Vec<Line<'static>>, content: &str, width: u16) {
    for (index, line) in markdown::render_markdown(content, width.saturating_sub(2))
        .into_iter()
        .enumerate()
    {
        let mut spans = if index == 0 {
            vec![Span::styled("• ", Style::default().fg(ACCENT))]
        } else {
            vec![Span::raw("  ")]
        };
        spans.extend(line.spans);
        lines.push(Line::from(spans));
    }
}

fn push_system_message(lines: &mut Vec<Line<'static>>, content: &str, width: u16) {
    for line in markdown::render_markdown(content, width.saturating_sub(2)) {
        let mut spans = vec![Span::styled("• ", Style::default().fg(WARNING))];
        spans.extend(line.spans);
        lines.push(Line::from(spans));
    }
}

fn line_plain_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect::<String>()
}

fn tool_line(tool: &ToolCall) -> Line<'static> {
    let marker = match tool.status {
        ToolStatus::Running => "…",
        ToolStatus::Done => "✓",
        ToolStatus::Error => "✗",
    };
    let style = match tool.status {
        ToolStatus::Running => Style::default().fg(INFO),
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
    fn conversation_lines_remove_role_labels() {
        let mut lines = Vec::new();
        push_turn_content(&mut lines, TurnRole::User, "hello", 40);
        push_turn_content(&mut lines, TurnRole::Assistant, "world", 40);

        let text = lines
            .iter()
            .map(line_plain_text)
            .collect::<Vec<_>>()
            .join("\n");

        assert!(!text.contains("user"));
        assert!(!text.contains("assistant"));
        assert!(text.contains("hello"));
        assert!(text.contains("• world"));
    }

    #[test]
    fn assistant_message_uses_single_bullet() {
        let mut lines = Vec::new();
        push_turn_content(&mut lines, TurnRole::Assistant, "first\nsecond", 40);

        let bullet_count = lines
            .iter()
            .map(line_plain_text)
            .filter(|line| line.starts_with('•'))
            .count();

        assert_eq!(bullet_count, 1);
    }

    #[tokio::test]
    async fn empty_conversation_does_not_render_chat_placeholder() {
        let app = App::new();

        assert!(conversation_lines(&app, 40).is_empty());
    }
}
