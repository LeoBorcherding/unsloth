use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

use crate::state::{ToolCall, ToolStatus};

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme::{ACCENT, ERROR, INFO, SECONDARY, SUCCESS, TEXT, WARNING},
};

const USER_MARKER: &str = "> ";

pub(super) enum TranscriptCell<'a> {
    User { content: &'a str },
    Assistant { content: &'a str },
    System { content: &'a str },
    Tool(&'a ToolCall),
    Thinking,
}

impl TranscriptCell<'_> {
    pub(super) fn display_lines(&self, width: u16) -> Vec<Line<'static>> {
        match self {
            Self::User { content } => user_message_lines(content, width),
            Self::Assistant { content } => assistant_message_lines(content, width),
            Self::System { content } => system_message_lines(content, width),
            Self::Tool(tool) => vec![tool_line(tool)],
            Self::Thinking => vec![Line::from(Span::styled(
                "  thinking...",
                Style::default().fg(SECONDARY),
            ))],
        }
    }
}

fn user_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(">", user_marker_style()))];
    };

    let lines = markdown::render_markdown(content, usize_to_u16_saturating(content_width));
    if lines.is_empty() {
        return vec![Line::from(Span::styled(">", user_marker_style()))];
    }

    let lines = lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(USER_MARKER, user_marker_style())
            } else {
                Span::raw("  ")
            };
            prefixed_line(prefix, line)
        })
        .collect();
    lines
}

fn user_marker_style() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

fn assistant_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    if content.is_empty() {
        return Vec::new();
    }

    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled("•", Style::default().fg(ACCENT)))];
    };
    let mut output = Vec::new();
    for (source_index, line) in
        markdown::render_markdown(content, usize_to_u16_saturating(content_width))
            .into_iter()
            .enumerate()
    {
        let continuation_indent = wrap::leading_whitespace(&line);
        let wrapped = wrap::adaptive_wrap_line(
            &line,
            &WrapOptions::new(content_width).subsequent_indent(continuation_indent),
        );
        for (wrapped_index, wrapped_line) in wrapped.into_iter().enumerate() {
            let prefix = if source_index == 0 && wrapped_index == 0 {
                Span::styled("• ", Style::default().fg(ACCENT))
            } else {
                Span::raw("  ")
            };
            output.push(prefixed_line(prefix, wrapped_line));
        }
    }
    output
}

fn system_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return Vec::new();
    };
    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .map(|line| prefixed_line(Span::styled("• ", Style::default().fg(WARNING)), line))
        .collect()
}

fn prefixed_line(prefix: Span<'static>, mut line: Line<'static>) -> Line<'static> {
    let mut spans = vec![prefix];
    spans.append(&mut line.spans);
    Line::from(spans).style(Style::default().fg(TEXT))
}

fn usize_to_u16_saturating(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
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

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn assistant_message_uses_single_bullet() {
        let lines = assistant_message_lines("first\nsecond", 40);
        let bullet_count = lines
            .iter()
            .map(line_text)
            .filter(|line| line.starts_with('•'))
            .count();

        assert_eq!(bullet_count, 1);
    }

    #[test]
    fn user_message_uses_gold_marker_without_background() {
        let lines = user_message_lines("hello", 40);

        assert_eq!(lines.len(), 1);
        assert_eq!(line_text(&lines[0]), "> hello");
        assert_eq!(lines[0].style.bg, None);
        assert_eq!(lines[0].spans[0].style.fg, Some(ACCENT));
        assert_eq!(lines[0].spans[0].style.bg, None);
    }

    #[test]
    fn assistant_wrapped_continuation_keeps_indent() {
        let lines = assistant_message_lines("- parent\n  - indented item text that wraps", 20);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.starts_with("    ")));
    }
}
