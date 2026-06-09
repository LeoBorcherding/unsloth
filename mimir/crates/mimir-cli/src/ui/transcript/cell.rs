use ratatui::text::{Line, Span};

use crate::state::ToolCall;

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::tool::{ToolOutputMode, tool_lines};

const USER_MARKER: &str = "> ";
const ASSISTANT_MARKER: &str = "• ";
const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const THINKING_HEADER_PREFIX: &str = "• ";
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_BODY_RESERVED_COLS: u16 = 4;
const TAB_REPLACEMENT: &str = "    ";

pub(super) enum TranscriptCell<'a> {
    User {
        content: &'a str,
    },
    Assistant {
        content: &'a str,
        show_marker: bool,
    },
    System {
        content: &'a str,
    },
    Tool {
        tool: &'a ToolCall,
        output_mode: ToolOutputMode,
    },
    Thinking {
        content: &'a str,
    },
}

impl TranscriptCell<'_> {
    pub(super) fn display_lines(&self, width: u16) -> Vec<Line<'static>> {
        match self {
            Self::User { content } => user_message_lines(content, width),
            Self::Assistant {
                content,
                show_marker,
            } => assistant_message_lines(content, width, *show_marker),
            Self::System { content } => system_message_lines(content, width),
            Self::Tool { tool, output_mode } => tool_lines(tool, width, *output_mode),
            Self::Thinking { content } => thinking_lines(content, width),
        }
    }
}

fn user_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(">", theme::user_marker_style()))];
    };

    let lines = markdown::render_markdown(content, usize_to_u16_saturating(content_width));
    if lines.is_empty() {
        return vec![Line::from(Span::styled(">", theme::user_marker_style()))];
    }

    lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(USER_MARKER, theme::user_marker_style())
            } else {
                Span::raw("  ")
            };
            prefixed_line(prefix, line)
        })
        .collect()
}

fn assistant_message_lines(content: &str, width: u16, show_marker: bool) -> Vec<Line<'static>> {
    if content.is_empty() {
        return Vec::new();
    }

    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(
            "•",
            theme::assistant_marker_style(),
        ))];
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
            let prefix = if show_marker && source_index == 0 && wrapped_index == 0 {
                Span::styled(ASSISTANT_MARKER, theme::assistant_marker_style())
            } else {
                Span::raw(ASSISTANT_CONTINUATION_MARKER)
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
        .map(|line| prefixed_line(Span::styled("• ", theme::system_marker_style()), line))
        .collect()
}

fn prefixed_line(prefix: Span<'static>, mut line: Line<'static>) -> Line<'static> {
    let mut spans = vec![prefix];
    spans.append(&mut line.spans);
    Line::from(spans).style(theme::body_style())
}

fn usize_to_u16_saturating(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

fn thinking_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    if content.trim().is_empty() {
        return Vec::new();
    }

    let mut lines = vec![Line::from(vec![
        Span::styled(THINKING_HEADER_PREFIX, theme::block_border_style()),
        Span::styled("thinking", theme::thinking_header_style()),
    ])];
    lines.extend(block_body_lines(content, width, |_| {
        theme::thinking_body_style()
    }));
    lines
}

fn block_body_lines<F>(content: &str, width: u16, style_for_line: F) -> Vec<Line<'static>>
where
    F: Fn(&str) -> ratatui::style::Style,
{
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::styled(
                TOOL_BODY_PREFIX,
                theme::block_border_style(),
            )));
            continue;
        }

        let wrapped = wrap::adaptive_wrap_line(
            &Line::from(Span::styled(
                normalized.clone(),
                style_for_line(&normalized),
            )),
            &WrapOptions::new(content_width)
                .subsequent_indent(body_continuation_indent(&normalized)),
        );
        for wrapped_line in wrapped {
            lines.push(prefixed_line(
                Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
                wrapped_line,
            ));
        }
    }
    lines
}

fn normalize_tool_output_line(line: &str) -> String {
    line.replace('\t', TAB_REPLACEMENT)
}

fn body_continuation_indent(line: &str) -> String {
    let normalized = normalize_tool_output_line(line);
    let gutter_width = numbered_line_gutter_width(&normalized)
        .unwrap_or_else(|| leading_ascii_space_width(&normalized));
    " ".repeat(gutter_width)
}

fn numbered_line_gutter_width(line: &str) -> Option<usize> {
    let mut width = leading_ascii_space_width(line);
    let mut chars = line[width..].chars().peekable();
    let mut digit_count = 0usize;
    while chars.peek().is_some_and(char::is_ascii_digit) {
        chars.next();
        digit_count = digit_count.saturating_add(1);
        width = width.saturating_add(1);
    }

    let mut separator_width = 0usize;
    while chars.peek().is_some_and(|ch| *ch == ' ') {
        chars.next();
        separator_width = separator_width.saturating_add(1);
        width = width.saturating_add(1);
    }

    (digit_count > 0 && separator_width >= 2).then_some(width)
}

fn leading_ascii_space_width(line: &str) -> usize {
    line.bytes().take_while(|byte| *byte == b' ').count()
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
        let lines = assistant_message_lines("first\nsecond", 40, true);
        let bullet_count = lines
            .iter()
            .map(line_text)
            .filter(|line| line.starts_with('•'))
            .count();

        assert_eq!(bullet_count, 1);
    }

    #[test]
    fn user_message_uses_green_marker_without_background() {
        let lines = user_message_lines("hello", 40);

        assert_eq!(lines.len(), 1);
        assert_eq!(line_text(&lines[0]), "> hello");
        assert_eq!(lines[0].style.bg, None);
        assert_eq!(lines[0].spans[0].style.fg, Some(theme::GREEN));
        assert_eq!(lines[0].spans[0].style.bg, None);
    }

    #[test]
    fn assistant_wrapped_continuation_keeps_indent() {
        let lines =
            assistant_message_lines("- parent\n  - indented item text that wraps", 20, true);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.starts_with("    ")));
    }

    #[test]
    fn thinking_renders_streamed_content() {
        let lines = thinking_lines("checking the plan\nthen editing", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "• thinking");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checking the plan"))
        );
        assert!(rendered.iter().any(|line| line.contains("then editing")));
        assert_eq!(lines[1].spans[1].style.fg, Some(theme::COMMENT));
    }
}
