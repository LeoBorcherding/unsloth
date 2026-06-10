use ratatui::text::{Line, Span};

use crate::plan::strip_printed_submit_plan_blocks;
use crate::state::{BashTranscript, ToolCall};

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::formatting::{normalize_tool_output_line, tool_body_continuation_indent};
use super::tool::{ToolOutputMode, tool_lines};

const USER_MARKER: &str = "> ";
const ASSISTANT_MARKER: &str = "• ";
const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const THINKING_PREFIX: &str = "Thinking: ";
const THINKING_CONTINUATION_PREFIX: &str = "          ";
const THINKING_RESERVED_COLS: u16 = 10;
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_BODY_RESERVED_COLS: u16 = 4;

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
    Bash {
        transcript: &'a BashTranscript,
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
            Self::Bash { transcript } => bash_transcript_lines(transcript, width),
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
    let content = strip_printed_submit_plan_blocks(content);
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
        markdown::render_markdown(&content, usize_to_u16_saturating(content_width))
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

fn bash_transcript_lines(transcript: &BashTranscript, width: u16) -> Vec<Line<'static>> {
    let status = if transcript.is_error { "error" } else { "done" };
    let mut header = vec![
        Span::styled(USER_MARKER, theme::user_marker_style()),
        Span::styled("Bash ! ", theme::tool_name_style()),
        Span::styled(transcript.command.clone(), theme::inline_code_style()),
        Span::styled(format!(" · {status}"), theme::muted_style()),
    ];
    if let Some(duration_ms) = transcript.duration_ms {
        header.push(Span::styled(
            format!(" · {duration_ms}ms"),
            theme::muted_style(),
        ));
    }

    let mut lines = vec![Line::from(header).style(theme::body_style())];
    let output = transcript.output.trim_end();
    if !output.is_empty() {
        lines.extend(block_body_lines(output, width, |_| {
            if transcript.is_error {
                theme::error_style()
            } else {
                theme::body_style()
            }
        }));
    }
    lines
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

    let Some(content_width) = usable_content_width(width, THINKING_RESERVED_COLS) else {
        return vec![Line::from(Span::styled(
            "Thinking:",
            theme::thinking_label_style(),
        ))];
    };

    let mut lines = Vec::new();
    for (source_index, source_line) in content.lines().enumerate() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::styled(
                THINKING_CONTINUATION_PREFIX,
                theme::thinking_body_style(),
            )));
            continue;
        }

        let wrapped = wrap::adaptive_wrap_line(
            &Line::from(Span::styled(
                normalized.clone(),
                theme::thinking_body_style(),
            )),
            &WrapOptions::new(content_width)
                .subsequent_indent(" ".repeat(tool_body_continuation_indent(&normalized))),
        );
        for (wrapped_index, wrapped_line) in wrapped.into_iter().enumerate() {
            let prefix = if source_index == 0 && wrapped_index == 0 {
                Span::styled(THINKING_PREFIX, theme::thinking_label_style())
            } else {
                Span::styled(THINKING_CONTINUATION_PREFIX, theme::thinking_body_style())
            };
            lines.push(prefixed_line(prefix, wrapped_line));
        }
    }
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
                .subsequent_indent(" ".repeat(tool_body_continuation_indent(&normalized))),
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
    fn assistant_message_hides_printed_submit_plan_payload() {
        let content = r#"Before
<SubmitPlan
  name="Printed plan"
  proposal="[
    { \"title\": \"Requirements\", \"body\": \"Ship it\" },
    { \"title\": \"Technical Design\", \"body\": \"Update `src/lib.rs`.\" }
  ]"
  delivery_plan="[
    { \"title\": \"Build\", \"body\": \"Implement it\" },
    { \"title\": \"Verify\", \"body\": \"Run tests\" }
  ]"
/>
After"#;

        let rendered = assistant_message_lines(content, 100, true)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.contains("Before")));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Submitted plan: Printed plan"))
        );
        assert!(rendered.iter().any(|line| line.contains("After")));
        assert!(!rendered.iter().any(|line| line.contains("proposal=")));
        assert!(!rendered.iter().any(|line| line.contains("delivery_plan=")));
    }

    #[test]
    fn thinking_renders_streamed_content() {
        let lines = thinking_lines("checking the plan\nthen editing", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "Thinking: checking the plan");
        assert!(rendered.iter().any(|line| line.contains("then editing")));
        assert_eq!(lines[0].spans[0].style.fg, Some(theme::DIM_BLUE));
        assert!(
            lines[0].spans[0]
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        );
        assert!(
            lines[0].spans[0]
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::DIM)
        );
    }
}
