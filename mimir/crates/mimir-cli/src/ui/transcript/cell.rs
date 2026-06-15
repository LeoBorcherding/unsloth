use ratatui::text::{Line, Span};

use crate::state::{ActiveRequest, BashTranscript, PendingPermissionRequest, ToolCall};

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::formatting::{normalize_tool_output_line, prefixed_line, tool_body_continuation_indent};
use super::tool::{ToolOutputMode, tool_lines};

const USER_MARKER: &str = "> ";
const ASSISTANT_MARKER: &str = "• ";
const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const THINKING_CLOSED_PREFIX: &str = "+ ";
const THINKING_OPEN_PREFIX: &str = "- ";
const THINKING_CONTINUATION_PREFIX: &str = "  ";
const THINKING_RESERVED_COLS: u16 = 2;
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_BODY_RESERVED_COLS: u16 = 4;
const ACTIVE_REQUEST_MARKER: &str = "? ";

#[derive(Clone, Copy)]
pub(super) enum ThinkingState {
    Streaming,
    Complete,
}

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
    ActiveRequest {
        request: &'a ActiveRequest,
    },
    PermissionRequest {
        request: &'a PendingPermissionRequest,
    },
    Bash {
        transcript: &'a BashTranscript,
    },
    Thinking {
        content: &'a str,
        state: ThinkingState,
        expanded: bool,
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
            Self::ActiveRequest { request } => active_request_lines(request, width),
            Self::PermissionRequest { request } => permission_request_lines(request, width),
            Self::Bash { transcript } => bash_transcript_lines(transcript, width),
            Self::Thinking {
                content,
                state,
                expanded,
            } => thinking_lines(content, width, *state, *expanded),
        }
    }
}

fn permission_request_lines(request: &PendingPermissionRequest, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled("?", theme::tool_name_style()))];
    };

    let header = Line::from(Span::styled(
        request.title().to_string(),
        theme::tool_name_style(),
    ));
    let mut lines = wrap::adaptive_wrap_line(&header, &WrapOptions::new(content_width))
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(ACTIVE_REQUEST_MARKER, theme::tool_name_style())
            } else {
                Span::raw("  ")
            };
            prefixed_line(prefix, line)
        })
        .collect::<Vec<_>>();

    for detail in request.detail_lines() {
        lines.extend(block_body_lines(&detail, width, |_| theme::body_style()));
    }

    lines
}

fn active_request_lines(request: &ActiveRequest, width: u16) -> Vec<Line<'static>> {
    let tool = request.tool();
    let title = tool
        .presentation
        .labels
        .running
        .as_deref()
        .unwrap_or("Awaiting user response");
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled("?", theme::tool_name_style()))];
    };

    let header = Line::from(Span::styled(title.to_string(), theme::tool_name_style()));
    let mut lines = wrap::adaptive_wrap_line(&header, &WrapOptions::new(content_width))
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(ACTIVE_REQUEST_MARKER, theme::tool_name_style())
            } else {
                Span::raw("  ")
            };
            prefixed_line(prefix, line)
        })
        .collect::<Vec<_>>();

    if let Some(question) = tool
        .input
        .question
        .as_deref()
        .filter(|question| !question.trim().is_empty())
    {
        lines.extend(block_body_lines(question, width, |_| theme::body_style()));
    }

    lines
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
        let prefix = if show_marker && source_index == 0 {
            Span::styled(ASSISTANT_MARKER, theme::assistant_marker_style())
        } else {
            Span::raw(ASSISTANT_CONTINUATION_MARKER)
        };
        output.push(prefixed_line(prefix, line));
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

fn usize_to_u16_saturating(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

struct ThinkingSummary<'a> {
    title: Option<&'a str>,
    body: &'a str,
}

fn thinking_summary(content: &str) -> ThinkingSummary<'_> {
    let content = content.trim();
    let Some(rest) = content.strip_prefix("**") else {
        return ThinkingSummary {
            title: None,
            body: content,
        };
    };
    let Some(title_end) = rest.find("**") else {
        return ThinkingSummary {
            title: None,
            body: content,
        };
    };

    let title = rest[..title_end].trim();
    if title.is_empty() || title.contains(['\n', '\r']) {
        return ThinkingSummary {
            title: None,
            body: content,
        };
    }

    let after_title = &rest[title_end + 2..];
    if after_title.is_empty() {
        return ThinkingSummary {
            title: Some(title),
            body: "",
        };
    }

    if let Some(body) = after_title
        .strip_prefix("\r\n\r\n")
        .or_else(|| after_title.strip_prefix("\n\n"))
    {
        return ThinkingSummary {
            title: Some(title),
            body: body.trim_end(),
        };
    }

    ThinkingSummary {
        title: None,
        body: content,
    }
}

fn thinking_lines(
    content: &str,
    width: u16,
    state: ThinkingState,
    expanded: bool,
) -> Vec<Line<'static>> {
    let summary = thinking_summary(content);
    if summary.body.is_empty() && summary.title.is_none() {
        return Vec::new();
    }

    let mut lines = thinking_header_lines(summary.title, width, state, expanded);
    if !expanded || summary.body.trim().is_empty() {
        return lines;
    }

    lines.extend(thinking_body_lines(summary.body, width));
    lines
}

fn thinking_header_lines(
    title: Option<&str>,
    width: u16,
    state: ThinkingState,
    expanded: bool,
) -> Vec<Line<'static>> {
    let label = match state {
        ThinkingState::Streaming => "Thinking",
        ThinkingState::Complete => "Thought",
    };
    let prefix = if expanded {
        THINKING_OPEN_PREFIX
    } else {
        THINKING_CLOSED_PREFIX
    };
    let header = title.map_or_else(
        || label.to_string(),
        |title| format!("{label}: {}", normalize_tool_output_line(title)),
    );

    let Some(content_width) = usable_content_width(width, THINKING_RESERVED_COLS) else {
        return vec![Line::from(Span::styled(
            prefix.trim(),
            theme::thinking_label_style(),
        ))];
    };

    let wrapped = wrap::adaptive_wrap_line(
        &Line::from(Span::styled(header, theme::thinking_label_style())),
        &WrapOptions::new(content_width),
    );
    wrapped
        .into_iter()
        .enumerate()
        .map(|(index, wrapped_line)| {
            let prefix = if index == 0 {
                Span::styled(prefix, theme::thinking_label_style())
            } else {
                Span::styled(THINKING_CONTINUATION_PREFIX, theme::thinking_label_style())
            };
            prefixed_line(prefix, wrapped_line)
        })
        .collect()
}

fn thinking_body_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, THINKING_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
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
        for wrapped_line in wrapped {
            lines.push(prefixed_line(
                Span::styled(THINKING_CONTINUATION_PREFIX, theme::thinking_body_style()),
                wrapped_line,
            ));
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
    fn assistant_message_keeps_preformatted_lines_intact() {
        let lines = assistant_message_lines(
            "```text\nabcdefghijklmnopqrstuvwxyz0123456789\n```",
            16,
            true,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line.contains("abcdefghijklmnopqrstuvwxyz0123456789"))
        );
    }

    #[test]
    fn assistant_message_keeps_printed_submit_plan_payload() {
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
        assert!(rendered.iter().any(|line| line.contains("<SubmitPlan")));
        assert!(rendered.iter().any(|line| line.contains("After")));
        assert!(rendered.iter().any(|line| line.contains("proposal=")));
        assert!(rendered.iter().any(|line| line.contains("delivery_plan=")));
    }

    #[test]
    fn thinking_collapses_streamed_content() {
        let lines = thinking_lines(
            "checking the plan\nthen editing",
            80,
            ThinkingState::Streaming,
            false,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["+ Thinking"]);
        assert!(!rendered.iter().any(|line| line.contains("checking")));
        assert!(!rendered.iter().any(|line| line.contains("then editing")));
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

    #[test]
    fn thinking_collapsed_header_uses_summary_title() {
        let lines = thinking_lines(
            "**Inspecting context**\n\nchecking the plan",
            80,
            ThinkingState::Streaming,
            false,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["+ Thinking: Inspecting context"]);
        assert!(!rendered.iter().any(|line| line.contains("checking")));
    }

    #[test]
    fn thinking_expanded_mode_keeps_body_rendering_available() {
        let lines = thinking_lines(
            "**Inspecting context**\n\nchecking the plan\nthen editing",
            80,
            ThinkingState::Complete,
            true,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "- Thought: Inspecting context");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checking the plan"))
        );
        assert!(rendered.iter().any(|line| line.contains("then editing")));
    }
}
