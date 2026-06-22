use cersei::tools::PermissionPreview;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use std::ops::Range;

use crate::state::{BashTranscript, PendingPermissionRequest, PlanReadyPreview, ToolCall};

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::formatting::{normalize_tool_output_line, prefixed_line, tool_body_continuation_indent};
use super::tool::{ToolOutputMode, file_change_preview_lines, tool_lines};

const USER_MARKER: &str = "> ";
const ASSISTANT_MARKER: &str = "• ";
const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const THINKING_CLOSED_PREFIX: &str = "+ ";
const THINKING_OPEN_PREFIX: &str = "- ";
const THINKING_CONTINUATION_PREFIX: &str = "  ";
const THINKING_RESERVED_COLS: u16 = 2;
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_BODY_RESERVED_COLS: u16 = 4;
const REQUEST_MARKER: &str = "? ";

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
    PlanReady {
        preview: &'a PlanReadyPreview,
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
            Self::PlanReady { preview } => plan_ready_lines(preview, width),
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

fn plan_ready_lines(preview: &PlanReadyPreview, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled("✓", theme::running_style()))];
    };
    let content_width_u16 = usize_to_u16_saturating(content_width);
    let mut lines = vec![
        Line::from(vec![
            Span::styled("✓ ", theme::running_style()),
            Span::styled(
                "Plan is ready: ",
                theme::body_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled(preview.name.clone(), theme::tool_name_style()),
        ]),
        prefixed_line(
            Span::raw("  "),
            Line::from(Span::styled(
                "─".repeat(content_width),
                theme::muted_style(),
            )),
        ),
        prefixed_line(
            Span::raw("  "),
            Line::from(Span::styled(
                preview.section_title.clone(),
                theme::heading_style(2),
            )),
        ),
    ];

    if !preview.section_body.trim().is_empty() {
        lines.extend(
            markdown::render_markdown(&preview.section_body, content_width_u16)
                .into_iter()
                .map(|line| prefixed_line(Span::raw("  "), line)),
        );
    }
    lines
}

fn permission_request_lines(request: &PendingPermissionRequest, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled("?", theme::tool_name_style()))];
    };

    let header = Line::from(Span::styled(
        request.title().clone(),
        theme::tool_name_style(),
    ));
    let mut lines = wrap::adaptive_wrap_line(&header, &WrapOptions::new(content_width))
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(REQUEST_MARKER, theme::tool_name_style())
            } else {
                Span::raw("  ")
            };
            prefixed_line(prefix, line)
        })
        .collect::<Vec<_>>();

    for detail in request.detail_lines() {
        lines.extend(block_body_lines(&detail, width, |_| theme::body_style()));
    }
    if let Some(preview) = request.preview() {
        lines.extend(permission_preview_lines(preview, width));
    }

    lines
}

fn permission_preview_lines(preview: &PermissionPreview, width: u16) -> Vec<Line<'static>> {
    match preview {
        PermissionPreview::FileChange(profile) => file_change_preview_lines(profile, width),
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
            prefixed_line(prefix, style_reference_mentions(line))
        })
        .collect()
}

fn style_reference_mentions(mut line: Line<'static>) -> Line<'static> {
    let mut previous = None;
    let mut spans = Vec::new();
    for span in line.spans {
        let text = span.content.into_owned();
        let ranges = reference_mention_ranges(&text, previous);
        previous = text.chars().last().or(previous);
        if ranges.is_empty() {
            spans.push(Span::styled(text, span.style));
            continue;
        }

        let mut cursor = 0;
        for range in ranges {
            if cursor < range.start {
                spans.push(Span::styled(
                    text[cursor..range.start].to_string(),
                    span.style,
                ));
            }
            spans.push(Span::styled(
                text[range.clone()].to_string(),
                Style::default()
                    .fg(theme::DIM_CYAN)
                    .add_modifier(Modifier::ITALIC),
            ));
            cursor = range.end;
        }
        if cursor < text.len() {
            spans.push(Span::styled(text[cursor..].to_string(), span.style));
        }
    }
    line.spans = spans;
    line
}

fn reference_mention_ranges(text: &str, previous: Option<char>) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = None;
    let mut previous_char = previous;
    for (index, character) in text.char_indices() {
        if let Some(start_index) = start {
            if character.is_whitespace() {
                ranges.push(start_index..index);
                start = None;
            }
        } else if character == '@'
            && previous_char.is_none_or(char::is_whitespace)
            && text[index + character.len_utf8()..]
                .chars()
                .next()
                .is_some_and(|next| !next.is_whitespace())
        {
            start = Some(index);
        }
        previous_char = Some(character);
    }
    if let Some(start_index) = start {
        ranges.push(start_index..text.len());
    }
    ranges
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

    let Some(content_width) = usable_content_width(width, THINKING_RESERVED_COLS) else {
        return vec![Line::from(Span::styled(
            prefix.trim(),
            theme::thinking_label_style(),
        ))];
    };

    let mut header_spans = vec![Span::styled(
        label.to_string(),
        theme::thinking_label_style(),
    )];
    if let Some(title) = title {
        header_spans.push(Span::styled(
            format!(": {}", normalize_tool_output_line(title)),
            theme::thinking_label_style(),
        ));
    }
    let wrapped =
        wrap::adaptive_wrap_line(&Line::from(header_spans), &WrapOptions::new(content_width));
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
    fn user_message_styles_file_reference_mentions() {
        let lines = user_message_lines(
            "@docs/content/docs/api-types.mdx whats this file is about?",
            100,
        );

        let mention = lines[0]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "@docs/content/docs/api-types.mdx")
            .expect("reference mention span");
        assert_eq!(mention.style.fg, Some(theme::DIM_CYAN));
        assert!(
            mention
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        );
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
<submit_plan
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
        assert!(rendered.iter().any(|line| line.contains("<submit_plan")));
        assert!(rendered.iter().any(|line| line.contains("After")));
        assert!(rendered.iter().any(|line| line.contains("proposal=")));
        assert!(rendered.iter().any(|line| line.contains("delivery_plan=")));
    }

    #[test]
    fn plan_ready_preview_renders_final_section() {
        let preview = PlanReadyPreview {
            name: "Structured plan".to_string(),
            section_title: "Delivery Plan".to_string(),
            section_body: "1. Implement the tool\n2. Verify the flow".to_string(),
        };

        let rendered = plan_ready_lines(&preview, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered[0].contains("✓ Plan is ready: Structured plan"));
        assert!(rendered.iter().any(|line| line.contains("Delivery Plan")));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Implement the tool"))
        );
        assert!(!rendered.iter().any(|line| line.contains("Submitted plan")));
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
        assert!(lines[0].spans.iter().any(|span| {
            span.style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        }));
    }

    #[test]
    fn completed_thinking_header_stays_static() {
        let lines = thinking_lines("checked the plan", 80, ThinkingState::Complete, false);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["+ Thought"]);
        assert!(
            lines[0]
                .spans
                .iter()
                .all(|span| span.style.fg == Some(theme::DIM_BLUE))
        );
    }

    #[test]
    fn permission_request_renders_file_change_preview() {
        let profile = cersei::tools::FileChangeProfile::single(
            cersei::tools::FileChangeFile::from_text_diff(
                "sample.txt",
                cersei::tools::FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
        );
        let request = cersei::tools::permissions::PermissionRequest {
            id: "call-1".to_string(),
            session_id: "session-a".to_string(),
            permission_scope_id: "scope-a".to_string(),
            working_dir: std::env::current_dir().unwrap_or_default(),
            tool_name: "Edit".to_string(),
            tool_category: cersei::tools::ToolCategory::FileSystem,
            permission_level: cersei::tools::PermissionLevel::Write,
            tool_input: serde_json::json!({ "file_path": "sample.txt" }),
            targets: vec![cersei::tools::permissions::PermissionTarget::path(
                "sample.txt",
                cersei::tools::permissions::PathAccess::Write,
            )],
            preview: Some(cersei::tools::PermissionPreview::FileChange(profile)),
            description: "edit file".to_string(),
        };
        let (respond_to, _response) = tokio::sync::oneshot::channel();
        let mut permissions = crate::state::PermissionState::new();
        permissions.enqueue(request, respond_to);

        let lines = permission_request_lines(
            permissions
                .current()
                .expect("permission request should be pending"),
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line == "? Allow changes in sample.txt")
        );
        assert!(rendered.iter().any(|line| line.contains("-1  old")));
        assert!(rendered.iter().any(|line| line.contains("+1  new")));
        assert!(!rendered.iter().any(|line| line.contains("Tool:")));
        assert!(!rendered.iter().any(|line| line.contains("Permission:")));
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
