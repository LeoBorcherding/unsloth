use cersei_types::ThinkingKind;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use std::{ops::Range, sync::Arc};

use crate::state::{PlanReadyPreview, ShellTranscript, ToolCall};

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::formatting::{
    ASSISTANT_CONTINUATION_MARKER, ASSISTANT_MARKER, normalize_tool_output_line, prefixed_line,
    tool_body_continuation_indent,
};
use super::tool::{ToolOutputMode, tool_lines};

const USER_MARKER: &str = "> ";
const THINKING_CLOSED_PREFIX: &str = "+ ";
const THINKING_OPEN_PREFIX: &str = "- ";
const THINKING_CONTINUATION_PREFIX: &str = "  ";
const THINKING_RESERVED_COLS: u16 = 2;
const SHELL_OUTPUT_PREFIX: &str = "  │ ";
const SHELL_OUTPUT_RESERVED_COLS: u16 = 4;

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
    SubagentCompletion {
        completion: &'a cersei_types::PromptCommandSubagentCompletion,
        output_mode: ToolOutputMode,
    },
    BranchSummary {
        content: &'a str,
    },
    Tool {
        tool: &'a ToolCall,
        output_mode: ToolOutputMode,
    },
    PlanReady {
        preview: &'a PlanReadyPreview,
    },
    Shell {
        transcript: &'a ShellTranscript,
    },
    Thinking {
        content: &'a str,
        state: ThinkingState,
        expanded: bool,
        kind: ThinkingKind,
    },
}

#[derive(Debug, Default, Clone)]
pub(super) struct StreamingAssistantMessageCache {
    markdown: markdown::StreamingMarkdownCache,
    stable_key: Option<StableAssistantMessageKey>,
    stable_lines: Arc<[Line<'static>]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StableAssistantMessageKey {
    width: u16,
    show_marker: bool,
    stable_prefix_len: usize,
    stable_revision: u64,

    theme_revision: u64,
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
            Self::SubagentCompletion {
                completion,
                output_mode,
            } => subagent_completion_lines(completion, width, *output_mode),
            Self::BranchSummary { content } => branch_summary_lines(content, width),
            Self::Tool { tool, output_mode } => tool_lines(tool, width, *output_mode),
            Self::PlanReady { preview } => plan_ready_lines(preview, width),
            Self::Shell { transcript } => shell_transcript_lines(transcript, width),
            Self::Thinking {
                content,
                state,
                expanded,
                kind,
            } => thinking_lines(content, width, *state, *expanded, *kind),
        }
    }

    pub(super) fn display_line_segments_streaming(
        &self,
        width: u16,
        cache: &mut StreamingAssistantMessageCache,
    ) -> Vec<Arc<[Line<'static>]>> {
        match self {
            Self::Assistant {
                content,
                show_marker,
            } => assistant_message_line_segments_streaming(content, width, *show_marker, cache),
            _ => vec![shared_lines(self.display_lines(width))],
        }
    }
}

fn plan_ready_lines(preview: &PlanReadyPreview, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled("◆︎", theme::running_style()))];
    };
    let content_width_u16 = usize_to_u16_saturating(content_width);
    let section = &preview.section;
    let mut lines = vec![
        Line::from(vec![
            Span::styled(ASSISTANT_MARKER, theme::running_style()),
            Span::styled(
                "Plan is ready: ",
                theme::body_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled(preview.name.clone(), theme::tool_name_style()),
        ]),
        prefixed_line(
            Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style()),
            Line::from(Span::styled(
                "─".repeat(content_width),
                theme::block_border_style(),
            )),
        ),
        prefixed_line(
            Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style()),
            Line::from(Span::styled(section.title.clone(), theme::heading_style(2))),
        ),
    ];

    if !section.body.trim().is_empty() {
        lines.extend(
            markdown::render_markdown(&section.body, content_width_u16)
                .into_iter()
                .map(|line| {
                    prefixed_line(
                        Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style()),
                        line,
                    )
                }),
        );
    }
    lines.push(prefixed_line(
        Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style()),
        Line::from(Span::styled(
            "Press Ctrl+P to view the full plan.",
            theme::muted_style(),
        )),
    ));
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
            prefixed_line(prefix, style_reference_mentions(line))
        })
        .collect()
}

fn branch_summary_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let content_width = width.saturating_sub(2).max(1);
    let lines = markdown::render_markdown(content, content_width);
    if lines.is_empty() {
        return vec![branch_summary_line(Line::default(), width)];
    }

    lines
        .into_iter()
        .map(|line| branch_summary_line(line, width))
        .collect()
}

fn branch_summary_line(mut line: Line<'static>, width: u16) -> Line<'static> {
    let mut spans = Vec::with_capacity(line.spans.len().saturating_add(2));
    let used_width = 2usize.saturating_add(line.width());
    spans.push(Span::styled("  ", theme::prompt_style()));
    for span in line.spans.drain(..) {
        spans.push(Span::styled(
            span.content.into_owned(),
            span.style.bg(theme::prompt_bg()),
        ));
    }
    if used_width < usize::from(width) {
        spans.push(Span::styled(
            " ".repeat(usize::from(width) - used_width),
            theme::prompt_style(),
        ));
    }
    Line::from(spans).style(theme::prompt_style())
}

fn style_reference_mentions(mut line: Line<'static>) -> Line<'static> {
    let text = line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect::<String>();
    let ranges = inline_reference_ranges(&text);
    if ranges.is_empty() {
        return line;
    }

    let mut spans = Vec::new();
    let mut span_start = 0;
    for span in line.spans {
        let text = span.content.into_owned();
        let mut cursor = 0;
        let span_end = span_start + text.len();
        for range in &ranges {
            let start = range.start.max(span_start);
            let end = range.end.min(span_end);
            if start >= end {
                continue;
            }
            let start = start - span_start;
            let end = end - span_start;
            if cursor < start {
                spans.push(Span::styled(text[cursor..start].to_string(), span.style));
            }
            spans.push(Span::styled(
                text[start..end].to_string(),
                theme::reference_mention_style(),
            ));
            cursor = end;
        }
        if cursor < text.len() {
            spans.push(Span::styled(text[cursor..].to_string(), span.style));
        }
        span_start = span_end;
    }
    line.spans = spans;
    line
}

fn inline_reference_ranges(text: &str) -> Vec<Range<usize>> {
    let mut ranges = reference_mention_ranges(text, None);
    ranges.extend(image_placeholder_ranges(text));
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.into_iter().fold(Vec::new(), |mut merged, range| {
        if let Some(previous) = merged.last_mut()
            && range.start <= previous.end
        {
            previous.end = previous.end.max(range.end);
        } else {
            merged.push(range);
        }
        merged
    })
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

fn image_placeholder_ranges(text: &str) -> Vec<Range<usize>> {
    const PREFIX: &str = "[Image #";

    text.match_indices(PREFIX)
        .filter_map(|(start, _)| {
            let number_start = start + PREFIX.len();
            let number_end = number_start + text[number_start..].find(']')?;
            let number = &text[number_start..number_end];
            (!number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
                .then_some(start..number_end + 1)
        })
        .collect()
}

fn assistant_message_lines(content: &str, width: u16, show_marker: bool) -> Vec<Line<'static>> {
    if content.is_empty() {
        return Vec::new();
    }

    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(
            ASSISTANT_MARKER.trim_end(),
            assistant_event_marker_style(),
        ))];
    };
    prefix_assistant_markdown_lines(
        markdown::render_markdown_preserving_preformatted(
            content,
            usize_to_u16_saturating(content_width),
        ),
        show_marker,
    )
}

fn assistant_message_line_segments_streaming(
    content: &str,
    width: u16,
    show_marker: bool,
    cache: &mut StreamingAssistantMessageCache,
) -> Vec<Arc<[Line<'static>]>> {
    if content.is_empty() {
        return Vec::new();
    }

    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![shared_lines(vec![Line::from(Span::styled(
            ASSISTANT_MARKER.trim_end(),
            assistant_event_marker_style(),
        ))])];
    };

    let rendered = cache
        .markdown
        .render_segments_preserving_preformatted(content, usize_to_u16_saturating(content_width));
    let stable_key = StableAssistantMessageKey {
        width,
        show_marker,
        stable_prefix_len: rendered.stable_prefix_len,
        stable_revision: rendered.stable_revision,

        theme_revision: theme::theme_revision(),
    };
    if cache.stable_key != Some(stable_key) {
        cache.stable_key = Some(stable_key);
        cache.stable_lines = shared_lines(prefix_assistant_markdown_lines_from_iter(
            rendered.stable_lines.iter().cloned(),
            show_marker,
        ));
    }

    let mut segments = Vec::new();
    if !cache.stable_lines.is_empty() {
        segments.push(cache.stable_lines.clone());
    }
    if !rendered.unstable_lines.is_empty() {
        let unstable_show_marker = show_marker && cache.stable_lines.is_empty();
        segments.push(shared_lines(prefix_assistant_markdown_lines(
            rendered.unstable_lines,
            unstable_show_marker,
        )));
    }
    segments
}

fn prefix_assistant_markdown_lines(
    lines: Vec<Line<'static>>,
    show_marker: bool,
) -> Vec<Line<'static>> {
    prefix_assistant_markdown_lines_from_iter(lines, show_marker)
}

fn prefix_assistant_markdown_lines_from_iter(
    lines: impl IntoIterator<Item = Line<'static>>,
    show_marker: bool,
) -> Vec<Line<'static>> {
    let mut output = Vec::new();
    for (source_index, line) in lines.into_iter().enumerate() {
        let prefix = if show_marker && source_index == 0 {
            Span::styled(ASSISTANT_MARKER, assistant_event_marker_style())
        } else {
            Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style())
        };
        output.push(prefixed_line(prefix, line));
    }
    output
}

fn shared_lines(lines: Vec<Line<'static>>) -> Arc<[Line<'static>]> {
    Arc::from(lines.into_boxed_slice())
}

fn assistant_event_marker_style() -> Style {
    theme::assistant_marker_style()
}

fn system_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return Vec::new();
    };
    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(ASSISTANT_MARKER, theme::system_marker_style())
            } else {
                Span::styled(ASSISTANT_CONTINUATION_MARKER, theme::block_border_style())
            };
            prefixed_line(prefix, line)
        })
        .collect()
}

fn subagent_completion_lines(
    completion: &cersei_types::PromptCommandSubagentCompletion,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let Some(heading_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(
            ASSISTANT_MARKER.trim_end(),
            theme::system_marker_style(),
        ))];
    };
    let heading = crate::subagents::notice::completion_heading(completion);
    let mut lines = wrap::adaptive_wrap_line(
        &Line::from(Span::styled(heading, theme::body_style())),
        &WrapOptions::new(heading_width),
    )
    .into_iter()
    .enumerate()
    .map(|(index, line)| {
        let prefix = if index == 0 {
            ASSISTANT_MARKER
        } else {
            ASSISTANT_CONTINUATION_MARKER
        };
        prefixed_line(Span::styled(prefix, theme::system_marker_style()), line)
    })
    .collect::<Vec<_>>();

    let Some(preview_width) = usable_content_width(width, 4) else {
        return lines;
    };
    if completion.result_preview().trim().is_empty() {
        return lines;
    }
    let preview_limit = if output_mode == ToolOutputMode::Preview {
        3
    } else {
        usize::MAX
    };
    let preview_lines = completion
        .result_preview()
        .lines()
        .flat_map(|line| {
            wrap::adaptive_wrap_line(
                &Line::from(Span::styled(line.to_string(), theme::muted_style())),
                &WrapOptions::new(preview_width),
            )
        })
        .take(preview_limit)
        .collect::<Vec<_>>();
    lines.extend(preview_lines.into_iter().enumerate().map(|(index, line)| {
        let prefix = if index == 0 { "  └ " } else { "    " };
        prefixed_line(Span::styled(prefix, theme::system_marker_style()), line)
    }));
    lines
}

fn shell_transcript_lines(transcript: &ShellTranscript, width: u16) -> Vec<Line<'static>> {
    let status = if transcript.is_error { "error" } else { "done" };
    let mut header = vec![
        Span::styled(USER_MARKER, theme::user_marker_style()),
        Span::styled("Shell ! ", theme::tool_name_style()),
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
    kind: ThinkingKind,
) -> Vec<Line<'static>> {
    if matches!(state, ThinkingState::Complete) && kind != ThinkingKind::Summary {
        return Vec::new();
    }

    let summary = thinking_summary(content);
    if summary.body.is_empty() && summary.title.is_none() {
        return Vec::new();
    }

    let expanded =
        expanded || (matches!(state, ThinkingState::Complete) && kind == ThinkingKind::Summary);
    let mut lines = thinking_header_lines(summary.title, width, expanded);
    if !expanded || summary.body.trim().is_empty() {
        return lines;
    }

    lines.extend(thinking_body_lines(summary.body, width));
    lines
}

fn thinking_header_lines(title: Option<&str>, width: u16, expanded: bool) -> Vec<Line<'static>> {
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

    let mut header_spans = vec![Span::styled("Thinking", theme::thinking_label_style())];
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
                Span::styled(THINKING_CONTINUATION_PREFIX, theme::block_border_style())
            };
            prefixed_line(prefix, wrapped_line)
        })
        .collect()
}

fn thinking_body_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, THINKING_RESERVED_COLS) else {
        return Vec::new();
    };

    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .map(|mut line| {
            for span in &mut line.spans {
                span.style = span.style.patch(theme::thinking_body_style());
            }
            prefixed_line(Span::raw(THINKING_CONTINUATION_PREFIX), line)
        })
        .collect()
}

fn block_body_lines<F>(content: &str, width: u16, style_for_line: F) -> Vec<Line<'static>>
where
    F: Fn(&str) -> ratatui::style::Style,
{
    let Some(content_width) = usable_content_width(width, SHELL_OUTPUT_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::styled(
                SHELL_OUTPUT_PREFIX,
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
                Span::styled(SHELL_OUTPUT_PREFIX, theme::block_border_style()),
                wrapped_line,
            ));
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use ratatui::{
        buffer::Buffer,
        layout::Rect,
        widgets::{Paragraph, Widget},
    };

    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn transcript_cell_marker_background_semantic_role_matrix() {
        let assistant = assistant_message_lines("first\nsecond", 40, true);
        let assistant_text = assistant.iter().map(line_text).collect::<Vec<_>>();
        assert_eq!(
            assistant_text,
            ["◆︎ first", "  second"],
            "assistant marker and aligned continuation"
        );

        let user = user_message_lines("hello", 40);
        assert_eq!(user.len(), 1, "user row count");
        assert_eq!(line_text(&user[0]), "> hello", "user marker text");
        assert_eq!(user[0].style.bg, None, "user row has no background");
        assert_eq!(
            user[0].spans[0].style.fg,
            Some(theme::success_color()),
            "user marker success role"
        );
        assert_eq!(
            user[0].spans[0].style.bg, None,
            "user marker has no background"
        );

        let branch = branch_summary_lines(
            "[BRANCH_SUMMARY]\n\n## Current objective\n- Preserve abandoned branch context.",
            48,
        );
        let area = Rect::new(0, 0, 48, u16::try_from(branch.len()).unwrap());
        let mut buffer = Buffer::empty(area);
        Paragraph::new(branch).render(area, &mut buffer);
        for row in area.y..area.bottom() {
            assert!(
                (area.x..area.right()).all(|column| buffer[(column, row)].bg == theme::prompt_bg()),
                "branch summary row {row} background"
            );
        }
        assert_eq!(buffer[(2, 0)].symbol(), "[", "branch summary content inset");
    }

    #[test]
    fn narrow_assistant_rendering_keeps_the_diamond_marker() {
        let committed = assistant_message_lines("hello", 1, true);
        let mut cache = StreamingAssistantMessageCache::default();
        let streaming = assistant_message_line_segments_streaming("hello", 1, true, &mut cache);

        assert_eq!(line_text(&committed[0]), ASSISTANT_MARKER.trim_end());
        assert_eq!(line_text(&streaming[0][0]), ASSISTANT_MARKER.trim_end());
    }

    #[test]
    fn assistant_message_keeps_alignment_on_markdown_blank_rows() {
        let lines = assistant_message_lines("## Section\nBody text", 40, true);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["◆︎ Section", "  ", "  Body text"]);
    }

    #[test]
    fn system_message_uses_one_marker_with_aligned_continuations() {
        let lines = system_message_lines("MCP servers\n• docs: connected · http", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["◆︎ MCP servers", "  • docs: connected · http"]);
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
        assert_eq!(mention.style.fg, Some(theme::link_color()));
        assert!(
            mention
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        );
    }

    #[test]
    fn user_message_styles_image_placeholders_like_references() {
        let lines = user_message_lines("[Image #1] whats on the image?", 100);

        let placeholder = lines[0]
            .spans
            .iter()
            .filter(|span| span.style.fg == Some(theme::link_color()))
            .map(|span| span.content.as_ref())
            .collect::<String>();
        assert_eq!(placeholder, "[Image #1]");
        assert!(
            lines[0]
                .spans
                .iter()
                .filter(|span| { ["[", "Image #1", "]"].contains(&span.content.as_ref()) })
                .all(|span| span
                    .style
                    .add_modifier
                    .contains(ratatui::style::Modifier::ITALIC))
        );
        let prompt = lines[0]
            .spans
            .iter()
            .find(|span| span.content.contains("whats on the image?"))
            .expect("surrounding prompt span");
        assert_ne!(prompt.style.fg, Some(theme::link_color()));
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
    fn plan_ready_preview_renders_final_section() {
        let preview = PlanReadyPreview {
            name: "Structured plan".to_string(),
            section: crate::state::PlanPreviewSection {
                title: "Delivery Plan".to_string(),
                body: "1. Implement the tool\n2. Verify the flow".to_string(),
            },
        };

        let rendered = plan_ready_lines(&preview, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered[0].contains("◆︎ Plan is ready: Structured plan"));
        assert!(rendered.iter().any(|line| line.contains("Delivery Plan")));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Implement the tool"))
        );

        assert!(rendered.iter().any(|line| line.contains("Press Ctrl+P")));
        assert!(!rendered.iter().any(|line| line.contains("Submitted plan")));
    }

    #[test]
    fn thinking_collapses_streamed_content() {
        let lines = thinking_lines(
            "checking the plan\nthen editing",
            80,
            ThinkingState::Streaming,
            false,
            ThinkingKind::Hidden,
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
    fn completed_thinking_is_hidden() {
        let lines = thinking_lines(
            "checked the plan",
            80,
            ThinkingState::Complete,
            false,
            ThinkingKind::Hidden,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(rendered.is_empty());
    }

    #[test]
    fn completed_summary_thinking_is_rendered() {
        let lines = thinking_lines(
            "**Inspecting context**\n\nchecked the plan",
            80,
            ThinkingState::Complete,
            false,
            ThinkingKind::Summary,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "- Thinking: Inspecting context");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checked the plan"))
        );
    }
    #[test]
    fn expanded_thinking_renders_markdown_without_continuation_rails() {
        let lines = thinking_lines(
            "**Assessing release limits**\n\n**Confirming publish workflow asset removal**",
            80,
            ThinkingState::Complete,
            false,
            ThinkingKind::Summary,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "- Thinking: Assessing release limits");
        assert_eq!(rendered[1], "  Confirming publish workflow asset removal");
        assert!(!rendered.iter().any(|line| line.contains('│')));
        assert!(!rendered.iter().any(|line| line.contains("**")));
        assert!(lines[1].spans.iter().any(|span| {
            span.content.contains("Confirming") && span.style.add_modifier.contains(Modifier::BOLD)
        }));
    }

    #[test]
    fn thinking_collapsed_header_uses_summary_title() {
        let lines = thinking_lines(
            "**Inspecting context**\n\nchecking the plan",
            80,
            ThinkingState::Streaming,
            false,
            ThinkingKind::Hidden,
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
            ThinkingState::Streaming,
            true,
            ThinkingKind::Hidden,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "- Thinking: Inspecting context");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checking the plan"))
        );
        assert!(rendered.iter().any(|line| line.contains("then editing")));
    }
}
