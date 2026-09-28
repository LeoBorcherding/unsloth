use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use std::ops::Range;

use super::RenderedSegment;
use crate::state::{PlanReadyPreview, ShellTranscript, TextPart};
use crate::ui::hyperlink::LinkedLine;

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::formatting::{
    ASSISTANT_CONTINUATION_MARKER, ASSISTANT_MARKER, normalize_tool_output_line,
    tool_body_continuation_indent,
};

const USER_MARKER: &str = "> ";
const SHELL_OUTPUT_PREFIX: &str = "  │ ";
const SHELL_OUTPUT_RESERVED_COLS: u16 = 4;

#[derive(Clone, Copy)]
pub(super) enum ThinkingState {
    Streaming,
    Complete,
}

pub(super) enum TranscriptCell<'a> {
    Assistant {
        content: &'a str,
    },
    System {
        content: &'a str,
    },
    BranchSummary {
        content: &'a str,
    },
    PluginSnapshot {
        snapshot: &'a mimir_memory::PluginDisplaySnapshot,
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
        elapsed_secs: u64,
        animation_tick: u64,
    },
}

#[derive(Debug, Default, Clone)]
pub(super) struct StreamingAssistantMessageCache {
    markdown: markdown::StreamingMarkdownCache,
    stable_lines: RenderedSegment,
}

impl TranscriptCell<'_> {
    pub(super) fn display_lines(&self, width: u16) -> Vec<LinkedLine> {
        match self {
            Self::Assistant { content } => assistant_message_lines(content, width),
            Self::System { content } => system_message_lines(content, width),
            Self::BranchSummary { content } => branch_summary_lines(content, width),
            Self::PluginSnapshot { snapshot } => plugin_snapshot_lines(snapshot, width),
            Self::PlanReady { preview } => plan_ready_lines(preview, width),
            Self::Shell { transcript } => shell_transcript_lines(transcript, width),
            Self::Thinking {
                content,
                state,
                expanded,
                elapsed_secs,
                animation_tick,
            } => thinking_lines(
                content,
                width,
                *state,
                *expanded,
                *elapsed_secs,
                *animation_tick,
            ),
        }
    }

    pub(super) fn display_line_segments_streaming(
        &self,
        width: u16,
        cache: &mut StreamingAssistantMessageCache,
    ) -> Vec<RenderedSegment> {
        match self {
            Self::Assistant { content } => {
                assistant_message_line_segments_streaming(content, width, cache)
            }
            _ => vec![self.display_lines(width).into()],
        }
    }
}

fn plugin_snapshot_lines(
    snapshot: &mimir_memory::PluginDisplaySnapshot,
    width: u16,
) -> Vec<LinkedLine> {
    let columns = usize::from(width.max(1));
    let title = if snapshot.title.trim().is_empty() {
        snapshot.plugin_id.as_str()
    } else {
        snapshot.title.as_str()
    };
    let mut lines = vec![
        Line::from(vec![
            Span::styled("◆︎ ", theme::system_marker_style()),
            Span::styled(
                title.to_string(),
                theme::body_style().add_modifier(Modifier::BOLD),
            ),
            Span::styled(" · saved snapshot", theme::muted_style()),
        ])
        .into(),
    ];
    let options = WrapOptions::new(columns);
    if snapshot.lines.is_empty() {
        lines.extend(markdown::render_markdown(&snapshot.fallback, width.max(1)));
        return lines;
    }
    for row in &snapshot.lines {
        let mut linked = LinkedLine::default();
        for span in &row.spans {
            let style = match span.tone {
                mimir_memory::PluginSnapshotTone::Normal => theme::body_style(),
                mimir_memory::PluginSnapshotTone::Muted => theme::muted_style(),
                mimir_memory::PluginSnapshotTone::Accent => theme::tool_name_style(),
                mimir_memory::PluginSnapshotTone::Success => theme::running_style(),
                mimir_memory::PluginSnapshotTone::Warning => {
                    theme::body_style().fg(theme::warning_color())
                }
                mimir_memory::PluginSnapshotTone::Error => theme::error_style(),
            };
            let mut modifier = match span.emphasis {
                mimir_memory::PluginSnapshotEmphasis::Plain => Modifier::empty(),
                mimir_memory::PluginSnapshotEmphasis::Bold => Modifier::BOLD,
                mimir_memory::PluginSnapshotEmphasis::Dim => Modifier::DIM,
            };
            modifier.set(Modifier::ITALIC, span.italic);
            modifier.set(Modifier::UNDERLINED, span.underline);
            let start = linked.text().len();
            linked.line.spans.push(Span::styled(
                span.text.clone(),
                span.style.unwrap_or_else(|| style.add_modifier(modifier)),
            ));
            // Saved sessions are data: their links pass the same check as Markdown's.
            if let Some(destination) = span
                .link
                .as_deref()
                .and_then(crate::ui::hyperlink::normalized_href)
            {
                linked.annotations.push(crate::ui::hyperlink::Link {
                    range: start..start + span.text.len(),
                    destination,
                });
            }
        }
        lines.extend(linked.wrap(&options));
    }
    lines
}

fn plan_ready_lines(preview: &PlanReadyPreview, width: u16) -> Vec<LinkedLine> {
    use crate::ui::text::width::{truncate_to_width, truncate_to_width_with_ellipsis};

    let row = |prefix: &str, text: &str, style| {
        let prefix = truncate_to_width(prefix, usize::from(width));
        let remaining = usize::from(width).saturating_sub(Line::from(prefix.clone()).width());
        let text = crate::plan::display_title(&crate::ui::terminal_text(text));
        LinkedLine::from(Line::from(vec![
            Span::styled(prefix, theme::block_border_style()),
            Span::styled(truncate_to_width_with_ellipsis(&text, remaining), style),
        ]))
    };
    let notice = match preview.notice_kind {
        mimir_memory::PlanNoticeKind::Submitted => "Plan ready: ",
        mimir_memory::PlanNoticeKind::Updated => "Plan updated: ",
    };
    let mut lines = vec![row(
        ASSISTANT_MARKER,
        &format!("{notice}{}", preview.name),
        theme::tool_name_style(),
    )];
    if !preview.overview.is_empty() {
        let overview = crate::plan::display_title(&crate::ui::terminal_text(&preview.overview));
        let mut summary = LinkedLine::from(Line::styled(overview, theme::body_style())).wrap(
            &WrapOptions::new(usize::from(width).max(1))
                .initial_indent(ASSISTANT_CONTINUATION_MARKER)
                .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
        );
        if summary.len() > 2 {
            summary.truncate(2);
            summary[1] = row(
                ASSISTANT_CONTINUATION_MARKER,
                &format!("{}…", summary[1].line.to_string().trim()),
                theme::body_style(),
            );
        }
        lines.extend(
            summary
                .into_iter()
                .map(|line| line.truncate(usize::from(width))),
        );
        lines.push(Line::default().into());
    }
    lines.push(row(
        ASSISTANT_CONTINUATION_MARKER,
        "Delivery Plan",
        theme::heading_style(2),
    ));
    for (index, stage) in preview.steps.iter().take(5).enumerate() {
        lines.push(row(
            ASSISTANT_CONTINUATION_MARKER,
            &format!("{}. {}", index + 1, stage.title),
            theme::body_style(),
        ));
        if !stage.body.is_empty() {
            lines.push(row("     ", &stage.body, theme::muted_style()));
        }
    }
    let omitted = preview
        .total_steps
        .saturating_sub(preview.steps.len().min(5));
    if omitted > 0 {
        lines.push(row(
            ASSISTANT_CONTINUATION_MARKER,
            &format!("… +{omitted} steps"),
            theme::muted_style(),
        ));
    }
    for note in preview.notes.iter().take(3) {
        lines.push(row(
            ASSISTANT_CONTINUATION_MARKER,
            &format!("{}: {}", note.title, note.body),
            theme::body_style(),
        ));
    }
    lines.push(row(
        ASSISTANT_CONTINUATION_MARKER,
        "Ctrl+P to view full plan",
        theme::muted_style(),
    ));
    lines
}

pub(super) fn user_message_lines(content: &TextPart, width: u16) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(">", theme::user_marker_style())).into()];
    };
    let options = WrapOptions::new(content_width).preserve_break_spaces();
    let mut source_offset = 0;
    let lines = content
        .content()
        .split('\n')
        .flat_map(|text| {
            let line_start = source_offset;
            let line_end = line_start + text.len();
            source_offset = line_end.saturating_add(1);
            let ranges = content
                .selected_mention_ranges()
                .iter()
                .filter_map(|range| {
                    let start = range.start.max(line_start);
                    let end = range.end.min(line_end);
                    (start < end).then_some(start - line_start..end - line_start)
                })
                .collect::<Vec<_>>();
            let line = Line::from(Span::styled(text.to_string(), theme::body_style()));
            let line = style_reference_ranges(line, &ranges);
            LinkedLine::annotate_urls(style_image_placeholders(line)).wrap(&options)
        })
        .collect::<Vec<_>>();

    lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(USER_MARKER, theme::user_marker_style())
            } else {
                Span::raw("  ")
            };
            line.prefix(prefix)
        })
        .collect()
}

fn branch_summary_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    let content_width = width.saturating_sub(2).max(1);
    let lines = markdown::render_markdown(content, content_width);
    if lines.is_empty() {
        return vec![branch_summary_line(LinkedLine::default(), width)];
    }

    lines
        .into_iter()
        .map(|line| branch_summary_line(line, width))
        .collect()
}

fn branch_summary_line(mut linked: LinkedLine, width: u16) -> LinkedLine {
    let line = &mut linked.line;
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
    linked.line = Line::from(spans).style(theme::prompt_style());
    for link in &mut linked.annotations {
        link.range.start += 2;
        link.range.end += 2;
    }
    linked
}

fn style_image_placeholders(line: Line<'static>) -> Line<'static> {
    let text = line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect::<String>();
    style_reference_ranges(line, &image_placeholder_ranges(&text))
}

fn style_reference_ranges(mut line: Line<'static>, ranges: &[Range<usize>]) -> Line<'static> {
    if ranges.is_empty() {
        return line;
    }

    let mut spans = Vec::new();
    let mut span_start = 0;
    for span in line.spans {
        let text = span.content.into_owned();
        let mut cursor = 0;
        let span_end = span_start + text.len();
        for range in ranges {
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

fn assistant_message_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    if content.is_empty() {
        return Vec::new();
    }

    markdown::render_markdown(content, width.max(1))
}

fn assistant_message_line_segments_streaming(
    content: &str,
    width: u16,
    cache: &mut StreamingAssistantMessageCache,
) -> Vec<RenderedSegment> {
    if content.is_empty() {
        return Vec::new();
    }

    let rendered = cache.markdown.render_segments(content, width.max(1));
    if rendered.stable_changed {
        cache.stable_lines = rendered
            .stable_lines
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .into();
    }

    let mut segments = Vec::new();
    if !cache.stable_lines.lines.is_empty() {
        segments.push(cache.stable_lines.clone());
    }
    if !rendered.unstable_lines.is_empty() {
        segments.push(rendered.unstable_lines.into());
    }
    segments
}

fn system_message_lines(content: &str, width: u16) -> Vec<LinkedLine> {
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
            line.prefix(prefix)
        })
        .collect()
}

fn shell_transcript_lines(transcript: &ShellTranscript, width: u16) -> Vec<LinkedLine> {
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

    let mut lines = vec![LinkedLine::annotate_urls(
        Line::from(header).style(theme::body_style()),
    )];
    let output = transcript.output();
    let output = output.trim_end();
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

fn thinking_lines(
    content: &str,
    width: u16,
    state: ThinkingState,
    expanded: bool,
    elapsed_secs: u64,
    animation_tick: u64,
) -> Vec<LinkedLine> {
    let header = match state {
        ThinkingState::Streaming => streaming_thinking_header(elapsed_secs, animation_tick),
        ThinkingState::Complete => Line::from(Span::styled(
            format!(
                "∴︎ Thought for {}",
                crate::ui::status_band::format_duration(std::time::Duration::from_secs(
                    elapsed_secs
                ))
            ),
            theme::thinking_label_style(),
        )),
    };
    let mut lines = thinking_header_lines(&header, width)
        .into_iter()
        .map(LinkedLine::from)
        .collect::<Vec<_>>();
    if expanded && !content.trim().is_empty() {
        lines.extend(thinking_body_lines(content, width));
    }
    lines
}

pub(super) fn active_thinking_header_lines(
    width: u16,
    elapsed_secs: u64,
    animation_tick: u64,
) -> Vec<Line<'static>> {
    thinking_header_lines(
        &streaming_thinking_header(elapsed_secs, animation_tick),
        width,
    )
}

fn streaming_thinking_header(elapsed_secs: u64, animation_tick: u64) -> Line<'static> {
    const SHIMMER_TEXT: &str = "Thinking";
    const TRACK_WIDTH: usize = SHIMMER_TEXT.len() + 1;
    let shimmer_style = |index| {
        theme::thinking_shimmer_style(thinking_shimmer_intensity(
            animation_tick,
            index,
            TRACK_WIDTH,
        ))
    };
    let mut spans = vec![
        Span::styled("∴︎", shimmer_style(0)),
        Span::styled(" ", theme::thinking_label_style()),
    ];
    spans.extend(SHIMMER_TEXT.chars().enumerate().map(|(index, character)| {
        Span::styled(
            character.to_string(),
            shimmer_style(index.saturating_add(1)),
        )
    }));
    spans.push(Span::styled("...", theme::thinking_label_style()));
    spans.push(Span::styled(
        format!(
            " ({})",
            crate::ui::status_band::format_duration(std::time::Duration::from_secs(elapsed_secs))
        ),
        theme::thinking_label_style(),
    ));
    Line::from(spans)
}

fn thinking_shimmer_intensity(animation_tick: u64, index: usize, track_width: usize) -> u8 {
    const SCALE: i64 = 256;
    const RADIUS: i64 = SCALE * 3;
    const SWEEP_FRAMES: u64 = 96;
    const PAUSE_FRAMES: u64 = 20;

    if track_width == 0 {
        return 0;
    }
    let cycle_frame = animation_tick % (SWEEP_FRAMES + PAUSE_FRAMES);
    if cycle_frame >= SWEEP_FRAMES {
        return 0;
    }
    let Ok(track_width) = i64::try_from(track_width) else {
        return 0;
    };
    let travel = (track_width + 5).saturating_mul(SCALE);
    let denominator = i64::try_from(SWEEP_FRAMES.saturating_sub(1)).unwrap_or(1);
    let frame = i64::try_from(cycle_frame).unwrap_or(0);
    let center = (-3 * SCALE).saturating_add(frame.saturating_mul(travel) / denominator);
    let position = i64::try_from(index)
        .unwrap_or(i64::MAX)
        .saturating_mul(SCALE);
    let distance = position.saturating_sub(center).unsigned_abs();
    let Ok(distance) = i64::try_from(distance) else {
        return 0;
    };
    if distance >= RADIUS {
        return 0;
    }
    let intensity = (RADIUS.saturating_sub(distance)).saturating_mul(255) / RADIUS;
    u8::try_from(intensity).unwrap_or(u8::MAX)
}

fn thinking_header_lines(header: &Line<'_>, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 0) else {
        return vec![Line::from(Span::styled("∴︎", theme::thinking_label_style()))];
    };

    wrap::adaptive_wrap_line(header, &WrapOptions::new(content_width))
}

fn thinking_body_lines(content: &str, width: u16) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, 0) else {
        return Vec::new();
    };

    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .map(|mut line| {
            for span in &mut line.line.spans {
                span.style = span.style.patch(theme::thinking_body_style());
            }
            line
        })
        .collect()
}

fn block_body_lines<F>(content: &str, width: u16, style_for_line: F) -> Vec<LinkedLine>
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
            lines.push(
                Line::from(Span::styled(
                    SHELL_OUTPUT_PREFIX,
                    theme::block_border_style(),
                ))
                .into(),
            );
            continue;
        }

        let wrapped = LinkedLine::annotate_urls(Line::from(Span::styled(
            normalized.clone(),
            style_for_line(&normalized),
        )))
        .wrap(
            &WrapOptions::new(content_width)
                .subsequent_indent(" ".repeat(tool_body_continuation_indent(&normalized))),
        );
        for wrapped_line in wrapped {
            lines.push(wrapped_line.prefix(Span::styled(
                SHELL_OUTPUT_PREFIX,
                theme::block_border_style(),
            )));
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

    #[test]
    fn saved_markdown_styles_survive_reload_and_narrow_wrapping() {
        let style = theme::inline_code_style().add_modifier(Modifier::BOLD | Modifier::ITALIC);
        let snapshot = mimir_memory::PluginDisplaySnapshot {
            plugin_id: "markdown".into(),
            title: "Answer".into(),
            revision: 1,
            anchor: mimir_memory::PluginSnapshotAnchor {
                turn: 0,
                part: 0,
                sequence: 0,
            },
            fallback: "code words".into(),
            lines: vec![mimir_memory::PluginSnapshotLine {
                spans: vec![mimir_memory::PluginSnapshotSpan {
                    text: "code words".into(),
                    tone: mimir_memory::PluginSnapshotTone::Normal,
                    emphasis: mimir_memory::PluginSnapshotEmphasis::Plain,
                    style: Some(style),
                    italic: false,
                    underline: false,
                    link: None,
                }],
            }],
        };
        let json = serde_json::to_string(&snapshot).unwrap();
        let restored = serde_json::from_str(&json).unwrap();
        for width in [8, 80] {
            let rows = plugin_snapshot_lines(&restored, width);
            let content = rows
                .iter()
                .skip(1)
                .flat_map(|row| &row.line.spans)
                .collect::<Vec<_>>();
            assert!(!content.is_empty());
            assert!(content.iter().all(|span| span.style == style));
            assert!(
                content
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect::<String>()
                    .contains("code")
            );
        }
    }

    #[test]
    fn saved_snapshot_links_pass_the_markdown_check() {
        let span = |text: &str, link: &str| mimir_memory::PluginSnapshotSpan {
            text: text.into(),
            tone: mimir_memory::PluginSnapshotTone::Normal,
            emphasis: mimir_memory::PluginSnapshotEmphasis::Plain,
            style: None,
            italic: true,
            underline: true,
            link: Some(link.into()),
        };
        let snapshot = mimir_memory::PluginDisplaySnapshot {
            plugin_id: "links".into(),
            title: "Links".into(),
            revision: 1,
            anchor: mimir_memory::PluginSnapshotAnchor {
                turn: 0,
                part: 0,
                sequence: 0,
            },
            fallback: String::new(),
            lines: vec![mimir_memory::PluginSnapshotLine {
                spans: vec![
                    span("docs", "https://example.com/docs"),
                    span(" run", "javascript:alert(1)"),
                ],
            }],
        };
        let rows = plugin_snapshot_lines(&snapshot, 80);
        let text = rows[1].text();
        let destinations = rows[1]
            .annotations
            .iter()
            .map(|link| (&text[link.range.clone()], link.destination.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(destinations, [("docs", "https://example.com/docs")]);
        assert!(
            rows[1].line.spans[1]
                .style
                .add_modifier
                .contains(Modifier::ITALIC | Modifier::UNDERLINED)
        );
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn transcript_cell_marker_background_semantic_role_matrix() {
        let assistant = assistant_message_lines("first\nsecond", 40);
        let assistant_text = assistant
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();
        assert_eq!(
            assistant_text,
            ["first", "second"],
            "assistant prose has no chrome"
        );

        let user = user_message_lines(&TextPart::from("hello"), 40);
        assert_eq!(user.len(), 1, "user row count");
        assert_eq!(line_text(&user[0].line), "> hello", "user marker text");
        assert_eq!(user[0].line.style.bg, None, "user row has no background");
        assert_eq!(
            user[0].line.spans[0].style.fg,
            Some(theme::success_color()),
            "user marker success role"
        );
        assert_eq!(
            user[0].line.spans[0].style.bg, None,
            "user marker has no background"
        );

        let branch = branch_summary_lines(
            "[BRANCH_SUMMARY]\n\n## Current objective\n- Preserve abandoned branch context.",
            48,
        );
        let area = Rect::new(0, 0, 48, u16::try_from(branch.len()).unwrap());
        let mut buffer = Buffer::empty(area);
        Paragraph::new(branch.into_iter().map(|line| line.line).collect::<Vec<_>>())
            .render(area, &mut buffer);
        for row in area.y..area.bottom() {
            assert!(
                (area.x..area.right()).all(|column| buffer[(column, row)].bg == theme::prompt_bg()),
                "branch summary row {row} background"
            );
        }
        assert_eq!(buffer[(2, 0)].symbol(), "[", "branch summary content inset");
    }

    #[test]
    fn narrow_assistant_rendering_keeps_prose_visible() {
        let committed = assistant_message_lines("hello", 1);
        let mut cache = StreamingAssistantMessageCache::default();
        let streaming = assistant_message_line_segments_streaming("hello", 1, &mut cache);

        assert_eq!(line_text(&committed[0].line), "h");
        assert_eq!(line_text(&streaming[0].lines[0]), "h");
    }

    #[test]
    fn assistant_message_keeps_markdown_blank_rows_without_a_gutter() {
        let lines = assistant_message_lines("## Section\nBody text", 40);
        let rendered = lines
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();

        assert_eq!(rendered, ["Section", "", "Body text"]);
    }

    #[test]
    fn system_message_uses_one_marker_with_aligned_continuations() {
        let lines = system_message_lines("MCP servers\n• docs: connected · http", 80);
        let rendered = lines
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();

        assert_eq!(rendered, ["◆︎ MCP servers", "  • docs: connected · http"]);
    }

    #[test]
    fn user_message_renders_markdown_and_at_text_literally() {
        let lines = user_message_lines(
            &TextPart::from("# Heading\n\n- **item** with [docs](https://example.com)\n@missing"),
            100,
        );
        let rendered = lines
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "> # Heading",
                "  ",
                "  - **item** with [docs](https://example.com)",
                "  @missing",
            ]
        );
        let missing = lines[3]
            .line
            .spans
            .iter()
            .find(|span| span.content.contains("@missing"))
            .expect("literal at text span");
        assert_ne!(missing.style.fg, Some(theme::link_color()));
        assert!(
            !missing
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        );
    }

    #[test]
    #[expect(
        clippy::single_range_in_vec_init,
        reason = "this is one selected mention span, intentionally an array containing a range"
    )]
    fn user_message_styles_only_exact_selected_mention_occurrence() {
        let content = TextPart::new("review @explore then @explore but not @missing", [21..29]);
        let lines = user_message_lines(&content, 100);
        let selected = lines[0]
            .line
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "@explore")
            .expect("selected occurrence span");
        assert_eq!(selected.style, theme::reference_mention_style());
        let unselected = lines[0]
            .line
            .spans
            .iter()
            .find(|span| span.content.contains("review @explore then "))
            .expect("unselected duplicate span");
        assert_eq!(unselected.style, theme::body_style());
        let missing = lines[0]
            .line
            .spans
            .iter()
            .find(|span| span.content.contains("@missing"))
            .expect("unselected mention span");
        assert_eq!(missing.style, theme::body_style());
    }

    #[test]
    fn user_message_plain_text_wraps_to_available_width() {
        const WIDTH: u16 = 8;
        let lines = user_message_lines(&TextPart::from("abcdefghijkl"), WIDTH);

        assert!(lines.len() > 1);
        assert!(
            lines
                .iter()
                .all(|line| line.line.width() <= usize::from(WIDTH))
        );
        assert_eq!(line_text(&lines[0].line), "> abcdef");
        assert_eq!(line_text(&lines[1].line), "  ghijkl");
    }

    #[test]
    fn user_message_styles_image_placeholders_like_references() {
        let lines = user_message_lines(&TextPart::from("[Image #1] whats on the image?"), 100);

        let placeholder = lines[0]
            .line
            .spans
            .iter()
            .filter(|span| span.style.fg == Some(theme::link_color()))
            .map(|span| span.content.as_ref())
            .collect::<String>();
        assert_eq!(placeholder, "[Image #1]");
        let placeholder_span = lines[0]
            .line
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "[Image #1]")
            .expect("image placeholder span");
        assert!(
            placeholder_span
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        );
        let prompt = lines[0]
            .line
            .spans
            .iter()
            .find(|span| span.content.contains("whats on the image?"))
            .expect("surrounding prompt span");
        assert_ne!(prompt.style.fg, Some(theme::link_color()));
    }

    #[test]
    fn assistant_wrapped_continuation_keeps_indent() {
        let lines = assistant_message_lines("- parent\n  - indented item text that wraps", 20);
        let rendered = lines
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.starts_with("    ")));
    }

    #[test]
    fn assistant_message_wraps_preformatted_lines_to_width() {
        const WIDTH: u16 = 32;
        let content =
            "```text\n/home/alice/.mimir/agent/sessions/long-artifact-name/tool-output.txt\n```";
        let committed = assistant_message_lines(content, WIDTH);
        let mut cache = StreamingAssistantMessageCache::default();
        let streaming = assistant_message_line_segments_streaming(content, WIDTH, &mut cache)
            .into_iter()
            .flat_map(|segment| segment.lines.iter().cloned().collect::<Vec<_>>())
            .collect::<Vec<_>>();

        assert!(committed.len() > 3, "the long path should wrap");
        assert!(
            committed
                .iter()
                .all(|line| line.line.width() <= usize::from(WIDTH))
        );
        assert_eq!(
            streaming,
            committed
                .into_iter()
                .map(|line| line.line)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn plan_ready_preview_is_bounded_and_terminal_safe_at_every_width() {
        for count in [1, 5, 7] {
            let preview = PlanReadyPreview {
                notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                name: "Structured plan".into(),
                overview: format!(
                    "Goal 界 e\u{301} {}\u{1b}[0m",
                    "meaningful summary ".repeat(30)
                ),
                steps: (1..=count.min(5))
                    .map(|index| mimir_types::PlanDeliveryStage {
                        title: format!(
                            "Build {index}\n and verify 界 e\u{301} {}\u{1b}[0m",
                            "long title ".repeat(30)
                        ),
                        body: format!("Outcome {index} {}\u{1b}[0m", "bounded detail ".repeat(30)),
                    })
                    .collect(),
                notes: vec![
                    mimir_types::PlanTab {
                        title: "Verification".into(),
                        body: "Run tests.".into(),
                    },
                    mimir_types::PlanTab {
                        title: "Risks".into(),
                        body: "Review migration.".into(),
                    },
                ],
                total_steps: count,
            };
            for width in [0, 1, 3, 4, 20, 40, 80, 120] {
                let rendered = plan_ready_lines(&preview, width);
                assert!(rendered.len() <= 8 + 2 * count.min(5) + usize::from(count > 5));
                assert!(
                    rendered
                        .iter()
                        .all(|line| line.line.width() <= usize::from(width))
                );
                let text = rendered
                    .iter()
                    .map(|line| line_text(&line.line))
                    .collect::<Vec<_>>()
                    .join("\n");
                assert!(!text.contains('\u{1b}'));
                assert!(!text.contains("Ctrl+T"));
                assert!(!text.contains('─'));
                if width >= 40 {
                    assert!(text.contains("Plan ready: Structured plan"));
                    assert!(text.contains("Delivery Plan"));
                    assert!(text.contains("1. Build 1 and verify"));
                    assert!(text.contains("Outcome 1"));
                    assert!(text.contains("Goal 界"));
                    assert!(text.contains("Verification: Run tests."));
                    assert!(text.contains("Risks: Review migration."));
                    assert!(text.contains("Ctrl+P to view full plan"));
                    assert_eq!(text.contains("… +2 steps"), count == 7);
                }
            }
        }
    }

    #[test]
    fn thinking_collapses_streamed_content() {
        let lines = thinking_lines(
            "checking the plan\nthen editing",
            80,
            ThinkingState::Streaming,
            false,
            61,
            54,
        );
        let rendered = lines
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();

        assert_eq!(rendered, ["∴︎ Thinking... (1m 01s)"]);
        assert!(!rendered.iter().any(|line| line.contains("checking")));
        assert!(lines[0].line.spans.iter().any(|span| {
            span.style
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        }));
        assert!(lines[0].line.spans.iter().all(|span| {
            !span
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::BOLD)
        }));
        assert!((0..9).any(|index| thinking_shimmer_intensity(54, index, 9) > 0));
    }

    #[test]
    fn live_thinking_shimmer_enters_left_exits_right_and_restarts_smoothly() {
        const TRACK_WIDTH: usize = 9;
        const SWEEP_END: u64 = 95;
        const PAUSE_END: u64 = 115;

        let visible_peak = |frame| {
            (0..TRACK_WIDTH)
                .max_by_key(|index| thinking_shimmer_intensity(frame, *index, TRACK_WIDTH))
        };
        let peaks = [20, 28, 36, 44, 52, 60, 68, 76]
            .map(|frame| visible_peak(frame).expect("non-empty shimmer track"));
        assert!(peaks.windows(2).all(|pair| pair[0] <= pair[1]), "{peaks:?}");

        for frame in 0..SWEEP_END {
            for index in 0..TRACK_WIDTH {
                let current = thinking_shimmer_intensity(frame, index, TRACK_WIDTH);
                let next = thinking_shimmer_intensity(frame + 1, index, TRACK_WIDTH);
                assert!(current.abs_diff(next) <= 14, "frame={frame} index={index}");
            }
        }

        assert!(
            (0..TRACK_WIDTH).all(|index| thinking_shimmer_intensity(0, index, TRACK_WIDTH) == 0)
        );
        assert!(thinking_shimmer_intensity(20, 0, TRACK_WIDTH) >= 250);
        assert!((0..TRACK_WIDTH).all(|index| thinking_shimmer_intensity(
            SWEEP_END,
            index,
            TRACK_WIDTH
        ) == 0));
        assert!((SWEEP_END..=PAUSE_END).all(|frame| {
            (0..TRACK_WIDTH).all(|index| thinking_shimmer_intensity(frame, index, TRACK_WIDTH) == 0)
        }));
        assert_eq!(thinking_shimmer_intensity(116, 0, TRACK_WIDTH), 0);
        assert!(thinking_shimmer_intensity(136, 0, TRACK_WIDTH) >= 250);

        let first = streaming_thinking_header(2, 0);
        let middle = streaming_thinking_header(2, 36);
        let paused = streaming_thinking_header(2, 104);
        assert_eq!(line_text(&first), line_text(&middle));
        assert_eq!(line_text(&middle), line_text(&paused));
        assert_eq!(first.spans[0].content.as_ref(), "∴︎");

        assert_eq!(
            theme::thinking_shimmer_style(u8::MAX).fg,
            Some(theme::info_highlight_color()),
            "peak shimmer should use the original accent glance",
        );
        assert!(
            theme::thinking_shimmer_style(u8::MAX)
                .add_modifier
                .contains(ratatui::style::Modifier::ITALIC)
        );
        assert!(
            !theme::thinking_shimmer_style(u8::MAX)
                .add_modifier
                .contains(ratatui::style::Modifier::DIM),
            "the glance comes from briefly lifting the label dimness",
        );
        assert_eq!(middle.spans[10].content.as_ref(), "...");
        assert_eq!(
            middle.spans[10].style,
            theme::thinking_label_style(),
            "ellipsis stays completely outside the shimmer track",
        );
        assert!(middle.spans.iter().all(|span| {
            !span
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::BOLD)
        }));
    }

    #[test]
    fn completed_thinking_persists_collapsed() {
        let lines = thinking_lines(
            "checked the plan",
            80,
            ThinkingState::Complete,
            false,
            3_661,
            99,
        );
        let rendered = lines
            .iter()
            .map(|line| line_text(&line.line))
            .collect::<Vec<_>>();

        assert_eq!(rendered, ["∴︎ Thought for 1h 01m 01s"]);
        assert!(!rendered.iter().any(|line| line.contains("checked")));
    }

    #[test]
    fn thinking_expands_raw_markdown_during_and_after_streaming() {
        for state in [ThinkingState::Streaming, ThinkingState::Complete] {
            let lines = thinking_lines(
                "**Inspecting context**\n\nchecking the plan\nthen editing",
                80,
                state,
                true,
                4,
                0,
            );
            let rendered = lines
                .iter()
                .map(|line| line_text(&line.line))
                .collect::<Vec<_>>();

            assert!(rendered[0].starts_with("∴︎ "));
            assert!(
                rendered
                    .iter()
                    .any(|line| line.contains("Inspecting context"))
            );
            assert!(
                rendered
                    .iter()
                    .any(|line| line.contains("checking the plan"))
            );
            assert!(rendered.iter().any(|line| line.contains("then editing")));
            assert!(!rendered.iter().any(|line| line.contains('│')));
            assert!(!rendered.iter().any(|line| line.contains("**")));

            assert!(
                lines
                    .iter()
                    .flat_map(|line| &line.line.spans)
                    .all(|span| span
                        .style
                        .add_modifier
                        .contains(ratatui::style::Modifier::DIM)),
                "expanded thinking spans stay dimmed"
            );
        }
    }
}
