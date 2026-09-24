use crate::ui::hyperlink::LinkedLine;
use std::{collections::HashMap, sync::Arc, time::Duration};

use crate::state::{ToolStatus, Turn, TurnPart, TurnRole};
use ratatui::text::{Line, Span};

use super::{
    super::theme,
    RenderedSegment,
    cell::{
        StreamingAssistantMessageCache, ThinkingState, TranscriptCell,
        active_thinking_header_lines, user_message_lines,
    },
    compaction::compaction_lines,
    tool::{
        ToolOutputMode, grouped_exploration_lines, grouped_subagent_lines,
        tool_is_groupable_exploration, tool_is_groupable_subagent, tool_lines,
    },
};

#[cfg(test)]
thread_local! {
    static TEXT_RENDER_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn text_render_count() -> usize {
    TEXT_RENDER_COUNT.get()
}

// Only these parts change presentation between preview and expanded transcript.
pub(super) fn parts_output_mode(
    parts: &[TurnPart],
    mode: ToolOutputMode,
) -> Option<ToolOutputMode> {
    parts
        .iter()
        .any(|part| {
            matches!(
                part,
                TurnPart::Tool(_) | TurnPart::Checkpoint(_) | TurnPart::SubagentNotice(_)
            )
        })
        .then_some(mode)
}

#[derive(Debug, Default, Clone)]
pub(super) struct PartsRenderCache {
    assistant_markdown: StreamingAssistantMessageCache,
    configuration: Option<(u16, ToolOutputMode, u64)>,
    blocks: HashMap<usize, CachedBlock>,
}

#[derive(Debug, Clone)]
struct CachedBlock {
    source: Vec<TurnPart>,
    segments: Vec<RenderedSegment>,
}

impl PartsRenderCache {
    pub(super) fn prepare(&mut self, width: u16, mode: ToolOutputMode, count: usize) {
        let configuration = (width, mode, theme::theme_revision());
        if let Some((old_width, old_mode, old_theme)) = self.configuration {
            if old_width != width || old_theme != configuration.2 {
                self.blocks.clear();
            } else if old_mode != mode {
                self.blocks
                    .retain(|_, block| parts_output_mode(&block.source, mode).is_none());
            }
        }
        self.configuration = Some(configuration);
        self.blocks.retain(|index, _| *index < count);
    }

    fn get(&self, index: usize, source: &[TurnPart]) -> Option<Vec<RenderedSegment>> {
        self.blocks
            .get(&index)
            .filter(|block| block.source == source)
            .map(|block| block.segments.clone())
    }

    fn insert(&mut self, index: usize, source: &[TurnPart], segments: &[RenderedSegment]) {
        self.blocks.insert(
            index,
            CachedBlock {
                source: source.to_vec(),
                segments: segments.to_vec(),
            },
        );
    }
}

#[cfg(test)]
pub(super) fn turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    turn_lines_with_mode(turn, width, ToolOutputMode::Preview)
}

#[cfg(test)]
pub(super) fn turn_lines_with_mode(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    render_turn(turn, width, output_mode).lines.to_vec()
}

pub(super) fn render_turn(turn: &Turn, width: u16, output_mode: ToolOutputMode) -> RenderedSegment {
    combine_segments(render_turn_segments(turn, width, output_mode, None))
}

pub(super) fn render_turn_segments(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
    mut cache: Option<&mut PartsRenderCache>,
) -> Vec<RenderedSegment> {
    match turn.role {
        TurnRole::User => {
            if let Some(cache) = cache.as_deref_mut() {
                cache.prepare(width, output_mode, turn.parts.len());
                if let Some(segments) = cache.get(0, &turn.parts) {
                    return segments;
                }
            }
            let segments = vec![user_turn_lines(turn, width).into()];
            if let Some(cache) = cache {
                cache.insert(0, &turn.parts, &segments);
            }
            segments
        }
        TurnRole::Assistant => {
            render_part_segments(
                &turn.parts,
                width,
                output_mode,
                ThinkingState::Complete,
                cache,
            )
            .0
        }
        TurnRole::System => system_turn_segments(turn, width, output_mode, cache),
    }
}

fn combine_segments(segments: Vec<RenderedSegment>) -> RenderedSegment {
    let mut lines = Vec::new();
    let mut pending_headers = Vec::new();
    let mut annotations = Vec::new();
    for segment in segments {
        pending_headers.extend(segment.pending_headers.iter().map(|row| lines.len() + row));
        annotations.extend(segment.annotations.iter().cloned().map(|mut link| {
            link.row += lines.len();
            link
        }));
        lines.extend(segment.lines.iter().cloned());
    }
    RenderedSegment {
        lines: lines.into(),
        pending_headers,
        annotations: annotations.into(),
    }
}

fn user_turn_lines(turn: &Turn, width: u16) -> Vec<LinkedLine> {
    let mut lines = Vec::new();
    for (index, part) in turn.parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(user_message_lines(content, width));
            }
            TurnPart::Shell(transcript) => {
                lines.extend(TranscriptCell::Shell { transcript }.display_lines(width));
            }
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::SubagentNotice(_)
            | TurnPart::PluginSnapshot(_)
            | TurnPart::PluginNotices(_)
            | TurnPart::BranchSummary(_)
            | TurnPart::Checkpoint(_) => {}
        }
        if index + 1 < turn.parts.len() {
            lines.push(LinkedLine::default());
        }
    }
    lines
}

fn system_turn_segments(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
    mut cache: Option<&mut PartsRenderCache>,
) -> Vec<RenderedSegment> {
    if let Some(cache) = cache.as_deref_mut() {
        cache.prepare(width, output_mode, turn.parts.len());
    }
    let mut segments = Vec::new();
    let mut rendered_part = false;
    let mut index = 0;
    while let Some(part) = turn.parts.get(index) {
        let group = completion_group_at(&turn.parts, index);
        let next = group.as_ref().map_or(index + 1, |(_, next)| *next);
        let source = &turn.parts[index..next];
        if let Some(cached) = cache.as_deref().and_then(|cache| cache.get(index, source)) {
            push_part_segments(&mut segments, &mut rendered_part, cached);
            index = next;
            continue;
        }
        let segment = if let Some((notices, _)) = group {
            super::subagent_notice::completion_lines(&notices, width, output_mode)
        } else {
            match part {
                TurnPart::Text(content) => TranscriptCell::System {
                    content: content.content(),
                }
                .display_lines(width)
                .into(),
                TurnPart::Checkpoint(notice) => compaction_lines(notice, width, output_mode).into(),
                TurnPart::SubagentNotice(notice) => {
                    super::subagent_notice::notice_lines(notice, width, output_mode)
                }
                TurnPart::BranchSummary(content) => TranscriptCell::BranchSummary { content }
                    .display_lines(width)
                    .into(),
                TurnPart::PluginNotices(notices) => plugin_notice_lines(notices, width),
                _ => {
                    index = next;
                    continue;
                }
            }
        };
        if let Some(cache) = cache.as_deref_mut() {
            cache.insert(index, source, std::slice::from_ref(&segment));
        }
        push_rendered_part(&mut segments, &mut rendered_part, segment);
        index = next;
    }
    segments
}

#[cfg(test)]
pub(super) fn render_parts(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    combine_segments(render_part_segments(parts, width, output_mode, thinking_state, None).0)
        .lines
        .to_vec()
}

pub(super) fn render_live_parts_segments_with_cache(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
    live_cache: &mut PartsRenderCache,
) -> (Vec<RenderedSegment>, Option<usize>) {
    render_part_segments(parts, width, output_mode, thinking_state, Some(live_cache))
}

// Background notices retain chronological positions without owning foreground activity.
fn foreground_part_index(parts: &[TurnPart]) -> Option<usize> {
    parts
        .iter()
        .rposition(|part| !matches!(part, TurnPart::SubagentNotice(_)))
}

pub(super) fn render_active_thinking_segment(
    parts: &[TurnPart],
    width: u16,
) -> Option<Arc<[Line<'static>]>> {
    let TurnPart::Thinking(thinking) = &parts[foreground_part_index(parts)?] else {
        return None;
    };
    thinking.is_active().then(|| {
        Arc::from(active_thinking_header_lines(
            width,
            thinking.duration_ms() / 1_000,
            thinking.animation_tick(),
        ))
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "the exhaustive part dispatch keeps cache reuse and layout ordering together"
)]
fn render_part_segments(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
    mut live_cache: Option<&mut PartsRenderCache>,
) -> (Vec<RenderedSegment>, Option<usize>) {
    let mut segments = Vec::new();
    if let Some(cache) = live_cache.as_deref_mut() {
        cache.prepare(width, output_mode, parts.len());
    }

    let foreground_index = foreground_part_index(parts);
    let mut active_thinking_segment = None;
    let mut rendered_part = false;
    let mut index = 0usize;
    while let Some(part) = parts.get(index) {
        if let Some((rendered, next)) =
            render_group_at(parts, index, width, output_mode, live_cache.as_deref_mut())
        {
            push_rendered_part(&mut segments, &mut rendered_part, rendered);
            index = next;
            continue;
        }

        let is_foreground_part = Some(index) == foreground_index;
        let render_active_text = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Text(_))
            && is_foreground_part;
        let render_active_thinking = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Thinking(thinking) if thinking.is_active())
            && is_foreground_part;
        // Active markdown and thinking have their own incremental/time-dependent rendering.
        let cacheable = !render_active_text
            && !matches!(part, TurnPart::Thinking(thinking) if thinking.is_active());
        let source = std::slice::from_ref(part);
        if cacheable
            && let Some(cached) = live_cache
                .as_deref()
                .and_then(|cache| cache.get(index, source))
        {
            if part_segments_have_lines(&cached) {
                push_part_segments(&mut segments, &mut rendered_part, cached);
            }
            index += 1;
            continue;
        }
        #[cfg(test)]
        if matches!(part, TurnPart::Text(_)) && !render_active_text {
            TEXT_RENDER_COUNT.set(TEXT_RENDER_COUNT.get() + 1);
        }
        let part_segments = match part {
            TurnPart::Text(content) if render_active_text => {
                let cell = TranscriptCell::Assistant {
                    content: content.content(),
                };
                match live_cache.as_deref_mut() {
                    Some(cache) => {
                        cell.display_line_segments_streaming(width, &mut cache.assistant_markdown)
                    }
                    None => vec![RenderedSegment::from(cell.display_lines(width))],
                }
            }
            TurnPart::Text(content) => vec![RenderedSegment::from(
                TranscriptCell::Assistant {
                    content: content.content(),
                }
                .display_lines(width),
            )],
            // Live parts are dropped at commit; do not flash them meanwhile.
            TurnPart::Thinking(thinking) if thinking.is_negligible() => Vec::new(),
            TurnPart::Thinking(thinking) if render_active_thinking => active_thinking_segments(
                &thinking.content,
                thinking.is_expanded(),
                thinking.duration_ms(),
                thinking.animation_tick(),
                width,
            ),
            TurnPart::Thinking(thinking) => {
                vec![RenderedSegment::from(thinking_lines(
                    &thinking.content,
                    thinking.is_active(),
                    thinking.is_expanded(),
                    thinking.duration_ms(),
                    thinking.animation_tick(),
                    width,
                ))]
            }
            TurnPart::SubagentNotice(notice) => vec![super::subagent_notice::notice_lines(
                notice,
                width,
                output_mode,
            )],
            TurnPart::PluginSnapshot(snapshot) => vec![RenderedSegment::from(
                TranscriptCell::PluginSnapshot { snapshot }.display_lines(width),
            )],
            TurnPart::Tool(tool) => vec![tool_lines(tool, width, output_mode)],
            TurnPart::PlanReady(preview) => vec![RenderedSegment::from(
                TranscriptCell::PlanReady { preview }.display_lines(width),
            )],
            TurnPart::WorkDuration(duration) => {
                vec![RenderedSegment::from(work_duration_lines(*duration, width))]
            }
            TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::BranchSummary(_)
            | TurnPart::PluginNotices(_) => Vec::new(),
        };
        if cacheable && let Some(cache) = live_cache.as_deref_mut() {
            cache.insert(index, source, &part_segments);
        }
        let rendered_active_thinking =
            render_active_thinking && part_segments_have_lines(&part_segments);
        if part_segments_have_lines(&part_segments) {
            let part_start = push_part_segments(&mut segments, &mut rendered_part, part_segments);
            if render_active_thinking {
                active_thinking_segment = part_start;
            }
        }
        if rendered_active_thinking {
            push_segment_gap_if_needed(&mut segments);
        }
        index = index.saturating_add(1);
    }
    (segments, active_thinking_segment)
}
fn active_thinking_segments(
    content: &str,
    expanded: bool,
    duration_ms: u64,
    animation_tick: u64,
    width: u16,
) -> Vec<RenderedSegment> {
    let header = active_thinking_header_lines(width, duration_ms / 1_000, animation_tick);
    let mut lines = thinking_lines(content, true, expanded, duration_ms, animation_tick, width);
    let body = lines.split_off(header.len().min(lines.len()));
    let mut segments = vec![RenderedSegment::from(header)];
    if !body.is_empty() {
        segments.push(RenderedSegment::from(body));
    }
    segments
}

fn thinking_lines(
    content: &str,
    is_active: bool,
    expanded: bool,
    duration_ms: u64,
    animation_tick: u64,
    width: u16,
) -> Vec<LinkedLine> {
    TranscriptCell::Thinking {
        content,
        state: if is_active {
            ThinkingState::Streaming
        } else {
            ThinkingState::Complete
        },
        expanded,
        elapsed_secs: duration_ms / 1_000,
        animation_tick,
    }
    .display_lines(width)
}

/// One compact row per delivered plugin notice; bodies stay model-only.
fn plugin_notice_lines(notices: &[crate::state::PluginNoticeRow], width: u16) -> RenderedSegment {
    use crate::ui::{subagents::single_line, text::width::truncate_to_width};
    notices
        .iter()
        .map(|notice| {
            LinkedLine::from(Line::from(vec![
                Span::styled(
                    truncate_to_width("◇ ", usize::from(width)),
                    theme::system_marker_style(),
                ),
                Span::styled(
                    truncate_to_width(
                        &format!(
                            "{}: {}",
                            single_line(&notice.plugin),
                            single_line(&notice.title)
                        ),
                        usize::from(width.saturating_sub(2)),
                    ),
                    theme::muted_style(),
                ),
            ]))
        })
        .collect::<Vec<_>>()
        .into()
}

fn push_rendered_part(
    segments: &mut Vec<RenderedSegment>,
    rendered_part: &mut bool,
    segment: RenderedSegment,
) {
    if !segment.lines.is_empty() {
        push_part_segments(segments, rendered_part, vec![segment]);
    }
}

fn push_part_segments(
    segments: &mut Vec<RenderedSegment>,
    rendered_part: &mut bool,
    part_segments: Vec<RenderedSegment>,
) -> Option<usize> {
    if *rendered_part {
        push_segment_gap_if_needed(segments);
    }
    let start = segments.len();
    segments.extend(
        part_segments
            .into_iter()
            .filter(|segment| !segment.lines.is_empty()),
    );
    if segments.len() == start {
        return None;
    }
    *rendered_part = true;
    Some(start)
}

fn push_segment_gap_if_needed(segments: &mut Vec<RenderedSegment>) {
    if segments
        .last()
        .and_then(|segment| segment.lines.last())
        .is_some_and(|line| !line.spans.is_empty())
    {
        segments.push(RenderedSegment::from(vec![Line::default()]));
    }
}

fn part_segments_have_lines(segments: &[RenderedSegment]) -> bool {
    segments.iter().any(|segment| !segment.lines.is_empty())
}

fn render_group_at(
    parts: &[TurnPart],
    index: usize,
    width: u16,
    output_mode: ToolOutputMode,
    cache: Option<&mut PartsRenderCache>,
) -> Option<(RenderedSegment, usize)> {
    if let Some((tools, next)) = super::tool::retained::group_at(parts, index) {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                super::tool::shell_lines(&tools, width, output_mode)
            }),
            next,
        ));
    }

    if let Some((notices, next)) = completion_group_at(parts, index) {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                super::subagent_notice::completion_lines(&notices, width, output_mode)
            }),
            next,
        ));
    }
    if let Some((tools, next)) = subagent_group_at(parts, index) {
        return Some((
            cached_group(cache, index, &parts[index..next], || {
                grouped_subagent_lines(&tools, width, output_mode)
            }),
            next,
        ));
    }
    exploration_group_at(parts, index).map(|(tools, next)| {
        (
            cached_group(cache, index, &parts[index..next], || {
                grouped_exploration_lines(&tools, width, output_mode)
            }),
            next,
        )
    })
}

fn cached_group(
    cache: Option<&mut PartsRenderCache>,
    index: usize,
    source: &[TurnPart],
    render: impl FnOnce() -> RenderedSegment,
) -> RenderedSegment {
    if let Some(cached) = cache.as_deref().and_then(|cache| cache.get(index, source)) {
        return cached.into_iter().next().expect("one group segment");
    }
    let rendered = render();
    if let Some(cache) = cache {
        cache.insert(index, source, std::slice::from_ref(&rendered));
    }
    rendered
}

fn completion_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::SubagentNotice>, usize)> {
    let notices = parts[start..]
        .iter()
        .map_while(|part| match part {
            TurnPart::SubagentNotice(notice @ crate::state::SubagentNotice::Completion { .. }) => {
                Some(notice)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let next = start + notices.len();
    (!notices.is_empty()).then_some((notices, next))
}

fn exploration_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let (tools, index) = contiguous_tool_group(parts, start, tool_is_groupable_exploration, true);
    (!tools.is_empty()).then_some((tools, index))
}

fn subagent_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let (tools, index) = contiguous_tool_group(parts, start, tool_is_groupable_subagent, false);
    (!tools.is_empty()).then_some((tools, index))
}

fn contiguous_tool_group(
    parts: &[TurnPart],
    start: usize,
    predicate: fn(&crate::state::ToolCall) -> bool,
    bridge_active_without_group_id: bool,
) -> (Vec<&crate::state::ToolCall>, usize) {
    let mut tools = Vec::new();
    let mut index = start;
    let group_id = match parts.get(start) {
        Some(TurnPart::Tool(tool)) => tool.transcript_group_id.as_deref(),
        _ => None,
    };
    while let Some(TurnPart::Tool(tool)) = parts.get(index) {
        if !predicate(tool) || super::tool::retained::group_at(parts, index).is_some() {
            break;
        }
        match group_id {
            Some(group_id)
                if tool.transcript_group_id.as_deref() != Some(group_id)
                    && !(bridge_active_without_group_id
                        && tool.transcript_group_id.is_none()
                        && (tool.status == ToolStatus::Running
                            || tool.is_provisionally_completed())) =>
            {
                break;
            }
            None if tool.transcript_group_id.is_some() => break,
            Some(_) | None => {}
        }
        tools.push(tool);
        index = index.saturating_add(1);
    }
    (tools, index)
}

fn work_duration_lines(duration: Duration, width: u16) -> Vec<Line<'static>> {
    let width = usize::from(width);
    if width == 0 {
        return Vec::new();
    }

    let prefix = "└─";
    if width <= prefix.chars().count() {
        return vec![Line::from(Span::styled(
            take_chars(prefix, width),
            theme::block_border_style(),
        ))];
    }

    let label = format!(" Worked for {} ", format_work_duration(duration));
    let prefix_width = prefix.chars().count();
    let available = width.saturating_sub(prefix_width);
    let mut spans = vec![Span::styled(prefix, theme::block_border_style())];
    let label_width = label.chars().count();
    if label_width >= available {
        spans.push(Span::styled(
            take_chars(&label, available),
            theme::body_style(),
        ));
    } else {
        spans.push(Span::styled(label, theme::body_style()));
        spans.push(Span::styled(
            "─".repeat(available - label_width),
            theme::block_border_style(),
        ));
    }

    vec![Line::from(spans)]
}

fn format_work_duration(duration: Duration) -> String {
    let total_seconds = duration.as_secs().max(1);
    let seconds = total_seconds % 60;
    let total_minutes = total_seconds / 60;
    if total_minutes == 0 {
        return format!("{seconds}s");
    }
    let minutes = total_minutes % 60;
    let hours = total_minutes / 60;
    if hours == 0 {
        return format!("{minutes}m {seconds:02}s");
    }
    format!("{hours}h {minutes:02}m {seconds:02}s")
}

fn take_chars(text: &str, width: usize) -> String {
    text.chars().take(width).collect()
}
