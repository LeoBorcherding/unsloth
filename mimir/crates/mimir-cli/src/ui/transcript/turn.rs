use std::{sync::Arc, time::Duration};

use cersei_types::ThinkingKind;
use ratatui::text::{Line, Span};

use crate::state::{ToolStatus, Turn, TurnPart, TurnRole};

use super::{
    super::theme,
    cell::{StreamingAssistantMessageCache, ThinkingState, TranscriptCell},
    compaction::compaction_lines,
    tool::{
        ToolOutputMode, grouped_exploration_lines, grouped_subagent_wait_lines,
        tool_is_groupable_exploration, tool_is_waiting_for_subagent,
    },
};

#[derive(Debug, Default, Clone)]
pub(super) struct LivePartsRenderCache {
    assistant_markdown: StreamingAssistantMessageCache,
}

pub(super) fn assistant_turns_connect(current: &Turn, next: &Turn) -> bool {
    current.role == TurnRole::Assistant
        && next.role == TurnRole::Assistant
        && !assistant_turn_closes_rail(current)
}

pub(super) fn assistant_turn_closes_rail(turn: &Turn) -> bool {
    turn.parts
        .last()
        .is_some_and(|part| matches!(part, TurnPart::WorkDuration(_)))
}

pub(super) fn separator_before_live_turn(last_turn: Option<&Turn>) -> Line<'static> {
    if last_turn
        .is_some_and(|turn| turn.role == TurnRole::Assistant && !assistant_turn_closes_rail(turn))
    {
        rail_gap_line()
    } else {
        Line::default()
    }
}

#[cfg(test)]
pub(super) fn turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    turn_lines_with_mode(turn, width, ToolOutputMode::Preview)
}

pub(super) fn turn_lines_with_mode(
    turn: &Turn,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    match turn.role {
        TurnRole::User => user_turn_lines(turn, width),
        TurnRole::Assistant => {
            render_parts(&turn.parts, width, output_mode, ThinkingState::Complete)
        }
        TurnRole::System => system_turn_lines(turn, width, output_mode),
    }
}

fn user_turn_lines(turn: &Turn, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (index, part) in turn.parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(TranscriptCell::User { content }.display_lines(width));
            }
            TurnPart::Shell(transcript) => {
                lines.extend(TranscriptCell::Shell { transcript }.display_lines(width));
            }
            TurnPart::Thinking(_)
            | TurnPart::SubagentCompletion(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::BranchSummary(_)
            | TurnPart::Compaction(_) => {}
        }
        if index + 1 < turn.parts.len() {
            lines.push(Line::default());
        }
    }
    lines
}

fn system_turn_lines(turn: &Turn, width: u16, output_mode: ToolOutputMode) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (index, part) in turn.parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(TranscriptCell::System { content }.display_lines(width));
            }
            TurnPart::SubagentCompletion(completion) => {
                lines.extend(
                    TranscriptCell::SubagentCompletion {
                        completion,
                        output_mode,
                    }
                    .display_lines(width),
                );
            }
            TurnPart::Compaction(result) => {
                lines.extend(compaction_lines(result, width, output_mode));
            }
            TurnPart::BranchSummary(content) => {
                lines.extend(TranscriptCell::BranchSummary { content }.display_lines(width));
            }
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_) => {}
        }
        if index + 1 < turn.parts.len() {
            push_blank_if_needed(&mut lines);
        }
    }
    lines
}

pub(super) fn render_parts(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    render_parts_without_live_cache(parts, width, output_mode, thinking_state)
}

fn render_parts_without_live_cache(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut rendered_part = false;
    let mut index = 0usize;
    while let Some(part) = parts.get(index) {
        if let Some((tools, next_index)) = subagent_wait_group_at(parts, index) {
            let part_lines = grouped_subagent_wait_lines(&tools, width, output_mode);
            if !part_lines.is_empty() {
                if rendered_part {
                    push_rail_gap_if_needed(&mut lines);
                }
                lines.extend(part_lines);
                rendered_part = true;
            }
            index = next_index;
            continue;
        }
        if let Some((tools, next_index)) = exploration_group_at(parts, index) {
            let part_lines = grouped_exploration_lines(&tools, width, output_mode);
            if !part_lines.is_empty() {
                if rendered_part {
                    push_rail_gap_if_needed(&mut lines);
                }
                lines.extend(part_lines);
                rendered_part = true;
            }
            index = next_index;
            continue;
        }

        let render_active_text = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Text(_))
            && index + 1 == parts.len();
        let render_active_thinking = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Thinking(_))
            && index + 1 == parts.len();
        let part_lines = match part {
            TurnPart::Text(content) if render_active_text => TranscriptCell::Assistant {
                content,
                show_marker: true,
            }
            .display_lines(width),
            TurnPart::Text(content) => TranscriptCell::Assistant {
                content,
                show_marker: true,
            }
            .display_lines(width),
            TurnPart::Thinking(thinking)
                if render_active_thinking || thinking.kind == ThinkingKind::Summary =>
            {
                TranscriptCell::Thinking {
                    content: &thinking.content,
                    state: thinking_state,
                    expanded: thinking.kind == ThinkingKind::Summary,
                    kind: thinking.kind,
                }
                .display_lines(width)
            }
            TurnPart::Tool(tool) => TranscriptCell::Tool { tool, output_mode }.display_lines(width),
            TurnPart::PlanReady(preview) => {
                TranscriptCell::PlanReady { preview }.display_lines(width)
            }
            TurnPart::WorkDuration(duration) => work_duration_lines(*duration, width),
            TurnPart::Thinking(_)
            | TurnPart::SubagentCompletion(_)
            | TurnPart::Shell(_)
            | TurnPart::Compaction(_)
            | TurnPart::BranchSummary(_) => Vec::new(),
        };
        let rendered_active_thinking = render_active_thinking && !part_lines.is_empty();
        if !part_lines.is_empty() {
            if rendered_part {
                push_rail_gap_if_needed(&mut lines);
            }
            lines.extend(part_lines);
            rendered_part = true;
        }
        if rendered_active_thinking {
            push_rail_gap_if_needed(&mut lines);
        }
        index = index.saturating_add(1);
    }
    lines
}

pub(super) fn render_live_parts_segments_with_cache(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
    live_cache: &mut LivePartsRenderCache,
) -> Vec<Arc<[Line<'static>]>> {
    let mut segments = Vec::new();
    let mut rendered_part = false;
    let mut index = 0usize;
    while let Some(part) = parts.get(index) {
        if let Some((tools, next_index)) = subagent_wait_group_at(parts, index) {
            let part_lines = grouped_subagent_wait_lines(&tools, width, output_mode);
            if !part_lines.is_empty() {
                push_part_segments(
                    &mut segments,
                    &mut rendered_part,
                    vec![shared_lines(part_lines)],
                );
            }
            index = next_index;
            continue;
        }
        if let Some((tools, next_index)) = exploration_group_at(parts, index) {
            let part_lines = grouped_exploration_lines(&tools, width, output_mode);
            if !part_lines.is_empty() {
                push_part_segments(
                    &mut segments,
                    &mut rendered_part,
                    vec![shared_lines(part_lines)],
                );
            }
            index = next_index;
            continue;
        }

        let render_active_text = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Text(_))
            && index + 1 == parts.len();
        let render_active_thinking = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Thinking(_))
            && index + 1 == parts.len();
        let part_segments = match part {
            TurnPart::Text(content) if render_active_text => {
                let cell = TranscriptCell::Assistant {
                    content,
                    show_marker: true,
                };
                cell.display_line_segments_streaming(width, &mut live_cache.assistant_markdown)
            }
            TurnPart::Text(content) => vec![shared_lines(
                TranscriptCell::Assistant {
                    content,
                    show_marker: true,
                }
                .display_lines(width),
            )],
            TurnPart::Thinking(thinking)
                if render_active_thinking || thinking.kind == ThinkingKind::Summary =>
            {
                vec![shared_lines(
                    TranscriptCell::Thinking {
                        content: &thinking.content,
                        state: thinking_state,
                        expanded: thinking.kind == ThinkingKind::Summary,
                        kind: thinking.kind,
                    }
                    .display_lines(width),
                )]
            }
            TurnPart::Tool(tool) => vec![shared_lines(
                TranscriptCell::Tool { tool, output_mode }.display_lines(width),
            )],
            TurnPart::PlanReady(preview) => {
                vec![shared_lines(
                    TranscriptCell::PlanReady { preview }.display_lines(width),
                )]
            }
            TurnPart::WorkDuration(duration) => {
                vec![shared_lines(work_duration_lines(*duration, width))]
            }
            TurnPart::Thinking(_)
            | TurnPart::SubagentCompletion(_)
            | TurnPart::Shell(_)
            | TurnPart::Compaction(_)
            | TurnPart::BranchSummary(_) => Vec::new(),
        };
        let rendered_active_thinking =
            render_active_thinking && part_segments_have_lines(&part_segments);
        if part_segments_have_lines(&part_segments) {
            push_part_segments(&mut segments, &mut rendered_part, part_segments);
        }
        if rendered_active_thinking {
            push_segment_rail_gap_if_needed(&mut segments);
        }
        index = index.saturating_add(1);
    }
    segments
}

fn push_part_segments(
    segments: &mut Vec<Arc<[Line<'static>]>>,
    rendered_part: &mut bool,
    part_segments: Vec<Arc<[Line<'static>]>>,
) {
    if *rendered_part {
        push_segment_rail_gap_if_needed(segments);
    }
    segments.extend(
        part_segments
            .into_iter()
            .filter(|segment| !segment.is_empty()),
    );
    *rendered_part = true;
}

fn push_segment_rail_gap_if_needed(segments: &mut Vec<Arc<[Line<'static>]>>) {
    if segments
        .last()
        .and_then(|segment| segment.last())
        .is_some_and(|line| !line.spans.is_empty())
    {
        segments.push(shared_lines(vec![rail_gap_line()]));
    }
}

fn part_segments_have_lines(segments: &[Arc<[Line<'static>]>]) -> bool {
    segments.iter().any(|segment| !segment.is_empty())
}

fn shared_lines(lines: Vec<Line<'static>>) -> Arc<[Line<'static>]> {
    Arc::from(lines.into_boxed_slice())
}

fn push_blank_if_needed(lines: &mut Vec<Line<'static>>) {
    if lines.last().is_some_and(|line| !line.spans.is_empty()) {
        lines.push(Line::default());
    }
}

fn push_rail_gap_if_needed(lines: &mut Vec<Line<'static>>) {
    if lines.last().is_some_and(|line| !line.spans.is_empty()) {
        lines.push(rail_gap_line());
    }
}

pub(super) fn rail_gap_line() -> Line<'static> {
    Line::from(Span::styled("│", theme::block_border_style()))
}

fn exploration_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let (tools, index) = contiguous_tool_group(parts, start, tool_is_groupable_exploration);
    (!tools.is_empty()).then_some((tools, index))
}

fn subagent_wait_group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&crate::state::ToolCall>, usize)> {
    let (tools, index) = contiguous_tool_group(parts, start, tool_is_waiting_for_subagent);
    (tools.len() >= 2).then_some((tools, index))
}

fn contiguous_tool_group(
    parts: &[TurnPart],
    start: usize,
    predicate: fn(&crate::state::ToolCall) -> bool,
) -> (Vec<&crate::state::ToolCall>, usize) {
    let mut tools = Vec::new();
    let mut index = start;
    let group_id = match parts.get(start) {
        Some(TurnPart::Tool(tool)) => tool.transcript_group_id.as_deref(),
        _ => None,
    };
    while let Some(TurnPart::Tool(tool)) = parts.get(index) {
        if !predicate(tool) {
            break;
        }
        match group_id {
            Some(group_id)
                if tool.transcript_group_id.as_deref() != Some(group_id)
                    && !(tool.transcript_group_id.is_none()
                        && matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running)) =>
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
