use ratatui::text::Line;

use crate::{
    app::App,
    state::{Turn, TurnPart, TurnRole},
};

use super::{
    cell::{ThinkingState, TranscriptCell},
    compaction::compaction_lines,
    tool::ToolOutputMode,
};

pub(super) fn committed_turn_lines(
    app: &App,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    for turn in &app.state.transcript.turns {
        lines.extend(turn_lines_with_mode(turn, width, output_mode));
        lines.push(Line::default());
    }

    lines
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
            TurnPart::Bash(transcript) => {
                lines.extend(TranscriptCell::Bash { transcript }.display_lines(width));
            }
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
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
            TurnPart::Compaction(result) => {
                lines.extend(compaction_lines(result, width, output_mode));
            }
            TurnPart::BranchSummary(content) => {
                lines.extend(TranscriptCell::BranchSummary { content }.display_lines(width));
            }
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::Bash(_) => {}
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
    let mut lines = Vec::new();
    let mut showed_assistant_marker = false;
    for (index, part) in parts.iter().enumerate() {
        match part {
            TurnPart::Text(content) => {
                lines.extend(
                    TranscriptCell::Assistant {
                        content,
                        show_marker: !showed_assistant_marker,
                    }
                    .display_lines(width),
                );
                showed_assistant_marker = true;
            }
            TurnPart::Thinking(content) => {
                push_blank_if_needed(&mut lines);
                lines.extend(
                    TranscriptCell::Thinking {
                        content,
                        state: thinking_state,
                        expanded: false,
                    }
                    .display_lines(width),
                );
            }
            TurnPart::Tool(tool) => {
                push_blank_if_needed(&mut lines);
                lines.extend(TranscriptCell::Tool { tool, output_mode }.display_lines(width));
            }
            TurnPart::PlanReady(preview) => {
                push_blank_if_needed(&mut lines);
                lines.extend(TranscriptCell::PlanReady { preview }.display_lines(width));
            }
            TurnPart::Bash(_) | TurnPart::Compaction(_) | TurnPart::BranchSummary(_) => {}
        }
        let trailing_streaming_thinking = matches!(thinking_state, ThinkingState::Streaming)
            && matches!(part, TurnPart::Thinking(_));
        if matches!(part, TurnPart::Thinking(_) | TurnPart::Tool(_))
            && (index + 1 < parts.len() || trailing_streaming_thinking)
        {
            push_blank_if_needed(&mut lines);
        }
    }
    lines
}

pub(super) fn render_live_parts(
    parts: &[TurnPart],
    width: u16,
    output_mode: ToolOutputMode,
    thinking_state: ThinkingState,
) -> Vec<Line<'static>> {
    render_parts(parts, width, output_mode, thinking_state)
}

fn push_blank_if_needed(lines: &mut Vec<Line<'static>>) {
    if lines.last().is_some_and(|line| !line.spans.is_empty()) {
        lines.push(Line::default());
    }
}
