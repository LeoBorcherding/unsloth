use ratatui::{
    layout::Alignment,
    text::{Line, Span},
};

use crate::{app::App, state::TurnRole, ui::theme};

use super::{
    append_live_tail_lines, cache::TranscriptRenderCache, tool::ToolOutputMode,
    turn::turn_lines_with_mode,
};

pub(super) fn latest_assistant_transcript_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the latest response",
        "Showing latest response • Ctrl+N show more",
        width,
    );
    lines.push(Line::default());

    if let Some(response_lines) = latest_response_lines(app, width) {
        lines.extend(response_lines);
    } else {
        lines.push(Line::from(Span::styled(
            "No response transcript yet",
            theme::muted_style(),
        )));
    }
    lines
}

fn latest_response_lines(app: &App, width: u16) -> Option<Vec<Line<'static>>> {
    app.state
        .transcript
        .turns
        .iter()
        .rev()
        .filter(|turn| turn.role != TurnRole::User)
        .find_map(|turn| {
            let lines = turn_lines_with_mode(turn, width, ToolOutputMode::Full);
            (!lines.is_empty()).then_some(lines)
        })
}

pub(super) fn latest_assistant_progressing_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the latest response",
        "Showing latest response • Ctrl+N show more",
        width,
    );
    lines.push(Line::default());
    append_live_tail_lines(&mut lines, app, width, cache, ToolOutputMode::Full, true);
    lines
}
pub(super) fn full_session_transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the current session",
        "Showing full transcript",
        width,
    );
    lines.push(Line::default());

    let committed = cache.committed_full_lines(app, width);
    let committed_is_empty = committed.is_empty();
    lines.extend(committed.iter().cloned());
    append_live_tail_lines(
        &mut lines,
        app,
        width,
        cache,
        ToolOutputMode::Full,
        committed_is_empty,
    );
    lines
}
fn transcript_mode_header(title: &str, subtitle: &str, width: u16) -> Vec<Line<'static>> {
    vec![
        Line::from(Span::styled("§", theme::muted_style())).alignment(Alignment::Center),
        Line::from(Span::styled(title.to_string(), theme::heading_style(2)))
            .alignment(Alignment::Center),
        Line::from(Span::styled(subtitle.to_string(), theme::muted_style()))
            .alignment(Alignment::Center),
        Line::from(Span::styled(
            "─".repeat(usize::from(width)),
            theme::block_border_style(),
        )),
    ]
}
