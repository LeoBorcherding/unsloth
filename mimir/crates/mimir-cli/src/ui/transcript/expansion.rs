use ratatui::{
    layout::Alignment,
    text::{Line, Span},
};

use crate::{app::App, state::TurnRole, ui::theme};

use super::{
    cache::TranscriptRenderCache,
    compaction::{compaction_lines, latest_compaction_result},
    tool::ToolOutputMode,
    turn::turn_lines_with_mode,
};

pub(super) fn latest_assistant_transcript_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the latest response",
        "Showing latest assistant response • ctrl + n show more",
        width,
    );
    lines.push(Line::default());

    if let Some(turn) = app
        .state
        .transcript
        .turns
        .iter()
        .rev()
        .find(|turn| turn.role == TurnRole::Assistant)
    {
        lines.extend(turn_lines_with_mode(turn, width, ToolOutputMode::Full));
    } else {
        lines.push(Line::from(Span::styled(
            "No assistant transcript yet",
            theme::muted_style(),
        )));
    }
    if let Some(compaction) = latest_compaction_result(app) {
        lines.push(Line::default());
        lines.extend(compaction_lines(compaction, width, ToolOutputMode::Full));
    }
    lines
}

pub(super) fn latest_assistant_progressing_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Vec<Line<'static>> {
    let mut lines = transcript_mode_header(
        "Transcript for the latest response",
        "Showing latest assistant response • ctrl + n show more",
        width,
    );
    lines.push(Line::default());
    lines.extend(
        cache
            .progressing_lines(app, width, ToolOutputMode::Full)
            .iter()
            .cloned(),
    );
    if let Some(compaction) = latest_compaction_result(app) {
        lines.push(Line::default());
        lines.extend(compaction_lines(compaction, width, ToolOutputMode::Full));
    }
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

    lines.extend(cache.committed_full_lines(app, width).iter().cloned());
    if app.state.transcript.has_live_parts() {
        lines.extend(
            cache
                .progressing_lines(app, width, ToolOutputMode::Full)
                .iter()
                .cloned(),
        );
    }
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
