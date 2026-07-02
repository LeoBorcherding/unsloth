mod cache;
mod cell;
mod compaction;
mod expansion;
mod formatting;
mod tool;
mod turn;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use ratatui::text::Line;

use crate::app::App;
use crate::state::TranscriptExpansion;

pub(crate) use self::cache::TranscriptRenderCache;
use self::cache::shared_lines;
use self::tool::ToolOutputMode;
use self::turn::{separator_before_live_turn, turn_lines_with_mode};
use super::splash::startup_splash_transcript_lines;

// A small forward overscan keeps wrapped lines stable when the user scrolls one row.
const VISIBLE_OVERSCAN_ROWS: usize = 2;
const STARTUP_SPLASH_MESSAGE_GAP_ROWS: usize = 2;

pub(crate) fn transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Arc<[Line<'static>]> {
    match app.state.transcript_expansion() {
        TranscriptExpansion::None => normal_transcript_lines(app, width, cache),
        TranscriptExpansion::LatestAssistant => cache.latest_assistant_lines(app, width),
        TranscriptExpansion::FullSession => cache.full_session_lines(app, width),
    }
}

pub(crate) fn visible_transcript_lines(
    lines: &[Line<'static>],
    scroll_offset: usize,
    viewport_height: u16,
) -> Vec<Line<'static>> {
    if viewport_height == 0 {
        return Vec::new();
    }

    let start = scroll_offset.min(lines.len());
    let visible_len = usize::from(viewport_height).saturating_add(VISIBLE_OVERSCAN_ROWS);
    let end = start.saturating_add(visible_len).min(lines.len());
    lines[start..end].to_vec()
}

fn normal_transcript_lines(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> Arc<[Line<'static>]> {
    let committed = cache.committed_lines(app, width);

    if !app.state.view.is_streaming && !app.state.transcript.has_live_parts() {
        return with_startup_splash(app, width, committed.iter().cloned());
    }

    let mut lines = Vec::with_capacity(committed.len());
    lines.extend(committed.iter().cloned());
    append_live_tail_lines(
        &mut lines,
        app,
        width,
        cache,
        ToolOutputMode::Preview,
        committed.is_empty(),
    );
    with_startup_splash(app, width, lines)
}
fn append_live_tail_lines(
    lines: &mut Vec<Line<'static>>,
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
    output_mode: ToolOutputMode,
    committed_is_empty: bool,
) {
    let progressing = cache.progressing_lines(app, width, output_mode);
    let optimistic = optimistic_user_lines(app, width, output_mode);
    if progressing.is_empty() && optimistic.is_empty() {
        return;
    }

    if !committed_is_empty {
        if progressing.is_empty() {
            lines.push(Line::default());
        } else {
            lines.push(separator_before_live_turn(
                app.state.transcript.turns.last(),
            ));
        }
    }
    lines.extend(progressing.iter().cloned());
    if !progressing.is_empty() && !optimistic.is_empty() {
        lines.push(Line::default());
    }
    lines.extend(optimistic);
}

fn optimistic_user_lines(app: &App, width: u16, output_mode: ToolOutputMode) -> Vec<Line<'static>> {
    let turns = app.state.transcript.optimistic_user_turns();
    let mut lines = Vec::new();
    for (index, turn) in turns.iter().enumerate() {
        lines.extend(turn_lines_with_mode(turn.turn(), width, output_mode));
        if index + 1 < turns.len() {
            lines.push(Line::default());
        }
    }
    lines
}

fn with_startup_splash(
    app: &App,
    width: u16,
    lines: impl IntoIterator<Item = Line<'static>>,
) -> Arc<[Line<'static>]> {
    let mut output =
        startup_splash_transcript_lines(app.startup_splash_info(), app.footer_model_name(), width);
    let lines = lines.into_iter().collect::<Vec<_>>();
    if !lines.is_empty() {
        output.extend((0..STARTUP_SPLASH_MESSAGE_GAP_ROWS).map(|_| Line::default()));
        output.extend(lines);
    }
    shared_lines(output)
}
