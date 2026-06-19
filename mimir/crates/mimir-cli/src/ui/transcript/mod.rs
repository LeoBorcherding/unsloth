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

use crate::{app::App, state::TranscriptExpansion};

pub(crate) use self::cache::TranscriptRenderCache;
use self::cache::shared_lines;
use self::cell::TranscriptCell;
use self::tool::ToolOutputMode;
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
    scroll_offset: u16,
    viewport_height: u16,
) -> Vec<Line<'static>> {
    if viewport_height == 0 {
        return Vec::new();
    }

    let start = usize::from(scroll_offset).min(lines.len());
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

    if !app.state.view.is_streaming
        && !app.state.transcript.has_live_parts()
        && !app.state.permissions.has_pending()
    {
        return with_startup_splash(app, committed.iter().cloned());
    }

    let progressing = cache.progressing_lines(app, width, ToolOutputMode::Preview);
    let mut lines = Vec::with_capacity(committed.len().saturating_add(progressing.len()));
    lines.extend(committed.iter().cloned());
    lines.extend(progressing.iter().cloned());
    for request in app.state.permissions.pending_requests() {
        push_blank_if_needed(&mut lines);
        lines.extend(TranscriptCell::PermissionRequest { request }.display_lines(width));
    }
    with_startup_splash(app, lines)
}

fn with_startup_splash(
    app: &App,
    lines: impl IntoIterator<Item = Line<'static>>,
) -> Arc<[Line<'static>]> {
    let mut output = startup_splash_transcript_lines(app.footer_cwd(), app.footer_model_name());
    let lines = lines.into_iter().collect::<Vec<_>>();
    if !lines.is_empty() {
        output.extend((0..STARTUP_SPLASH_MESSAGE_GAP_ROWS).map(|_| Line::default()));
        output.extend(lines);
    }
    shared_lines(output)
}

fn push_blank_if_needed(lines: &mut Vec<Line<'static>>) {
    if lines.last().is_some_and(|line| !line.spans.is_empty()) {
        lines.push(Line::default());
    }
}
