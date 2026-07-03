mod cache;
mod cell;
mod compaction;
mod formatting;
mod tool;
mod turn;

#[cfg(test)]
mod tests;

use crate::app::App;

pub(crate) use self::cache::{PreparedTranscriptViewport, TranscriptRenderCache};

// A small forward overscan keeps wrapped lines stable when the user scrolls one row.
const VISIBLE_OVERSCAN_ROWS: usize = 2;
const STARTUP_SPLASH_MESSAGE_GAP_ROWS: usize = 2;

pub(crate) fn transcript_total_height(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
) -> usize {
    cache.total_height(app, width)
}

pub(crate) fn prepare_transcript_viewport(
    app: &App,
    width: u16,
    cache: &mut TranscriptRenderCache,
    scroll_offset: usize,
    viewport_height: u16,
) -> PreparedTranscriptViewport {
    cache.viewport(app, width, scroll_offset, viewport_height)
}
