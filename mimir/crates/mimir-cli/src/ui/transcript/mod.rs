mod cache;
mod cell;
mod compaction;
mod formatting;
mod subagent_notice;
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
    let mut viewport = cache.viewport(app, width, scroll_offset, viewport_height);
    viewport.inline_subagent_animation_visible = viewport.visible_lines.iter().any(|line| {
        line.spans.iter().any(|span| {
            span.content
                .contains(tool::INLINE_SUBAGENT_SPINNER_PLACEHOLDER)
        })
    });
    animate_inline_subagent_placeholders(&mut viewport.visible_lines);
    viewport
}

fn animate_inline_subagent_placeholders(lines: &mut [ratatui::text::Line<'static>]) {
    let elapsed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    replace_inline_subagent_placeholders(lines, crate::ui::subagents::spinner_frame(elapsed));
}

fn replace_inline_subagent_placeholders(lines: &mut [ratatui::text::Line<'static>], frame: char) {
    let placeholder = tool::INLINE_SUBAGENT_SPINNER_PLACEHOLDER;
    if frame == placeholder {
        return;
    }
    for span in lines.iter_mut().flat_map(|line| line.spans.iter_mut()) {
        if span.content.contains(placeholder) {
            span.content = span.content.replace(placeholder, &frame.to_string()).into();
        }
    }
}
