use crate::state::{InputMode, PromptComposer};

use super::{
    PROMPT_BORDER_WIDTH, PROMPT_HEIGHT, PROMPT_LEFT_PADDING, PROMPT_MAX_HEIGHT,
    PROMPT_VERTICAL_PADDING,
    editor::{
        PromptRenderCache, marker_width, prompt_marker, prompt_projection,
        prompt_uses_inline_marker,
    },
};

pub(super) fn prompt_height_for_text_rows(rows: usize) -> u16 {
    u16::try_from(rows.max(1))
        .unwrap_or(u16::MAX)
        .saturating_add(PROMPT_VERTICAL_PADDING)
        .clamp(PROMPT_HEIGHT, PROMPT_MAX_HEIGHT)
}

pub(super) fn prompt_composer_line_count_cached(
    composer: &PromptComposer,
    prompt_width: u16,
    session_id: &str,

    input_mode: InputMode,
    cache: &mut PromptRenderCache,
) -> usize {
    if prompt_uses_inline_marker(input_mode) && !composer.is_empty() {
        let content_width = prompt_width.saturating_sub(prompt_content_gutter_width());
        return prompt_projection(
            cache,
            composer,
            session_id,
            content_width,
            input_mode,
            true,
            true,
        )
        .line_count();
    }

    prompt_projection(
        cache,
        composer,
        session_id,
        prompt_text_width(prompt_width, input_mode),
        input_mode,
        false,
        true,
    )
    .line_count()
}

fn prompt_text_width(prompt_width: u16, input_mode: InputMode) -> u16 {
    prompt_width.saturating_sub(prompt_gutter_width(input_mode))
}

pub(super) const fn prompt_content_gutter_width() -> u16 {
    PROMPT_BORDER_WIDTH.saturating_add(PROMPT_LEFT_PADDING)
}

pub(super) fn prompt_gutter_width(input_mode: InputMode) -> u16 {
    let marker = prompt_marker(input_mode);
    PROMPT_BORDER_WIDTH
        .saturating_add(PROMPT_LEFT_PADDING)
        .saturating_add(marker_width(marker))
}
