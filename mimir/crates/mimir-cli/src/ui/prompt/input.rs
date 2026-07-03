use ratatui::{buffer::Buffer, layout::Rect};

use crate::{
    app::App,
    state::{InputMode, Overlay},
};

use super::{
    editor::{
        PromptRenderCache, prompt_marker, prompt_marker_style_for, prompt_placeholder,
        prompt_projection, prompt_uses_inline_marker, render_empty_prompt, render_prompt_border,
        render_prompt_marker, render_prompt_projection, render_text_editor,
    },
    layout::{prompt_content_gutter_width, prompt_gutter_width},
    prompt_layout_with_gutter,
};

pub(super) fn render_prompt_input_cached(
    app: &App,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    render_prompt_input_with_cursor(app, area, true, cache, buf);
}

pub(super) fn render_prompt_input_with_cursor(
    app: &App,
    area: Rect,
    cursor_enabled: bool,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let input_mode = app.state.input_mode();
    render_prompt_border(area, input_mode, buf);
    let marker = prompt_marker(input_mode);
    let inline_prompt = prompt_uses_inline_marker(input_mode)
        && !app.state.prompt.is_empty()
        && !app.state.view.is_streaming
        && !matches!(app.state.view.overlay, Overlay::CommandMenu(_));
    let gutter_width = if inline_prompt {
        prompt_content_gutter_width()
    } else {
        prompt_gutter_width(input_mode)
    };
    let editor_width = area.width.saturating_sub(gutter_width);
    let cursor_visible = cursor_enabled && !app.state.view.overlay.is_open();
    let projection = (!app.state.prompt.is_empty()
        && !matches!(app.state.view.overlay, Overlay::CommandMenu(_)))
    .then(|| {
        prompt_projection(
            cache,
            &app.state.prompt,
            editor_width,
            if inline_prompt {
                input_mode
            } else {
                InputMode::Chat
            },
            inline_prompt,
            cursor_visible,
        )
    });
    let line_count = match &app.state.view.overlay {
        Overlay::CommandMenu(commands) => commands.filter.visual_line_count(editor_width),
        _ => projection
            .as_ref()
            .map_or(1, super::editor::PromptProjection::line_count),
    };
    let (marker_y, editor_area) = prompt_layout_with_gutter(area, line_count, gutter_width);
    if !inline_prompt {
        render_prompt_marker(
            area,
            marker_y,
            marker,
            prompt_marker_style_for(input_mode),
            buf,
        );
    }

    let answering_user_request = !app.state.transcript.active_requests().is_empty();
    if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
        render_text_editor(&commands.filter, editor_area, cursor_enabled, buf);
        return;
    }

    if app.state.prompt.is_empty() {
        render_empty_prompt(
            editor_area,
            cursor_visible,
            &prompt_placeholder(app, input_mode, answering_user_request),
            buf,
        );
        return;
    }

    if let Some(projection) = projection {
        render_prompt_projection(&projection, editor_area, buf);
    }
}
