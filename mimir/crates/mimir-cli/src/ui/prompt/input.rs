use ratatui::{buffer::Buffer, layout::Rect};

use crate::{
    app::App,
    state::{InputMode, Overlay},
};

use super::{
    editor::{
        PromptProjection, PromptRenderCache, normalize_prompt_editor_background, prompt_marker,
        prompt_marker_style_for, prompt_placeholder, prompt_projection, prompt_uses_inline_marker,
        render_empty_prompt, render_full_prompt_border, render_prompt_border, render_prompt_marker,
        render_prompt_projection, render_text_editor,
    },
    layout::{prompt_content_gutter_width, prompt_gutter_width},
    prompt_layout_with_gutter,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptFrame {
    LeftBorder,
    FullBorder,
}

impl PromptFrame {
    const fn right_border_width(self) -> u16 {
        match self {
            Self::LeftBorder => 0,
            Self::FullBorder => 1,
        }
    }
}

pub(super) fn render_prompt_input_cached(
    app: &App,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    render_prompt_input(app, area, true, PromptFrame::FullBorder, cache, buf);
}

struct PreparedPromptInput {
    inline_prompt: bool,
    gutter_width: u16,
    line_count: usize,
    projection: Option<PromptProjection>,
}

pub(super) fn prompt_input_line_count_cached(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> usize {
    prepare_prompt_input(app, prompt_width, true, PromptFrame::FullBorder, cache).line_count
}

fn prepare_prompt_input(
    app: &App,
    prompt_width: u16,
    cursor_enabled: bool,
    frame: PromptFrame,
    cache: &mut PromptRenderCache,
) -> PreparedPromptInput {
    let input_mode = app.state.input_mode();
    let inline_prompt = prompt_uses_inline_marker(input_mode)
        && !app.state.prompt.is_empty()
        && !app.state.view.is_streaming
        && !matches!(app.state.view.overlay, Overlay::CommandMenu(_));
    let gutter_width = if inline_prompt {
        prompt_content_gutter_width()
    } else {
        prompt_gutter_width(input_mode)
    };
    let editor_width = prompt_width
        .saturating_sub(gutter_width)
        .saturating_sub(frame.right_border_width());
    let cursor_visible = cursor_enabled && !app.state.view.overlay.is_open();
    let projection = (!app.state.prompt.is_empty()
        && !matches!(app.state.view.overlay, Overlay::CommandMenu(_)))
    .then(|| {
        prompt_projection(
            cache,
            &app.state.prompt,
            app.session_id(),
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
        _ => projection.as_ref().map_or(1, PromptProjection::line_count),
    };
    PreparedPromptInput {
        inline_prompt,
        gutter_width,
        line_count,
        projection,
    }
}

pub(super) fn render_prompt_input_with_cursor(
    app: &App,
    area: Rect,
    cursor_enabled: bool,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    render_prompt_input(
        app,
        area,
        cursor_enabled,
        PromptFrame::LeftBorder,
        cache,
        buf,
    );
}

fn render_prompt_input(
    app: &App,
    area: Rect,
    cursor_enabled: bool,
    frame: PromptFrame,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let input_mode = app.state.input_mode();
    match frame {
        PromptFrame::LeftBorder => render_prompt_border(area, input_mode, buf),
        PromptFrame::FullBorder => render_full_prompt_border(area, input_mode, buf),
    }
    let marker = prompt_marker(input_mode);
    let prepared = prepare_prompt_input(app, area.width, cursor_enabled, frame, cache);
    let (marker_y, mut editor_area) =
        prompt_layout_with_gutter(area, prepared.line_count, prepared.gutter_width);
    editor_area.width = editor_area.width.saturating_sub(frame.right_border_width());
    if !prepared.inline_prompt {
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
    } else if app.state.prompt.is_empty() {
        let cursor_visible = cursor_enabled && !app.state.view.overlay.is_open();
        render_empty_prompt(
            editor_area,
            cursor_visible,
            &prompt_placeholder(app, input_mode, answering_user_request),
            buf,
        );
    } else if let Some(projection) = prepared.projection {
        render_prompt_projection(&projection, editor_area, buf);
    }

    if frame == PromptFrame::FullBorder {
        normalize_prompt_editor_background(area, buf);
    }
}
