use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    text::Span,
    widgets::{Paragraph, Widget},
};

use crate::ui::theme::{prompt_style, subtle_color};

use crate::{
    app::App,
    state::{InputMode, Overlay},
};

use super::{
    editor::{
        PromptProjection, PromptRenderCache, normalize_prompt_editor_background, prompt_marker,
        prompt_marker_style_for, prompt_placeholder, prompt_projection, render_empty_prompt,
        render_full_prompt_border, render_prompt_border, render_prompt_marker,
        render_prompt_projection, render_text_editor,
    },
    layout::prompt_gutter_width,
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

pub(crate) fn prompt_navigation_width(app: &App, prompt_width: u16) -> u16 {
    let right_border_width = u16::from(!super::prompt_area_uses_full_width(app));
    prompt_width
        .saturating_sub(prompt_gutter_width(app.state.input_mode()))
        .saturating_sub(right_border_width)
        .max(1)
}

fn prepare_prompt_input(
    app: &App,
    prompt_width: u16,
    cursor_enabled: bool,
    frame: PromptFrame,
    cache: &mut PromptRenderCache,
) -> PreparedPromptInput {
    let input_mode = app.state.input_mode();
    let gutter_width = prompt_gutter_width(input_mode);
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
            InputMode::Chat,
            false,
            cursor_visible,
        )
    });
    let line_count = match &app.state.view.overlay {
        Overlay::CommandMenu(commands) => commands.filter.visual_line_count(editor_width),
        _ => projection.as_ref().map_or(1, PromptProjection::line_count),
    };
    PreparedPromptInput {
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
        PromptFrame::FullBorder => {
            render_full_prompt_border(area, input_mode, app.has_active_goal(), buf);
        }
    }
    let marker = prompt_marker(input_mode);
    let prepared = prepare_prompt_input(app, area.width, cursor_enabled, frame, cache);
    let (marker_y, mut editor_area) =
        prompt_layout_with_gutter(area, prepared.line_count, prepared.gutter_width);
    editor_area.width = editor_area.width.saturating_sub(frame.right_border_width());
    render_prompt_marker(
        area,
        marker_y,
        marker,
        prompt_marker_style_for(input_mode),
        buf,
    );

    let answering_user_request = !app.state.transcript.active_requests().is_empty();
    if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
        render_text_editor(&commands.filter, editor_area, cursor_enabled, buf);
        render_argument_hint(
            &commands.filter.text(),
            commands.argument_hint(),
            editor_area,
            buf,
        );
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
        render_argument_hint(
            &app.state.prompt.text(),
            app.prompt_argument_hint().as_deref(),
            editor_area,
            buf,
        );
    }

    if frame == PromptFrame::FullBorder {
        normalize_prompt_editor_background(area, buf);
    }
}

/// Ghost text is clipped to the current row, never changes wrapping or submitted input,
/// and leaves the trailing cursor cell untouched.
fn render_argument_hint(text: &str, hint: Option<&str>, area: Rect, buf: &mut Buffer) {
    let Some(hint) = hint else { return };
    let offset = text.cell_width().saturating_add(1);
    if area.is_empty() || offset >= area.width {
        return;
    }
    let area = Rect::new(area.x + offset, area.y, area.width - offset, 1);
    Paragraph::new(Span::styled(
        format!("[{hint}]"),
        prompt_style().fg(subtle_color()),
    ))
    .render(area, buf);
}
