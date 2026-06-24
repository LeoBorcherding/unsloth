use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
    text::Span,
    widgets::{Paragraph, Widget},
};

use crate::{app::App, state::Overlay};

use super::{
    editor::{
        inline_prompt_cursor_position, prompt_composer_cursor_position, prompt_inline_line_count,
        prompt_marker, prompt_marker_style_for, prompt_placeholder, prompt_uses_inline_marker,
        render_empty_prompt, render_prompt_border, render_prompt_composer,
        render_prompt_composer_with_inline_marker, render_prompt_marker, render_text_editor,
    },
    layout::{prompt_content_gutter_width, prompt_gutter_width},
    prompt_layout_with_gutter,
};
use crate::ui::theme::prompt_style;

pub(super) fn render_prompt_input(app: &App, area: Rect, buf: &mut Buffer) {
    render_prompt_input_with_cursor(app, area, app.state.view.cursor_visible, buf);
}

pub(super) fn render_prompt_input_with_cursor(
    app: &App,
    area: Rect,
    cursor_blink_visible: bool,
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
    let line_count = match &app.state.view.overlay {
        Overlay::CommandMenu(commands) => commands.filter.visual_line_count(editor_width),
        _ if inline_prompt => prompt_inline_line_count(&app.state.prompt, editor_width, input_mode),
        _ => app.state.prompt.visual_line_count(editor_width),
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
    if app.state.view.is_streaming && !answering_user_request {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style())).render(editor_area, buf);
        return;
    }

    if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
        render_text_editor(&commands.filter, editor_area, cursor_blink_visible, buf);
        return;
    }

    let cursor_visible = cursor_blink_visible && !app.state.view.overlay.is_open();
    if app.state.prompt.is_empty() {
        render_empty_prompt(
            editor_area,
            cursor_visible,
            &prompt_placeholder(app, input_mode, answering_user_request),
            buf,
        );
        return;
    }

    if inline_prompt {
        render_prompt_composer_with_inline_marker(
            &app.state.prompt,
            editor_area,
            input_mode,
            cursor_visible,
            buf,
        );
    } else {
        render_prompt_composer(&app.state.prompt, editor_area, cursor_visible, buf);
    }
}

pub(super) fn prompt_input_cursor_position(app: &App, area: Rect) -> Option<Position> {
    if area.is_empty() {
        return None;
    }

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
    let editor_width = area.width.saturating_sub(gutter_width).max(1);
    let line_count = if inline_prompt {
        prompt_inline_line_count(&app.state.prompt, editor_width, input_mode)
    } else {
        app.state.prompt.visual_line_count(editor_width)
    };
    let (_marker_y, editor_area) = prompt_layout_with_gutter(area, line_count, gutter_width);

    if app.state.prompt.is_empty() {
        return Some(Position {
            x: editor_area.x,
            y: editor_area.y,
        });
    }

    if inline_prompt {
        inline_prompt_cursor_position(&app.state.prompt, editor_area, input_mode)
    } else {
        prompt_composer_cursor_position(&app.state.prompt, editor_area)
    }
}
