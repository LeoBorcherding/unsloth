use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
    style::Style,
};

use crate::app::App;

mod editor;
mod input;
mod layout;
mod plan_controls;
mod transcript_controls;
mod tree_actions;
mod user_request;

use input::{prompt_input_cursor_position, render_prompt_input};
use layout::{prompt_composer_line_count, prompt_height_for_text_rows};
use plan_controls::{
    plan_action_chooser_is_visible, plan_review_area_height, plan_view_control_area_height,
    plan_view_control_is_visible, render_plan_review_area, render_plan_view_control_area,
};
use transcript_controls::render_transcript_controls;
use tree_actions::{
    render_tree_action_area, tree_action_area_height, tree_action_chooser_is_visible,
};
use user_request::{
    render_user_request_action_chooser, user_request_action_chooser_is_visible,
    user_request_area_height,
};

pub(super) use super::layout::{
    PROMPT_HEIGHT, PROMPT_MAX_HEIGHT, PROMPT_VERTICAL_PADDING, prompt_layout_with_gutter,
};
use super::theme::{APP_BG, TEXT, prompt_style};

const PROMPT_PLACEHOLDER: &str = "Type a prompt and press Enter";
const USER_REQUEST_PLACEHOLDER: &str = "Reply and press Enter";
const PLAN_PLACEHOLDER: &str = "What are we planning?";
const BASH_PLACEHOLDER: &str = "Type your command...";
const PROMPT_BORDER_SYMBOL: &str = "▌";
const PROMPT_BORDER_WIDTH: u16 = 1;
const PROMPT_LEFT_PADDING: u16 = 1;
const USER_REQUEST_ROW_OFFSET: u16 = 2;
const USER_REQUEST_MARKER_WIDTH: u16 = 2;

pub(super) fn prompt_area_height(app: &App, prompt_width: u16) -> u16 {
    if user_request_action_chooser_is_visible(app) {
        user_request_area_height(app, prompt_width)
    } else if tree_action_chooser_is_visible(app) {
        tree_action_area_height(app, prompt_width)
    } else if plan_action_chooser_is_visible(app) {
        plan_review_area_height(app, prompt_width)
    } else if plan_view_control_is_visible(app) {
        plan_view_control_area_height(app, prompt_width)
    } else {
        prompt_height_for_text_rows(prompt_composer_line_count(
            &app.state.prompt,
            prompt_width,
            app.state.input_mode(),
        ))
    }
}

pub(super) const fn prompt_area_width(root_width: u16, prompt_full_width: bool) -> u16 {
    if prompt_full_width {
        root_width
    } else {
        root_width.saturating_sub(2)
    }
}

pub(super) fn prompt_area_uses_full_width(app: &App) -> bool {
    user_request_action_chooser_is_visible(app)
        || tree_action_chooser_is_visible(app)
        || plan_action_chooser_is_visible(app)
        || plan_view_control_is_visible(app)
}

pub(super) fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    if app.state.transcript.transcript_expansion_is_open() {
        buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));
        render_transcript_controls(app.state.transcript.transcript_expansion(), area, buf);
        return;
    }

    if let Some(request) = app.state.transcript.active_user_request()
        && user_request_action_chooser_is_visible(app)
    {
        render_user_request_action_chooser(
            request,
            &app.state.prompt,
            app.state.view.cursor_visible,
            area,
            buf,
        );
        return;
    }

    if tree_action_chooser_is_visible(app) {
        render_tree_action_area(app, area, buf);
        return;
    }

    if let Some(action) = app.state.plan.review_action()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
    {
        render_plan_review_area(app, action, area, buf);
        return;
    }

    if plan_view_control_is_visible(app) {
        render_plan_view_control_area(app, area, buf);
        return;
    }

    render_prompt_input(app, area, buf);
}

pub(super) fn prompt_cursor_position(app: &App, area: Rect) -> Option<Position> {
    if !app.state.view.cursor_visible
        || app.state.view.overlay.is_open()
        || app.state.view.is_streaming
        || app.state.transcript.transcript_expansion_is_open()
        || app.state.transcript.active_user_request().is_some()
        || app.state.pending_tree_action().is_some()
        || app.state.plan.review_action().is_some()
        || plan_view_control_is_visible(app)
    {
        return None;
    }

    prompt_input_cursor_position(app, area)
}

#[cfg(test)]
mod tests;
