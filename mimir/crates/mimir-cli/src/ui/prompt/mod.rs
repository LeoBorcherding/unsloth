use ratatui::{buffer::Buffer, layout::Rect, style::Style};

use crate::app::App;

mod editor;
mod input;
mod layout;
mod plan_controls;
mod transcript_controls;
mod tree_actions;
mod user_request;

pub(crate) use editor::PromptRenderCache;
use input::render_prompt_input_cached;
use layout::{prompt_composer_line_count_cached, prompt_height_for_text_rows};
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
const SHELL_PLACEHOLDER: &str = "Type your command...";
const PROMPT_BORDER_SYMBOL: &str = "▌";
const PROMPT_BORDER_WIDTH: u16 = 1;
const PROMPT_LEFT_PADDING: u16 = 1;
const USER_REQUEST_ROW_OFFSET: u16 = 2;
const USER_REQUEST_MARKER_WIDTH: u16 = 2;

#[cfg(test)]
pub(super) fn prompt_area_height(app: &App, prompt_width: u16) -> u16 {
    let mut cache = PromptRenderCache::default();
    prompt_area_height_cached(app, prompt_width, &mut cache)
}

pub(super) fn prompt_area_height_cached(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    if user_request_action_chooser_is_visible(app) {
        user_request_area_height(app, prompt_width)
    } else if tree_action_chooser_is_visible(app) {
        tree_action_area_height(app, prompt_width, cache)
    } else if plan_action_chooser_is_visible(app) {
        plan_review_area_height(app, prompt_width, cache)
    } else if plan_view_control_is_visible(app) {
        plan_view_control_area_height(app, prompt_width, cache)
    } else {
        prompt_height_for_text_rows(prompt_composer_line_count_cached(
            &app.state.prompt,
            prompt_width,
            app.state.input_mode(),
            cache,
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

#[cfg(test)]
pub(super) fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let mut cache = PromptRenderCache::default();
    render_prompt_area_cached(app, area, &mut cache, buf);
}

pub(super) fn render_prompt_area_cached(
    app: &App,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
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
        render_user_request_action_chooser(request, &app.state.prompt, true, area, buf);
        return;
    }

    if tree_action_chooser_is_visible(app) {
        render_tree_action_area(app, area, cache, buf);
        return;
    }

    if let Some(action) = app.state.plan.review_action()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
    {
        render_plan_review_area(app, action, area, cache, buf);
        return;
    }

    if plan_view_control_is_visible(app) {
        render_plan_view_control_area(app, area, cache, buf);
        return;
    }

    render_prompt_input_cached(app, area, cache, buf);
}

#[cfg(test)]
mod tests;
