use std::borrow::Cow;

use ratatui::{buffer::Buffer, layout::Rect};

use crate::{
    app::App,
    state::{TreeActionChoice, TreeActionChooser},
};

use super::{
    PromptRenderCache,
    input::render_prompt_input_with_cursor,
    layout::{prompt_composer_line_count_cached, prompt_height_for_text_rows},
};
use crate::ui::action_chooser::{ActionChoice, action_chooser_height, render_action_chooser};

pub(super) fn tree_action_area_height(
    app: &App,
    prompt_width: u16,
    cache: &mut PromptRenderCache,
) -> u16 {
    let Some(action) = app.state.pending_tree_action() else {
        return 0;
    };
    let chooser_height = action_chooser_height(TreeActionChooser::actions().len());
    if !action.selected_is_custom_summary() {
        return chooser_height;
    }
    chooser_height.saturating_add(prompt_height_for_text_rows(
        prompt_composer_line_count_cached(
            &app.state.prompt,
            prompt_width,
            app.session_id(),
            app.state.input_mode(),
            cache,
        ),
    ))
}

pub(super) fn render_tree_action_area(
    app: &App,
    area: Rect,
    cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let Some(action) = app.state.pending_tree_action() else {
        return;
    };
    let chooser_height = action_chooser_height(TreeActionChooser::actions().len()).min(area.height);
    let chooser = Rect::new(area.x, area.y, area.width, chooser_height);
    render_tree_action_chooser(action, chooser, buf);

    if !action.selected_is_custom_summary() {
        return;
    }

    let prompt_y = area.y.saturating_add(chooser_height);
    if prompt_y < area.bottom() {
        render_prompt_input_with_cursor(
            app,
            Rect::new(area.x, prompt_y, area.width, area.bottom() - prompt_y),
            true,
            cache,
            buf,
        );
    }
}

fn render_tree_action_chooser(action: &TreeActionChooser, area: Rect, buf: &mut Buffer) {
    let options = TreeActionChooser::actions()
        .iter()
        .enumerate()
        .map(|(index, option)| ActionChoice {
            label: tree_action_label(*option),
            description: tree_action_description(*option),
            selected: index == action.selected_index(),
        })
        .collect::<Vec<_>>();
    render_action_chooser("Tree action", &options, area, buf);
}

fn tree_action_label(action: TreeActionChoice) -> &'static str {
    match action {
        TreeActionChoice::ContinueHere => "Continue here",
        TreeActionChoice::SummarizeBranch => "Summarize branch",
        TreeActionChoice::CustomSummary => "Custom summary",
        TreeActionChoice::ForkSession => "Fork session",
    }
}

fn tree_action_description(action: TreeActionChoice) -> Cow<'static, str> {
    match action {
        TreeActionChoice::ContinueHere => Cow::Borrowed("Continue from selected point."),
        TreeActionChoice::SummarizeBranch => Cow::Borrowed("Append branch context."),
        TreeActionChoice::CustomSummary => Cow::Borrowed("Add local instructions."),
        TreeActionChoice::ForkSession => Cow::Borrowed("Copy this path into a new session."),
    }
}

pub(super) fn tree_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && !app.state.view.overlay.is_open()
        && !app.state.view.is_streaming
        && app.state.transcript.active_user_request().is_none()
        && app.state.pending_tree_action().is_some()
}
