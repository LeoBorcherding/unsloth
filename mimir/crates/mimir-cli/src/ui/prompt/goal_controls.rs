use std::borrow::Cow;

use ratatui::{buffer::Buffer, layout::Rect};

use crate::{app::App, goal::GoalViewAction};

use super::super::action_chooser::{ActionChoice, action_chooser_height, render_action_chooser};

pub(super) fn visible(app: &App) -> bool {
    app.goal_view()
        .is_some_and(|view| !view.actions().is_empty())
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
        && app.state.transcript.active_user_request().is_none()
}

pub(super) fn height(app: &App) -> u16 {
    app.goal_view()
        .map_or(0, |view| action_chooser_height(view.actions().len()))
}

pub(super) fn render(app: &App, area: Rect, buf: &mut Buffer) {
    let Some(view) = app.goal_view() else {
        return;
    };
    let choices = view
        .actions()
        .iter()
        .enumerate()
        .map(|(index, action)| ActionChoice {
            label: match action {
                GoalViewAction::Confirm => "Confirm and start",
                GoalViewAction::Amend => "Amend goal",
                GoalViewAction::Abandon => "Abandon goal",
            },
            description: Cow::Borrowed(match action {
                GoalViewAction::Confirm => "Approve this plan and start work round 1.",
                GoalViewAction::Amend => "Draft a durable /goal amend command.",
                GoalViewAction::Abandon => "End this goal without marking it complete.",
            }),
            selected: index == view.selected_action(),
        })
        .collect::<Vec<_>>();
    render_action_chooser("Goal actions", &choices, area, buf);
}
