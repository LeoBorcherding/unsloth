use super::super::App;
use super::super::ui_action::UiAction;

impl App {
    pub(super) fn toggle_plan_view(&mut self) {
        self.disarm_quit();
        self.reload_current_plan();
        if self.state.plan.has_document() || self.state.is_plan_mode() {
            self.state.toggle_plan_view();
            self.refresh_plan_status();
        } else {
            self.state.set_status("No plan yet");
        }
    }

    #[expect(
        clippy::future_not_send,
        reason = "plan action handling can rebuild session while owning TUI state"
    )]
    pub(super) async fn handle_plan_review_action(
        &mut self,
        ui_action: UiAction,
    ) -> color_eyre::Result<bool> {
        if !self.state.plan.review_is_pending() {
            return Ok(false);
        }

        match ui_action {
            UiAction::Back => {
                self.state.close_plan_view();
                self.refresh_plan_status();
            }
            UiAction::Previous => {
                self.state.select_previous_plan_review_action();
            }
            UiAction::Next => {
                self.state.select_next_plan_review_action();
            }
            UiAction::Activate => {
                let Some(selected) = self.state.plan.selected_review_action() else {
                    return Ok(false);
                };
                self.handle_plan_action(selected).await?;
            }
            _ => return Ok(true),
        }
        Ok(true)
    }

    pub(super) fn handle_plan_view_action(
        &mut self,
        action: UiAction,
        allow_actions: bool,
    ) -> bool {
        let review_is_pending = self.state.plan.review_is_pending();
        match action {
            UiAction::Back if allow_actions && !review_is_pending => {
                self.state.close_plan_view();
                self.refresh_plan_status();
            }
            UiAction::MoveRight => self.state.select_next_plan_tab(),
            UiAction::MoveLeft => self.state.select_previous_plan_tab(),
            UiAction::Previous if !review_is_pending || !allow_actions => {
                self.state.plan_scroll_up(1);
            }
            UiAction::Next if !review_is_pending || !allow_actions => {
                self.state.plan_scroll_down(1);
            }
            UiAction::PageUp => self.state.plan_scroll_up(10),
            UiAction::PageDown => self.state.plan_scroll_down(10),
            UiAction::Home => self.state.plan_scroll_to_top(),
            UiAction::End => self.state.plan_scroll_to_bottom(),
            UiAction::OpenPlanPath if allow_actions => self.show_plan_path(),
            UiAction::SavePlan if allow_actions => self.save_current_plan(),
            _ => return false,
        }
        true
    }
}
