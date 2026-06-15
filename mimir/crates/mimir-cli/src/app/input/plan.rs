use super::super::App;
use super::super::ui_action::{PlanReviewInputAction, PlanViewInputAction};

impl App {
    pub(super) fn toggle_plan_view(&mut self) {
        self.disarm_quit();
        self.reload_current_plan();
        if self.state.plan.has_document() || self.state.is_plan_mode() {
            self.state.plan.toggle_view();
            self.state.request_redraw();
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
        action: PlanReviewInputAction,
    ) -> color_eyre::Result<()> {
        if !self.state.plan.review_is_pending() {
            return Ok(());
        }

        match action {
            PlanReviewInputAction::Back => {
                self.state.plan.close_view();
                self.state.request_redraw();
                self.refresh_plan_status();
            }
            PlanReviewInputAction::Previous => {
                if let Some(action) = self.state.plan.review_action_mut() {
                    action.select_previous();
                    self.state.request_redraw();
                }
            }
            PlanReviewInputAction::Next => {
                if let Some(action) = self.state.plan.review_action_mut() {
                    action.select_next();
                    self.state.request_redraw();
                }
            }
            PlanReviewInputAction::Activate => {
                let Some(selected) = self.state.plan.selected_review_action() else {
                    return Ok(());
                };
                self.handle_plan_action(selected).await?;
            }
        }
        Ok(())
    }

    pub(super) fn handle_plan_view_action(&mut self, action: PlanViewInputAction) {
        let review_is_pending = self.state.plan.review_is_pending();
        match action {
            PlanViewInputAction::Back if !review_is_pending => {
                self.state.plan.close_view();
                self.state.request_redraw();
                self.refresh_plan_status();
            }
            PlanViewInputAction::MoveRight => {
                self.state.plan.select_next_tab();
                self.state.request_redraw();
            }
            PlanViewInputAction::MoveLeft => {
                self.state.plan.select_previous_tab();
                self.state.request_redraw();
            }
            PlanViewInputAction::Previous => {
                self.state.plan.scroll_up(1);
                self.state.request_redraw();
            }
            PlanViewInputAction::Next => {
                self.state.plan.scroll_down(1);
                self.state.request_redraw();
            }
            PlanViewInputAction::PageUp => {
                self.state.plan.scroll_up(10);
                self.state.request_redraw();
            }
            PlanViewInputAction::PageDown => {
                self.state.plan.scroll_down(10);
                self.state.request_redraw();
            }
            PlanViewInputAction::Home => {
                self.state.plan.scroll_to_top();
                self.state.request_redraw();
            }
            PlanViewInputAction::End => {
                self.state.plan.scroll_to_bottom();
                self.state.request_redraw();
            }
            PlanViewInputAction::OpenPlanPath => self.show_plan_path(),
            PlanViewInputAction::SavePlan => self.save_current_plan(),
            PlanViewInputAction::Back => {}
        }
    }
}
