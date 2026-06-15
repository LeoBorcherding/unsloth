use super::super::App;
use super::super::ui_action::{PlanReviewInputAction, PlanViewInputAction};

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
        action: PlanReviewInputAction,
    ) -> color_eyre::Result<()> {
        if !self.state.plan.review_is_pending() {
            return Ok(());
        }

        match action {
            PlanReviewInputAction::Back => {
                self.state.close_plan_view();
                self.refresh_plan_status();
            }
            PlanReviewInputAction::Previous => {
                self.state.select_previous_plan_review_action();
            }
            PlanReviewInputAction::Next => {
                self.state.select_next_plan_review_action();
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
                self.state.close_plan_view();
                self.refresh_plan_status();
            }
            PlanViewInputAction::MoveRight => self.state.select_next_plan_tab(),
            PlanViewInputAction::MoveLeft => self.state.select_previous_plan_tab(),
            PlanViewInputAction::Previous => self.state.plan_scroll_up(1),
            PlanViewInputAction::Next => self.state.plan_scroll_down(1),
            PlanViewInputAction::PageUp => self.state.plan_scroll_up(10),
            PlanViewInputAction::PageDown => self.state.plan_scroll_down(10),
            PlanViewInputAction::Home => self.state.plan_scroll_to_top(),
            PlanViewInputAction::End => self.state.plan_scroll_to_bottom(),
            PlanViewInputAction::OpenPlanPath => self.show_plan_path(),
            PlanViewInputAction::SavePlan => self.save_current_plan(),
            PlanViewInputAction::Back => {}
        }
    }
}
