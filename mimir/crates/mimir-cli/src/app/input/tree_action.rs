use crate::state::TreeActionChoice;

use super::super::App;
use super::super::ui_action::TreeActionInputAction;

impl App {
    pub(super) async fn handle_tree_action(
        &mut self,
        action: TreeActionInputAction,
    ) -> color_eyre::Result<()> {
        match action {
            TreeActionInputAction::Cancel => {
                self.state.cancel_tree_action();
                self.state.set_status("Ready");
            }
            TreeActionInputAction::Previous => self.update_tree_action_choice(|action| {
                action.select_previous();
            }),
            TreeActionInputAction::Next => self.update_tree_action_choice(|action| {
                action.select_next();
            }),
            TreeActionInputAction::Select(index) => self.update_tree_action_choice(|action| {
                action.select_index(index);
            }),
            TreeActionInputAction::Activate => match self.state.selected_tree_action() {
                Some(TreeActionChoice::ForkSession) => {
                    if let Some(selection) = self.state.finish_tree_action_fork() {
                        self.fork_tree_session(selection).await?;
                    }
                }
                Some(
                    TreeActionChoice::ContinueHere
                    | TreeActionChoice::SummarizeBranch
                    | TreeActionChoice::CustomSummary,
                ) => {
                    if let Some(selection) = self.state.finish_tree_action_navigation() {
                        self.drain_memory_for_lifecycle().await;
                        self.start_tree_navigation(selection);
                    }
                }
                None => {}
            },
        }
        Ok(())
    }

    fn update_tree_action_choice(
        &mut self,
        update: impl FnOnce(&mut crate::state::TreeActionChooser),
    ) {
        if let Some(action) = self.state.pending_tree_action_mut() {
            update(action);
            self.state.request_redraw();
        }
    }
}
