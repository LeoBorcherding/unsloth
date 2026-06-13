use std::sync::Arc;

use cersei::types::PlanProposal;

use crate::plan::PlanStore;
use crate::session::SessionConfig;
use crate::state::{InputMode, PlanAction};

use super::{App, CLEAR_CONTEXT_PLAN_PREFIX, PLAN_FORMAT_STATUS};

impl App {
    pub(super) async fn handle_plan_action(
        &mut self,
        action: PlanAction,
    ) -> color_eyre::Result<()> {
        match action {
            PlanAction::Implement => self.implement_current_plan(false).await,
            PlanAction::ClearContextAndImplement => self.implement_current_plan(true).await,
            PlanAction::StayInPlan => {
                self.state.plan.close_actions();
                self.state.plan.close_view();
                self.set_input_mode(InputMode::Plan);
                self.state.set_status("Plan Mode");
                Ok(())
            }
        }
    }

    async fn implement_current_plan(&mut self, clear_context: bool) -> color_eyre::Result<()> {
        let Some(plan) = self
            .state
            .plan
            .document
            .as_ref()
            .map(|plan| plan.markdown.clone())
        else {
            self.state.set_status("No plan available");
            return Ok(());
        };

        self.state.plan.close_actions();
        self.state.plan.close_view();
        self.set_input_mode(InputMode::Chat);

        if clear_context {
            self.start_fresh_session().await?;
        }

        let guidance = if clear_context {
            format!("{CLEAR_CONTEXT_PLAN_PREFIX}\n\nAccepted plan:\n{plan}")
        } else {
            format!(
                "[system] The user accepted the saved plan. Implement it now.\n\nAccepted plan:\n{plan}"
            )
        };
        self.start_agent_input(
            cersei::RunInput::new("Implement accepted plan").with_transient_guidance(guidance),
        );
        Ok(())
    }

    async fn start_fresh_session(&mut self) -> color_eyre::Result<()> {
        self.session.cancel();
        let codebase = self.session_config.codebase.clone();
        self.session_config = SessionConfig::for_cwd(self.session_config.cwd.clone());
        self.session_config.codebase = codebase;
        self.plan_store = PlanStore::for_cwd(&self.session_config.cwd);
        self.state.replace_history(&[]);

        if let Some(provider) = self.connected_provider.clone() {
            let agent = self.build_agent_for_connection(&provider).await?;
            self.session.attach_agent(Arc::new(agent));
        } else {
            self.session.detach_agent();
        }

        self.sync_agent_mode();
        Ok(())
    }

    pub(super) fn handle_assistant_completion(&mut self) {
        if !self.state.is_plan_mode() {
            return;
        }

        if self.structured_plan_submitted_this_turn {
            self.structured_plan_submitted_this_turn = false;
            self.state.plan.open_view();
            self.state.plan.show_actions();
            if let Some(path) = self
                .state
                .plan
                .document
                .as_ref()
                .map(|plan| plan.path.display().to_string())
            {
                self.state.set_status(format!("Plan saved · {path}"));
            }
            return;
        }

        self.state.plan.close_actions();
        self.state.set_status(PLAN_FORMAT_STATUS);
    }

    pub(super) fn handle_plan_proposal(&mut self, session_id: &str, plan: &PlanProposal) {
        if !self.state.is_plan_mode() || session_id != self.session_config.id {
            return;
        }

        self.save_submitted_plan(plan);
    }

    fn save_submitted_plan(&mut self, plan: &PlanProposal) {
        match self
            .plan_store
            .save_submitted(&self.session_config.id, plan)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.current_plan_slug = Some(document.slug.clone());
                self.structured_plan_submitted_this_turn = true;
                self.state.plan.set_document(document);
                self.state.plan.open_view();
                self.state.plan.show_actions();
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    pub(super) fn restore_plan_for_session(&mut self) -> color_eyre::Result<()> {
        if let Some(document) = self
            .plan_store
            .latest_for_session(&self.session_config.id)?
        {
            self.current_plan_slug = Some(document.slug.clone());
            self.state.plan.set_document(document);
            self.state.plan.close_view();
            self.state.plan.close_actions();
            return Ok(());
        }

        self.current_plan_slug = None;
        self.state.plan.clear_document();
        Ok(())
    }

    pub(super) fn show_plan_path(&mut self) {
        if let Some(plan) = &self.state.plan.document {
            self.state
                .set_status(format!("Plan · {}", plan.path.display()));
        } else {
            self.state.set_status("No plan yet");
        }
    }

    pub(super) fn save_current_plan(&mut self) {
        let Some(plan) = self.state.plan.document.as_ref() else {
            self.state.set_status("No plan yet");
            return;
        };

        match self
            .plan_store
            .save(&self.session_config.id, &plan.slug, &plan.markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.state.plan.set_document(document);
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }
}
