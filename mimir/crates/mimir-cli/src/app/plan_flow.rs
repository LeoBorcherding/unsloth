use std::sync::Arc;

use cersei::prelude::Message;
use cersei::tools::submit_plan::{SubmittedPlan, plan_from_details};

use crate::agent;
use crate::plan::PlanStore;
use crate::session::SessionConfig;
use crate::state::{PlanAction, PromptMode};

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
                self.set_prompt_mode(PromptMode::Plan);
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
        self.set_prompt_mode(PromptMode::Chat);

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
        self.session_config = SessionConfig::for_cwd(self.session_config.cwd.clone());
        self.plan_store = PlanStore::for_cwd(&self.session_config.cwd);
        self.state.replace_history(&[]);

        if let Some(provider) = &self.connected_provider {
            let agent =
                agent::build_agent(&provider.credentials, &provider.model, &self.session_config)
                    .await?;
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

    pub(super) fn handle_submit_plan_details(&mut self, details: &serde_json::Value) {
        if !self.state.is_plan_mode() {
            return;
        }

        let Some(plan) = plan_from_details(details) else {
            self.state
                .push_system("SubmitPlan completed without structured plan details");
            self.state.set_status("Plan save failed");
            return;
        };
        self.save_submitted_plan(&plan);
    }

    fn save_submitted_plan(&mut self, plan: &SubmittedPlan) {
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

    pub(super) fn restore_plan_from_messages(
        &mut self,
        messages: &[Message],
    ) -> color_eyre::Result<()> {
        if let Some(plan) = cersei::tools::submit_plan::latest_plan_from_messages(messages) {
            let document = self
                .plan_store
                .save_submitted(&self.session_config.id, &plan)?;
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
