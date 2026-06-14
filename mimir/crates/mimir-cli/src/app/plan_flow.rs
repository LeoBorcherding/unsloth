use std::sync::Arc;

use cersei::types::PlanProposal;

use crate::plan::PlanStore;
use crate::session::SessionConfig;
use crate::state::{InputMode, PlanAction};

use super::{App, PLAN_FORMAT_STATUS};

impl App {
    pub(super) async fn handle_plan_action(
        &mut self,
        action: PlanAction,
    ) -> color_eyre::Result<()> {
        match action {
            PlanAction::Implement => self.implement_current_plan(false).await,
            PlanAction::ClearContextAndImplement => self.implement_current_plan(true).await,
            PlanAction::StayInPlan => {
                self.state.plan.mark_refining();
                self.state.plan.close_view();
                self.set_input_mode(InputMode::Plan);
                self.state.set_status("Plan Mode");
                Ok(())
            }
        }
    }

    async fn implement_current_plan(&mut self, clear_context: bool) -> color_eyre::Result<()> {
        if !self.reload_current_plan() {
            return Ok(());
        }

        let Some(plan) = self.state.plan.document().map(|plan| plan.markdown.clone()) else {
            self.state.set_status("No plan available");
            return Ok(());
        };

        self.state.plan.mark_accepted(if clear_context {
            PlanAction::ClearContextAndImplement
        } else {
            PlanAction::Implement
        });
        self.state.plan.close_view();
        self.set_input_mode(InputMode::Chat);
        self.state.plan.mark_implementing(clear_context);

        if clear_context {
            self.start_fresh_session().await?;
        }

        let context = if clear_context {
            cersei::AcceptedPlanContext::FreshSession
        } else {
            cersei::AcceptedPlanContext::CurrentSession
        };
        self.start_agent_input(cersei::RunInput::accepted_plan(plan, context));
        Ok(())
    }

    pub(super) fn reload_current_plan(&mut self) -> bool {
        let Some(slug) = self.state.plan.artifact_slug().map(ToOwned::to_owned) else {
            return self.state.plan.has_document();
        };

        match self.plan_store.load(&self.session_config.id, &slug) {
            Ok(Some(document)) => {
                self.track_current_plan(document.slug.clone());
                self.state.plan.set_document(document);
                true
            }
            Ok(None) => {
                self.clear_current_plan();
                self.state.set_status("No plan yet");
                false
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error loading plan: {error}"));
                self.state.set_status("Plan reload failed");
                false
            }
        }
    }

    pub(super) fn poll_current_plan_artifact(&mut self) {
        let Some(slug) = self.state.plan.artifact_slug().map(ToOwned::to_owned) else {
            return;
        };

        match self.plan_store.modified_at(&slug) {
            Ok(modified) if modified != self.state.plan.artifact_modified() => {
                self.reload_current_plan();
                self.state.request_redraw();
            }
            Ok(_) => {}
            Err(error) => {
                self.state
                    .push_system(format!("Error checking plan: {error}"));
                self.state.set_status("Plan reload failed");
                self.state.request_redraw();
            }
        }
    }

    fn track_current_plan(&mut self, slug: String) {
        let modified = self.plan_store.modified_at(&slug).ok().flatten();
        self.state.plan.track_artifact(slug, modified);
    }

    fn clear_current_plan(&mut self) {
        self.state.plan.clear_document();
    }

    async fn start_fresh_session(&mut self) -> color_eyre::Result<()> {
        self.session.cancel();
        let codebase = self.session_config.codebase.clone();
        self.session_config = SessionConfig::for_cwd(self.session_config.cwd.clone());
        self.session_config.codebase = codebase;
        self.plan_store = PlanStore::for_cwd(&self.session_config.cwd);
        self.clear_current_plan();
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

        if self.state.plan.review_is_pending() {
            self.refresh_plan_status();
            return;
        }

        self.state.plan.begin_planning();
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
                self.track_current_plan(document.slug.clone());
                self.state.plan.review_submitted_plan(document);
                self.refresh_plan_status();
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
            self.track_current_plan(document.slug.clone());
            self.state.plan.set_document(document);
            self.state.plan.close_view();
            self.state.plan.finish_planning();
            return Ok(());
        }

        self.clear_current_plan();
        Ok(())
    }

    pub(super) fn show_plan_path(&mut self) {
        self.reload_current_plan();
        if let Some(plan) = self.state.plan.document() {
            self.state
                .set_status(format!("Plan · {}", plan.path.display()));
        } else {
            self.state.set_status("No plan yet");
        }
    }

    pub(super) fn save_current_plan(&mut self) {
        let Some(plan) = self.state.plan.document() else {
            self.state.set_status("No plan yet");
            return;
        };

        match self
            .plan_store
            .save(&self.session_config.id, &plan.slug, &plan.markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.track_current_plan(document.slug.clone());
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
