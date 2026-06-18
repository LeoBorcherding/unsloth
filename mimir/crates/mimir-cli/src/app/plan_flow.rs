use std::path::Path;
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
                self.state.request_redraw();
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
        self.state.request_redraw();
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
        let Some(artifact) = self.state.plan.tracked_artifact().cloned() else {
            return self.state.plan.has_document();
        };

        match self.plan_store.load_artifact(&artifact) {
            Ok(Some(document)) => {
                if self.state.plan.set_document(document) {
                    self.sync_plan_artifact_watch();
                    true
                } else {
                    self.state.set_status("Plan session mismatch");
                    false
                }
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

    pub(super) fn handle_plan_artifact_changed(&mut self, generation: u64, path: &Path) {
        if !self.plan_watcher.accepts_event(generation, path) {
            return;
        }

        self.reload_current_plan();
        self.state.request_redraw();
    }

    pub(super) fn handle_plan_artifact_watch_failed(
        &mut self,
        generation: u64,
        path: &Path,
        message: &str,
    ) {
        if !self.plan_watcher.accepts_event(generation, path) {
            return;
        }

        self.state
            .push_system(format!("Error watching plan: {message}"));
        self.state.set_status("Plan watch failed");
        self.state.request_redraw();
    }

    fn clear_current_plan(&mut self) {
        self.state.plan.clear_document();
        self.plan_watcher.clear();
    }

    async fn start_fresh_session(&mut self) -> color_eyre::Result<()> {
        self.session.cancel();
        let tool_profile = self.session_config.tool_profile;
        let graph = self.session_config.graph.clone();
        self.session_config = SessionConfig::for_cwd(self.session_config.cwd.clone());
        self.session_config.tool_profile = tool_profile;
        self.session_config.graph = graph;
        self.plan_store = PlanStore::for_cwd(&self.session_config.cwd);
        self.state.plan.start_session(&self.session_config.id);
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
                self.state.plan.review_submitted_plan(document);
                if self.state.view.is_streaming {
                    self.state.commit_assistant();
                }
                self.sync_plan_artifact_watch();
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
            if !self.state.plan.set_document(document) {
                self.clear_current_plan();
                self.state.set_status("Plan session mismatch");
                return Ok(());
            }
            self.sync_plan_artifact_watch();
            self.state.plan.close_view();
            self.state.request_redraw();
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
                if self.state.plan.set_document(document) {
                    self.sync_plan_artifact_watch();
                    self.state.set_status(format!("Plan saved · {path}"));
                } else {
                    self.state.set_status("Plan session mismatch");
                }
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    fn sync_plan_artifact_watch(&mut self) {
        let Some(artifact) = self.state.plan.tracked_artifact().cloned() else {
            self.plan_watcher.clear();
            return;
        };

        if let Err(error) = self.plan_watcher.watch(&artifact, self.events.sender()) {
            self.state
                .push_system(format!("Error watching plan: {error}"));
            self.state.set_status("Plan watch failed");
        }
    }
}
