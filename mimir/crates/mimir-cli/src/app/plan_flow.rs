use std::path::Path;

use cersei_types::PlanArtifactRef;
use cersei_types::PlanProposal;

use crate::plan::{PlanArtifactSnapshot, PlanStatus};
use crate::state::{InputMode, PlanAction, PlanReadyPreview};

use super::{App, PLAN_FORMAT_STATUS};

impl App {
    pub(super) async fn handle_plan_action(&mut self, action: PlanAction) {
        match action {
            PlanAction::Implement => self.implement_current_plan().await,
            PlanAction::SaveAndStop => {
                self.save_plan_and_stop().await;
            }
            PlanAction::ViewPlan => {
                self.toggle_plan_view();
            }
        }
    }

    pub(super) async fn implement_current_plan(&mut self) {
        if !self.session.has_agent() {
            self.state
                .push_system("No agent is connected yet. Type / and choose /model.");
            self.state.set_status("No agent attached");
            return;
        }

        if !self.reload_current_plan() {
            return;
        }

        let Some(current_document) = self.state.plan.document().cloned() else {
            self.state.set_status("No plan available");
            return;
        };

        let Some(document) = self.mark_current_plan_accepted_on_disk(&current_document) else {
            return;
        };
        if let Err(error) = self
            .persist_plan_lifecycle_for_document(
                &document,
                cersei_memory::PlanLifecycleStatus::Accepted,
                None,
            )
            .await
        {
            self.state
                .push_system(format!("Error saving plan lifecycle: {error}"));
            self.state.set_status("Plan lifecycle save failed");
            return;
        }
        if let Err(error) = self
            .persist_plan_lifecycle_for_document(
                &document,
                cersei_memory::PlanLifecycleStatus::Implementing,
                None,
            )
            .await
        {
            self.state
                .push_system(format!("Error saving plan lifecycle: {error}"));
            self.state.set_status("Plan lifecycle save failed");
            return;
        }
        self.set_input_mode(InputMode::Chat);
        self.state.plan.mark_implementing();
        self.state.request_redraw();
        self.start_agent_input(cersei_agent::RunInput::accepted_plan_artifact(
            document.markdown,
            cersei_agent::AcceptedPlanContext::CurrentSession,
            document.path,
            Some(document.slug),
        ));
    }

    pub(super) fn reload_current_plan(&mut self) -> bool {
        let Some(artifact) = self.state.plan.tracked_artifact().cloned() else {
            return self.state.plan.has_document();
        };

        match crate::plan::PlanStore::load_artifact(&artifact) {
            Ok(Some(document)) => {
                if self.state.plan.set_document(document) {
                    self.sync_runtime_plan_artifact();
                    self.sync_plan_artifact_watch();
                    true
                } else {
                    self.state.set_status("Plan session mismatch");
                    false
                }
            }
            Ok(None) => {
                self.clear_current_plan();
                self.state.set_status("No submitted plan yet");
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

    pub(super) fn clear_current_plan(&mut self) {
        self.state.plan.clear_document();
        self.session.clear_plan_artifact();
        self.plan_watcher.clear();
    }

    pub(super) async fn complete_implementing_plan(&mut self) {
        if !matches!(
            self.state.plan.protocol_state(),
            crate::state::PlanProtocolState::Implementing
        ) {
            return;
        }
        let Some(document) = self.state.plan.document().cloned() else {
            self.state.plan.finish_planning();
            return;
        };
        if let Err(error) = self
            .persist_plan_lifecycle_for_document(
                &document,
                cersei_memory::PlanLifecycleStatus::Completed,
                None,
            )
            .await
        {
            self.state
                .push_system(format!("Error saving plan lifecycle: {error}"));
            self.state.set_status("Plan lifecycle save failed");
            return;
        }
        self.state.plan.finish_planning();
        self.clear_current_plan();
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

    pub(super) async fn handle_plan_proposal(
        &mut self,
        tool_id: &str,
        session_id: &str,
        plan: &PlanProposal,
    ) {
        if !self.state.is_plan_mode() {
            self.state.set_status("Plan ignored · not in Plan Mode");
            self.state.request_redraw();
            return;
        }
        if session_id != self.session_config.id {
            self.state.set_status("Plan ignored · session mismatch");
            self.state.request_redraw();
            return;
        }

        self.save_submitted_plan(tool_id, plan).await;
    }

    async fn save_submitted_plan(&mut self, tool_id: &str, plan: &PlanProposal) {
        let current_document = self.state.plan.document().cloned();
        let saved = if let Some(document) = current_document.as_ref().filter(|document| {
            document.session_id == self.session_config.id
                && document.path.exists()
                && document.status != PlanStatus::Completed
                && document.status != PlanStatus::Abandoned
        }) {
            self.plan_store.save_submitted_document(document, plan)
        } else {
            self.plan_store
                .save_submitted(&self.session_config.id, plan)
        };

        match saved {
            Ok(document) => {
                let preview = PlanReadyPreview::from_document(&document);
                self.state.plan.review_submitted_plan(document);
                if let Some(document) = self.state.plan.document() {
                    self.persist_plan_lifecycle_for_document(
                        document,
                        cersei_memory::PlanLifecycleStatus::ReviewPending,
                        Some(tool_id),
                    )
                    .await
                    .unwrap_or_else(|error| {
                        self.state
                            .push_system(format!("Error saving plan lifecycle: {error}"));
                        self.state.set_status("Plan lifecycle save failed");
                    });
                }
                self.sync_runtime_plan_artifact();
                self.state.transcript.show_plan_ready(tool_id, preview);
                if self.state.view.is_streaming {
                    let work_duration = self.state.stream_elapsed();
                    if self.state.commit_assistant() {
                        self.state
                            .transcript
                            .append_work_duration_to_latest_assistant(work_duration);
                    }
                }
                self.sync_plan_artifact_watch();
                self.refresh_status_from_session();
                self.refresh_plan_status();
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    pub(super) fn restore_plan_for_session(
        &mut self,
        transcript: &cersei_memory::SessionTranscript,
        target: &cersei_memory::SessionLeafTarget,
    ) -> color_eyre::Result<()> {
        let Some(lifecycle) = transcript.active_plan_lifecycle(target)? else {
            self.clear_current_plan();
            return Ok(());
        };

        let snapshot =
            PlanArtifactSnapshot::from_artifact_ref(&self.session_config.id, &lifecycle.artifact);
        let Some(document) = crate::plan::PlanStore::load_artifact(&snapshot)? else {
            self.clear_current_plan();
            self.state.set_status("Saved plan file missing");
            return Ok(());
        };
        if !self.state.plan.set_document(document) {
            self.clear_current_plan();
            self.state.set_status("Plan session mismatch");
            return Ok(());
        }
        self.state.plan.close_view();
        self.state.request_redraw();
        match lifecycle.status {
            cersei_memory::PlanLifecycleStatus::Drafting => self.state.plan.begin_planning(),
            cersei_memory::PlanLifecycleStatus::ReviewPending
            | cersei_memory::PlanLifecycleStatus::Accepted => self.state.plan.mark_review_pending(),
            cersei_memory::PlanLifecycleStatus::SavedStopped => self.state.plan.finish_planning(),
            cersei_memory::PlanLifecycleStatus::Implementing => self.state.plan.mark_implementing(),
            cersei_memory::PlanLifecycleStatus::Completed
            | cersei_memory::PlanLifecycleStatus::Abandoned => self.clear_current_plan(),
        }
        self.sync_runtime_plan_artifact();
        self.sync_plan_artifact_watch();
        Ok(())
    }

    fn save_current_plan(&mut self) -> Option<String> {
        let Some(plan) = self.state.plan.document() else {
            self.state.set_status("No submitted plan yet");
            return None;
        };

        match self
            .plan_store
            .save_stopped(&self.session_config.id, &plan.slug, &plan.markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                if self.state.plan.set_document(document) {
                    self.sync_runtime_plan_artifact();
                    self.sync_plan_artifact_watch();
                    Some(path)
                } else {
                    self.state.set_status("Plan session mismatch");
                    None
                }
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
                None
            }
        }
    }

    async fn save_plan_and_stop(&mut self) {
        let Some(path) = self.save_current_plan() else {
            return;
        };

        self.state.plan.finish_planning();
        self.state.plan.close_view();
        self.state.request_redraw();
        self.set_input_mode(InputMode::Chat);
        self.state.set_status(format!("Plan saved · {path}"));
        if let Some(document) = self.state.plan.document() {
            self.persist_plan_lifecycle_for_document(
                document,
                cersei_memory::PlanLifecycleStatus::SavedStopped,
                None,
            )
            .await
            .unwrap_or_else(|error| {
                self.state
                    .push_system(format!("Error saving plan lifecycle: {error}"));
                self.state.set_status("Plan lifecycle save failed");
            });
        }
    }

    fn mark_current_plan_accepted_on_disk(
        &mut self,
        document: &crate::plan::PlanDocument,
    ) -> Option<crate::plan::PlanDocument> {
        match self.plan_store.accept(document) {
            Ok(document) => {
                if self.state.plan.set_document(document.clone()) {
                    self.sync_plan_artifact_watch();
                    Some(document)
                } else {
                    self.state.set_status("Plan session mismatch");
                    None
                }
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error marking plan accepted: {error}"));
                self.state.set_status("Plan accept save failed");
                None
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

    pub(super) fn sync_runtime_plan_artifact(&self) {
        let Some(document) = self.state.plan.document() else {
            self.session.clear_plan_artifact();
            return;
        };
        if !self.state.plan.review_is_pending() {
            self.session.clear_plan_artifact();
            return;
        }

        self.session
            .set_plan_artifact(cersei_tools::PlanFileArtifact::new(
                document.path.clone(),
                Some(document.display_name()),
            ));
    }

    async fn persist_plan_lifecycle_for_document(
        &self,
        document: &crate::plan::PlanDocument,
        status: cersei_memory::PlanLifecycleStatus,
        source_tool_id: Option<&str>,
    ) -> color_eyre::Result<()> {
        if !self.session.has_agent() {
            return Ok(());
        }
        let lifecycle = cersei_memory::SessionPlanLifecycle {
            artifact: PlanArtifactRef::new(
                document.slug.clone(),
                document.path.clone(),
                document.slug.clone(),
                document.display_name(),
            ),
            status,
            source_tool_id: source_tool_id.map(ToString::to_string),
        };
        self.session.append_plan_lifecycle(lifecycle).await?;
        Ok(())
    }
}
