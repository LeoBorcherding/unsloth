use std::path::Path;

use crate::state::{InputMode, PlanAction, PlanReadyPreview};

use super::{App, PLAN_FORMAT_STATUS};

impl App {
    pub(super) fn handle_plan_action(&mut self, action: PlanAction) {
        match action {
            PlanAction::Implement => self.implement_current_plan(),
            PlanAction::SaveAndStop => self.save_plan_and_stop(),
            PlanAction::ViewPlan => self.toggle_plan_view(),
        }
    }

    pub(super) fn implement_current_plan(&mut self) {
        if self.session.runtime_state.is_none() {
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

        self.start_plan_decision(
            current_document,
            mimir_plugin::session_control::PlanDecision::Implement,
        );
    }

    fn start_plan_decision(
        &mut self,
        document: crate::plan::PlanDocument,
        decision: mimir_plugin::session_control::PlanDecision,
    ) {
        if self.transition_pending() {
            return;
        }
        let Some(lifecycle) = self.state.plan.lifecycle() else {
            self.state.set_status("No current plan decision available");
            return;
        };
        let controller = self.controller().clone();
        let plan_id = lifecycle.artifact.plan_id.clone();
        self.start_transition("Saving plan decision…", async move {
            let result = controller.decide_plan(&plan_id, decision).await.map(|_| ());
            Ok(super::transition::TransitionResult::PlanDecision {
                document,
                result,
                decision,
            })
        });
    }

    /// Applies a controller-published plan lifecycle update.
    ///
    /// `SessionUpdate::PlanChanged` is the sole owner of lifecycle state. A
    /// terminal transition retires the tracked plan so the next Plan Mode entry
    /// drafts a fresh plan instead of resurrecting the finished review.
    pub(super) fn apply_plan_lifecycle_state(
        &mut self,
        lifecycle: mimir_memory::SessionPlanLifecycle,
    ) {
        if self.tracked_plan_matches(&lifecycle)
            && matches!(
                lifecycle.status,
                mimir_memory::PlanLifecycleStatus::Completed
                    | mimir_memory::PlanLifecycleStatus::Abandoned
            )
        {
            self.clear_current_plan();
            self.state.request_redraw();
            return;
        }
        self.state.plan.set_lifecycle(lifecycle);
        self.state.plan.finish_planning();
        self.state.plan.close_view();
        self.state.set_input_mode(InputMode::Chat);
        self.sync_runtime_plan_artifact();
        self.state.request_redraw();
    }

    fn tracked_plan_matches(&self, lifecycle: &mimir_memory::SessionPlanLifecycle) -> bool {
        self.state
            .plan
            .lifecycle()
            .is_some_and(|current| current.artifact.plan_id == lifecycle.artifact.plan_id)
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
                self.state.push_system(format!(
                    "Plan unavailable · {} · file is missing",
                    artifact.path().display()
                ));
                self.clear_current_plan();
                self.state.set_status("Plan unavailable · file missing");
                false
            }
            Err(error) => {
                self.state.push_system(format!(
                    "Plan unavailable · {} · {error}",
                    artifact.path().display()
                ));
                self.clear_current_plan();
                self.state.set_status("Plan unavailable · file unreadable");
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
        if let Some(state) = &self.session.runtime_state {
            state.clear_plan_file();
        }
        self.plan_watcher.clear();
    }

    pub(super) fn handle_assistant_completion(&mut self) {
        if !self.state.is_plan_mode() {
            return;
        }

        if self.state.plan.finish_review_finalization() {
            self.sync_runtime_plan_artifact();
            self.refresh_plan_status();
            return;
        }

        if self.state.plan.review_is_pending() {
            self.refresh_plan_status();
            return;
        }

        self.state.plan.begin_planning();
        self.state.set_status(PLAN_FORMAT_STATUS);
    }

    pub(super) fn handle_plan_proposal(
        &mut self,
        tool_id: &str,
        session_id: &str,
        notice_kind: mimir_memory::PlanNoticeKind,
        document: Option<crate::plan::PlanDocument>,
    ) {
        if !self.state.is_plan_mode() {
            self.state.set_status("Plan ignored · not in Plan Mode");
            self.state.request_redraw();
            return;
        }
        if session_id != self.session.config.id {
            self.state.set_status("Plan ignored · session mismatch");
            self.state.request_redraw();
            return;
        }

        let Some(document) = document else {
            self.state
                .push_system("Observed plan artifact is unavailable".to_string());
            self.state.set_status("Plan observation unavailable");
            return;
        };

        let preview = PlanReadyPreview::from_document(&document, notice_kind);
        let lifecycle = document.lifecycle(
            mimir_memory::PlanLifecycleStatus::ReviewPending,
            notice_kind,
            Some(tool_id.to_string()),
        );
        self.state.plan.set_document(document);
        self.state.plan.set_finalizing_lifecycle(lifecycle);
        self.sync_runtime_plan_artifact();
        self.state.transcript.show_plan_ready(tool_id, preview);
        self.sync_plan_artifact_watch();
        self.refresh_status_from_session();
        self.state.set_status("Plan finalization is finishing");
    }

    pub(super) fn restore_plan_for_session(
        &mut self,
        lifecycle: Option<mimir_memory::SessionPlanLifecycle>,
    ) {
        let Some(lifecycle) = lifecycle else {
            self.clear_current_plan();
            return;
        };

        let snapshot = self
            .plan_store
            .artifact_snapshot(&self.session.config.id, &lifecycle.artifact);
        let document = match crate::plan::PlanStore::load_artifact(&snapshot) {
            Ok(Some(document)) => document,
            Ok(None) => {
                self.clear_current_plan();
                self.state.push_system(format!(
                    "Plan unavailable · {} · file is missing",
                    lifecycle.artifact.display_name
                ));
                self.state.set_status("Plan unavailable · file missing");
                return;
            }
            Err(error) => {
                self.clear_current_plan();
                self.state.push_system(format!(
                    "Plan unavailable · {} · {error}",
                    lifecycle.artifact.display_name
                ));
                self.state.set_status("Plan unavailable · file unreadable");
                return;
            }
        };
        if !self.state.plan.set_document(document) {
            self.clear_current_plan();
            self.state
                .push_system("Plan unavailable · session identity mismatch");
            self.state.set_status("Plan unavailable · session mismatch");
            return;
        }
        self.state.plan.close_view();
        self.state.request_redraw();
        self.state.plan.restore_lifecycle(lifecycle.clone());
        if matches!(
            lifecycle.status,
            mimir_memory::PlanLifecycleStatus::Completed
                | mimir_memory::PlanLifecycleStatus::Abandoned
        ) {
            self.clear_current_plan();
        }
        self.sync_runtime_plan_artifact();
        self.sync_plan_artifact_watch();
    }

    fn save_plan_and_stop(&mut self) {
        if !self.reload_current_plan() {
            return;
        }
        let Some(document) = self.state.plan.document().cloned() else {
            self.state.set_status("No submitted plan yet");
            return;
        };
        self.start_plan_decision(
            document,
            mimir_plugin::session_control::PlanDecision::SaveAndStop,
        );
    }

    fn sync_plan_artifact_watch(&mut self) {
        let Some(artifact) = self.state.plan.tracked_artifact().cloned() else {
            self.plan_watcher.clear();
            return;
        };

        let sender = self.events.sender();
        if let Err(error) = self.plan_watcher.watch(&artifact, &sender) {
            self.state
                .push_system(format!("Error watching plan: {error}"));
            self.state.set_status("Plan watch failed");
        }
    }

    pub(super) fn sync_runtime_plan_artifact(&self) {
        let Some(document) = self.state.plan.document() else {
            if let Some(state) = &self.session.runtime_state {
                state.clear_plan_file();
            }
            return;
        };
        if !self
            .state
            .plan
            .lifecycle()
            .is_some_and(|lifecycle| lifecycle.status.is_refinable())
        {
            if let Some(state) = &self.session.runtime_state {
                state.clear_plan_file();
            }
            return;
        }

        if let Some(state) = &self.session.runtime_state {
            state.set_plan_file(mimir_tools::PlanFileArtifact::new(
                document.path.clone(),
                Some(document.display_name()),
            ));
        }
    }
}
