mod session;
mod workflow;

use mimir_memory::{PlanLifecycleStatus, SessionPlanLifecycle};

use crate::plan::PlanDocument;

use self::session::PlanSessionState;
use self::workflow::PlanWorkflow;
pub use self::workflow::{PlanAction, PlanActionChooser};
use crate::plan::PlanArtifactSnapshot;

use super::scroll::TranscriptScroll;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlanControlFocus {
    #[default]
    Actions,
    Prompt,
}

#[derive(Debug, Clone, Default)]
pub struct PlanState {
    session: PlanSessionState,
    view_open: bool,
    control_focus: PlanControlFocus,
    selected_tab: usize,
    scroll: TranscriptScroll,
    pub(crate) rendered_section: std::cell::RefCell<Option<crate::ui::PlanViewBody>>,
    lifecycle: Option<SessionPlanLifecycle>,

    workflow: PlanWorkflow,
}

impl PlanState {
    pub fn start_session(&mut self, session_id: &str) {
        if self.session.start_session(session_id) {
            self.rendered_section.get_mut().take();
            self.view_open = false;
            self.control_focus = PlanControlFocus::Actions;
            self.selected_tab = 0;
            self.scroll.scroll_to_top();
            self.lifecycle = None;

            self.workflow.finish_planning();
        }
    }

    #[cfg(test)]
    pub(crate) fn session_id(&self) -> Option<&str> {
        self.session.session_id()
    }

    pub fn begin_planning(&mut self) {
        if let Some(lifecycle) = self.lifecycle.as_ref().filter(|lifecycle| {
            matches!(
                lifecycle.status,
                PlanLifecycleStatus::ReviewPending | PlanLifecycleStatus::Accepted
            )
        }) {
            self.workflow.restore_lifecycle(lifecycle.status);
        } else {
            self.workflow.begin_drafting();
        }
    }

    pub fn finish_planning(&mut self) {
        self.workflow.finish_planning();
    }

    pub fn mark_submit_pending(&mut self) {
        self.workflow.mark_submit_pending();
    }

    pub fn restore_review_pending_after_refinement(&mut self) -> bool {
        self.workflow.restore_review_pending_after_refinement()
    }

    pub fn finish_review_finalization(&mut self) -> bool {
        if !self
            .lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == PlanLifecycleStatus::ReviewPending)
        {
            return false;
        }
        self.control_focus = PlanControlFocus::Actions;
        self.workflow.finish_review_finalization();
        true
    }

    pub fn review_finalization_pending(&self) -> bool {
        self.lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == PlanLifecycleStatus::ReviewPending)
            && self.workflow.review_action().is_none()
    }

    pub fn lifecycle(&self) -> Option<&SessionPlanLifecycle> {
        self.lifecycle.as_ref()
    }

    pub fn set_lifecycle(&mut self, lifecycle: SessionPlanLifecycle) {
        self.control_focus = PlanControlFocus::Actions;
        self.workflow.restore_lifecycle(lifecycle.status);
        self.lifecycle = Some(lifecycle);
    }

    pub fn set_finalizing_lifecycle(&mut self, lifecycle: SessionPlanLifecycle) {
        self.lifecycle = Some(lifecycle);
    }

    #[cfg(test)]
    fn set_lifecycle_status(&mut self, status: PlanLifecycleStatus) {
        let Some(document) = self.document() else {
            return;
        };
        let source_tool_id = self
            .lifecycle
            .as_ref()
            .and_then(|lifecycle| lifecycle.source_tool_id.clone());

        let notice_kind = self
            .lifecycle
            .as_ref()
            .map_or(mimir_memory::PlanNoticeKind::Submitted, |lifecycle| {
                lifecycle.notice_kind
            });
        self.lifecycle = Some(document.lifecycle(status, notice_kind, source_tool_id));
    }

    pub fn restore_lifecycle(&mut self, lifecycle: SessionPlanLifecycle) {
        self.set_lifecycle(lifecycle);
    }

    pub fn is_implementing(&self) -> bool {
        self.lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == PlanLifecycleStatus::Implementing)
    }

    #[cfg(test)]
    pub fn is_idle(&self) -> bool {
        self.workflow.is_idle()
    }

    #[cfg(test)]
    pub fn review_submitted_plan(&mut self, document: PlanDocument) {
        if !self.set_document(document) {
            return;
        }
        self.mark_review_pending();
    }

    #[cfg(test)]
    pub fn mark_review_pending(&mut self) {
        self.control_focus = PlanControlFocus::Actions;

        self.set_lifecycle_status(PlanLifecycleStatus::ReviewPending);
        self.workflow.mark_review_pending();
    }

    pub fn review_is_pending(&self) -> bool {
        self.lifecycle.as_ref().is_some_and(|lifecycle| {
            matches!(
                lifecycle.status,
                PlanLifecycleStatus::ReviewPending | PlanLifecycleStatus::Accepted
            )
        }) && self.workflow.review_action().is_some()
    }

    pub fn review_action(&self) -> Option<&PlanActionChooser> {
        self.workflow.review_action()
    }

    pub fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        self.workflow.review_action_mut()
    }

    pub fn selected_review_action(&self) -> Option<PlanAction> {
        self.review_action().map(PlanActionChooser::selected_action)
    }

    pub const fn control_focus(&self) -> PlanControlFocus {
        self.control_focus
    }

    pub fn focus_control_actions(&mut self) {
        self.control_focus = PlanControlFocus::Actions;
    }

    pub fn focus_control_prompt(&mut self) {
        self.control_focus = PlanControlFocus::Prompt;
    }

    pub fn document(&self) -> Option<&PlanDocument> {
        self.session.document()
    }

    pub fn has_document(&self) -> bool {
        self.session.has_document()
    }

    pub const fn is_view_open(&self) -> bool {
        self.view_open
    }

    pub const fn selected_tab(&self) -> usize {
        self.selected_tab
    }

    pub(crate) fn tracked_artifact(&self) -> Option<&PlanArtifactSnapshot> {
        self.session.tracked_artifact()
    }

    pub(crate) fn track_artifact(&mut self, artifact: PlanArtifactSnapshot) {
        self.start_session(artifact.session_id());
        self.session.track_artifact(artifact);
    }

    pub(crate) fn mark_unavailable(&mut self, diagnostic: String, invalid_body: bool) -> bool {
        self.rendered_section.get_mut().take();
        self.view_open = false;
        self.session.mark_unavailable(diagnostic, invalid_body)
    }

    pub(crate) fn refinable_artifact(&self) -> Option<&PlanArtifactSnapshot> {
        self.session.refinable_artifact()
    }

    pub fn set_document(&mut self, document: PlanDocument) -> bool {
        self.rendered_section.get_mut().take();
        if !self.session.set_document(document) {
            self.view_open = false;
            self.control_focus = PlanControlFocus::Actions;
            self.selected_tab = 0;
            self.scroll.scroll_to_top();
            self.lifecycle = None;

            self.workflow.finish_planning();
            return false;
        }
        self.selected_tab = self.selected_tab.min(self.max_tab_index());
        self.scroll.scroll_to_top();
        true
    }

    pub fn clear_document(&mut self) {
        self.rendered_section.get_mut().take();
        self.session.clear_document();

        self.lifecycle = None;
        self.view_open = false;
        self.control_focus = PlanControlFocus::Actions;
        self.selected_tab = 0;
        self.scroll.scroll_to_top();
        self.workflow.finish_planning();
    }

    #[cfg(test)]
    pub fn open_view(&mut self) {
        self.view_open = true;
        self.control_focus = PlanControlFocus::Actions;
    }

    pub fn close_view(&mut self) {
        self.rendered_section.get_mut().take();
        self.view_open = false;
        self.control_focus = PlanControlFocus::Actions;
    }

    pub fn toggle_view(&mut self) {
        self.rendered_section.get_mut().take();
        self.view_open = !self.view_open;
        if self.view_open {
            self.control_focus = PlanControlFocus::Actions;
        }
    }

    pub fn select_next_tab(&mut self) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        self.select_tab((self.selected_tab + 1) % count);
    }

    pub fn select_previous_tab(&mut self) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        let selected = if self.selected_tab == 0 {
            count - 1
        } else {
            self.selected_tab - 1
        };
        self.select_tab(selected);
    }

    pub fn select_tab(&mut self, index: usize) {
        let count = self.tab_count();
        if count == 0 {
            return;
        }
        if self.selected_tab != index.min(count - 1) {
            self.rendered_section.get_mut().take();
        }
        self.selected_tab = index.min(count - 1);
        self.scroll.scroll_to_top();
    }

    pub fn tab_count(&self) -> usize {
        self.session.section_count()
    }

    #[cfg(test)]
    pub fn scroll_offset(&self) -> usize {
        self.scroll.offset()
    }

    pub fn scroll_offset_for_dimensions(
        &self,
        content_height: usize,
        viewport_height: u16,
    ) -> usize {
        self.scroll
            .offset_for_dimensions(content_height, viewport_height)
    }

    pub fn update_scroll_dimensions(&mut self, content_height: usize, viewport_height: u16) {
        self.scroll
            .update_dimensions(content_height, viewport_height);
    }

    pub fn scroll_up(&mut self, rows: u16) {
        self.scroll.scroll_up(rows);
    }

    pub fn scroll_down(&mut self, rows: u16) {
        self.scroll.scroll_down(rows);
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll.scroll_to_top();
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll.scroll_to_bottom();
    }

    fn max_tab_index(&self) -> usize {
        self.tab_count().saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::SystemTime;

    use super::*;
    use crate::plan::PlanDocument;

    fn tab_selection_wraps() {
        let mut state = PlanState::default();
        state.set_document(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                None,
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );

        state.select_previous_tab();
        assert_eq!(state.selected_tab(), 1);

        state.select_next_tab();
        assert_eq!(state.selected_tab(), 0);
    }

    fn chooser_defaults_to_implementation_and_wraps() {
        let mut chooser = PlanActionChooser::new();

        assert_eq!(chooser.selected_action(), PlanAction::Implement);
        chooser.select_previous();
        assert_eq!(chooser.selected_action(), PlanAction::ViewPlan);
    }

    fn submitted_plan_moves_to_inline_review_pending() {
        let mut state = PlanState::default();

        state.review_submitted_plan(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                None,
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );

        assert!(!state.is_view_open());
        assert!(state.review_is_pending());
        assert_eq!(state.selected_review_action(), Some(PlanAction::Implement));
    }

    fn review_transitions_track_implementation() {
        let mut state = PlanState::default();
        state.review_submitted_plan(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                None,
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );

        state.set_lifecycle_status(PlanLifecycleStatus::Implementing);
        state.workflow.finish_planning();
        assert!(state.is_implementing());
        assert!(!state.review_is_pending());
    }

    fn review_refinement_hides_actions_then_restores_previous_choice() {
        let mut state = PlanState::default();
        state.review_submitted_plan(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                None,
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );
        state
            .review_action_mut()
            .expect("review action should exist")
            .select_index(1);

        state.mark_submit_pending();

        assert!(!state.review_is_pending());
        assert!(state.review_action().is_none());
        assert_eq!(
            state.lifecycle().map(|lifecycle| lifecycle.status),
            Some(mimir_memory::PlanLifecycleStatus::ReviewPending)
        );

        assert!(state.restore_review_pending_after_refinement());

        assert!(state.review_is_pending());
        assert_eq!(
            state.selected_review_action(),
            Some(PlanAction::SaveAndStop)
        );
        assert!(!state.restore_review_pending_after_refinement());
    }

    fn restoring_review_lifecycle_preserves_existing_choice() {
        let mut state = PlanState::default();
        state.review_submitted_plan(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                None,
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );
        state
            .review_action_mut()
            .expect("review action should exist")
            .select_index(1);
        state.mark_submit_pending();

        let lifecycle = state
            .lifecycle()
            .cloned()
            .expect("plan lifecycle should exist");
        state.restore_lifecycle(lifecycle);

        assert!(state.review_is_pending());
        assert_eq!(
            state.selected_review_action(),
            Some(PlanAction::SaveAndStop)
        );
    }

    #[test]
    fn plan_state_transition_table() {
        let cases: [(&str, fn()); 6] = [
            ("tab_selection_wraps", tab_selection_wraps),
            (
                "chooser_defaults_to_implementation_and_wraps",
                chooser_defaults_to_implementation_and_wraps,
            ),
            (
                "submitted_plan_moves_to_inline_review_pending",
                submitted_plan_moves_to_inline_review_pending,
            ),
            (
                "review_transitions_track_implementation",
                review_transitions_track_implementation,
            ),
            (
                "review_refinement_hides_actions_then_restores_previous_choice",
                review_refinement_hides_actions_then_restores_previous_choice,
            ),
            (
                "restoring_review_lifecycle_preserves_existing_choice",
                restoring_review_lifecycle_preserves_existing_choice,
            ),
        ];
        for (label, run) in cases {
            assert!(
                std::panic::catch_unwind(run).is_ok(),
                "plan-state-transition-table case `{label}` failed"
            );
        }
    }

    #[test]
    fn current_document_tracks_artifact_and_clearing_resets_state() {
        let mut state = PlanState::default();
        let modified_at = SystemTime::UNIX_EPOCH;
        state.review_submitted_plan(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                Some(modified_at),
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );

        let artifact = state
            .tracked_artifact()
            .expect("document with mtime should track its artifact");
        assert_eq!(artifact.identity().slug, "plan");
        assert_eq!(artifact.identity().plan_id, "plan-id");
        assert_eq!(artifact.session_id(), "session-a");
        assert_eq!(artifact.path(), Path::new("plan.md"));

        state.clear_document();

        assert!(state.tracked_artifact().is_none());
        assert!(state.is_idle());
    }

    #[test]
    fn session_change_clears_live_plan_artifact() {
        let mut state = PlanState::default();
        state.start_session("session-a");
        state.review_submitted_plan(
            PlanDocument::from_proposal(
                "session-a".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                Some(SystemTime::UNIX_EPOCH),
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );

        state.start_session("session-b");

        assert_eq!(state.session_id(), Some("session-b"));
        assert!(state.document().is_none());
        assert!(state.tracked_artifact().is_none());
        assert!(!state.is_view_open());
        assert!(state.is_idle());
    }

    #[test]
    fn document_from_another_session_is_rejected() {
        let mut state = PlanState::default();
        state.start_session("session-a");

        let accepted = state.set_document(
            PlanDocument::from_proposal(
                "session-b".into(),
                mimir_types::PlanArtifactIdentity::new("plan-id", "plan", "Plan"),
                PathBuf::from("plan.md"),
                Some(SystemTime::UNIX_EPOCH),
                String::new(),
                crate::plan::tests::proposal("Plan"),
            )
            .unwrap(),
        );

        assert!(!accepted);
        assert_eq!(state.session_id(), Some("session-a"));
        assert!(state.document().is_none());
        assert!(state.tracked_artifact().is_none());
    }
}
