use std::time::SystemTime;

use crate::plan::PlanDocument;

use super::scroll::TranscriptScroll;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InputMode {
    #[default]
    Chat,
    Plan,
    Bash,
}

#[derive(Debug, Clone)]
pub struct PlanState {
    document: Option<PlanDocument>,
    view_open: bool,
    selected_tab: usize,
    scroll: TranscriptScroll,
    live: PlanLiveState,
    artifact: Option<PlanArtifactState>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PlanLiveState {
    #[default]
    Idle,
    Planning,
    SubmitPending,
    ReviewPending {
        chooser: PlanActionChooser,
    },
    Accepted {
        action: PlanAction,
    },
    Refining,
    Implementing {
        clear_context: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanArtifactState {
    slug: String,
    modified: Option<SystemTime>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanActionChooser {
    selected: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAction {
    Implement,
    ClearContextAndImplement,
    StayInPlan,
}

const PLAN_ACTIONS: &[PlanAction] = &[
    PlanAction::StayInPlan,
    PlanAction::Implement,
    PlanAction::ClearContextAndImplement,
];

impl PlanState {
    pub fn new() -> Self {
        Self {
            document: None,
            view_open: false,
            selected_tab: 0,
            scroll: TranscriptScroll::new(),
            live: PlanLiveState::Idle,
            artifact: None,
        }
    }

    pub const fn live_state(&self) -> &PlanLiveState {
        &self.live
    }

    pub fn begin_planning(&mut self) {
        self.live = PlanLiveState::Planning;
    }

    pub fn finish_planning(&mut self) {
        self.live = PlanLiveState::Idle;
    }

    pub fn mark_submit_pending(&mut self) {
        self.live = PlanLiveState::SubmitPending;
    }

    pub fn mark_refining(&mut self) {
        self.live = PlanLiveState::Refining;
    }

    pub fn mark_accepted(&mut self, action: PlanAction) {
        self.live = PlanLiveState::Accepted { action };
    }

    pub fn mark_implementing(&mut self, clear_context: bool) {
        self.live = PlanLiveState::Implementing { clear_context };
    }

    pub fn review_submitted_plan(&mut self, document: PlanDocument) {
        self.set_document(document);
        self.open_view();
        self.live = PlanLiveState::ReviewPending {
            chooser: PlanActionChooser::new(),
        };
    }

    pub fn review_is_pending(&self) -> bool {
        matches!(self.live, PlanLiveState::ReviewPending { .. })
    }

    pub fn review_action(&self) -> Option<&PlanActionChooser> {
        match &self.live {
            PlanLiveState::ReviewPending { chooser } => Some(chooser),
            _ => None,
        }
    }

    pub fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        match &mut self.live {
            PlanLiveState::ReviewPending { chooser } => Some(chooser),
            _ => None,
        }
    }

    pub fn selected_review_action(&self) -> Option<PlanAction> {
        self.review_action().map(PlanActionChooser::selected_action)
    }

    pub fn document(&self) -> Option<&PlanDocument> {
        self.document.as_ref()
    }

    pub fn has_document(&self) -> bool {
        self.document.is_some()
    }

    pub const fn is_view_open(&self) -> bool {
        self.view_open
    }

    pub const fn selected_tab(&self) -> usize {
        self.selected_tab
    }

    pub fn artifact_slug(&self) -> Option<&str> {
        self.artifact
            .as_ref()
            .map(|artifact| artifact.slug.as_str())
    }

    pub fn artifact_modified(&self) -> Option<SystemTime> {
        self.artifact
            .as_ref()
            .and_then(|artifact| artifact.modified)
    }

    pub fn track_artifact(&mut self, slug: impl Into<String>, modified: Option<SystemTime>) {
        self.artifact = Some(PlanArtifactState {
            slug: slug.into(),
            modified,
        });
    }

    pub fn clear_artifact(&mut self) {
        self.artifact = None;
    }

    pub fn set_document(&mut self, document: PlanDocument) {
        self.document = Some(document);
        self.selected_tab = self.selected_tab.min(self.max_tab_index());
        self.scroll.scroll_to_top();
    }

    pub fn clear_document(&mut self) {
        self.document = None;
        self.view_open = false;
        self.selected_tab = 0;
        self.scroll.scroll_to_top();
        self.live = PlanLiveState::Idle;
        self.clear_artifact();
    }

    pub fn open_view(&mut self) {
        self.view_open = true;
    }

    pub fn close_view(&mut self) {
        self.view_open = false;
    }

    pub fn toggle_view(&mut self) {
        self.view_open = !self.view_open;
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
        self.selected_tab = index.min(count - 1);
        self.scroll.scroll_to_top();
    }

    pub fn tab_count(&self) -> usize {
        self.document
            .as_ref()
            .map(|document| document.sections.len())
            .unwrap_or_default()
    }

    pub fn scroll_offset(&self) -> u16 {
        self.scroll.offset()
    }

    pub fn scroll_offset_for_dimensions(&self, content_height: usize, viewport_height: u16) -> u16 {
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

impl Default for PlanState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanActionChooser {
    pub const fn new() -> Self {
        Self { selected: 0 }
    }

    pub fn selected_action(&self) -> PlanAction {
        PLAN_ACTIONS
            .get(self.selected)
            .copied()
            .unwrap_or(PlanAction::StayInPlan)
    }

    pub const fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn select_next(&mut self) {
        self.selected = (self.selected + 1) % PLAN_ACTIONS.len();
    }

    pub fn select_previous(&mut self) {
        self.selected = if self.selected == 0 {
            PLAN_ACTIONS.len() - 1
        } else {
            self.selected - 1
        };
    }

    pub const fn actions() -> &'static [PlanAction] {
        PLAN_ACTIONS
    }
}

impl Default for PlanActionChooser {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanAction {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Implement => "Yes, implement this plan",
            Self::ClearContextAndImplement => "Yes, clear context and implement",
            Self::StayInPlan => "Revise plan",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::PlanDocument;
    use std::path::PathBuf;

    #[test]
    fn tab_selection_wraps() {
        let mut state = PlanState::new();
        state.set_document(PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            PathBuf::from("plan.md"),
            "# One\nA\n# Two\nB".to_string(),
        ));

        state.select_previous_tab();
        assert_eq!(state.selected_tab(), 1);

        state.select_next_tab();
        assert_eq!(state.selected_tab(), 0);
    }

    #[test]
    fn chooser_defaults_to_refinement_and_wraps() {
        let mut chooser = PlanActionChooser::new();

        assert_eq!(chooser.selected_action(), PlanAction::StayInPlan);
        chooser.select_previous();
        assert_eq!(
            chooser.selected_action(),
            PlanAction::ClearContextAndImplement
        );
    }

    #[test]
    fn submitted_plan_moves_to_review_pending() {
        let mut state = PlanState::new();

        state.review_submitted_plan(PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            PathBuf::from("plan.md"),
            "# One\nA".to_string(),
        ));

        assert!(state.is_view_open());
        assert!(state.review_is_pending());
        assert_eq!(state.selected_review_action(), Some(PlanAction::StayInPlan));
    }

    #[test]
    fn review_transitions_track_acceptance_and_refinement() {
        let mut state = PlanState::new();
        state.review_submitted_plan(PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            PathBuf::from("plan.md"),
            "# One\nA".to_string(),
        ));

        state.mark_accepted(PlanAction::ClearContextAndImplement);
        assert!(matches!(
            state.live_state(),
            PlanLiveState::Accepted {
                action: PlanAction::ClearContextAndImplement
            }
        ));

        state.mark_refining();
        assert!(matches!(state.live_state(), PlanLiveState::Refining));
    }
}
