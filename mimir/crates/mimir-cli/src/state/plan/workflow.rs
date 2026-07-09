use crate::plan::PlanDocument;

/// Product workflow for one Mimir plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanWorkflow {
    phase: PlanWorkflowPhase,
}

/// Current product phase for one Mimir plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanWorkflowPhase {
    Idle,
    Drafting,
    SubmitPending,
    ReviewPending { chooser: PlanActionChooser },
    ReviewRefinementPending { chooser: PlanActionChooser },
    Accepted { chooser: PlanActionChooser },
    Implementing,
    Completed,
    Abandoned,
}

/// Plan review action chooser state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanActionChooser {
    selected: usize,
}

/// User-visible actions for a submitted plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAction {
    Implement,
    SaveAndStop,
    ViewPlan,
}

const PLAN_ACTIONS: &[PlanAction] = &[
    PlanAction::Implement,
    PlanAction::SaveAndStop,
    PlanAction::ViewPlan,
];

impl PlanWorkflow {
    /// Creates an idle plan workflow.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: PlanWorkflowPhase::Idle,
        }
    }

    pub(super) fn begin_drafting(&mut self) {
        self.phase = PlanWorkflowPhase::Drafting;
    }

    pub(super) fn finish_planning(&mut self) {
        self.phase = PlanWorkflowPhase::Idle;
    }

    pub(super) fn mark_submit_pending(&mut self) {
        self.phase = match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => {
                PlanWorkflowPhase::ReviewRefinementPending {
                    chooser: chooser.clone(),
                }
            }
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Drafting
            | PlanWorkflowPhase::SubmitPending
            | PlanWorkflowPhase::ReviewRefinementPending { .. }
            | PlanWorkflowPhase::Accepted { .. }
            | PlanWorkflowPhase::Implementing
            | PlanWorkflowPhase::Completed
            | PlanWorkflowPhase::Abandoned => PlanWorkflowPhase::SubmitPending,
        };
    }

    pub(super) fn mark_review_pending(&mut self) {
        self.phase = PlanWorkflowPhase::ReviewPending {
            chooser: PlanActionChooser::new(),
        };
    }

    pub(super) fn mark_accepted(&mut self) {
        self.phase = PlanWorkflowPhase::Accepted {
            chooser: PlanActionChooser::new(),
        };
    }

    pub(super) fn mark_implementing(&mut self) {
        self.phase = PlanWorkflowPhase::Implementing;
    }

    pub(super) fn mark_completed(&mut self) {
        self.phase = PlanWorkflowPhase::Completed;
    }

    pub(super) fn mark_abandoned(&mut self) {
        self.phase = PlanWorkflowPhase::Abandoned;
    }

    pub(super) fn restore_review_pending_after_refinement(&mut self) -> bool {
        let PlanWorkflowPhase::ReviewRefinementPending { chooser } = &self.phase else {
            return false;
        };
        self.phase = PlanWorkflowPhase::ReviewPending {
            chooser: chooser.clone(),
        };
        true
    }

    /// Restores workflow phase from durable memory lifecycle state.
    pub(super) fn restore_lifecycle(&mut self, status: cersei_memory::PlanLifecycleStatus) {
        match status {
            cersei_memory::PlanLifecycleStatus::Drafting => self.begin_drafting(),
            cersei_memory::PlanLifecycleStatus::ReviewPending => self.restore_review_lifecycle(),
            cersei_memory::PlanLifecycleStatus::Accepted => self.mark_accepted(),
            cersei_memory::PlanLifecycleStatus::SavedStopped => self.finish_planning(),
            cersei_memory::PlanLifecycleStatus::Implementing => self.mark_implementing(),
            cersei_memory::PlanLifecycleStatus::Completed => self.mark_completed(),
            cersei_memory::PlanLifecycleStatus::Abandoned => self.mark_abandoned(),
        }
    }

    fn restore_review_lifecycle(&mut self) {
        self.phase = match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser }
            | PlanWorkflowPhase::ReviewRefinementPending { chooser } => {
                PlanWorkflowPhase::ReviewPending {
                    chooser: chooser.clone(),
                }
            }
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Drafting
            | PlanWorkflowPhase::SubmitPending
            | PlanWorkflowPhase::Accepted { .. }
            | PlanWorkflowPhase::Implementing
            | PlanWorkflowPhase::Completed
            | PlanWorkflowPhase::Abandoned => PlanWorkflowPhase::ReviewPending {
                chooser: PlanActionChooser::new(),
            },
        };
    }

    /// Returns true when a submitted plan awaits a user decision.
    #[must_use]
    pub const fn review_is_pending(&self) -> bool {
        matches!(
            self.phase,
            PlanWorkflowPhase::ReviewPending { .. } | PlanWorkflowPhase::Accepted { .. }
        )
    }

    /// Returns true when implementation has started for the accepted plan.
    #[must_use]
    pub const fn is_implementing(&self) -> bool {
        matches!(self.phase, PlanWorkflowPhase::Implementing)
    }

    /// Returns true when the workflow is idle.
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        matches!(self.phase, PlanWorkflowPhase::Idle)
    }

    /// Returns the visible review action chooser when actionable.
    #[must_use]
    pub const fn review_action(&self) -> Option<&PlanActionChooser> {
        match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser }
            | PlanWorkflowPhase::Accepted { chooser } => Some(chooser),
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Drafting
            | PlanWorkflowPhase::SubmitPending
            | PlanWorkflowPhase::ReviewRefinementPending { .. }
            | PlanWorkflowPhase::Implementing
            | PlanWorkflowPhase::Completed
            | PlanWorkflowPhase::Abandoned => None,
        }
    }

    /// Returns the mutable visible review action chooser when actionable.
    pub fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        match &mut self.phase {
            PlanWorkflowPhase::ReviewPending { chooser }
            | PlanWorkflowPhase::Accepted { chooser } => Some(chooser),
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Drafting
            | PlanWorkflowPhase::SubmitPending
            | PlanWorkflowPhase::ReviewRefinementPending { .. }
            | PlanWorkflowPhase::Implementing
            | PlanWorkflowPhase::Completed
            | PlanWorkflowPhase::Abandoned => None,
        }
    }

    /// Returns the current workflow projection for memory lifecycle persistence.
    #[must_use]
    pub const fn lifecycle_status(&self) -> cersei_memory::PlanLifecycleStatus {
        match self.phase {
            PlanWorkflowPhase::Idle => cersei_memory::PlanLifecycleStatus::SavedStopped,
            PlanWorkflowPhase::Drafting | PlanWorkflowPhase::SubmitPending => {
                cersei_memory::PlanLifecycleStatus::Drafting
            }
            PlanWorkflowPhase::ReviewPending { .. }
            | PlanWorkflowPhase::ReviewRefinementPending { .. } => {
                cersei_memory::PlanLifecycleStatus::ReviewPending
            }
            PlanWorkflowPhase::Accepted { .. } => cersei_memory::PlanLifecycleStatus::Accepted,
            PlanWorkflowPhase::Implementing => cersei_memory::PlanLifecycleStatus::Implementing,
            PlanWorkflowPhase::Completed => cersei_memory::PlanLifecycleStatus::Completed,
            PlanWorkflowPhase::Abandoned => cersei_memory::PlanLifecycleStatus::Abandoned,
        }
    }

    /// Describes the workflow for context compaction.
    #[must_use]
    pub fn compaction_state<'a>(
        &'a self,
        document: Option<&'a PlanDocument>,
    ) -> PlanCompactionState<'a> {
        match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => {
                PlanCompactionState::ReviewPending { chooser, document }
            }
            PlanWorkflowPhase::ReviewRefinementPending { chooser } => {
                PlanCompactionState::ReviewRefinementPending { chooser, document }
            }
            PlanWorkflowPhase::Accepted { chooser } => {
                PlanCompactionState::Accepted { chooser, document }
            }
            PlanWorkflowPhase::Implementing => PlanCompactionState::Implementing { document },
            PlanWorkflowPhase::Drafting => PlanCompactionState::Drafting,
            PlanWorkflowPhase::SubmitPending => PlanCompactionState::SubmitPending,
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Completed
            | PlanWorkflowPhase::Abandoned => PlanCompactionState::Idle { document },
        }
    }
}

impl Default for PlanWorkflow {
    fn default() -> Self {
        Self::new()
    }
}

/// Workflow projection used to build compaction context text.
#[derive(Debug, Clone, Copy)]
pub enum PlanCompactionState<'a> {
    Idle {
        document: Option<&'a PlanDocument>,
    },
    Drafting,
    SubmitPending,
    ReviewPending {
        chooser: &'a PlanActionChooser,
        document: Option<&'a PlanDocument>,
    },
    ReviewRefinementPending {
        chooser: &'a PlanActionChooser,
        document: Option<&'a PlanDocument>,
    },

    Accepted {
        chooser: &'a PlanActionChooser,
        document: Option<&'a PlanDocument>,
    },
    Implementing {
        document: Option<&'a PlanDocument>,
    },
}

impl PlanActionChooser {
    /// Creates a chooser with the implementation action selected.
    #[must_use]
    pub const fn new() -> Self {
        Self { selected: 0 }
    }

    /// Returns the currently selected action.
    #[must_use]
    pub fn selected_action(&self) -> PlanAction {
        PLAN_ACTIONS
            .get(self.selected)
            .copied()
            .unwrap_or(PlanAction::Implement)
    }

    /// Returns the currently selected action index.
    #[must_use]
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

    pub fn select_index(&mut self, index: usize) {
        self.selected = index.min(PLAN_ACTIONS.len().saturating_sub(1));
    }

    /// Returns true when the selected action is the final visible option.
    #[must_use]
    pub fn selected_is_last(&self) -> bool {
        self.selected.saturating_add(1) >= PLAN_ACTIONS.len()
    }

    /// Returns all visible plan actions.
    #[must_use]
    pub const fn actions() -> &'static [PlanAction] {
        PLAN_ACTIONS
    }
}

impl Default for PlanActionChooser {
    fn default() -> Self {
        Self::new()
    }
}
