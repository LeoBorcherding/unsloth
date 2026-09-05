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
            | PlanWorkflowPhase::ReviewRefinementPending { .. } => PlanWorkflowPhase::SubmitPending,
        };
    }

    pub(super) fn mark_review_pending(&mut self) {
        self.phase = PlanWorkflowPhase::ReviewPending {
            chooser: PlanActionChooser::new(),
        };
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

    pub(super) fn finish_review_finalization(&mut self) {
        if !self.restore_review_pending_after_refinement() {
            self.mark_review_pending();
        }
    }

    /// Restores transient review controls from durable session lifecycle state.
    pub(super) fn restore_lifecycle(&mut self, status: mimir_memory::PlanLifecycleStatus) {
        match status {
            mimir_memory::PlanLifecycleStatus::Drafting => self.begin_drafting(),
            mimir_memory::PlanLifecycleStatus::ReviewPending
            | mimir_memory::PlanLifecycleStatus::Accepted => self.restore_review_lifecycle(),
            mimir_memory::PlanLifecycleStatus::SavedStopped
            | mimir_memory::PlanLifecycleStatus::Implementing
            | mimir_memory::PlanLifecycleStatus::Completed
            | mimir_memory::PlanLifecycleStatus::Abandoned => self.finish_planning(),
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
            | PlanWorkflowPhase::SubmitPending => PlanWorkflowPhase::ReviewPending {
                chooser: PlanActionChooser::new(),
            },
        };
    }

    /// Returns the visible review action chooser when actionable.
    /// Returns true when no transient plan workflow is active.
    #[must_use]
    #[cfg(test)]
    pub const fn is_idle(&self) -> bool {
        matches!(self.phase, PlanWorkflowPhase::Idle)
    }

    #[must_use]
    pub const fn review_action(&self) -> Option<&PlanActionChooser> {
        match &self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => Some(chooser),
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Drafting
            | PlanWorkflowPhase::SubmitPending
            | PlanWorkflowPhase::ReviewRefinementPending { .. } => None,
        }
    }

    /// Returns the mutable visible review action chooser when actionable.
    pub fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        match &mut self.phase {
            PlanWorkflowPhase::ReviewPending { chooser } => Some(chooser),
            PlanWorkflowPhase::Idle
            | PlanWorkflowPhase::Drafting
            | PlanWorkflowPhase::SubmitPending
            | PlanWorkflowPhase::ReviewRefinementPending { .. } => None,
        }
    }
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
