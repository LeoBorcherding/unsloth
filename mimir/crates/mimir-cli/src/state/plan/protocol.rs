#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PlanProtocolState {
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
    PlanAction::Implement,
    PlanAction::ClearContextAndImplement,
    PlanAction::StayInPlan,
];

impl PlanProtocolState {
    pub(super) fn begin_planning(&mut self) {
        *self = Self::Planning;
    }

    pub(super) fn finish_planning(&mut self) {
        *self = Self::Idle;
    }

    pub(super) fn mark_submit_pending(&mut self) {
        *self = Self::SubmitPending;
    }

    pub(super) fn mark_refining(&mut self) {
        *self = Self::Refining;
    }

    pub(super) fn mark_accepted(&mut self, action: PlanAction) {
        *self = Self::Accepted { action };
    }

    pub(super) fn mark_implementing(&mut self, clear_context: bool) {
        *self = Self::Implementing { clear_context };
    }

    pub(super) fn mark_review_pending(&mut self) {
        *self = Self::ReviewPending {
            chooser: PlanActionChooser::new(),
        };
    }

    pub(super) fn review_is_pending(&self) -> bool {
        matches!(self, Self::ReviewPending { .. })
    }

    pub(super) fn review_action(&self) -> Option<&PlanActionChooser> {
        match self {
            Self::ReviewPending { chooser } => Some(chooser),
            Self::Idle
            | Self::Planning
            | Self::SubmitPending
            | Self::Accepted { .. }
            | Self::Refining
            | Self::Implementing { .. } => None,
        }
    }

    pub(super) fn review_action_mut(&mut self) -> Option<&mut PlanActionChooser> {
        match self {
            Self::ReviewPending { chooser } => Some(chooser),
            Self::Idle
            | Self::Planning
            | Self::SubmitPending
            | Self::Accepted { .. }
            | Self::Refining
            | Self::Implementing { .. } => None,
        }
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
            Self::StayInPlan => "No, stay in Plan mode",
        }
    }
}
