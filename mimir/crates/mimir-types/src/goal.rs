//! Shared vocabulary and bounded state for persistent goal execution.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(transparent)]
pub struct GoalId(String);

impl GoalId {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(transparent)]
pub struct GoalDuration(u64);

impl GoalDuration {
    #[must_use]
    pub const fn from_seconds(seconds: u64) -> Option<Self> {
        if seconds == 0 {
            None
        } else {
            Some(Self(seconds))
        }
    }

    #[must_use]
    pub const fn seconds(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn as_duration(self) -> Duration {
        Duration::from_secs(self.0)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalPhase {
    Planning,
    AwaitingConfirmation,
    Active,
    Paused,
    Blocked,
    Complete,
    Abandoned,
}

impl GoalPhase {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Abandoned)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanKind {
    Direct,
    Planned,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryStepStatus {
    Pending,
    InProgress,
    Done,
}

impl DeliveryStepStatus {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Done)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DeliveryStep {
    pub text: String,
    pub status: DeliveryStepStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalPlan {
    pub kind: PlanKind,
    pub steps: Vec<DeliveryStep>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AcceptanceStatus {
    Pending,
    Met,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalAcceptance {
    pub text: String,
    pub status: AcceptanceStatus,
    pub evidence: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct PendingGoalAmendment {
    pub text: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalStopReason {
    AwaitingConfirmation,
    UserInput,
    Manual,
    TimeLimit,
    Restart,
    Blocked,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalCompletion {
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalRecord {
    pub id: GoalId,
    pub revision: u64,
    pub objective: String,
    pub pending_amendments: Vec<PendingGoalAmendment>,
    pub phase: GoalPhase,
    pub plan: Option<GoalPlan>,
    pub acceptance: Vec<GoalAcceptance>,
    pub checkpoint: String,
    pub work_rounds_started: u32,
    pub blocker: Option<String>,
    pub last_stop_reason: Option<GoalStopReason>,
    pub completion: Option<GoalCompletion>,
    pub requested_duration: Option<GoalDuration>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalChange {
    pub goal: GoalRecord,
}

#[derive(Debug, Default)]
struct GoalControllerState {
    record: Option<GoalRecord>,
    pending: Vec<GoalChange>,
}

#[derive(Debug, Clone, Default)]
pub struct GoalController(Arc<Mutex<GoalControllerState>>);

impl GoalController {
    #[must_use]
    pub fn new(record: GoalRecord) -> Self {
        let change = GoalChange {
            goal: record.clone(),
        };
        Self(Arc::new(Mutex::new(GoalControllerState {
            record: Some(record),
            pending: vec![change],
        })))
    }

    #[must_use]
    pub fn restored(record: GoalRecord) -> Self {
        Self(Arc::new(Mutex::new(GoalControllerState {
            record: Some(record),
            pending: Vec::new(),
        })))
    }

    #[must_use]
    pub fn snapshot(&self) -> Option<GoalRecord> {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .record
            .clone()
    }

    pub fn change(
        &self,
        expected_revision: u64,
        mutate: impl FnOnce(&mut GoalRecord) -> Result<(), String>,
    ) -> Result<GoalRecord, String> {
        let mut state = self.0.lock().expect("goal controller mutex poisoned");
        let current = state
            .record
            .as_ref()
            .ok_or_else(|| "goal state is unavailable".to_string())?;
        if current.revision != expected_revision {
            return Err(format!(
                "stale goal revision {expected_revision}; current revision is {}",
                current.revision
            ));
        }
        let mut snapshot = current.clone();
        mutate(&mut snapshot)?;
        snapshot.revision = snapshot.revision.saturating_add(1);
        state.record = Some(snapshot.clone());
        state.pending.push(GoalChange {
            goal: snapshot.clone(),
        });
        Ok(snapshot)
    }

    #[must_use]
    pub fn pending_changes(&self) -> Vec<GoalChange> {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .pending
            .clone()
    }

    pub fn acknowledge_through(&self, revision: u64) {
        self.0
            .lock()
            .expect("goal controller mutex poisoned")
            .pending
            .retain(|change| change.goal.revision > revision);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct GoalContext {
    pub id: GoalId,
    pub duration: Option<GoalDuration>,
    #[serde(skip)]
    pub controller: GoalController,
}

impl GoalContext {
    #[must_use]
    pub fn new(id: GoalId, duration: Option<GoalDuration>) -> Self {
        Self {
            id,
            duration,
            controller: GoalController::default(),
        }
    }

    #[must_use]
    pub fn with_controller(
        id: GoalId,
        duration: Option<GoalDuration>,
        controller: GoalController,
    ) -> Self {
        Self {
            id,
            duration,
            controller,
        }
    }
}

impl PartialEq for GoalContext {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.duration == other.duration
    }
}

impl Eq for GoalContext {}
