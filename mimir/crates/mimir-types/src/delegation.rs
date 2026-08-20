//! Durable delegation assignment and worker-attempt records.

use serde::{Deserialize, Serialize};

use crate::{SubagentBrief, SubagentReport, Usage};

/// Model-selected relationship between a new worker attempt and its assignment.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DelegationOperationKind {
    Launch,
    Continue,
    Replace,
}

/// Optional delivery-plan step owned by one worker attempt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DelegationStep {
    pub index: usize,
    pub title: String,
}

/// Immutable reference to one exact worker attempt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DelegationAttemptRef {
    pub worker_id: String,
    pub attempt: u32,
}

/// Durable lifecycle status of one delegation attempt.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DelegationAttemptStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Deadline,
    Stopped,
    Interrupted,
}

impl DelegationAttemptStatus {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Deadline | Self::Stopped | Self::Interrupted
        )
    }
}

/// Complete latest snapshot for one immutable assignment attempt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct DelegationAttemptRecord {
    pub assignment_id: String,
    pub attempt: u32,
    pub worker_id: String,
    pub agent: String,
    pub description: String,
    pub brief: SubagentBrief,
    pub operation: DelegationOperationKind,
    pub predecessor: Option<DelegationAttemptRef>,
    pub step: Option<DelegationStep>,
    pub reviews: Option<DelegationAttemptRef>,
    pub depends_on: Vec<DelegationAttemptRef>,
    pub status: DelegationAttemptStatus,
    pub report: Option<SubagentReport>,

    pub result: Option<String>,
    pub changed_files: Vec<String>,
    pub usage: Usage,
    pub error: Option<String>,
}

impl DelegationAttemptRecord {
    /// Converts an in-flight record loaded after process restart into an honest terminal state.
    #[must_use]
    pub fn interrupt_after_restart(mut self) -> Self {
        if !self.status.is_terminal() {
            self.status = DelegationAttemptStatus::Interrupted;
            self.error = Some("Mimir stopped while this subagent attempt was active".to_string());
        }
        self
    }
}
