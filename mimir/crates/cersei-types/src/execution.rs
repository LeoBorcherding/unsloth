//! Shared execution lifecycle vocabulary.

use serde::{Deserialize, Serialize};

/// Identifies where an execution budget originated.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionBudgetSource {
    /// Interactive execution without a time limit.
    InteractiveUnbounded,
    /// A timeout configured for a root agent run.
    ConfiguredRoot,

    /// A duration supplied by an autonomous `/goal` request.
    Goal,
    /// A timeout allocated to autonomous child work.
    SubagentAllocation,
}

/// Coarse phase within bounded or unbounded execution.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPhase {
    /// Execution has no configured time bound.
    Unbounded,
    Explore,
    Implement,
    Validate,
    Reserve,
}

/// Authoritative terminal cause for an execution run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTerminalCause {
    Completed,
    UserCancelled,
    ParentCancelled,
    Deadline,
    ProviderFailure,
    Error,
}
