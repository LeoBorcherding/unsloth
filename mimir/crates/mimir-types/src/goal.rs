//! Shared vocabulary for autonomous goal execution.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Stable identity for one active goal and its delegated work.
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

/// Positive, single-unit duration parsed from a `/goal` command.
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

/// Request-local metadata carried by a goal run and its children.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct GoalTask {
    pub id: GoalId,
    pub duration: Option<GoalDuration>,
}

impl GoalTask {
    #[must_use]
    pub const fn new(id: GoalId, duration: Option<GoalDuration>) -> Self {
        Self { id, duration }
    }
}
