//! Deterministic workspace mutation and validation facts shared across session persistence.

use serde::{Deserialize, Serialize};

/// Details key carrying a [`LineAnchorHighWater`].
const LINE_ANCHOR_HIGH_WATER_DETAILS_KEY: &str = "line_anchor_high_water";

/// Next line-anchor ids of an agent tree: the root agent's lane and the lane
/// its subagents share.
///
/// Recorded in the details of tool results and of messages that deliver
/// subagent reports. Resumed sessions continue allocation above the largest
/// recorded values, so a token in retained history never names a different
/// line after a restart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineAnchorHighWater {
    pub primary: u64,
    pub subagent: u64,
}

impl LineAnchorHighWater {
    /// Lane-wise maximum.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self {
            primary: self.primary.max(other.primary),
            subagent: self.subagent.max(other.subagent),
        }
    }

    /// Reads the value recorded in message details.
    #[must_use]
    pub fn from_details(details: &serde_json::Value) -> Option<Self> {
        serde_json::from_value(details.get(LINE_ANCHOR_HIGH_WATER_DETAILS_KEY)?.clone()).ok()
    }

    /// Records this value in message details; nothing is written before any
    /// anchor was issued.
    pub fn write_to_details(self, details: &mut serde_json::Value) {
        if self == Self::default() {
            return;
        }
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut() {
            map.insert(
                LINE_ANCHOR_HIGH_WATER_DETAILS_KEY.to_string(),
                serde_json::json!(self),
            );
        }
    }
}

/// Maximum number of mutation or validation records retained in runtime state.
pub const MAX_WORKSPACE_FACTS: usize = 16;

/// One observed workspace mutation at its resulting revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WorkspaceMutation {
    pub revision: u64,
    pub tool_name: String,
    pub paths: Vec<String>,
}

/// One validation command outcome at the revision where it executed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ValidationOutcome {
    pub revision: u64,
    pub command: String,
    pub succeeded: bool,
}

/// Persistable deterministic runtime facts for one workspace session branch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WorkspaceRuntimeState {
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutations: Vec<WorkspaceMutation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub validations: Vec<ValidationOutcome>,
}

impl WorkspaceRuntimeState {
    pub const DETAILS_KEY: &'static str = "workspace_runtime_state";

    /// Reads deterministic workspace facts from persisted tool-result details.
    #[must_use]
    pub fn from_details(details: &serde_json::Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes deterministic workspace facts into tool-result details.
    pub fn write_to_details(&self, details: &mut serde_json::Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), value);
        }
    }
}
