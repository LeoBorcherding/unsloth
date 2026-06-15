//! Tool presentation metadata shared by the runtime and Mimir.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Mimir-facing presentation metadata for a tool result.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolPresentation {
    pub display_kind: ToolDisplayKind,
    #[serde(default, skip_serializing_if = "ToolResultState::is_normal")]
    pub result_state: ToolResultState,
    #[serde(default, skip_serializing_if = "ToolPreviewPolicy::is_auto")]
    pub preview: ToolPreviewPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_anchor: Option<String>,
}

impl ToolPresentation {
    pub const DETAILS_KEY: &'static str = "presentation";

    /// Creates presentation metadata for the given tool kind.
    #[must_use]
    pub const fn new(display_kind: ToolDisplayKind) -> Self {
        Self {
            display_kind,
            result_state: ToolResultState::Normal,
            preview: ToolPreviewPolicy::Auto,
            summary: None,
            primary_anchor: None,
        }
    }

    /// Creates presentation metadata for a no-match result.
    #[must_use]
    pub const fn no_matches(display_kind: ToolDisplayKind) -> Self {
        Self {
            display_kind,
            result_state: ToolResultState::NoMatches,
            preview: ToolPreviewPolicy::Auto,
            summary: None,
            primary_anchor: None,
        }
    }

    /// Stores a compact summary for transcript headers.
    #[must_use]
    pub fn with_summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = Some(summary.into());
        self
    }

    /// Stores the primary file path, URL, or result anchor.
    #[must_use]
    pub fn with_primary_anchor(mut self, primary_anchor: impl Into<String>) -> Self {
        self.primary_anchor = Some(primary_anchor.into());
        self
    }

    /// Reads presentation metadata previously stored in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes this presentation metadata into a details object.
    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(presentation) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), presentation);
        }
    }
}

/// Stable display category for a tool result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDisplayKind {
    #[default]
    Generic,
    Shell,
    FileOpen,
    FileChange,
    FileContentSearch,
    FilePathSearch,
    Todo,
    Plan,
    Web,
    Codebase,
}

/// Stable result state for transcript rendering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolResultState {
    #[default]
    Normal,
    Empty,
    NoMatches,
}

impl ToolResultState {
    /// Returns true when the result has no special display state.
    #[must_use]
    pub const fn is_normal(&self) -> bool {
        matches!(self, Self::Normal)
    }
}

/// Preview policy requested by the tool runtime.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolPreviewPolicy {
    #[default]
    Auto,
    Compact,
    Full,
}

impl ToolPreviewPolicy {
    /// Returns true when the default transcript preview behavior applies.
    #[must_use]
    pub const fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}
