//! Tool presentation metadata shared by the runtime and Mimir.

use std::borrow::Cow;

use mimir_types::SubagentRunPresentation;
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
    #[serde(default, skip_serializing_if = "ToolDisplayLabels::is_empty")]
    pub labels: ToolDisplayLabels,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent: Option<SubagentRunPresentation>,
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
            labels: ToolDisplayLabels::EMPTY,
            summary: None,
            subagent: None,
        }
    }

    /// Creates presentation metadata for a no-match result.
    #[must_use]
    pub const fn no_matches(display_kind: ToolDisplayKind) -> Self {
        Self {
            display_kind,
            result_state: ToolResultState::NoMatches,
            preview: ToolPreviewPolicy::Auto,
            labels: ToolDisplayLabels::EMPTY,
            summary: None,
            subagent: None,
        }
    }

    /// Stores transcript labels for each lifecycle state.
    #[must_use]
    pub fn with_labels(mut self, labels: ToolDisplayLabels) -> Self {
        self.labels = labels;
        self
    }

    /// Stores a compact summary for transcript headers.
    #[must_use]
    pub fn with_summary(mut self, summary: impl Into<String>) -> Self {
        self.summary = Some(summary.into());
        self
    }

    /// Resolves an optional author label for a completed tool call.
    #[must_use]
    pub fn completion_label(&self, is_error: bool) -> Option<&str> {
        if is_error {
            return self.labels.error.as_deref();
        }
        match self.result_state {
            ToolResultState::NoMatches => self.labels.no_matches.as_deref(),
            ToolResultState::Empty => self.labels.empty.as_deref(),
            ToolResultState::Normal => None,
        }
        .or(self.labels.success.as_deref())
    }

    /// Stores semantic identity and progress for a subagent run.
    #[must_use]
    pub fn with_subagent(mut self, subagent: SubagentRunPresentation) -> Self {
        self.subagent = Some(subagent);
        self
    }

    /// Stores the preview policy requested by the tool runtime.
    #[must_use]
    pub const fn with_preview(mut self, preview: ToolPreviewPolicy) -> Self {
        self.preview = preview;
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

    /// Merges this presentation with defaults from the tool catalog.
    #[must_use]
    pub fn merge_defaults(mut self, defaults: Self) -> Self {
        if self.display_kind == ToolDisplayKind::Generic {
            self.display_kind = defaults.display_kind;
        }
        if self.preview.is_auto() {
            self.preview = defaults.preview;
        }
        self.labels = self.labels.merge_defaults(defaults.labels);
        if self.summary.is_none() {
            self.summary = defaults.summary;
        }
        if self.subagent.is_none() {
            self.subagent = defaults.subagent;
        }
        self
    }
}

/// Stable display category for a tool result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDisplayKind {
    #[default]
    Generic,
    Shell,
    FileRead,
    ImageView,
    FileChange,
    FileContentSearch,
    FilePathSearch,
    Status,
    Plan,
    Answer,
    UserRequest,
    Web,
    Agent,
    Mcp,
}

impl ToolDisplayKind {
    /// Short present-progress label shared by lifecycle UIs.
    #[must_use]
    pub const fn active_label(self) -> &'static str {
        match self {
            Self::FileRead => "reading",
            Self::ImageView => "viewing image",
            Self::FileChange => "editing files",
            Self::FileContentSearch | Self::FilePathSearch => "searching",
            Self::Shell => "running command",
            Self::Web => "browsing",
            Self::Status => "updating status",
            Self::Plan => "planning",
            Self::Answer => "answering",
            Self::UserRequest => "waiting for input",
            Self::Agent => "delegating",
            Self::Mcp => "calling MCP tool",
            Self::Generic => "using tool",
        }
    }

    /// Builds a compact activity summary from the tool's structured input.
    #[must_use]
    pub fn active_summary(self, input: &Value) -> Cow<'static, str> {
        let count = match self {
            Self::FileChange => input.get("files").and_then(Value::as_array).map(Vec::len),
            Self::FileRead => input.get("paths").and_then(Value::as_array).map(Vec::len),
            Self::Generic
            | Self::Shell
            | Self::ImageView
            | Self::FileContentSearch
            | Self::FilePathSearch
            | Self::Status
            | Self::Plan
            | Self::Answer
            | Self::UserRequest
            | Self::Web
            | Self::Agent
            | Self::Mcp => None,
        };
        match (self, count) {
            (Self::FileChange, Some(count)) if count > 1 => {
                Cow::Owned(format!("editing {count} files"))
            }
            (Self::FileRead, Some(count)) if count > 1 => {
                Cow::Owned(format!("reading {count} files"))
            }
            _ => Cow::Borrowed(self.active_label()),
        }
    }
}

/// State-specific transcript labels for a tool.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDisplayLabels {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub success: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub empty: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_matches: Option<String>,
}

impl ToolDisplayLabels {
    pub const EMPTY: Self = Self {
        success: None,
        error: None,
        empty: None,
        no_matches: None,
    };

    /// Creates empty display labels.
    #[must_use]
    pub const fn new() -> Self {
        Self::EMPTY
    }

    /// Stores the label shown after a successful result.
    #[must_use]
    pub fn success(mut self, label: impl Into<String>) -> Self {
        self.success = Some(label.into());
        self
    }

    /// Stores the label shown after an error result.
    #[must_use]
    pub fn error(mut self, label: impl Into<String>) -> Self {
        self.error = Some(label.into());
        self
    }

    /// Stores the label shown for an empty result.
    #[must_use]
    pub fn empty(mut self, label: impl Into<String>) -> Self {
        self.empty = Some(label.into());
        self
    }

    /// Stores the label shown for a no-match result.
    #[must_use]
    pub fn no_matches(mut self, label: impl Into<String>) -> Self {
        self.no_matches = Some(label.into());
        self
    }

    /// Returns true when no labels were configured.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.success.is_none()
            && self.error.is_none()
            && self.empty.is_none()
            && self.no_matches.is_none()
    }

    /// Fills missing labels from the tool catalog defaults.
    #[must_use]
    pub fn merge_defaults(mut self, defaults: Self) -> Self {
        if self.success.is_none() {
            self.success = defaults.success;
        }
        if self.error.is_none() {
            self.error = defaults.error;
        }
        if self.empty.is_none() {
            self.empty = defaults.empty;
        }
        if self.no_matches.is_none() {
            self.no_matches = defaults.no_matches;
        }
        self
    }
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
}

impl ToolPreviewPolicy {
    /// Returns true when the default transcript preview behavior applies.
    #[must_use]
    pub const fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_presentation_keeps_tool_labels_from_defaults() {
        let default = ToolPresentation::new(ToolDisplayKind::FileContentSearch).with_labels(
            ToolDisplayLabels::new()
                .success("Searched")
                .no_matches("No matches for"),
        );
        let result =
            ToolPresentation::no_matches(ToolDisplayKind::Generic).with_summary("agent events");

        let merged = result.merge_defaults(default);

        assert_eq!(merged.display_kind, ToolDisplayKind::FileContentSearch);
        assert_eq!(merged.result_state, ToolResultState::NoMatches);
        assert_eq!(merged.summary.as_deref(), Some("agent events"));
        assert_eq!(merged.labels.success.as_deref(), Some("Searched"));
        assert_eq!(merged.labels.no_matches.as_deref(), Some("No matches for"));
        assert_eq!(merged.completion_label(false), Some("No matches for"));
        assert_eq!(merged.completion_label(true), None);
    }

    #[test]
    fn active_summary_reports_structured_multi_file_work() {
        let input = serde_json::json!({
            "files": [{"path": "a.rs"}, {"path": "b.rs"}],
            "paths": ["a.rs", "b.rs", "c.rs"]
        });

        assert_eq!(
            ToolDisplayKind::FileChange.active_summary(&input),
            "editing 2 files"
        );
        assert_eq!(
            ToolDisplayKind::FileRead.active_summary(&input),
            "reading 3 files"
        );
        assert_eq!(
            ToolDisplayKind::FileContentSearch.active_summary(&input),
            "searching"
        );
    }
}
