//! Plan and prompt intent types.

use crate::mode::ModeSelection;
use serde::{Deserialize, Serialize};

use std::path::PathBuf;

// ─── Plan proposals ─────────────────────────────────────────────────────────

/// A saved plan artifact referenced by session lifecycle state.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PlanArtifactRef {
    pub plan_id: String,
    pub path: PathBuf,
    pub slug: String,
    pub display_name: String,
}

impl PlanArtifactRef {
    /// Creates a plan artifact reference.
    #[must_use]
    pub fn new(
        plan_id: impl Into<String>,
        path: impl Into<PathBuf>,
        slug: impl Into<String>,
        display_name: impl Into<String>,
    ) -> Self {
        Self {
            plan_id: plan_id.into(),
            path: path.into(),
            slug: slug.into(),
            display_name: display_name.into(),
        }
    }

    /// Returns the saved plan path.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Returns the stable display name.
    #[must_use]
    pub fn display_name(&self) -> &str {
        &self.display_name
    }
}

/// Context for an accepted plan implementation run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AcceptedPlanContext {
    /// Implement the accepted plan in the current conversation.
    CurrentSession,
    /// Implement the accepted plan after the caller has reset conversation context.
    FreshSession,
}

/// User prompt intent independent of the task being performed.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptIntent {
    /// Route this as a fresh user turn.
    Fresh,
    /// Answer in chat modes.
    Ask,
    /// Continue the active task with the persisted selected-mode set.
    Continue,
    /// Real-time follow-up submitted while another run was active.
    RealtimeFollowUp,
}

/// A selected prompt reference persisted with a prompt command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandReference {
    pub visible_text: String,
    pub path: PathBuf,
    pub kind: PromptCommandReferenceKind,
    pub line_range: Option<PromptCommandLineRange>,
}

/// The filesystem kind selected by a prompt reference.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum PromptCommandReferenceKind {
    File,
    Directory,
}

/// A one-based inclusive line range persisted with a prompt command.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandLineRange {
    pub start: usize,
    pub end: usize,
}

/// A selected Agent Skill persisted with a prompt command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandSkill {
    pub visible_text: String,
    pub name: String,
    pub path: Option<PathBuf>,
}

/// A selected subagent mention persisted with a prompt command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandSubagentMention {
    pub visible_text: String,
    pub name: String,
    pub description: String,
}

/// Terminal state attached to a background subagent completion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SubagentCompletionStatus {
    /// The subagent returned a result.
    Completed,
    /// The subagent failed before returning a result.
    Failed,
    /// The user stopped the subagent.
    Stopped,
}

impl SubagentCompletionStatus {
    /// Returns the stable model-facing status label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
        }
    }
}

/// A background subagent completion persisted with a prompt command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandSubagentCompletion {
    pub agent_id: String,
    pub agent: String,
    pub description: String,
    pub status: SubagentCompletionStatus,
    pub changed_files: Vec<String>,
    pub omitted_changed_files: usize,
    pub result_preview: String,
    pub result_truncated: bool,
}

/// Task intent attached to one run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TaskIntent {
    /// Let the runtime route the task.
    AutoRoute,
    /// Use a specific selected mode set.
    Mode { selection: ModeSelection },
    /// Draft a plan in Plan Mode.
    PlanDraft,
    /// Refine the active saved plan artifact.
    PlanRefine { artifact: PlanArtifactRef },
    /// Implement the accepted saved plan artifact.
    PlanImplement {
        artifact: PlanArtifactRef,
        context: AcceptedPlanContext,
    },
}

/// A structured implementation plan proposed by an agent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanProposal {
    pub name: String,
    pub tabs: Vec<PlanTab>,
    pub delivery_steps: Vec<PlanDeliveryStage>,
}

/// A user-facing tab in a submitted plan proposal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanTab {
    pub title: String,
    pub body: String,
}

/// A meaningful implementation stage in a submitted plan proposal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanDeliveryStage {
    pub title: String,
    pub body: String,
}

impl PlanProposal {
    /// Return a plan with display-oriented entry prefixes removed from titles.
    #[must_use]
    pub fn normalized(mut self) -> Self {
        self.name = self.name.trim().to_string();
        for tab in &mut self.tabs {
            tab.title = normalize_plan_entry_title(&tab.title);
            tab.body = tab.body.trim().to_string();
        }
        for stage in &mut self.delivery_steps {
            stage.title = normalize_plan_entry_title(&stage.title);
            stage.body = stage.body.trim().to_string();
        }
        self
    }

    /// Whether this proposal is complete enough to present for review.
    #[must_use]
    pub fn is_reviewable(&self) -> bool {
        has_alphanumeric_content(&self.name)
            && !self.tabs.is_empty()
            && !self.delivery_steps.is_empty()
            && self.tabs.iter().all(|tab| {
                has_alphanumeric_content(&tab.title) && has_alphanumeric_content(&tab.body)
            })
            && self.delivery_steps.iter().all(|stage| {
                has_alphanumeric_content(&stage.title) && has_alphanumeric_content(&stage.body)
            })
    }
}

fn normalize_plan_entry_title(title: &str) -> String {
    let mut title = title.trim();
    while let Some(stripped) = strip_plan_entry_prefix(title) {
        title = stripped;
    }
    title.trim().to_string()
}

fn strip_plan_entry_prefix(input: &str) -> Option<&str> {
    let input = input.trim_start();
    strip_marker_prefix(input)
        .or_else(|| strip_checkbox_prefix(input))
        .or_else(|| strip_parenthesized_label_prefix(input))
        .or_else(|| strip_ordered_label_prefix(input))
}

fn strip_marker_prefix(input: &str) -> Option<&str> {
    let marker = input.chars().next()?;
    if !matches!(marker, '-' | '*' | '+') {
        return None;
    }

    let rest = &input[marker.len_utf8()..];
    rest.chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| rest.trim_start())
}

fn strip_checkbox_prefix(input: &str) -> Option<&str> {
    let bytes = input.as_bytes();
    if bytes.len() < 3
        || bytes[0] != b'['
        || bytes[2] != b']'
        || !matches!(bytes[1], b' ' | b'x' | b'X')
    {
        return None;
    }
    Some(input[3..].trim_start())
}

fn strip_parenthesized_label_prefix(input: &str) -> Option<&str> {
    let rest = input.strip_prefix('(')?;
    let close = rest.find(')')?;
    let label = &rest[..close];
    if !is_entry_label(label) {
        return None;
    }

    let after_label = &rest[close + 1..];
    after_label
        .chars()
        .next()
        .filter(char::is_ascii_whitespace)
        .map(|_| after_label.trim_start())
}

fn strip_ordered_label_prefix(input: &str) -> Option<&str> {
    for (index, ch) in input.char_indices() {
        if ch == '.' || ch == ')' {
            let label = &input[..index];
            let after_label = &input[index + ch.len_utf8()..];
            return (is_entry_label(label)
                && after_label
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_ascii_whitespace()))
            .then(|| after_label.trim_start());
        }
        if !ch.is_ascii_alphanumeric() {
            return None;
        }
    }
    None
}

fn is_entry_label(label: &str) -> bool {
    !label.is_empty()
        && (label.chars().all(|ch| ch.is_ascii_digit())
            || (label.len() == 1 && label.chars().all(|ch| ch.is_ascii_alphabetic())))
}

fn has_alphanumeric_content(value: &str) -> bool {
    value.chars().any(char::is_alphanumeric)
}
