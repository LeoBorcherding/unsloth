//! Persisted session JSONL schema types.

use cersei_types::{
    ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, Message, ModeSelection, PlanArtifactRef, PromptCommandReference,
    PromptCommandSkill, PromptCommandSubagentCompletion, PromptCommandSubagentMention,
    PromptIntent, Role, TaskIntent, text::truncate_end_with_marker,
};
use serde::{Deserialize, Serialize};

use super::leaf::SessionLeafTarget;

/// Header metadata for a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub(crate) entry_type: String,
    pub version: u8,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
    pub origin: Option<SessionForkOrigin>,
}

/// Exact source lineage for a forked session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionForkOrigin {
    pub session_id: String,
    pub entry_id: String,
}

/// A typed entry in a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum SessionEntry {
    #[serde(rename = "message")]
    Message {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    },
    #[serde(rename = "compaction")]
    Compaction {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        summary: String,
        #[serde(rename = "firstKeptEntryId")]
        first_kept_entry_id: Option<String>,
        #[serde(rename = "tokensBefore")]
        tokens_before: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        details: Option<Box<SessionCompactionDetails>>,
    },
    #[serde(rename = "file_context")]
    FileContext {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        context: SessionFileContextRecord,
    },
    #[serde(rename = "branch_summary")]
    BranchSummary {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        summary: String,
        #[serde(rename = "sourceLeafId")]
        source_leaf_id: String,
        #[serde(rename = "targetLeafId")]
        target_leaf_id: Option<String>,
        #[serde(rename = "messageCount")]
        message_count: usize,
        #[serde(rename = "customPrompt", skip_serializing_if = "Option::is_none")]
        custom_prompt: Option<String>,
    },
    #[serde(rename = "mode_selection")]
    ModeSelection {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        selection: ModeSelection,
    },
    #[serde(rename = "prompt_command")]
    PromptCommand {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        command: SessionPromptCommand,
    },
    #[serde(rename = "run_lifecycle")]
    RunLifecycle {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        lifecycle: SessionRunLifecycle,
    },
    #[serde(rename = "plan_lifecycle")]
    PlanLifecycle {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        lifecycle: SessionPlanLifecycle,
    },
    #[serde(rename = "active_leaf")]
    ActiveLeaf {
        id: String,
        timestamp: String,
        #[serde(rename = "targetLeafId")]
        target_leaf_id: Option<String>,
    },
}

impl SessionEntry {
    /// Creates a message entry.
    #[must_use]
    pub fn new_message(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    ) -> Self {
        Self::Message {
            id,
            parent_id,
            timestamp,
            message,
        }
    }

    /// Creates a compaction entry.
    #[must_use]
    pub fn new_compaction(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        compaction: SessionCompaction,
    ) -> Self {
        Self::Compaction {
            id,
            parent_id,
            timestamp,
            summary: compaction.summary,
            first_kept_entry_id: compaction.first_kept_entry_id,
            tokens_before: compaction.tokens_before,
            details: compaction.details.map(Box::new),
        }
    }

    /// Creates a file-context entry.
    #[must_use]
    pub fn new_file_context(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        context: SessionFileContextRecord,
    ) -> Self {
        Self::FileContext {
            id,
            parent_id,
            timestamp,
            context,
        }
    }

    /// Creates a branch summary entry.
    #[must_use]
    pub fn new_branch_summary(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        summary: SessionBranchSummary,
    ) -> Self {
        Self::BranchSummary {
            id,
            parent_id,
            timestamp,
            summary: summary.summary,
            source_leaf_id: summary.source_leaf_id,
            target_leaf_id: summary.target_leaf_id,
            message_count: summary.message_count,
            custom_prompt: summary.custom_prompt,
        }
    }

    /// Creates a mode selection entry.
    #[must_use]
    pub fn new_mode_selection(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        selection: ModeSelection,
    ) -> Self {
        Self::ModeSelection {
            id,
            parent_id,
            timestamp,
            selection,
        }
    }

    /// Creates an active leaf selection entry.
    #[must_use]
    pub fn new_active_leaf(id: String, timestamp: String, target_leaf_id: Option<String>) -> Self {
        Self::ActiveLeaf {
            id,
            timestamp,
            target_leaf_id,
        }
    }

    /// Creates a prompt command lifecycle entry.
    #[must_use]
    pub fn new_prompt_command(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        command: SessionPromptCommand,
    ) -> Self {
        Self::PromptCommand {
            id,
            parent_id,
            timestamp,
            command,
        }
    }

    /// Creates a run lifecycle entry.
    #[must_use]
    pub fn new_run_lifecycle(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        lifecycle: SessionRunLifecycle,
    ) -> Self {
        Self::RunLifecycle {
            id,
            parent_id,
            timestamp,
            lifecycle,
        }
    }

    /// Creates a plan lifecycle entry.
    #[must_use]
    pub fn new_plan_lifecycle(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        lifecycle: SessionPlanLifecycle,
    ) -> Self {
        Self::PlanLifecycle {
            id,
            parent_id,
            timestamp,
            lifecycle,
        }
    }

    /// Returns this entry's stable id.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Message { id, .. }
            | Self::Compaction { id, .. }
            | Self::FileContext { id, .. }
            | Self::BranchSummary { id, .. }
            | Self::ModeSelection { id, .. }
            | Self::PromptCommand { id, .. }
            | Self::RunLifecycle { id, .. }
            | Self::PlanLifecycle { id, .. }
            | Self::ActiveLeaf { id, .. } => id,
        }
    }

    /// Returns this entry's parent id.
    #[must_use]
    pub fn parent_id(&self) -> Option<&str> {
        match self {
            Self::Message { parent_id, .. }
            | Self::Compaction { parent_id, .. }
            | Self::FileContext { parent_id, .. }
            | Self::BranchSummary { parent_id, .. }
            | Self::ModeSelection { parent_id, .. }
            | Self::PromptCommand { parent_id, .. }
            | Self::RunLifecycle { parent_id, .. }
            | Self::PlanLifecycle { parent_id, .. } => parent_id.as_deref(),
            Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's timestamp.
    #[must_use]
    pub fn timestamp(&self) -> &str {
        match self {
            Self::Message { timestamp, .. }
            | Self::Compaction { timestamp, .. }
            | Self::FileContext { timestamp, .. }
            | Self::BranchSummary { timestamp, .. }
            | Self::ModeSelection { timestamp, .. }
            | Self::PromptCommand { timestamp, .. }
            | Self::RunLifecycle { timestamp, .. }
            | Self::PlanLifecycle { timestamp, .. }
            | Self::ActiveLeaf { timestamp, .. } => timestamp,
        }
    }

    /// Returns this entry's message when it is a message entry.
    #[must_use]
    pub fn message(&self) -> Option<&Message> {
        match self {
            Self::Message { message, .. } => Some(message),
            Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's compaction details when it is a compaction entry.
    #[must_use]
    pub fn compaction(&self) -> Option<SessionCompactionRef<'_>> {
        match self {
            Self::Message { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
            Self::Compaction {
                summary,
                first_kept_entry_id,
                tokens_before,
                details,
                ..
            } => Some(SessionCompactionRef {
                summary,
                first_kept_entry_id: first_kept_entry_id.as_deref(),
                tokens_before: *tokens_before,
                details: details.as_deref(),
            }),
        }
    }

    /// Returns this entry's file context when present.
    #[must_use]
    pub fn file_context(&self) -> Option<&SessionFileContextRecord> {
        match self {
            Self::FileContext { context, .. } => Some(context),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's branch summary fields when present.
    #[must_use]
    pub fn branch_summary(&self) -> Option<SessionBranchSummaryRef<'_>> {
        match self {
            Self::BranchSummary {
                summary,
                source_leaf_id,
                target_leaf_id,
                message_count,
                custom_prompt,
                ..
            } => Some(SessionBranchSummaryRef {
                summary,
                source_leaf_id,
                target_leaf_id: target_leaf_id.as_deref(),
                message_count: *message_count,
                custom_prompt: custom_prompt.as_deref(),
            }),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's mode selection when present.
    #[must_use]
    pub fn mode_selection(&self) -> Option<&ModeSelection> {
        match self {
            Self::ModeSelection { selection, .. } => Some(selection),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's prompt command when present.
    #[must_use]
    pub fn prompt_command(&self) -> Option<&SessionPromptCommand> {
        match self {
            Self::PromptCommand { command, .. } => Some(command),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's run lifecycle when present.
    #[must_use]
    pub fn run_lifecycle(&self) -> Option<&SessionRunLifecycle> {
        match self {
            Self::RunLifecycle { lifecycle, .. } => Some(lifecycle),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's plan lifecycle when present.
    #[must_use]
    pub fn plan_lifecycle(&self) -> Option<&SessionPlanLifecycle> {
        match self {
            Self::PlanLifecycle { lifecycle, .. } => Some(lifecycle),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's explicit active leaf selection when present.
    #[must_use]
    pub fn active_leaf_target(&self) -> Option<SessionLeafTarget> {
        match self {
            Self::ActiveLeaf { target_leaf_id, .. } => {
                Some(SessionLeafTarget::from_owned(target_leaf_id.clone()))
            }
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. } => None,
        }
    }

    pub(crate) fn is_branch_entry(&self) -> bool {
        matches!(
            self,
            Self::Message { .. }
                | Self::Compaction { .. }
                | Self::FileContext { .. }
                | Self::BranchSummary { .. }
                | Self::ModeSelection { .. }
                | Self::PromptCommand { .. }
                | Self::RunLifecycle { .. }
                | Self::PlanLifecycle { .. }
        )
    }

    pub(super) fn snippet(&self) -> String {
        const SNIPPET_CHARS: usize = 96;
        let raw = match self {
            Self::Message { message, .. } => message.display_text(),
            Self::Compaction { summary, .. } | Self::BranchSummary { summary, .. } => {
                summary.clone()
            }
            Self::FileContext { context, .. } => format!("file context: {}", context.path),
            Self::ModeSelection { selection, .. } => {
                format!("mode selection: {}", selection.mode_labels().join(","))
            }
            Self::PromptCommand { command, .. } => {
                format!("prompt command: {}", command.text)
            }
            Self::RunLifecycle { lifecycle, .. } => {
                format!("run {}: {:?}", lifecycle.run_id, lifecycle.status)
            }
            Self::PlanLifecycle { lifecycle, .. } => {
                format!(
                    "plan {}: {:?}",
                    lifecycle.artifact.display_name, lifecycle.status
                )
            }
            Self::ActiveLeaf { target_leaf_id, .. } => target_leaf_id.as_ref().map_or_else(
                || "active leaf: root".to_string(),
                |id| format!("active leaf: {id}"),
            ),
        };
        let single_line = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        truncate_chars(&single_line, SNIPPET_CHARS)
    }

    /// Returns editable user prompt text for tree navigation.
    #[must_use]
    pub fn user_prompt_text(&self) -> Option<String> {
        match self {
            Self::Message { message, .. } if message.role() == Role::User => {
                Some(message.display_text())
            }
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::PromptCommand { .. }
            | Self::RunLifecycle { .. }
            | Self::PlanLifecycle { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    pub(crate) fn can_start_compaction_suffix(&self) -> bool {
        matches!(self, Self::Message { .. } | Self::BranchSummary { .. })
    }
}

/// A compaction entry without generated tree metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionCompaction {
    pub summary: String,
    pub first_kept_entry_id: Option<String>,
    pub tokens_before: u64,
    pub details: Option<SessionCompactionDetails>,
}

/// A persisted observation about one file in session context.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionFileContextRecord {
    pub path: String,
    pub content_fingerprint: String,
    pub source: SessionFileContextSource,
    pub observed_at: String,
    pub requires_reread: bool,
}

/// Source of a persisted file-context observation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionFileContextSource {
    ReadTool,
    MimirEdited,
    UserEdited,
    FileMentioned,
}

/// A branch summary entry without generated tree metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionBranchSummary {
    pub summary: String,
    pub source_leaf_id: String,
    pub target_leaf_id: Option<String>,
    pub message_count: usize,
    pub custom_prompt: Option<String>,
}

/// Lifecycle status for a submitted prompt command.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptCommandStatus {
    Queued,
    Started,
    Cancelled,
    Completed,
    Errored,
}

/// Persisted prompt command lifecycle entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionPromptCommand {
    pub command_id: String,
    pub status: PromptCommandStatus,
    pub text: String,
    #[serde(default)]
    pub references: Vec<PromptCommandReference>,
    #[serde(default)]
    pub skills: Vec<PromptCommandSkill>,
    #[serde(default)]
    pub subagents: Vec<PromptCommandSubagentMention>,
    #[serde(default)]
    pub subagent_completions: Vec<PromptCommandSubagentCompletion>,
    #[serde(default)]
    pub images: Vec<PromptCommandImage>,
    pub prompt_intent: PromptIntent,
    pub task_intent: TaskIntent,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct PromptCommandImage {
    pub placeholder: String,
    pub source: cersei_types::ImageSource,
}

/// Lifecycle status for an agent run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunLifecycleStatus {
    Started,
    Cancelled,
    Completed,
    Errored,
}

/// Persisted run lifecycle entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionRunLifecycle {
    pub run_id: String,
    pub status: RunLifecycleStatus,
    pub prompt_command_id: Option<String>,
    pub started_at: Option<String>,
    pub cancelled_at: Option<String>,
    pub completed_at: Option<String>,
}

/// Lifecycle status for one active plan artifact.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanLifecycleStatus {
    Drafting,
    ReviewPending,
    SavedStopped,
    Accepted,
    Implementing,
    Completed,
    Abandoned,
}

impl PlanLifecycleStatus {
    /// Returns whether this plan remains active on a session branch.
    #[must_use]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Completed | Self::Abandoned)
    }
}

/// Persisted active-plan lifecycle entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionPlanLifecycle {
    pub artifact: PlanArtifactRef,
    pub status: PlanLifecycleStatus,
    pub source_tool_id: Option<String>,
}

/// Borrowed branch summary fields from a session entry.
#[derive(Debug, Clone, Copy)]
pub struct SessionBranchSummaryRef<'a> {
    pub summary: &'a str,
    pub source_leaf_id: &'a str,
    pub target_leaf_id: Option<&'a str>,
    pub message_count: usize,
    pub custom_prompt: Option<&'a str>,
}

/// Borrowed compaction fields from a session entry.
#[derive(Debug, Clone, Copy)]
pub struct SessionCompactionRef<'a> {
    pub summary: &'a str,
    pub first_kept_entry_id: Option<&'a str>,
    pub tokens_before: u64,
    pub details: Option<&'a SessionCompactionDetails>,
}

/// Mimir-specific context compaction metadata.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionCompactionDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<ContextCompactionStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ContextCompactionReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<ContextCompactionStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages_before: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages_after: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_message_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before_breakdown: Option<ContextTokenBreakdown>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after_breakdown: Option<ContextTokenBreakdown>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_context: Vec<SessionFileContextRecord>,
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    truncate_end_with_marker(text, max_chars, "...")
}
