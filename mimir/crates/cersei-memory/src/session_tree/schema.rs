//! Persisted session JSONL schema types.

use cersei_types::{
    ExecutionBudgetSource, ExecutionPhase, ExecutionTerminalCause, Message, PlanArtifactIdentity,
    PromptCommandReference, PromptCommandSkill, PromptCommandSubagentCompletion,
    PromptCommandSubagentMention, PromptIntent, Role, SelectedMode, SessionBranchState, TaskIntent,
    text::truncate_end_with_marker,
};
use serde::{Deserialize, Serialize};

use super::leaf::{SessionLeafTarget, SessionRevision};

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

/// Common envelope for one typed session record.
#[derive(Debug, Clone)]
pub struct SessionEntry {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    payload: SessionEntryPayload,
}

#[derive(Debug, Clone)]
pub(crate) enum SessionEntryPayload {
    Message(Message),
    Compaction(SessionCompaction),
    FileContext(SessionFileContextRecord),
    BranchSummary(SessionBranchSummary),
    BranchState(SessionBranchState),
    SelectedMode(SelectedMode),
    PromptCommand(SessionPromptCommand),
    RunLifecycle(SessionRunLifecycle),
    PlanLifecycle(SessionPlanLifecycle),
    ActiveLeaf(Option<String>),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SessionEntryKind {
    Message,
    Compaction,
    FileContext,
    BranchSummary,
    BranchState,
    SelectedMode,
    PromptCommand,
    RunLifecycle,
    PlanLifecycle,
    ActiveLeaf,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SessionEntryWireRef<'a> {
    id: &'a str,
    parent_id: Option<&'a str>,
    timestamp: &'a str,
    #[serde(rename = "type")]
    kind: SessionEntryKind,
    payload: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SessionEntryWire {
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    #[serde(rename = "type")]
    kind: SessionEntryKind,
    payload: serde_json::Value,
}

impl Serialize for SessionEntry {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let (kind, payload) = match &self.payload {
            SessionEntryPayload::Message(value) => {
                (SessionEntryKind::Message, serde_json::to_value(value))
            }
            SessionEntryPayload::Compaction(value) => {
                (SessionEntryKind::Compaction, serde_json::to_value(value))
            }
            SessionEntryPayload::FileContext(value) => {
                (SessionEntryKind::FileContext, serde_json::to_value(value))
            }
            SessionEntryPayload::BranchSummary(value) => {
                (SessionEntryKind::BranchSummary, serde_json::to_value(value))
            }
            SessionEntryPayload::BranchState(value) => {
                (SessionEntryKind::BranchState, serde_json::to_value(value))
            }
            SessionEntryPayload::SelectedMode(value) => {
                (SessionEntryKind::SelectedMode, serde_json::to_value(value))
            }
            SessionEntryPayload::PromptCommand(value) => {
                (SessionEntryKind::PromptCommand, serde_json::to_value(value))
            }
            SessionEntryPayload::RunLifecycle(value) => {
                (SessionEntryKind::RunLifecycle, serde_json::to_value(value))
            }
            SessionEntryPayload::PlanLifecycle(value) => {
                (SessionEntryKind::PlanLifecycle, serde_json::to_value(value))
            }
            SessionEntryPayload::ActiveLeaf(value) => {
                (SessionEntryKind::ActiveLeaf, serde_json::to_value(value))
            }
        };
        let payload = payload.map_err(serde::ser::Error::custom)?;
        SessionEntryWireRef {
            id: &self.id,
            parent_id: self.parent_id.as_deref(),
            timestamp: &self.timestamp,
            kind,
            payload,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SessionEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = SessionEntryWire::deserialize(deserializer)?;
        let payload = match wire.kind {
            SessionEntryKind::Message => SessionEntryPayload::Message(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::Compaction => SessionEntryPayload::Compaction(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::FileContext => SessionEntryPayload::FileContext(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::BranchSummary => SessionEntryPayload::BranchSummary(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::BranchState => SessionEntryPayload::BranchState(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::SelectedMode => SessionEntryPayload::SelectedMode(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::PromptCommand => SessionEntryPayload::PromptCommand(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::RunLifecycle => SessionEntryPayload::RunLifecycle(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::PlanLifecycle => SessionEntryPayload::PlanLifecycle(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
            SessionEntryKind::ActiveLeaf => SessionEntryPayload::ActiveLeaf(
                serde_json::from_value(wire.payload).map_err(serde::de::Error::custom)?,
            ),
        };
        Ok(Self {
            id: wire.id,
            parent_id: wire.parent_id,
            timestamp: wire.timestamp,
            payload,
        })
    }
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::Message(message),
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::Compaction(compaction),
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::FileContext(context),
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::BranchSummary(summary),
        }
    }

    /// Creates a mode selection entry.
    #[must_use]
    pub fn new_selected_mode(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        selection: SelectedMode,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::SelectedMode(selection),
        }
    }
    /// Creates a generic provider/model/reasoning branch-state entry.
    #[must_use]
    pub fn new_branch_state(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        state: SessionBranchState,
    ) -> Self {
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::BranchState(state),
        }
    }

    /// Creates an active leaf selection entry.
    #[must_use]
    pub fn new_active_leaf(id: String, timestamp: String, target_leaf_id: Option<String>) -> Self {
        Self {
            id,
            parent_id: None,
            timestamp,
            payload: SessionEntryPayload::ActiveLeaf(target_leaf_id),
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::PromptCommand(command),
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::RunLifecycle(lifecycle),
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
        Self {
            id,
            parent_id,
            timestamp,
            payload: SessionEntryPayload::PlanLifecycle(lifecycle),
        }
    }

    /// Returns this entry's stable id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns this entry's parent id.
    #[must_use]
    pub fn parent_id(&self) -> Option<&str> {
        self.parent_id.as_deref()
    }

    /// Returns this entry's timestamp.
    #[must_use]
    pub fn timestamp(&self) -> &str {
        &self.timestamp
    }

    /// Returns this entry's message when it is a message entry.
    #[must_use]
    pub fn message(&self) -> Option<&Message> {
        match &self.payload {
            SessionEntryPayload::Message(message) => Some(message),
            _ => None,
        }
    }

    /// Returns this entry's compaction record when present.
    #[must_use]
    pub fn compaction(&self) -> Option<SessionCompactionRef<'_>> {
        match &self.payload {
            SessionEntryPayload::Compaction(compaction) => Some(SessionCompactionRef {
                trigger: compaction.trigger,
                source_revision: &compaction.source_revision,
                source_boundary: &compaction.source_boundary,
                messages: &compaction.messages,
            }),
            _ => None,
        }
    }

    /// Returns this entry's file context when present.
    #[must_use]
    pub fn file_context(&self) -> Option<&SessionFileContextRecord> {
        match &self.payload {
            SessionEntryPayload::FileContext(context) => Some(context),
            _ => None,
        }
    }

    /// Returns this entry's branch summary fields when present.
    #[must_use]
    pub fn branch_summary(&self) -> Option<SessionBranchSummaryRef<'_>> {
        match &self.payload {
            SessionEntryPayload::BranchSummary(summary) => Some(SessionBranchSummaryRef {
                summary: &summary.summary,
                source_leaf_id: &summary.source_leaf_id,
                target_leaf_id: summary.target_leaf_id.as_deref(),
                message_count: summary.message_count,
                custom_prompt: summary.custom_prompt.as_deref(),
            }),
            _ => None,
        }
    }

    /// Returns this entry's generic provider/model/reasoning branch state when present.
    #[must_use]
    pub fn branch_state(&self) -> Option<&SessionBranchState> {
        match &self.payload {
            SessionEntryPayload::BranchState(state) => Some(state),
            _ => None,
        }
    }

    /// Returns this entry's mode selection when present.
    #[must_use]
    pub fn selected_mode(&self) -> Option<&SelectedMode> {
        match &self.payload {
            SessionEntryPayload::SelectedMode(selection) => Some(selection),
            _ => None,
        }
    }

    /// Returns this entry's prompt command when present.
    #[must_use]
    pub fn prompt_command(&self) -> Option<&SessionPromptCommand> {
        match &self.payload {
            SessionEntryPayload::PromptCommand(command) => Some(command),
            _ => None,
        }
    }

    /// Returns this entry's run lifecycle when present.
    #[must_use]
    pub fn run_lifecycle(&self) -> Option<&SessionRunLifecycle> {
        match &self.payload {
            SessionEntryPayload::RunLifecycle(lifecycle) => Some(lifecycle),
            _ => None,
        }
    }

    /// Returns this entry's plan lifecycle when present.
    #[must_use]
    pub fn plan_lifecycle(&self) -> Option<&SessionPlanLifecycle> {
        match &self.payload {
            SessionEntryPayload::PlanLifecycle(lifecycle) => Some(lifecycle),
            _ => None,
        }
    }

    /// Returns this entry's explicit active leaf selection when present.
    #[must_use]
    pub fn active_leaf_target(&self) -> Option<SessionLeafTarget> {
        match &self.payload {
            SessionEntryPayload::ActiveLeaf(target_leaf_id) => {
                Some(SessionLeafTarget::from_owned(target_leaf_id.clone()))
            }
            _ => None,
        }
    }

    pub(crate) fn is_branch_entry(&self) -> bool {
        !matches!(self.payload, SessionEntryPayload::ActiveLeaf(_))
    }

    pub(super) fn snippet(&self) -> String {
        const SNIPPET_CHARS: usize = 96;
        let raw = match &self.payload {
            SessionEntryPayload::Message(message) => message.display_text(),
            SessionEntryPayload::Compaction(compaction) => format!(
                "{:?} compaction ({} messages)",
                compaction.trigger,
                compaction.messages.len()
            ),
            SessionEntryPayload::BranchSummary(summary) => summary.summary.clone(),
            SessionEntryPayload::FileContext(context) => format!("file context: {}", context.path),
            SessionEntryPayload::BranchState(state) => {
                format!("model: {}/{}", state.provider, state.model)
            }

            SessionEntryPayload::SelectedMode(selection) => {
                format!("selected mode: {}", selection.label())
            }
            SessionEntryPayload::PromptCommand(command) => {
                format!("prompt command: {}", command.text)
            }
            SessionEntryPayload::RunLifecycle(lifecycle) => {
                format!("run {}: {:?}", lifecycle.run_id, lifecycle.status)
            }
            SessionEntryPayload::PlanLifecycle(lifecycle) => {
                format!(
                    "plan {}: {:?}",
                    lifecycle.artifact.display_name, lifecycle.status
                )
            }
            SessionEntryPayload::ActiveLeaf(target_leaf_id) => target_leaf_id.as_ref().map_or_else(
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
        match &self.payload {
            SessionEntryPayload::Message(message) if message.role() == Role::User => {
                Some(message.display_text())
            }
            _ => None,
        }
    }

    pub(crate) fn can_start_compaction_boundary(&self) -> bool {
        matches!(
            self.payload,
            SessionEntryPayload::Message(_) | SessionEntryPayload::BranchSummary(_)
        )
    }

    pub(crate) fn into_parts(self) -> (String, Option<String>, String, SessionEntryPayload) {
        (self.id, self.parent_id, self.timestamp, self.payload)
    }
}

/// An applied strict-v7 model-projection checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionCompaction {
    pub trigger: SessionCompactionTrigger,
    pub source_revision: SessionRevision,
    pub source_boundary: String,

    pub messages: Vec<Message>,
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
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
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
    pub references: Vec<PromptCommandReference>,
    pub skills: Vec<PromptCommandSkill>,
    pub subagents: Vec<PromptCommandSubagentMention>,
    pub subagent_completions: Vec<PromptCommandSubagentCompletion>,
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
    Interrupted,
    Cancelled,
    Deadline,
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
    pub prompt_command_id: String,
    pub budget_source: ExecutionBudgetSource,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub budget_limit_ms: Option<u64>,
    pub started_at: String,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub deadline_at: Option<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub finished_at: Option<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub terminal_cause: Option<ExecutionTerminalCause>,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub final_phase: Option<ExecutionPhase>,

    pub consumed_ms: u64,
    pub model_calls: u32,
    pub tool_calls: u32,
}

fn deserialize_required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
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

    /// Returns whether this plan may be refined in Plan Mode.
    #[must_use]
    pub const fn is_refinable(self) -> bool {
        matches!(
            self,
            Self::Drafting | Self::ReviewPending | Self::SavedStopped | Self::Accepted
        )
    }
}

/// Persisted active-plan lifecycle entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionPlanLifecycle {
    pub artifact: PlanArtifactIdentity,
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

/// Trigger persisted for an applied compaction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionCompactionTrigger {
    Automatic,
    Manual,
}

/// Borrowed fields from an applied compaction.
#[derive(Debug, Clone, Copy)]
pub struct SessionCompactionRef<'a> {
    pub trigger: SessionCompactionTrigger,
    pub source_revision: &'a SessionRevision,
    pub source_boundary: &'a str,
    pub messages: &'a [Message],
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    truncate_end_with_marker(text, max_chars, "...")
}
