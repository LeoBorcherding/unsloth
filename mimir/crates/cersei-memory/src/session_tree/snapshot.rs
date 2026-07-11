//! Live session tree snapshots.

use std::sync::Arc;

use cersei_types::{Message, ModeSelection, PromptCommandSubagentCompletion, Result};

use super::{
    CompressionIntentStatus, ProjectedSessionEntry, SessionCompactionOrigin,
    SessionCompressionIntent, SessionEntry, SessionFileContextRecord, SessionLeafTarget,
    SessionOutputRetentionCounts, SessionPlanLifecycle, SessionPromptCommand, SessionRevision,
    SessionRevisionLeaf, SessionRunLifecycle, SessionTranscript, SessionTreeRow,
    projection::project_entries,
    reducers::{
        active_file_context_records_from_path, active_mode_selection_from_path,
        active_plan_lifecycle_from_path, compression_intents_from_path,
        current_run_lifecycle_from_path, latest_compression_intent_from_path,
        latest_plan_lifecycle_from_path, pending_compression_intents_from_path,
        pending_prompt_commands_from_path, prompt_commands_from_path, run_lifecycles_from_path,
    },
    tree_rows::tree_rows_from_entries,
};

/// Cached tree rows for one live session generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeSnapshot {
    pub session_id: String,
    pub generation: u64,
    pub active_leaf: SessionLeafTarget,
    pub rows: Vec<SessionTreeRow>,
    pub selected_entry_id: Option<String>,
}

/// Active branch projection for one live session generation.
#[derive(Debug, Clone)]
pub struct SessionProjectionSnapshot {
    pub session_id: String,
    pub generation: u64,
    pub active_leaf: SessionLeafTarget,
    pub projected_entries: Vec<ProjectedSessionEntry>,
    pub model_messages: Vec<Message>,
    pub display_items: Vec<SessionDisplayItem>,
    pub mode_selection: Option<ModeSelection>,
    pub plan_lifecycle: Option<SessionPlanLifecycle>,
    pub latest_plan_lifecycle: Option<SessionPlanLifecycle>,
    pub pending_prompt_commands: Vec<SessionPromptCommand>,

    pub prompt_commands: Vec<SessionPromptCommand>,
    pub run_lifecycles: Vec<SessionRunLifecycle>,
    pub compression_intents: Vec<SessionCompressionIntent>,

    pub latest_compression_intent: Option<SessionCompressionIntent>,
    pub pending_compression_intents: Vec<SessionCompressionIntent>,
    pub run_lifecycle: Option<SessionRunLifecycle>,
    pub file_context_records: Vec<SessionFileContextRecord>,
    pub transcript_counts: SessionTranscriptCounts,
}

/// Display item for rebuilding the active visible transcript.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionDisplayItem {
    Message(Message),
    SubagentCompletions(Vec<PromptCommandSubagentCompletion>),
    PlanLifecycle(SessionPlanLifecycle),
    Compaction(SessionCompactionDisplay),
    BranchSummary(String),
}

/// Summary-free metadata for a visible compaction checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionCompactionDisplay {
    pub origin: SessionCompactionOrigin,
    pub phase: CompressionIntentStatus,
    pub source_run_id: Option<String>,
    pub intent_id: Option<String>,
    pub checkpoint_id: String,
    pub tokens_before: u64,
    pub retention: Option<SessionOutputRetentionCounts>,
}

/// Resolved tree selection for navigation and fork operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSelection {
    pub target_leaf: SessionLeafTarget,
    pub editor_text: Option<String>,
}

/// Counts derived from a projected transcript.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionTranscriptCounts {
    pub assistant_turns: usize,
    pub tool_results: usize,
}

/// Result of moving a live session leaf.
#[derive(Debug, Clone)]
pub struct SessionMoveOutcome {
    pub changed: bool,
    pub projection: Arc<SessionProjectionSnapshot>,
}

impl SessionTreeSnapshot {
    /// Builds tree rows from an indexed transcript.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn from_transcript(
        session_id: impl Into<String>,
        generation: u64,
        transcript: &SessionTranscript,
        active_leaf: SessionLeafTarget,
    ) -> Result<Self> {
        let active_leaf = transcript.normalize_target(&active_leaf)?;
        let active_path = transcript.active_path_entries(&active_leaf)?;
        Ok(Self::from_active_path(
            session_id,
            generation,
            &transcript.entries,
            active_leaf,
            &active_path,
        ))
    }

    /// Builds tree rows from cached entries and an active path.
    #[must_use]
    pub(crate) fn from_active_path(
        session_id: impl Into<String>,
        generation: u64,
        entries: &[SessionEntry],
        active_leaf: SessionLeafTarget,
        active_path: &[&SessionEntry],
    ) -> Self {
        let rows = tree_rows_from_entries(entries, active_path);
        let selected_entry_id = rows
            .iter()
            .find(|row| row.is_active_leaf)
            .map(|row| row.entry_id.clone());
        Self {
            session_id: session_id.into(),
            generation,
            active_leaf,
            rows,
            selected_entry_id,
        }
    }
}

impl SessionTreeSnapshot {
    /// Returns this snapshot's concrete optimistic-concurrency revision.
    #[must_use]
    pub fn revision(&self) -> SessionRevision {
        SessionRevision::new(
            self.generation,
            SessionRevisionLeaf::from_normalized_target(self.active_leaf.clone()),
        )
    }
}

impl SessionProjectionSnapshot {
    /// Builds a projection snapshot from a transcript.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path or projection is invalid.
    pub fn from_transcript(
        session_id: impl Into<String>,
        generation: u64,
        transcript: &SessionTranscript,
        active_leaf: SessionLeafTarget,
    ) -> Result<Self> {
        let active_leaf = transcript.normalize_target(&active_leaf)?;
        let active_path = transcript.active_path_entries(&active_leaf)?;
        Self::from_active_path(session_id, generation, active_leaf, &active_path)
    }

    /// Builds a projection snapshot from an already validated active path.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path projection is invalid.
    pub(crate) fn from_active_path(
        session_id: impl Into<String>,
        generation: u64,
        active_leaf: SessionLeafTarget,
        active_path: &[&SessionEntry],
    ) -> Result<Self> {
        let projected_entries = project_entries(active_path)?;
        let model_messages = projected_entries
            .iter()
            .map(ProjectedSessionEntry::message)
            .collect::<Vec<_>>();
        let transcript_counts = SessionTranscriptCounts::from_messages(&model_messages);
        let display_items = display_items_from_path(active_path)?;
        let compression_intents = compression_intents_from_path(active_path);

        let latest_compression_intent = latest_compression_intent_from_path(active_path);
        let pending_compression_intents = pending_compression_intents_from_path(active_path);

        let mode_selection = active_mode_selection_from_path(active_path);
        let plan_lifecycle = active_plan_lifecycle_from_path(active_path);
        let latest_plan_lifecycle = latest_plan_lifecycle_from_path(active_path);
        let pending_prompt_commands = pending_prompt_commands_from_path(active_path);

        let prompt_commands = prompt_commands_from_path(active_path);
        let run_lifecycles = run_lifecycles_from_path(active_path);
        let run_lifecycle = current_run_lifecycle_from_path(active_path);
        let file_context_records = active_file_context_records_from_path(active_path);
        Ok(Self {
            session_id: session_id.into(),
            generation,
            active_leaf,
            projected_entries,
            model_messages,
            display_items,
            mode_selection,
            plan_lifecycle,
            latest_plan_lifecycle,
            pending_prompt_commands,

            prompt_commands,
            run_lifecycles,
            compression_intents,

            latest_compression_intent,
            pending_compression_intents,

            run_lifecycle,
            file_context_records,
            transcript_counts,
        })
    }

    /// Returns this snapshot's concrete optimistic-concurrency revision.
    #[must_use]
    pub fn revision(&self) -> SessionRevision {
        SessionRevision::new(
            self.generation,
            SessionRevisionLeaf::from_normalized_target(self.active_leaf.clone()),
        )
    }
}

impl SessionTranscriptCounts {
    fn from_messages(messages: &[Message]) -> Self {
        Self {
            assistant_turns: messages
                .iter()
                .filter(|message| message.role() == cersei_types::Role::Assistant)
                .count(),
            tool_results: messages
                .iter()
                .filter(|message| message.role() == cersei_types::Role::ToolResult)
                .count(),
        }
    }
}

pub(crate) fn display_items_from_path(path: &[&SessionEntry]) -> Result<Vec<SessionDisplayItem>> {
    if path
        .iter()
        .any(|entry| matches!(entry, SessionEntry::Compaction { .. }))
    {
        project_entries(path)?;
    }

    let mut pending_intent_ids = Vec::new();
    let mut items = Vec::new();
    for entry in path {
        match entry {
            SessionEntry::CompressionIntent { intent, .. } => match intent.status {
                CompressionIntentStatus::Queued => {
                    if !pending_intent_ids.contains(&intent.intent_id) {
                        pending_intent_ids.push(intent.intent_id.clone());
                    }
                }
                CompressionIntentStatus::Applied
                | CompressionIntentStatus::Skipped
                | CompressionIntentStatus::Failed
                | CompressionIntentStatus::Cancelled => {
                    pending_intent_ids.retain(|intent_id| intent_id != &intent.intent_id);
                }
            },
            SessionEntry::Compaction {
                id,
                tokens_before,
                details,
                ..
            } => {
                let details = details.as_deref();
                let origin = details
                    .and_then(|details| details.origin)
                    .unwrap_or(SessionCompactionOrigin::AutomaticTaskBoundary);
                let intent_id = (origin == SessionCompactionOrigin::ManualQueued)
                    .then(|| pending_intent_ids.last().cloned())
                    .flatten();
                items.push(SessionDisplayItem::Compaction(SessionCompactionDisplay {
                    origin,
                    phase: CompressionIntentStatus::Applied,
                    source_run_id: details.and_then(|details| details.source_run_id.clone()),
                    intent_id,
                    checkpoint_id: id.clone(),
                    tokens_before: *tokens_before,
                    retention: details.and_then(|details| details.output_retention),
                }));
            }
            _ => {
                if let Some(item) = display_item_from_entry(entry) {
                    items.push(item);
                }
            }
        }
    }
    Ok(items)
}

fn display_item_from_entry(entry: &SessionEntry) -> Option<SessionDisplayItem> {
    match entry {
        SessionEntry::Message { message, .. } => Some(SessionDisplayItem::Message(message.clone())),
        SessionEntry::BranchSummary { summary, .. } => {
            Some(SessionDisplayItem::BranchSummary(summary.clone()))
        }
        SessionEntry::PlanLifecycle { lifecycle, .. } => {
            Some(SessionDisplayItem::PlanLifecycle(lifecycle.clone()))
        }
        SessionEntry::PromptCommand { command, .. }
            if command.status == super::PromptCommandStatus::Started
                && !command.subagent_completions.is_empty() =>
        {
            Some(SessionDisplayItem::SubagentCompletions(
                command.subagent_completions.clone(),
            ))
        }
        SessionEntry::Compaction { .. }
        | SessionEntry::CompressionIntent { .. }
        | SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::PromptCommand { .. }
        | SessionEntry::RunLifecycle { .. }
        | SessionEntry::ActiveLeaf { .. } => None,
    }
}
