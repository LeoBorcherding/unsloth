//! Live session tree snapshots.

use std::sync::Arc;

use cersei_types::{Message, ModeSelection, PromptCommandSubagentCompletion, Result};

use super::{
    ProjectedSessionEntry, SessionCompaction, SessionEntry, SessionFileContextRecord,
    SessionLeafTarget, SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
    SessionTranscript, SessionTreeRow,
    projection::project_entries,
    reducers::{
        active_file_context_records_from_path, active_mode_selection_from_path,
        active_plan_lifecycle_from_path, current_run_lifecycle_from_path,
        latest_plan_lifecycle_from_path, pending_prompt_commands_from_path,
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
    Compaction(Box<SessionCompaction>),
    BranchSummary(String),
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
        let mode_selection = active_mode_selection_from_path(active_path);
        let plan_lifecycle = active_plan_lifecycle_from_path(active_path);
        let latest_plan_lifecycle = latest_plan_lifecycle_from_path(active_path);
        let pending_prompt_commands = pending_prompt_commands_from_path(active_path);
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
            run_lifecycle,
            file_context_records,
            transcript_counts,
        })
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
    let start_index = latest_compaction_display_start(path);
    Ok(path[start_index..]
        .iter()
        .filter_map(|entry| display_item_from_entry(entry))
        .collect())
}

fn latest_compaction_display_start(path: &[&SessionEntry]) -> usize {
    let Some((
        compaction_index,
        SessionEntry::Compaction {
            first_kept_entry_id,
            ..
        },
    )) = path
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| matches!(entry, SessionEntry::Compaction { .. }))
    else {
        return 0;
    };
    let Some(first_kept_entry_id) = first_kept_entry_id else {
        return compaction_index;
    };

    path.iter()
        .position(|entry| entry.id() == first_kept_entry_id.as_str())
        .unwrap_or(0)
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
        SessionEntry::Compaction {
            summary,
            first_kept_entry_id,
            tokens_before,
            details,
            ..
        } => Some(SessionDisplayItem::Compaction(Box::new(
            SessionCompaction {
                summary: summary.clone(),
                first_kept_entry_id: first_kept_entry_id.clone(),
                tokens_before: *tokens_before,
                details: details.as_deref().cloned(),
            },
        ))),
        SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::PromptCommand { .. }
        | SessionEntry::RunLifecycle { .. }
        | SessionEntry::ActiveLeaf { .. } => None,
    }
}
