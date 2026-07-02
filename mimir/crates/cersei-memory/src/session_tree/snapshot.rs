//! Live session tree snapshots.

use std::sync::Arc;

use cersei_types::{Message, ModeSelection, Result};

use super::{
    ProjectedSessionEntry, SessionLeafTarget, SessionPlanLifecycle, SessionPromptCommand,
    SessionRunLifecycle, SessionTranscript, SessionTreeRow,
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
    pub transcript: SessionTranscript,
    pub projected_entries: Vec<ProjectedSessionEntry>,
    pub model_messages: Vec<Message>,
    pub mode_selection: Option<ModeSelection>,
    pub plan_lifecycle: Option<SessionPlanLifecycle>,
    pub pending_prompt_commands: Vec<SessionPromptCommand>,
    pub run_lifecycle: Option<SessionRunLifecycle>,
    pub transcript_counts: SessionTranscriptCounts,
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
        let rows = transcript.tree_rows(&active_leaf)?;
        let selected_entry_id = rows
            .iter()
            .find(|row| row.is_active_leaf)
            .map(|row| row.entry_id.clone());
        Ok(Self {
            session_id: session_id.into(),
            generation,
            active_leaf,
            rows,
            selected_entry_id,
        })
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
        let projected_entries = transcript.active_projected_entries(&active_leaf)?;
        let model_messages = projected_entries
            .iter()
            .map(ProjectedSessionEntry::message)
            .collect::<Vec<_>>();
        let transcript_counts = SessionTranscriptCounts::from_messages(&model_messages);
        let mode_selection = transcript.active_mode_selection(&active_leaf)?;
        let plan_lifecycle = transcript.active_plan_lifecycle(&active_leaf)?;
        let pending_prompt_commands = transcript.pending_prompt_commands(&active_leaf)?;
        let run_lifecycle = transcript.current_run_lifecycle(&active_leaf)?;
        Ok(Self {
            session_id: session_id.into(),
            generation,
            active_leaf,
            transcript: transcript.clone(),
            projected_entries,
            model_messages,
            mode_selection,
            plan_lifecycle,
            pending_prompt_commands,
            run_lifecycle,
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
