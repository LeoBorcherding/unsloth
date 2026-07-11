//! Session transcript persistence contracts.

use std::{
    fmt::{Display, Formatter},
    sync::Arc,
};

use async_trait::async_trait;
use cersei_types::{CerseiError, Message, Result, SessionInfo};
use std::path::PathBuf;

use crate::{
    SessionAppendItem, SessionAppendParent, SessionAppendResult, SessionBranchSummary,
    SessionCompressionIntent, SessionCompressionIntentTransitionOutcome, SessionEntry,
    SessionFileContextRecord, SessionLeafTarget, SessionMoveOutcome, SessionProjectionSnapshot,
    SessionRevision, SessionRevisionAppendOutcome, SessionSelection, SessionTreeSnapshot,
};

/// Backend for storing and retrieving Mimir session transcripts.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Checkpoint conversation messages and file-context records for a session.
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult;

    /// Load conversation history for a session.
    async fn load(&self, session_id: &str) -> Result<Vec<Message>>;

    /// Load every durable entry across all branches without projection.
    async fn session_entries(&self, session_id: &str) -> Result<Vec<SessionEntry>>;

    /// Delete one session's durable transcript.
    async fn delete_session(&self, session_id: &str) -> Result<()>;

    /// Append typed entries to a session.
    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult;

    /// Append a complete batch only when the live revision still matches.
    async fn append_entries_if_revision(
        &self,
        session_id: &str,
        expected: &SessionRevision,
        entries: &[SessionAppendItem],
    ) -> std::result::Result<SessionRevisionAppendOutcome, crate::SessionAppendError>;

    /// Atomically terminalize an exact queued intent on the current active branch.
    async fn terminalize_compression_intent(
        &self,
        session_id: &str,
        terminal: &SessionCompressionIntent,
    ) -> std::result::Result<SessionCompressionIntentTransitionOutcome, crate::SessionAppendError>;

    /// Return the current concrete live session revision.
    async fn session_revision(&self, session_id: &str) -> Result<SessionRevision>;

    /// Return the active session leaf target.
    async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget>;

    /// Set the active session leaf target.
    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()>;

    /// Build indexed tree rows from live session state.
    async fn tree_snapshot(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionTreeSnapshot>>;

    /// Project live session state into model-visible state.
    async fn project_session(
        &self,
        session_id: &str,
        active_leaf: SessionLeafTarget,
    ) -> Result<Arc<SessionProjectionSnapshot>>;

    /// Move the active live session leaf and return its projection.
    async fn move_active_leaf(
        &self,
        session_id: &str,
        new_leaf: SessionLeafTarget,
        summary: Option<SessionBranchSummary>,
    ) -> Result<SessionMoveOutcome>;

    /// Resolve a tree selection into a leaf target and optional editor text.
    async fn resolve_session_selection(
        &self,
        session_id: &str,
        selected_entry_id: &str,
    ) -> Result<SessionSelection>;

    /// Return model messages from the branch segment being abandoned.
    async fn abandoned_branch_messages(
        &self,
        session_id: &str,
        from_leaf_id: &str,
        to_target: SessionLeafTarget,
    ) -> Result<Vec<Message>>;

    /// List available sessions and isolate malformed session files.
    async fn sessions(&self) -> Result<SessionListing>;
}

/// Valid session summaries plus per-file parse diagnostics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionListing {
    pub sessions: Vec<SessionInfo>,
    pub diagnostics: Vec<SessionFileDiagnostic>,
}

/// Concise diagnostic for one valid-named malformed session file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionFileDiagnostic {
    pub path: PathBuf,
    pub message: String,
}

/// Result returned by a session checkpoint.
pub type SessionCheckpointResult =
    std::result::Result<SessionCheckpointOutcome, SessionCheckpointError>;

/// Counts persisted by a session checkpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionCheckpointOutcome {
    pub appended_messages: usize,
    pub appended_file_contexts: usize,
}

/// Error returned when a session checkpoint partially fails.
#[derive(Debug)]
pub struct SessionCheckpointError {
    pub appended_messages: usize,
    pub appended_file_contexts: usize,
    pub source: CerseiError,
}

impl Display for SessionCheckpointError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "session checkpoint failed after appending {} messages and {} file contexts: {}",
            self.appended_messages, self.appended_file_contexts, self.source
        )
    }
}

impl std::error::Error for SessionCheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl From<SessionCheckpointError> for CerseiError {
    fn from(error: SessionCheckpointError) -> Self {
        error.source
    }
}
