//! cersei-memory: Memory trait and backends for the Mimir runtime.
//!
//! Memory provides session persistence and retrieval, enabling resumable
//! conversations and long-term knowledge storage.

mod append;
#[cfg(feature = "embed")]
pub mod embedding_memory;
pub mod graph;
mod in_memory;
pub mod instructions;
mod jsonl;
pub mod memdir;
mod paths;
mod session_tree;
pub mod stack;

#[doc(inline)]
pub use append::{
    SessionAppendError, SessionAppendItem, SessionAppendOutcome, SessionAppendParent,
    SessionAppendResult,
};
#[doc(inline)]
pub use in_memory::InMemory;
#[doc(inline)]
pub use jsonl::JsonlMemory;
#[doc(inline)]
pub use paths::{
    is_valid_session_id, new_session_id, sanitize_session_cwd, session_dir_for_cwd, sessions_root,
};
#[doc(inline)]
pub use session_tree::{
    PlanLifecycleStatus, ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry,
    PromptCommandStatus, RunLifecycleStatus, SessionBranchSummary, SessionBranchSummaryRef,
    SessionCompaction, SessionCompactionDetails, SessionCompactionRef, SessionDisplayItem,
    SessionEntry, SessionFileContextRecord, SessionFileContextSource, SessionHeader,
    SessionLeafTarget, SessionMoveOutcome, SessionPlanLifecycle, SessionProjectionSnapshot,
    SessionPromptCommand, SessionRunLifecycle, SessionSelection, SessionTranscript,
    SessionTranscriptCounts, SessionTreeRow, SessionTreeRowKind, SessionTreeSnapshot,
};
#[doc(inline)]
pub use stack::MemoryStack;

use async_trait::async_trait;
use cersei_types::{CerseiError, MemoryEntry, Message, Result, SessionInfo};
use std::fmt::{Display, Formatter};
use std::sync::Arc;

/// Strip YAML frontmatter from content.
#[must_use]
pub fn strip_frontmatter(content: &str) -> String {
    if let Some(stripped) = content.strip_prefix("---")
        && let Some(close_pos) = stripped.find("\n---")
    {
        return stripped[close_pos + 4..]
            .trim_start_matches('\n')
            .to_string();
    }
    content.to_string()
}

/// Memory backend for storing and retrieving agent transcripts.
#[async_trait]
pub trait Memory: Send + Sync {
    /// Checkpoint conversation messages and file-context records for a session.
    async fn checkpoint(
        &self,
        session_id: &str,
        messages: &[Message],
        file_contexts: &[SessionFileContextRecord],
    ) -> SessionCheckpointResult;

    /// Load conversation history for a session.
    async fn load(&self, session_id: &str) -> Result<Vec<Message>>;

    /// Append typed entries to a session.
    async fn append_entries(
        &self,
        session_id: &str,
        parent: SessionAppendParent,
        entries: &[SessionAppendItem],
    ) -> SessionAppendResult;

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

    /// Search memories relevant to a query.
    async fn search(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>>;

    /// List available sessions.
    async fn sessions(&self) -> Result<Vec<SessionInfo>>;

    /// Delete a session.
    async fn delete(&self, session_id: &str) -> Result<()>;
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
