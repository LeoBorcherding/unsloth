//! cersei-memory: Memory trait and backends for the Mimir runtime.
//!
//! Memory provides session persistence and retrieval, enabling resumable
//! conversations and long-term knowledge storage.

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
    SessionCompaction, SessionCompactionDetails, SessionCompactionRef, SessionEntry,
    SessionFileContextRecord, SessionFileContextSource, SessionHeader, SessionLeafTarget,
    SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle, SessionTranscript,
    SessionTreeRow, SessionTreeRowKind,
};
#[doc(inline)]
pub use stack::MemoryStack;

use async_trait::async_trait;
use cersei_types::{MemoryEntry, Message, Result, SessionInfo};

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
    /// Store conversation messages for a session.
    async fn store(&self, session_id: &str, messages: &[Message]) -> Result<()>;

    /// Load conversation history for a session.
    async fn load(&self, session_id: &str) -> Result<Vec<Message>>;

    /// Append a typed context compaction entry for a session.
    async fn append_compaction(
        &self,
        session_id: &str,
        compaction: SessionCompaction,
    ) -> Result<String>;

    /// Append a typed file-context entry for a session.
    async fn append_file_context(
        &self,
        session_id: &str,
        context: SessionFileContextRecord,
    ) -> Result<String>;

    /// Append a typed branch summary entry for a session.
    async fn append_branch_summary(
        &self,
        session_id: &str,
        summary: SessionBranchSummary,
        parent: SessionLeafTarget,
    ) -> Result<String>;

    /// Append a typed mode selection entry for a session.
    async fn append_mode_selection(
        &self,
        session_id: &str,
        selection: cersei_types::ModeSelection,
    ) -> Result<String>;

    /// Append a typed prompt command lifecycle entry for a session.
    async fn append_prompt_command(
        &self,
        session_id: &str,
        command: SessionPromptCommand,
    ) -> Result<String>;

    /// Append a typed run lifecycle entry for a session.
    async fn append_run_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionRunLifecycle,
    ) -> Result<String>;

    /// Append a typed plan lifecycle entry for a session.
    async fn append_plan_lifecycle(
        &self,
        session_id: &str,
        lifecycle: SessionPlanLifecycle,
    ) -> Result<String>;

    /// Return the active session leaf target.
    async fn active_leaf_target(&self, session_id: &str) -> Result<SessionLeafTarget>;

    /// Set the active session leaf target.
    async fn set_active_leaf_target(
        &self,
        session_id: &str,
        target: SessionLeafTarget,
    ) -> Result<()>;

    /// Load typed session entries for a session.
    async fn load_transcript(&self, session_id: &str) -> Result<SessionTranscript>;

    /// Search memories relevant to a query.
    async fn search(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>>;

    /// List available sessions.
    async fn sessions(&self) -> Result<Vec<SessionInfo>>;

    /// Delete a session.
    async fn delete(&self, session_id: &str) -> Result<()>;
}
