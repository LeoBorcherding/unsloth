//! `cersei-memory`: Session persistence and Markdown long-term memory for Mimir.
//!
//! Session transcripts are handled by [`SessionStore`]. Durable user and
//! project memory is handled by [`MimirMemory`].

mod append;
#[doc(hidden)]
pub mod contained_fs;
mod in_memory;
pub mod instructions;
mod jsonl;
pub mod long_term;
mod paths;
mod session_store;
mod session_tree;

#[doc(inline)]
pub use append::{
    SessionAppendError, SessionAppendItem, SessionAppendOutcome, SessionAppendParent,
    SessionAppendResult, SessionCompressionIntentTransitionOutcome, SessionRevisionAppendOutcome,
};
#[doc(inline)]
pub use in_memory::InMemorySessionStore;
#[doc(inline)]
pub use jsonl::JsonlSessionStore;
#[doc(inline)]
pub use long_term::{
    DailyLogRequest, MemoryOrigin, MemoryRetrievalHit, MemoryScope, MemoryStats,
    MemoryWriteOutcome, MemoryWriteRequest, MimirMemory, ProjectIdentity,
};
#[doc(inline)]
pub use paths::{
    is_valid_session_id, new_session_id, sanitize_session_cwd, session_dir_for_cwd, sessions_root,
    validate_session_id,
};
#[doc(inline)]
pub use session_store::{
    SessionCheckpointError, SessionCheckpointOutcome, SessionCheckpointResult,
    SessionFileDiagnostic, SessionListing, SessionStore,
};
#[doc(inline)]
pub use session_tree::{
    CompressionIntentStatus, PlanLifecycleStatus, ProjectedCompaction, ProjectedMessage,
    ProjectedSessionEntry, PromptCommandImage, PromptCommandStatus, RunLifecycleStatus,
    SessionBranchSummary, SessionBranchSummaryRef, SessionCompaction, SessionCompactionDetails,
    SessionCompactionDisplay, SessionCompactionOrigin, SessionCompactionRef,
    SessionCompressionIntent, SessionCompressionPolicyFingerprint, SessionDisplayItem,
    SessionEntry, SessionFileContextRecord, SessionFileContextSource, SessionForkOrigin,
    SessionHeader, SessionLeafTarget, SessionMoveOutcome, SessionOutputRetentionCounts,
    SessionPlanLifecycle, SessionProjectionSnapshot, SessionPromptCommand, SessionRevision,
    SessionRevisionLeaf, SessionRunLifecycle, SessionSelection, SessionTranscript,
    SessionTranscriptCounts, SessionTreeRow, SessionTreeRowKind, SessionTreeSnapshot,
};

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
