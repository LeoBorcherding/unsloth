//! Tree-shaped session transcript types.

mod leaf;
mod parse;
mod path;
mod projection;
mod reducers;
mod schema;
mod snapshot;

pub(crate) mod summary;
mod transcript;
mod tree_rows;
mod validate;

#[cfg(test)]
mod tests;

pub(crate) const TREE_SESSION_VERSION: u8 = 6;

pub use leaf::{SessionLeafTarget, SessionRevision, SessionRevisionLeaf};
pub(crate) use parse::{parse_entry_line, parse_tree};
pub(crate) use path::SessionPathIndex;
pub use projection::{ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry};
pub(crate) use projection::{branch_messages_after_common_ancestor, project_entries};
pub use schema::{
    CompressionIntentStatus, PlanLifecycleStatus, PromptCommandImage, PromptCommandStatus,
    RunLifecycleStatus, SessionBranchSummary, SessionBranchSummaryRef, SessionCompaction,
    SessionCompactionDetails, SessionCompactionOrigin, SessionCompactionRef,
    SessionCompressionIntent, SessionCompressionPolicyFingerprint, SessionEntry,
    SessionFileContextRecord, SessionFileContextSource, SessionForkOrigin, SessionHeader,
    SessionOutputRetentionCounts, SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
};
pub use snapshot::{
    SessionCompactionDisplay, SessionDisplayItem, SessionMoveOutcome, SessionProjectionSnapshot,
    SessionSelection, SessionTranscriptCounts, SessionTreeSnapshot,
};
pub use transcript::SessionTranscript;
pub use tree_rows::{SessionTreeRow, SessionTreeRowKind};
pub(crate) use validate::{
    CanonicalEntryValidator, validate_branch_summary, validate_compaction_details,
    validate_compression_intent, validate_compression_intent_source, validate_file_context,
    validate_plan_lifecycle, validate_prompt_command, validate_run_lifecycle,
};
