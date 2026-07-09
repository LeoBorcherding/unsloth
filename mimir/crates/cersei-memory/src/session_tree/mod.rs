//! Tree-shaped session transcript types.

mod leaf;
mod parse;
mod path;
mod projection;
mod reducers;
mod schema;
mod snapshot;
mod transcript;
mod tree_rows;
mod validate;

#[cfg(test)]
mod tests;

pub(crate) const TREE_SESSION_VERSION: u8 = 5;

pub use leaf::SessionLeafTarget;
pub(crate) use parse::parse_tree;
pub(crate) use path::SessionPathIndex;
pub use projection::{ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry};
pub(crate) use projection::{branch_messages_after_common_ancestor, project_entries};
pub use schema::{
    PlanLifecycleStatus, PromptCommandImage, PromptCommandStatus, RunLifecycleStatus,
    SessionBranchSummary, SessionBranchSummaryRef, SessionCompaction, SessionCompactionDetails,
    SessionCompactionRef, SessionEntry, SessionFileContextRecord, SessionFileContextSource,
    SessionHeader, SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
};
pub use snapshot::{
    SessionDisplayItem, SessionMoveOutcome, SessionProjectionSnapshot, SessionSelection,
    SessionTranscriptCounts, SessionTreeSnapshot,
};
pub use transcript::SessionTranscript;
pub use tree_rows::{SessionTreeRow, SessionTreeRowKind};
pub(crate) use validate::{
    validate_branch_summary, validate_file_context, validate_plan_lifecycle,
    validate_prompt_command, validate_run_lifecycle,
};
