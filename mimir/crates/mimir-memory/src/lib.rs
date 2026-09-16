//! `mimir-memory`: Session persistence for Mimir.

mod append;

#[doc(hidden)]
pub mod atomic_file;

#[doc(hidden)]
pub mod contained_fs;
mod delegation;
pub mod instructions;
mod jsonl;
mod paths;
mod session_tree;
mod usage_journal;

#[doc(inline)]
pub use append::{
    SessionAppendError, SessionAppendItem, SessionAppendOutcome, SessionAppendParent,
    SessionAppendResult, SessionRevisionAppendOutcome,
};

#[doc(inline)]
pub use delegation::DelegationStore;
#[doc(inline)]
pub use jsonl::{
    JsonlSessionStore, SessionCheckpointError, SessionCheckpointOutcome, SessionCheckpointResult,
    SessionFileDiagnostic, SessionListRequest, SessionListing,
};
#[doc(inline)]
pub use paths::{
    is_valid_session_id, new_session_id, sanitize_session_cwd, session_dir_for_cwd, sessions_root,
    validate_session_id,
};
#[doc(inline)]
pub use session_tree::{
    CompletedRun, MAX_PLUGIN_SNAPSHOT_LINES, MAX_PLUGIN_SNAPSHOT_SPANS,
    MAX_PLUGIN_SNAPSHOT_TEXT_BYTES, PlanLifecycleStatus, PlanNoticeKind, PluginDisplaySnapshot,
    PluginSnapshotAnchor, PluginSnapshotEmphasis, PluginSnapshotLine, PluginSnapshotSpan,
    PluginSnapshotTone, ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry,
    PromptCommandImage, PromptCommandStatus, RunLifecycleStatus, SessionBranchSummary,
    SessionBranchSummaryRef, SessionCompaction, SessionCompactionDisplay,
    SessionCompactionMeasurement, SessionCompactionMeasurementBasis, SessionCompactionRef,
    SessionCompactionTrigger, SessionDisplayEntry, SessionDisplayItem, SessionEntry,
    SessionFileContextRecord, SessionFileContextSource, SessionForkOrigin, SessionHeader,
    SessionLeafTarget, SessionMoveOutcome, SessionPlanLifecycle, SessionProjectionSnapshot,
    SessionPromptCommand, SessionRevision, SessionRevisionLeaf, SessionRunLifecycle,
    SessionSelection, SessionTranscript, SessionTranscriptCounts, SessionTreeRow,
    SessionTreeRowContent, SessionTreeRowKind, SessionTreeSnapshot, SessionTreeToolInvocation,
};
#[doc(inline)]
pub use usage_journal::{
    DailyUsage, ModelUsage, UsageJournal, UsagePeriods, UsageQuery, UsageQueryModel,
    UsageQueryResult, UsageQueryScope, UsageRecord, UsageService, UsageSnapshot, UsageSource,
    UsageTotals, aggregate_usage, global_usage_journal_path,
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
