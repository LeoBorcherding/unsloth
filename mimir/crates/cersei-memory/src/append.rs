//! Batched session append operations.

use crate::session_tree::{
    CompressionIntentStatus, SessionBranchSummary, SessionBranchSummaryRef, SessionCompaction,
    SessionCompressionIntent, SessionEntry, SessionFileContextRecord, SessionLeafTarget,
    SessionPlanLifecycle, SessionPromptCommand, SessionRevision, SessionRunLifecycle,
    SessionTranscript, validate_branch_summary, validate_compaction_details,
    validate_compression_intent, validate_compression_intent_source, validate_file_context,
    validate_plan_lifecycle, validate_prompt_command, validate_run_lifecycle,
};
use cersei_types::{CerseiError, Message, ModeSelection, Result};
use std::{
    collections::{HashMap, HashSet},
    fmt::{Display, Formatter},
};

/// Selects the parent for the first appended session entry.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SessionAppendParent {
    /// Append after the current active session leaf.
    #[default]
    Active,
    /// Append after a specific session leaf target.
    Target(SessionLeafTarget),
}

/// A session entry without generated tree metadata.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionAppendItem {
    /// Append a conversation message.
    Message(Message),
    /// Append a context compaction.
    Compaction(SessionCompaction),
    /// Append a compression-intent lifecycle state.
    CompressionIntent(SessionCompressionIntent),
    /// Append a file-context observation.
    FileContext(SessionFileContextRecord),
    /// Append a branch summary.
    BranchSummary(SessionBranchSummary),
    /// Append a mode selection.
    ModeSelection(ModeSelection),
    /// Append a prompt command lifecycle record.
    PromptCommand(SessionPromptCommand),
    /// Append a run lifecycle record.
    RunLifecycle(SessionRunLifecycle),
    /// Append a plan lifecycle record.
    PlanLifecycle(SessionPlanLifecycle),
}

/// Result returned by a session append batch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionAppendOutcome {
    pub entry_ids: Vec<String>,
}

/// Outcome of an optimistic session append.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionRevisionAppendOutcome {
    /// The revision matched and the complete batch was appended.
    Appended(SessionAppendOutcome),
    /// The session changed before the batch could be appended.
    Stale {
        /// Current concrete revision observed inside the critical section.
        current: SessionRevision,
    },
}

/// Outcome of atomically terminalizing one compression intent on the active branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionCompressionIntentTransitionOutcome {
    /// The exact queued intent was terminalized by this call.
    Appended(SessionAppendOutcome),
    /// The intent is already terminal on the active branch.
    AlreadyResolved(CompressionIntentStatus),
    /// The intent is not present on the active branch.
    NotActive,
}

/// Error returned when a session append batch partially fails.
#[derive(Debug)]
pub struct SessionAppendError {
    pub appended_entries: usize,
    pub entry_ids: Vec<String>,
    pub source: CerseiError,
}

/// Result returned by a session append batch.
pub type SessionAppendResult = std::result::Result<SessionAppendOutcome, SessionAppendError>;

impl Display for SessionAppendError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "session append failed after appending {} entries: {}",
            self.appended_entries, self.source
        )
    }
}

impl std::error::Error for SessionAppendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl From<SessionAppendError> for CerseiError {
    fn from(error: SessionAppendError) -> Self {
        error.source
    }
}

pub(crate) fn append_error(
    appended_entries: usize,
    entry_ids: Vec<String>,
    source: CerseiError,
) -> SessionAppendError {
    SessionAppendError {
        appended_entries,
        entry_ids,
        source,
    }
}
pub(crate) fn reject_unconditional_queued_intents(items: &[SessionAppendItem]) -> Result<()> {
    if items.iter().any(|item| {
        matches!(
            item,
            SessionAppendItem::CompressionIntent(intent)
                if intent.status == CompressionIntentStatus::Queued
        )
    }) {
        return Err(CerseiError::Config(
            "Queued compression intents require a revision-conditional append".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_queued_intent_revision(
    expected: &SessionRevision,
    items: &[SessionAppendItem],
) -> Result<()> {
    for intent in items.iter().filter_map(|item| match item {
        SessionAppendItem::CompressionIntent(intent)
            if intent.status == CompressionIntentStatus::Queued =>
        {
            Some(intent)
        }
        _ => None,
    }) {
        if intent.source_revision.as_ref() != Some(expected)
            || intent.source_boundary.as_ref() != Some(&expected.active_leaf)
        {
            return Err(CerseiError::Config(format!(
                "Queued compression intent '{}' is not bound to the expected session revision",
                intent.intent_id
            )));
        }
    }
    Ok(())
}

pub(crate) fn build_append_entries<S>(
    session: &S,
    active_leaf: SessionLeafTarget,
    parent: SessionAppendParent,
    items: &[SessionAppendItem],
    mut next_id: impl FnMut() -> String,
    mut timestamp: impl FnMut() -> String,
) -> Result<Vec<SessionEntry>>
where
    S: SessionAppendContext + ?Sized,
{
    let mut parent_id = match parent {
        SessionAppendParent::Active => active_leaf.entry_id_or_else(|| session.default_leaf_id()),
        SessionAppendParent::Target(target) => session.resolved_entry_id(&target),
    };
    let active_target = SessionLeafTarget::from_owned(parent_id.clone());
    let mut compression_intent_statuses = session.compression_intent_statuses(&active_target)?;

    let mut compaction_boundaries = session.compaction_boundary_ids(&active_target)?;
    let mut appended_branch_ids = HashSet::with_capacity(items.len());
    let mut entries = Vec::with_capacity(items.len());

    for item in items {
        let id = next_id();
        let entry = append_item_entry(id.clone(), parent_id.clone(), timestamp(), item);
        validate_append_entry(
            session,
            &appended_branch_ids,
            &compaction_boundaries,
            &entry,
            &mut compression_intent_statuses,
        )?;
        if entry.can_start_compaction_suffix() {
            compaction_boundaries.insert(id.clone());
        }
        appended_branch_ids.insert(id.clone());
        parent_id = Some(id);
        entries.push(entry);
    }

    Ok(entries)
}

pub(crate) trait SessionAppendContext {
    fn default_leaf_id(&self) -> Option<String>;

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String>;

    fn compression_intent_statuses(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<HashMap<String, CompressionIntentStatus>>;

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>>;

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()>;
}

impl SessionAppendContext for SessionTranscript {
    fn default_leaf_id(&self) -> Option<String> {
        Self::default_leaf_id(self)
    }

    fn resolved_entry_id(&self, target: &SessionLeafTarget) -> Option<String> {
        Self::resolved_entry_id(self, target)
    }

    fn compression_intent_statuses(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<HashMap<String, CompressionIntentStatus>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter_map(|entry| entry.compression_intent())
            .map(|intent| (intent.intent_id.clone(), intent.status))
            .collect())
    }

    fn compaction_boundary_ids(&self, target: &SessionLeafTarget) -> Result<HashSet<String>> {
        Ok(Self::active_path_entries(self, target)?
            .into_iter()
            .filter(|entry| entry.can_start_compaction_suffix())
            .map(|entry| entry.id().to_string())
            .collect())
    }

    fn validate_leaf_target(&self, target: &SessionLeafTarget) -> Result<()> {
        Self::active_path_entries(self, target).map(|_| ())
    }
}

fn append_item_entry(
    id: String,
    parent_id: Option<String>,
    timestamp: String,
    item: &SessionAppendItem,
) -> SessionEntry {
    match item {
        SessionAppendItem::Message(message) => {
            SessionEntry::new_message(id, parent_id, timestamp, message.clone())
        }
        SessionAppendItem::Compaction(compaction) => {
            SessionEntry::new_compaction(id, parent_id, timestamp, compaction.clone())
        }
        SessionAppendItem::CompressionIntent(intent) => {
            SessionEntry::new_compression_intent(id, parent_id, timestamp, intent.clone())
        }
        SessionAppendItem::FileContext(context) => {
            SessionEntry::new_file_context(id, parent_id, timestamp, context.clone())
        }
        SessionAppendItem::BranchSummary(summary) => {
            SessionEntry::new_branch_summary(id, parent_id, timestamp, summary.clone())
        }
        SessionAppendItem::ModeSelection(selection) => {
            SessionEntry::new_mode_selection(id, parent_id, timestamp, selection.clone())
        }
        SessionAppendItem::PromptCommand(command) => {
            SessionEntry::new_prompt_command(id, parent_id, timestamp, command.clone())
        }
        SessionAppendItem::RunLifecycle(lifecycle) => {
            SessionEntry::new_run_lifecycle(id, parent_id, timestamp, lifecycle.clone())
        }
        SessionAppendItem::PlanLifecycle(lifecycle) => {
            SessionEntry::new_plan_lifecycle(id, parent_id, timestamp, lifecycle.clone())
        }
    }
}

fn validate_append_entry<S>(
    session: &S,
    appended_branch_ids: &HashSet<String>,
    compaction_boundaries: &HashSet<String>,
    entry: &SessionEntry,
    compression_intent_statuses: &mut HashMap<String, CompressionIntentStatus>,
) -> Result<()>
where
    S: SessionAppendContext + ?Sized,
{
    if let Some(compaction) = entry.compaction() {
        validate_append_compaction(entry.id(), compaction_boundaries, compaction)?;
    }
    if let Some(intent) = entry.compression_intent() {
        validate_append_compression_intent(
            entry.id(),
            entry.parent_id(),
            compression_intent_statuses,
            intent,
        )?;
    }
    if let Some(context) = entry.file_context() {
        validate_file_context(entry.id(), context)?;
    }
    if let Some(summary) = entry.branch_summary() {
        validate_append_branch_summary(session, appended_branch_ids, entry.id(), summary)?;
    }
    if let Some(selection) = entry.mode_selection()
        && let Err(message) = selection.validate()
    {
        return Err(CerseiError::Config(format!(
            "Mode selection entry '{}' is invalid: {message}",
            entry.id()
        )));
    }
    if let Some(command) = entry.prompt_command() {
        validate_prompt_command(entry.id(), command)?;
    }
    if let Some(lifecycle) = entry.run_lifecycle() {
        validate_run_lifecycle(entry.id(), lifecycle)?;
    }
    if let Some(lifecycle) = entry.plan_lifecycle() {
        validate_plan_lifecycle(entry.id(), lifecycle)?;
    }
    Ok(())
}

fn validate_append_compression_intent(
    id: &str,
    parent_id: Option<&str>,
    statuses: &mut HashMap<String, CompressionIntentStatus>,
    intent: &SessionCompressionIntent,
) -> Result<()> {
    validate_compression_intent(id, intent)?;

    validate_compression_intent_source(id, parent_id, intent)?;
    let previous = statuses.get(&intent.intent_id).copied();
    match (previous, intent.status) {
        (None, CompressionIntentStatus::Queued)
        | (Some(CompressionIntentStatus::Queued), CompressionIntentStatus::Queued)
        | (Some(CompressionIntentStatus::Queued), _) => {}
        (None, status) => {
            return Err(CerseiError::Config(format!(
                "Compression intent entry '{id}' starts intent '{}' with terminal status '{status:?}'",
                intent.intent_id
            )));
        }
        (Some(status), _) => {
            return Err(CerseiError::Config(format!(
                "Compression intent entry '{id}' follows terminal status '{status:?}' for intent '{}'",
                intent.intent_id
            )));
        }
    }
    statuses.insert(intent.intent_id.clone(), intent.status);
    Ok(())
}

fn validate_append_compaction(
    id: &str,
    compaction_boundaries: &HashSet<String>,
    compaction: crate::SessionCompactionRef<'_>,
) -> Result<()> {
    if compaction.summary.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty summary"
        )));
    }
    if let Some(details) = compaction.details {
        validate_compaction_details(id, details)?;
    }
    let Some(first_kept_entry_id) = compaction.first_kept_entry_id.map(str::trim) else {
        return Ok(());
    };
    if first_kept_entry_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty firstKeptEntryId"
        )));
    }

    if !compaction_boundaries.contains(first_kept_entry_id) {
        return Err(CerseiError::Config(format!(
            "Compaction firstKeptEntryId '{first_kept_entry_id}' does not reference a message or branch summary on the active path"
        )));
    }
    Ok(())
}

fn validate_append_branch_summary<S>(
    session: &S,
    appended_branch_ids: &HashSet<String>,
    id: &str,
    summary: SessionBranchSummaryRef<'_>,
) -> Result<()>
where
    S: SessionAppendContext + ?Sized,
{
    validate_branch_summary(id, summary)?;
    validate_append_leaf_target(
        session,
        appended_branch_ids,
        &SessionLeafTarget::entry(summary.source_leaf_id),
    )?;
    validate_append_leaf_target(
        session,
        appended_branch_ids,
        &SessionLeafTarget::from_owned(summary.target_leaf_id.map(ToString::to_string)),
    )
}

fn validate_append_leaf_target<S>(
    session: &S,
    appended_branch_ids: &HashSet<String>,
    target: &SessionLeafTarget,
) -> Result<()>
where
    S: SessionAppendContext + ?Sized,
{
    let SessionLeafTarget::Entry(id) = target else {
        return Ok(());
    };
    if appended_branch_ids.contains(id.trim()) {
        return Ok(());
    }
    session.validate_leaf_target(target)
}
