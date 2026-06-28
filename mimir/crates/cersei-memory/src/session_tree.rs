//! Tree-shaped session transcript types.

use cersei_types::{
    CerseiError, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, Message, ModeSelection, Result, Role, text::truncate_end_with_marker,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub(crate) const TREE_SESSION_VERSION: u8 = 4;

/// A tree-shaped session transcript.
#[derive(Debug, Clone, Default)]
pub struct SessionTranscript {
    pub header: Option<SessionHeader>,
    pub entries: Vec<SessionEntry>,
    pub path: Option<PathBuf>,
}

/// Target used when resolving a session branch.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SessionLeafTarget {
    /// Use the transcript's latest branch entry.
    #[default]
    Default,
    /// Use the root before any branch entry.
    Root,
    /// Use a specific branch entry.
    Entry(String),
}

impl SessionLeafTarget {
    /// Creates a target for one branch entry.
    #[must_use]
    pub fn entry(id: impl Into<String>) -> Self {
        Self::Entry(id.into())
    }

    /// Creates a root or entry target from an optional entry id.
    #[must_use]
    pub fn from_entry_id(id: Option<String>) -> Self {
        id.map_or(Self::Root, Self::Entry)
    }

    /// Resolves this target to a concrete entry id for a transcript.
    #[must_use]
    pub fn resolved_entry_id(&self, transcript: &SessionTranscript) -> Option<String> {
        match self {
            Self::Default => transcript.default_leaf_id(),
            Self::Root => None,
            Self::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub(crate) fn entry_id_or_else(
        self,
        default: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        match self {
            Self::Default => default(),
            Self::Root => None,
            Self::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub(crate) fn from_path(id: Option<&str>) -> Self {
        id.map_or(Self::Root, |id| Self::Entry(id.to_string()))
    }

    pub(crate) fn from_owned(id: Option<String>) -> Self {
        id.map_or(Self::Root, Self::Entry)
    }
}

impl SessionTranscript {
    /// Returns the default active leaf for this transcript.
    #[must_use]
    pub fn default_leaf_id(&self) -> Option<String> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.is_branch_entry())
            .map(SessionEntry::id)
            .filter(|id| !id.trim().is_empty())
            .map(ToString::to_string)
    }

    /// Returns the current active leaf, or the default branch leaf.
    #[must_use]
    pub fn active_leaf_target(&self) -> SessionLeafTarget {
        let Some((index, target)) = self
            .entries
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, entry)| entry.active_leaf_target().map(|target| (index, target)))
        else {
            return SessionLeafTarget::from_owned(self.default_leaf_id());
        };

        self.latest_descendant_after_active_leaf(index, &target)
            .map(SessionLeafTarget::Entry)
            .unwrap_or(target)
    }

    fn latest_descendant_after_active_leaf(
        &self,
        active_leaf_index: usize,
        target: &SessionLeafTarget,
    ) -> Option<String> {
        let mut active_ids = HashSet::new();
        if let Some(id) = target.resolved_entry_id(self) {
            active_ids.insert(id);
        }

        let mut latest = None;
        for entry in self
            .entries
            .iter()
            .skip(active_leaf_index.saturating_add(1))
        {
            if !entry.is_branch_entry() {
                continue;
            }

            let extends_active_branch = match entry.parent_id() {
                Some(parent_id) => active_ids.contains(parent_id),
                None => matches!(target, SessionLeafTarget::Root),
            };
            if extends_active_branch {
                active_ids.insert(entry.id().to_string());
                latest = Some(entry.id().to_string());
            }
        }
        latest
    }

    /// Returns entries on the root-to-leaf path.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected leaf or one of its ancestors is absent.
    pub fn active_path_entries(&self, target: &SessionLeafTarget) -> Result<Vec<&SessionEntry>> {
        let Some(leaf_id) = target.resolved_entry_id(self) else {
            return Ok(Vec::new());
        };

        let mut by_id = HashMap::new();
        for entry in &self.entries {
            if !entry.is_branch_entry() {
                continue;
            }
            if by_id.insert(entry.id(), entry).is_some() {
                return Err(CerseiError::Config(format!(
                    "Session transcript contains duplicate entry id '{}'",
                    entry.id()
                )));
            }
        }
        let mut path = Vec::new();
        let mut current_id = Some(leaf_id.as_str());
        let mut seen = HashSet::new();

        while let Some(id) = current_id {
            if !seen.insert(id.to_string()) {
                return Err(CerseiError::Config(format!(
                    "Session branch contains a parent cycle at '{id}'"
                )));
            }
            let entry = by_id.get(id).copied().ok_or_else(|| {
                CerseiError::Config(format!("Session branch references missing entry '{id}'"))
            })?;
            path.push(entry);
            current_id = entry.parent_id();
        }

        path.reverse();
        Ok(path)
    }

    /// Returns active entries projected into model messages.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_model_messages(&self, target: &SessionLeafTarget) -> Result<Vec<Message>> {
        Ok(self
            .active_projection(target)?
            .into_iter()
            .map(|projected| projected.message)
            .collect())
    }

    /// Returns active projected model messages with their source entry ids.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_projection(&self, target: &SessionLeafTarget) -> Result<Vec<ProjectedMessage>> {
        Ok(self
            .active_projected_entries(target)?
            .into_iter()
            .map(ProjectedSessionEntry::into_message)
            .collect())
    }

    /// Returns active projected entries with compactions preserved as entries.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path or compaction boundary is invalid.
    pub fn active_projected_entries(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Vec<ProjectedSessionEntry>> {
        let path = self.active_path_entries(target)?;
        project_entries(&path)
    }

    /// Returns tree rows for branch browsing.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn tree_rows(&self, target: &SessionLeafTarget) -> Result<Vec<SessionTreeRow>> {
        let active_path = self.active_path_entries(target)?;
        let active_leaf_id = active_path
            .iter()
            .rev()
            .find(|entry| SessionTreeRowKind::from_entry(entry).is_some())
            .map(|entry| entry.id());
        let active_ids = active_path
            .iter()
            .map(|entry| entry.id().to_string())
            .collect::<HashSet<_>>();
        let visible_links = visible_tree_links(&self.entries);
        let mut rows = Vec::new();

        for entry in self.entries.iter().filter(|entry| entry.is_branch_entry()) {
            let Some(kind) = SessionTreeRowKind::from_entry(entry) else {
                continue;
            };
            rows.push(SessionTreeRow {
                entry_id: entry.id().to_string(),
                parent_id: visible_links.parent_ids.get(entry.id()).cloned().flatten(),
                depth: visible_links
                    .depths
                    .get(entry.id())
                    .copied()
                    .unwrap_or_default(),
                kind,
                on_active_path: active_ids.contains(entry.id()),
                is_active_leaf: active_leaf_id == Some(entry.id()),
                child_count: visible_links
                    .child_counts
                    .get(entry.id())
                    .copied()
                    .unwrap_or_default(),
                timestamp: entry.timestamp().to_string(),
                snippet: entry.snippet(),
                prompt_text: entry.user_prompt_text(),
            });
        }

        Ok(rows)
    }

    /// Returns model messages from the branch segment being abandoned.
    ///
    /// The segment starts after the common ancestor of `from_leaf_id` and
    /// `to_leaf_id` and ends at `from_leaf_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if either leaf id is invalid.
    pub fn abandoned_branch_messages(
        &self,
        from_leaf_id: &str,
        to_target: &SessionLeafTarget,
    ) -> Result<Vec<Message>> {
        let from_projection =
            self.active_projection(&SessionLeafTarget::Entry(from_leaf_id.to_string()))?;
        let to_projection = self.active_projection(to_target)?;
        let common_len = from_projection
            .iter()
            .zip(to_projection.iter())
            .take_while(|(left, right)| left.entry_id == right.entry_id)
            .count();
        Ok(from_projection[common_len..]
            .iter()
            .map(|entry| entry.message.clone())
            .collect())
    }

    /// Returns the latest mode selection on the active branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path is invalid.
    pub fn active_mode_selection(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<ModeSelection>> {
        Ok(self
            .active_path_entries(target)?
            .iter()
            .rev()
            .find_map(|entry| entry.mode_selection().cloned()))
    }
}

/// Header metadata for a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionHeader {
    #[serde(rename = "type")]
    pub(crate) entry_type: String,
    pub version: u8,
    pub id: String,
    pub timestamp: String,
    pub cwd: String,
}

/// A typed entry in a tree-shaped session transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum SessionEntry {
    #[serde(rename = "message")]
    Message {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    },
    #[serde(rename = "compaction")]
    Compaction {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        summary: String,
        #[serde(rename = "firstKeptEntryId")]
        first_kept_entry_id: Option<String>,
        #[serde(rename = "tokensBefore")]
        tokens_before: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        details: Option<Box<SessionCompactionDetails>>,
    },
    #[serde(rename = "file_context")]
    FileContext {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        context: SessionFileContextRecord,
    },
    #[serde(rename = "branch_summary")]
    BranchSummary {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        summary: String,
        #[serde(rename = "sourceLeafId")]
        source_leaf_id: String,
        #[serde(rename = "targetLeafId")]
        target_leaf_id: Option<String>,
        #[serde(rename = "messageCount")]
        message_count: usize,
        #[serde(rename = "customPrompt", skip_serializing_if = "Option::is_none")]
        custom_prompt: Option<String>,
    },
    #[serde(rename = "mode_selection")]
    ModeSelection {
        id: String,
        #[serde(rename = "parentId")]
        parent_id: Option<String>,
        timestamp: String,
        selection: ModeSelection,
    },
    #[serde(rename = "active_leaf")]
    ActiveLeaf {
        id: String,
        timestamp: String,
        #[serde(rename = "targetLeafId")]
        target_leaf_id: Option<String>,
    },
}

impl SessionEntry {
    /// Creates a message entry.
    #[must_use]
    pub fn new_message(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        message: Message,
    ) -> Self {
        Self::Message {
            id,
            parent_id,
            timestamp,
            message,
        }
    }

    /// Creates a compaction entry.
    #[must_use]
    pub fn new_compaction(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        compaction: SessionCompaction,
    ) -> Self {
        Self::Compaction {
            id,
            parent_id,
            timestamp,
            summary: compaction.summary,
            first_kept_entry_id: compaction.first_kept_entry_id,
            tokens_before: compaction.tokens_before,
            details: compaction.details.map(Box::new),
        }
    }

    /// Creates a file-context entry.
    #[must_use]
    pub fn new_file_context(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        context: SessionFileContextRecord,
    ) -> Self {
        Self::FileContext {
            id,
            parent_id,
            timestamp,
            context,
        }
    }

    /// Creates a branch summary entry.
    #[must_use]
    pub fn new_branch_summary(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        summary: SessionBranchSummary,
    ) -> Self {
        Self::BranchSummary {
            id,
            parent_id,
            timestamp,
            summary: summary.summary,
            source_leaf_id: summary.source_leaf_id,
            target_leaf_id: summary.target_leaf_id,
            message_count: summary.message_count,
            custom_prompt: summary.custom_prompt,
        }
    }

    /// Creates a mode selection entry.
    #[must_use]
    pub fn new_mode_selection(
        id: String,
        parent_id: Option<String>,
        timestamp: String,
        selection: ModeSelection,
    ) -> Self {
        Self::ModeSelection {
            id,
            parent_id,
            timestamp,
            selection,
        }
    }

    /// Creates an active leaf selection entry.
    #[must_use]
    pub fn new_active_leaf(id: String, timestamp: String, target_leaf_id: Option<String>) -> Self {
        Self::ActiveLeaf {
            id,
            timestamp,
            target_leaf_id,
        }
    }

    /// Returns this entry's stable id.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Message { id, .. }
            | Self::Compaction { id, .. }
            | Self::FileContext { id, .. }
            | Self::BranchSummary { id, .. }
            | Self::ModeSelection { id, .. }
            | Self::ActiveLeaf { id, .. } => id,
        }
    }

    /// Returns this entry's parent id.
    #[must_use]
    pub fn parent_id(&self) -> Option<&str> {
        match self {
            Self::Message { parent_id, .. }
            | Self::Compaction { parent_id, .. }
            | Self::FileContext { parent_id, .. }
            | Self::BranchSummary { parent_id, .. }
            | Self::ModeSelection { parent_id, .. } => parent_id.as_deref(),
            Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's timestamp.
    #[must_use]
    pub fn timestamp(&self) -> &str {
        match self {
            Self::Message { timestamp, .. }
            | Self::Compaction { timestamp, .. }
            | Self::FileContext { timestamp, .. }
            | Self::BranchSummary { timestamp, .. }
            | Self::ModeSelection { timestamp, .. }
            | Self::ActiveLeaf { timestamp, .. } => timestamp,
        }
    }

    /// Returns this entry's message when it is a message entry.
    #[must_use]
    pub fn message(&self) -> Option<&Message> {
        match self {
            Self::Message { message, .. } => Some(message),
            Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's compaction details when it is a compaction entry.
    #[must_use]
    pub fn compaction(&self) -> Option<SessionCompactionRef<'_>> {
        match self {
            Self::Message { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::ActiveLeaf { .. } => None,
            Self::Compaction {
                summary,
                first_kept_entry_id,
                tokens_before,
                details,
                ..
            } => Some(SessionCompactionRef {
                summary,
                first_kept_entry_id: first_kept_entry_id.as_deref(),
                tokens_before: *tokens_before,
                details: details.as_deref(),
            }),
        }
    }

    /// Returns this entry's file context when present.
    #[must_use]
    pub fn file_context(&self) -> Option<&SessionFileContextRecord> {
        match self {
            Self::FileContext { context, .. } => Some(context),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's branch summary fields when present.
    #[must_use]
    pub fn branch_summary(&self) -> Option<SessionBranchSummaryRef<'_>> {
        match self {
            Self::BranchSummary {
                summary,
                source_leaf_id,
                target_leaf_id,
                message_count,
                custom_prompt,
                ..
            } => Some(SessionBranchSummaryRef {
                summary,
                source_leaf_id,
                target_leaf_id: target_leaf_id.as_deref(),
                message_count: *message_count,
                custom_prompt: custom_prompt.as_deref(),
            }),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::ModeSelection { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's mode selection when present.
    #[must_use]
    pub fn mode_selection(&self) -> Option<&ModeSelection> {
        match self {
            Self::ModeSelection { selection, .. } => Some(selection),
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    /// Returns this entry's explicit active leaf selection when present.
    #[must_use]
    pub fn active_leaf_target(&self) -> Option<SessionLeafTarget> {
        match self {
            Self::ActiveLeaf { target_leaf_id, .. } => {
                Some(SessionLeafTarget::from_owned(target_leaf_id.clone()))
            }
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. } => None,
        }
    }

    fn is_branch_entry(&self) -> bool {
        matches!(
            self,
            Self::Message { .. }
                | Self::Compaction { .. }
                | Self::FileContext { .. }
                | Self::BranchSummary { .. }
                | Self::ModeSelection { .. }
        )
    }

    fn snippet(&self) -> String {
        const SNIPPET_CHARS: usize = 96;
        let raw = match self {
            Self::Message { message, .. } => message.display_text(),
            Self::Compaction { summary, .. } | Self::BranchSummary { summary, .. } => {
                summary.clone()
            }
            Self::FileContext { context, .. } => format!("file context: {}", context.path),
            Self::ModeSelection { selection, .. } => {
                format!("mode selection: {}", selection.mode_labels().join(","))
            }
            Self::ActiveLeaf { target_leaf_id, .. } => target_leaf_id.as_ref().map_or_else(
                || "active leaf: root".to_string(),
                |id| format!("active leaf: {id}"),
            ),
        };
        let single_line = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        truncate_chars(&single_line, SNIPPET_CHARS)
    }

    fn user_prompt_text(&self) -> Option<String> {
        match self {
            Self::Message { message, .. } if message.role() == Role::User => {
                Some(message.display_text())
            }
            Self::Message { .. }
            | Self::Compaction { .. }
            | Self::FileContext { .. }
            | Self::BranchSummary { .. }
            | Self::ModeSelection { .. }
            | Self::ActiveLeaf { .. } => None,
        }
    }

    pub(crate) fn can_start_compaction_suffix(&self) -> bool {
        matches!(self, Self::Message { .. } | Self::BranchSummary { .. })
    }
}

/// A compaction entry without generated tree metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionCompaction {
    pub summary: String,
    pub first_kept_entry_id: Option<String>,
    pub tokens_before: u64,
    pub details: Option<SessionCompactionDetails>,
}

/// A persisted observation about one file in session context.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionFileContextRecord {
    pub path: String,
    pub content_fingerprint: String,
    pub source: SessionFileContextSource,
    pub observed_at: String,
    pub requires_reread: bool,
}

/// Source of a persisted file-context observation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SessionFileContextSource {
    ReadTool,
    MimirEdited,
    UserEdited,
    FileMentioned,
}

/// A branch summary entry without generated tree metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionBranchSummary {
    pub summary: String,
    pub source_leaf_id: String,
    pub target_leaf_id: Option<String>,
    pub message_count: usize,
    pub custom_prompt: Option<String>,
}

/// Borrowed branch summary fields from a session entry.
#[derive(Debug, Clone, Copy)]
pub struct SessionBranchSummaryRef<'a> {
    pub summary: &'a str,
    pub source_leaf_id: &'a str,
    pub target_leaf_id: Option<&'a str>,
    pub message_count: usize,
    pub custom_prompt: Option<&'a str>,
}

/// Borrowed compaction fields from a session entry.
#[derive(Debug, Clone, Copy)]
pub struct SessionCompactionRef<'a> {
    pub summary: &'a str,
    pub first_kept_entry_id: Option<&'a str>,
    pub tokens_before: u64,
    pub details: Option<&'a SessionCompactionDetails>,
}

/// Mimir-specific context compaction metadata.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionCompactionDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<ContextCompactionStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<ContextCompactionReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<ContextCompactionStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_after: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages_before: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub messages_after: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_message_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before_breakdown: Option<ContextTokenBreakdown>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after_breakdown: Option<ContextTokenBreakdown>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_context: Vec<SessionFileContextRecord>,
}

/// A projected model message and the entry that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedMessage {
    pub entry_id: String,
    pub message: Message,
}

/// A projected transcript entry.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "session projection keeps compaction state inline for straightforward cloning and matching"
)]
pub enum ProjectedSessionEntry {
    Message(ProjectedMessage),
    BranchSummary(ProjectedMessage),
    Compaction(ProjectedCompaction),
}

impl ProjectedSessionEntry {
    /// Returns the source session entry id.
    #[must_use]
    pub fn entry_id(&self) -> &str {
        match self {
            Self::Message(message) | Self::BranchSummary(message) => &message.entry_id,
            Self::Compaction(compaction) => &compaction.entry_id,
        }
    }

    /// Returns the model-visible message for this projected entry.
    #[must_use]
    pub fn message(&self) -> Message {
        self.clone().into_message().message
    }

    fn into_message(self) -> ProjectedMessage {
        match self {
            Self::Message(message) | Self::BranchSummary(message) => message,
            Self::Compaction(compaction) => ProjectedMessage {
                entry_id: compaction.entry_id,
                message: Message::user(compaction.compaction.summary),
            },
        }
    }
}

/// A projected compaction entry and its persisted fields.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedCompaction {
    pub entry_id: String,
    pub compaction: SessionCompaction,
}

/// A row in the session tree browser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeRow {
    pub entry_id: String,
    pub parent_id: Option<String>,
    pub depth: usize,
    pub kind: SessionTreeRowKind,
    pub on_active_path: bool,
    pub is_active_leaf: bool,
    pub child_count: usize,
    pub timestamp: String,
    pub snippet: String,
    pub prompt_text: Option<String>,
}

/// Display kind for a session tree row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionTreeRowKind {
    User,
    Assistant,
    Tool,
    System,
    Compaction,
    BranchSummary,
}

impl SessionTreeRowKind {
    fn from_entry(entry: &SessionEntry) -> Option<Self> {
        match entry {
            SessionEntry::Message { message, .. } => Some(match message.role() {
                Role::User => Self::User,
                Role::Assistant => Self::Assistant,
                Role::ToolResult => Self::Tool,
                Role::System => Self::System,
            }),
            SessionEntry::Compaction { .. } => Some(Self::Compaction),
            SessionEntry::BranchSummary { .. } => Some(Self::BranchSummary),
            SessionEntry::FileContext { .. }
            | SessionEntry::ModeSelection { .. }
            | SessionEntry::ActiveLeaf { .. } => None,
        }
    }

    /// Returns the compact badge shown in tree navigation.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::User => "[user]",
            Self::Assistant => "[assistant]",
            Self::Tool => "[tool]",
            Self::System => "[system]",
            Self::Compaction => "[compact]",
            Self::BranchSummary => "[summary]",
        }
    }
}

pub(crate) fn parse_tree(content: &str) -> Result<SessionTranscript> {
    let mut header: Option<SessionHeader> = None;
    let mut entries = Vec::new();
    let mut non_empty_line_count = 0usize;

    for (line_number, line) in content
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        non_empty_line_count += 1;
        let value: serde_json::Value = serde_json::from_str(line)?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("session") => {
                if header.is_some() {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has a duplicate session header",
                        line_number.saturating_add(1)
                    )));
                }
                if non_empty_line_count != 1 {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has a session header after entries",
                        line_number.saturating_add(1)
                    )));
                }
                header = Some(serde_json::from_value(value)?);
            }
            Some(
                "message" | "compaction" | "file_context" | "branch_summary" | "mode_selection"
                | "active_leaf",
            ) => {
                if header.is_none() {
                    return Err(CerseiError::Config(format!(
                        "Session transcript line {} has an entry before the session header",
                        line_number.saturating_add(1)
                    )));
                }
                entries.push(serde_json::from_value(value)?);
            }
            Some(entry_type) => {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} has unsupported entry type '{entry_type}'",
                    line_number.saturating_add(1)
                )));
            }
            None => {
                return Err(CerseiError::Config(format!(
                    "Session transcript line {} is missing a typed entry kind",
                    line_number.saturating_add(1)
                )));
            }
        }
    }

    if non_empty_line_count == 0 {
        return Err(CerseiError::Config(
            "Session transcript is empty".to_string(),
        ));
    }

    let header_ref = header.as_ref().ok_or_else(|| {
        CerseiError::Config("Session transcript entries require a session header".to_string())
    })?;
    if header_ref.entry_type != "session" {
        return Err(CerseiError::Config(format!(
            "Session transcript header has unsupported type '{}'",
            header_ref.entry_type
        )));
    }
    if header_ref.id.trim().is_empty() {
        return Err(CerseiError::Config(
            "Session transcript header id is empty".to_string(),
        ));
    }
    if header_ref.version != TREE_SESSION_VERSION {
        return Err(CerseiError::Config(format!(
            "Session transcript version {} is not supported",
            header_ref.version
        )));
    }

    let transcript = SessionTranscript {
        header,
        entries,
        path: None,
    };
    validate_canonical_transcript(&transcript)?;
    Ok(transcript)
}

fn validate_canonical_transcript(transcript: &SessionTranscript) -> Result<()> {
    let mut seen = HashSet::new();
    let mut seen_compaction_boundaries = HashSet::new();
    let mut seen_branch_entries = HashSet::new();

    for entry in &transcript.entries {
        let id = entry.id().trim();
        validate_entry_basics(
            entry,
            id,
            &mut seen,
            &mut seen_compaction_boundaries,
            &mut seen_branch_entries,
        )?;
        validate_parent(entry, id, &seen_branch_entries)?;
        if let Some(summary) = entry.branch_summary() {
            validate_branch_summary(id, summary)?;
        }
        if let Some(compaction) = entry.compaction() {
            validate_compaction(id, compaction, &seen, &seen_compaction_boundaries)?;
        }
        if let Some(context) = entry.file_context() {
            validate_file_context(id, context)?;
        }
        if let Some(selection) = entry.mode_selection()
            && let Err(message) = selection.validate()
        {
            return Err(CerseiError::Config(format!(
                "Mode selection entry '{id}' is invalid: {message}"
            )));
        }
        if let Some(active_leaf) = entry.active_leaf_target() {
            validate_active_leaf(id, &active_leaf, &seen_branch_entries)?;
        }
        if entry.is_branch_entry() {
            transcript.active_projected_entries(&SessionLeafTarget::Entry(id.to_string()))?;
        }
    }

    Ok(())
}

fn validate_entry_basics(
    entry: &SessionEntry,
    id: &str,
    seen: &mut HashSet<String>,
    seen_compaction_boundaries: &mut HashSet<String>,
    seen_branch_entries: &mut HashSet<String>,
) -> Result<()> {
    if id.is_empty() {
        return Err(CerseiError::Config(
            "Session transcript contains an entry with an empty id".to_string(),
        ));
    }
    if !seen.insert(id.to_string()) {
        return Err(CerseiError::Config(format!(
            "Session transcript contains duplicate entry id '{id}'"
        )));
    }
    if entry.can_start_compaction_suffix() {
        seen_compaction_boundaries.insert(id.to_string());
    }
    if entry.is_branch_entry() {
        seen_branch_entries.insert(id.to_string());
    }
    if entry.timestamp().trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Session transcript entry '{id}' has an empty timestamp"
        )));
    }
    Ok(())
}

fn validate_parent(
    entry: &SessionEntry,
    id: &str,
    seen_branch_entries: &HashSet<String>,
) -> Result<()> {
    let Some(parent_id) = entry.parent_id().map(str::trim) else {
        return Ok(());
    };
    if parent_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Session transcript entry '{id}' has an empty parentId"
        )));
    }
    if !seen_branch_entries.contains(parent_id) {
        return Err(CerseiError::Config(format!(
            "Session transcript entry '{id}' references unknown or later parentId \
             '{parent_id}'"
        )));
    }
    Ok(())
}

fn validate_branch_summary(id: &str, summary: SessionBranchSummaryRef<'_>) -> Result<()> {
    if summary.summary.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Branch summary entry '{id}' has an empty summary"
        )));
    }
    let source_leaf_id = summary.source_leaf_id.trim();
    if source_leaf_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Branch summary entry '{id}' has an empty sourceLeafId"
        )));
    }
    if let Some(target_leaf_id) = summary.target_leaf_id {
        validate_branch_summary_target(id, target_leaf_id)?;
    }
    Ok(())
}

fn validate_branch_summary_target(id: &str, target_leaf_id: &str) -> Result<()> {
    let target_leaf_id = target_leaf_id.trim();
    if target_leaf_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Branch summary entry '{id}' has an empty targetLeafId"
        )));
    }
    Ok(())
}

fn validate_file_context(id: &str, context: &SessionFileContextRecord) -> Result<()> {
    if context.path.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "File context entry '{id}' has an empty path"
        )));
    }
    if context.content_fingerprint.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "File context entry '{id}' has an empty contentFingerprint"
        )));
    }
    if context.observed_at.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "File context entry '{id}' has an empty observedAt"
        )));
    }
    Ok(())
}

fn validate_active_leaf(
    id: &str,
    target: &SessionLeafTarget,
    seen_branch_entries: &HashSet<String>,
) -> Result<()> {
    let SessionLeafTarget::Entry(target_leaf_id) = target else {
        return Ok(());
    };
    let target_leaf_id = target_leaf_id.trim();
    if target_leaf_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Active leaf entry '{id}' has an empty targetLeafId"
        )));
    }
    if !seen_branch_entries.contains(target_leaf_id) {
        return Err(CerseiError::Config(format!(
            "Active leaf entry '{id}' references unknown or later targetLeafId \
             '{target_leaf_id}'"
        )));
    }
    Ok(())
}

fn validate_compaction(
    id: &str,
    compaction: SessionCompactionRef<'_>,
    seen: &HashSet<String>,
    seen_compaction_boundaries: &HashSet<String>,
) -> Result<()> {
    if compaction.summary.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty summary"
        )));
    }
    let Some(first_kept_entry_id) = compaction.first_kept_entry_id.map(str::trim) else {
        return Ok(());
    };
    if first_kept_entry_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty firstKeptEntryId"
        )));
    }
    if !seen.contains(first_kept_entry_id) {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' references missing firstKeptEntryId \
             '{first_kept_entry_id}'"
        )));
    }
    if !seen_compaction_boundaries.contains(first_kept_entry_id) {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' does not \
             reference a message or branch summary entry"
        )));
    }
    Ok(())
}

fn project_entries(path: &[&SessionEntry]) -> Result<Vec<ProjectedSessionEntry>> {
    let mut projected = Vec::new();
    let Some((compaction_index, compaction_entry)) = path
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| matches!(entry, SessionEntry::Compaction { .. }))
    else {
        for entry in path {
            push_projected_message(&mut projected, entry);
        }
        return Ok(projected);
    };

    let SessionEntry::Compaction {
        id,
        summary,
        first_kept_entry_id,
        tokens_before,
        details,
        ..
    } = *compaction_entry
    else {
        unreachable!("latest compaction search only returns compaction entries");
    };

    projected.push(ProjectedSessionEntry::Compaction(ProjectedCompaction {
        entry_id: id.clone(),
        compaction: SessionCompaction {
            summary: summary.clone(),
            first_kept_entry_id: first_kept_entry_id.clone(),
            tokens_before: *tokens_before,
            details: details.as_deref().cloned(),
        },
    }));

    let Some(first_kept_entry_id) = first_kept_entry_id else {
        for entry in &path[compaction_index + 1..] {
            push_projected_message(&mut projected, entry);
        }
        return Ok(projected);
    };

    let first_kept_index = path
        .iter()
        .position(|entry| entry.id() == first_kept_entry_id.as_str())
        .ok_or_else(|| {
            CerseiError::Config(format!(
                "Compaction entry '{id}' references missing firstKeptEntryId \
                 '{first_kept_entry_id}'"
            ))
        })?;
    if first_kept_index >= compaction_index {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has firstKeptEntryId '{first_kept_entry_id}' outside the \
             compacted prefix"
        )));
    }
    if !path[first_kept_index].can_start_compaction_suffix() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' does not reference \
             a message or branch summary entry"
        )));
    }

    for entry in &path[first_kept_index..compaction_index] {
        push_projected_message(&mut projected, entry);
    }

    for entry in &path[compaction_index + 1..] {
        push_projected_message(&mut projected, entry);
    }

    Ok(projected)
}

fn push_projected_message(projected: &mut Vec<ProjectedSessionEntry>, entry: &SessionEntry) {
    match entry {
        SessionEntry::Message { id, message, .. } => {
            projected.push(ProjectedSessionEntry::Message(ProjectedMessage {
                entry_id: id.clone(),
                message: message.clone(),
            }));
        }
        SessionEntry::BranchSummary { id, summary, .. } => {
            projected.push(ProjectedSessionEntry::BranchSummary(ProjectedMessage {
                entry_id: id.clone(),
                message: Message::user(summary.clone()),
            }));
        }
        SessionEntry::Compaction { .. }
        | SessionEntry::FileContext { .. }
        | SessionEntry::ModeSelection { .. }
        | SessionEntry::ActiveLeaf { .. } => {}
    }
}

struct VisibleTreeLinks {
    parent_ids: HashMap<String, Option<String>>,
    depths: HashMap<String, usize>,
    child_counts: HashMap<String, usize>,
}

fn visible_tree_links(entries: &[SessionEntry]) -> VisibleTreeLinks {
    let mut parent_ids = HashMap::new();
    let mut depths = HashMap::new();
    let mut child_counts = HashMap::new();
    let mut visible_self_or_ancestor: HashMap<String, Option<String>> = HashMap::new();

    for entry in entries.iter().filter(|entry| entry.is_branch_entry()) {
        let parent_id = entry
            .parent_id()
            .and_then(|id| visible_self_or_ancestor.get(id).cloned().flatten());

        if SessionTreeRowKind::from_entry(entry).is_some() {
            let depth = parent_id
                .as_deref()
                .and_then(|id| depths.get(id).copied())
                .map_or(0, |depth| depth + 1);
            if let Some(parent_id) = &parent_id {
                *child_counts.entry(parent_id.clone()).or_default() += 1;
            }
            parent_ids.insert(entry.id().to_string(), parent_id);
            depths.insert(entry.id().to_string(), depth);
            visible_self_or_ancestor.insert(entry.id().to_string(), Some(entry.id().to_string()));
        } else {
            visible_self_or_ancestor.insert(entry.id().to_string(), parent_id);
        }
    }

    VisibleTreeLinks {
        parent_ids,
        depths,
        child_counts,
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    truncate_end_with_marker(text, max_chars, "...")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message_entry(id: &str, parent_id: Option<&str>, message: Message) -> SessionEntry {
        SessionEntry::new_message(
            id.to_string(),
            parent_id.map(ToString::to_string),
            format!("2026-06-24T12:00:{id}.000Z"),
            message,
        )
    }

    fn transcript(entries: Vec<SessionEntry>) -> SessionTranscript {
        SessionTranscript {
            header: None,
            entries,
            path: None,
        }
    }

    #[test]
    fn tree_rows_include_child_counts_and_active_path() {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root prompt")),
            message_entry("02", Some("01"), Message::assistant("root answer")),
            message_entry("03", Some("02"), Message::user("active branch prompt")),
            message_entry("04", Some("01"), Message::user("side branch prompt")),
        ]);

        let rows = transcript
            .tree_rows(&SessionLeafTarget::Entry("03".to_string()))
            .unwrap();

        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].entry_id, "01");
        assert_eq!(rows[0].child_count, 2);
        assert!(rows[0].on_active_path);
        assert!(!rows[0].is_active_leaf);
        assert_eq!(rows[0].prompt_text.as_deref(), Some("root prompt"));

        assert_eq!(rows[1].entry_id, "02");
        assert_eq!(rows[1].kind, SessionTreeRowKind::Assistant);

        assert_eq!(rows[2].entry_id, "03");
        assert_eq!(rows[2].depth, 2);
        assert!(rows[2].is_active_leaf);
        assert_eq!(rows[2].prompt_text.as_deref(), Some("active branch prompt"));

        assert_eq!(rows[3].entry_id, "04");
        assert!(!rows[3].on_active_path);
    }

    #[test]
    fn tree_rows_collapse_hidden_mode_selection_parent() {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root prompt")),
            SessionEntry::new_mode_selection(
                "selection-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:00:02.000Z".to_string(),
                ModeSelection::single(cersei_types::TurnMode::Plan),
            ),
            message_entry(
                "03",
                Some("selection-1"),
                Message::assistant("plan response"),
            ),
        ]);

        let rows = transcript
            .tree_rows(&SessionLeafTarget::Entry("03".to_string()))
            .unwrap();

        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].entry_id, "01");
        assert_eq!(rows[0].child_count, 1);
        assert_eq!(rows[1].entry_id, "03");
        assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
        assert_eq!(rows[1].depth, 1);
        assert!(rows[1].is_active_leaf);
    }

    #[test]
    fn branch_summary_projects_as_user_message_without_compaction_entry() {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("original prompt")),
            message_entry("02", Some("01"), Message::assistant("abandoned answer")),
            SessionEntry::new_branch_summary(
                "summary-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:01:00.000Z".to_string(),
                SessionBranchSummary {
                    summary: "summary of abandoned answer".to_string(),
                    source_leaf_id: "02".to_string(),
                    target_leaf_id: Some("01".to_string()),
                    message_count: 1,
                    custom_prompt: None,
                },
            ),
        ]);

        let projected = transcript
            .active_projected_entries(&SessionLeafTarget::Entry("summary-1".to_string()))
            .unwrap();

        assert_eq!(projected.len(), 2);
        assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
        assert!(matches!(
            projected[1],
            ProjectedSessionEntry::BranchSummary(_)
        ));
        let messages = transcript
            .active_model_messages(&SessionLeafTarget::Entry("summary-1".to_string()))
            .unwrap();
        assert_eq!(messages[1].role(), Role::User);
        assert_eq!(messages[1].display_text(), "summary of abandoned answer");
    }

    #[test]
    fn mode_selection_is_branch_state_without_model_projection() {
        let selection = cersei_types::ModeSelection::code_task();
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root prompt")),
            SessionEntry::new_mode_selection(
                "selection-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:01:00.000Z".to_string(),
                selection.clone(),
            ),
            message_entry("02", Some("selection-1"), Message::assistant("root answer")),
        ]);

        let projected = transcript
            .active_projected_entries(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap();
        assert_eq!(projected.len(), 2);
        assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
        assert!(matches!(projected[1], ProjectedSessionEntry::Message(_)));
        assert_eq!(
            transcript
                .active_mode_selection(&SessionLeafTarget::Entry("02".to_string()))
                .unwrap(),
            Some(selection)
        );

        let rows = transcript
            .tree_rows(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.entry_id.as_str())
                .collect::<Vec<_>>(),
            vec!["01", "02"]
        );
        assert_eq!(rows[1].depth, 1);
        assert!(rows[1].is_active_leaf);
    }

    #[test]
    fn file_context_is_branch_state_without_model_projection() {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root prompt")),
            SessionEntry::new_file_context(
                "context-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:01:00.000Z".to_string(),
                SessionFileContextRecord {
                    path: "src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                },
            ),
            message_entry("02", Some("context-1"), Message::assistant("root answer")),
        ]);

        let path = transcript
            .active_path_entries(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap();
        assert_eq!(path.len(), 3);
        let projected = transcript
            .active_projected_entries(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap();
        assert_eq!(projected.len(), 2);
        assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
        assert!(matches!(projected[1], ProjectedSessionEntry::Message(_)));

        let rows = transcript
            .tree_rows(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.entry_id.as_str())
                .collect::<Vec<_>>(),
            vec!["01", "02"]
        );
        assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
        assert_eq!(rows[1].depth, 1);
    }

    #[test]
    fn abandoned_branch_messages_start_after_common_ancestor() {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root prompt")),
            message_entry("02", Some("01"), Message::assistant("root answer")),
            message_entry("03", Some("02"), Message::user("branch prompt")),
            message_entry("04", Some("03"), Message::assistant("branch answer")),
            message_entry("05", Some("02"), Message::user("target branch")),
        ]);

        let messages = transcript
            .abandoned_branch_messages("04", &SessionLeafTarget::Entry("05".to_string()))
            .unwrap();

        assert_eq!(
            messages
                .iter()
                .map(Message::display_text)
                .collect::<Vec<_>>(),
            vec!["branch prompt".to_string(), "branch answer".to_string()]
        );
    }

    #[test]
    fn invalid_leaf_ids_fail_clearly() {
        let transcript = transcript(vec![message_entry("01", None, Message::user("root"))]);

        let error = transcript
            .active_path_entries(&SessionLeafTarget::Entry("missing".to_string()))
            .unwrap_err();

        assert!(error.to_string().contains("missing entry 'missing'"));
    }

    #[test]
    fn branch_summary_can_start_compaction_suffix() {
        let transcript = transcript(vec![
            message_entry("01", None, Message::user("root prompt")),
            message_entry("02", Some("01"), Message::assistant("abandoned answer")),
            SessionEntry::new_branch_summary(
                "summary-1".to_string(),
                Some("01".to_string()),
                "2026-06-24T12:01:00.000Z".to_string(),
                SessionBranchSummary {
                    summary: "summary of abandoned answer".to_string(),
                    source_leaf_id: "02".to_string(),
                    target_leaf_id: Some("01".to_string()),
                    message_count: 1,
                    custom_prompt: None,
                },
            ),
            SessionEntry::new_compaction(
                "compact-1".to_string(),
                Some("summary-1".to_string()),
                "2026-06-24T12:02:00.000Z".to_string(),
                SessionCompaction {
                    summary: "older context".to_string(),
                    first_kept_entry_id: Some("summary-1".to_string()),
                    tokens_before: 42,
                    details: None,
                },
            ),
        ]);

        let projected = transcript
            .active_projected_entries(&SessionLeafTarget::Entry("compact-1".to_string()))
            .unwrap();

        assert_eq!(projected.len(), 2);
        assert!(matches!(projected[0], ProjectedSessionEntry::Compaction(_)));
        assert!(matches!(
            projected[1],
            ProjectedSessionEntry::BranchSummary(_)
        ));
    }
}
