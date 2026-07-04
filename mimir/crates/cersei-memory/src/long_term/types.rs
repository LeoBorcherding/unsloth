use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::util::{git_root, stable_hash};

/// Scope controlling where a memory is visible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    Global,
    Project,
}

impl MemoryScope {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Project => "project",
        }
    }
}

/// Origin and precedence class for a memory write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryOrigin {
    User,
    Summary,
}

impl MemoryOrigin {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Summary => "summary",
        }
    }
}

/// Stable identity for a project-scoped memory namespace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectIdentity {
    pub project_id: String,
    pub label: String,
    pub root: PathBuf,
}

impl ProjectIdentity {
    /// Derives a stable project identity from a working directory.
    #[must_use]
    pub fn for_cwd(cwd: impl AsRef<Path>) -> Self {
        let cwd = cwd.as_ref();
        let root = git_root(cwd).unwrap_or_else(|| cwd.to_path_buf());
        let canonical = root.canonicalize().unwrap_or(root);
        let label = canonical
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.trim().is_empty())
            .map_or_else(|| canonical.display().to_string(), ToOwned::to_owned);
        Self {
            project_id: stable_hash(canonical.to_string_lossy().as_bytes()),
            label,
            root: canonical,
        }
    }
}

/// Request to append a Markdown memory block.
#[derive(Debug, Clone)]
pub struct MemoryWriteRequest {
    pub key: String,
    pub value: String,
    pub scope: MemoryScope,
    pub project: Option<ProjectIdentity>,
    pub origin: MemoryOrigin,
    pub source_session_id: Option<String>,
}

impl MemoryWriteRequest {
    /// Creates a user-authored memory write.
    #[must_use]
    pub fn user(
        key: impl Into<String>,
        value: impl Into<String>,
        scope: MemoryScope,
        project: Option<ProjectIdentity>,
        source_session_id: Option<String>,
    ) -> Self {
        Self {
            key: key.into(),
            value: value.into(),
            scope,
            project,
            origin: MemoryOrigin::User,
            source_session_id,
        }
    }
}

/// Result of a memory write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryWriteOutcome {
    Created { id: String },
    Rejected { reason: String },
}

/// Request to forget a memory by id, key, or content hash.
#[derive(Debug, Clone)]
pub struct ForgetMemory {
    pub target: String,
    pub scope: Option<MemoryScope>,
    pub project: Option<ProjectIdentity>,
    pub reason: Option<String>,
    pub authoring_session_id: Option<String>,
}

/// Retrieval hit returned by Markdown memory lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRetrievalHit {
    pub id: String,
    pub title: String,
    pub content: String,
    pub scope: MemoryScope,
    pub project_label: Option<String>,
    pub origin: MemoryOrigin,
    pub score: f32,
    pub source_path: String,
}

/// Aggregate memory stats for UI and diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub long_term_blocks: usize,
    pub daily_blocks: usize,
    pub scratchpad_items: usize,
    pub tombstones: usize,
    pub pending_jobs: usize,
}

/// Source of a durable summary queue request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummarySource {
    SessionDrain,
    Manual,
}

impl SummarySource {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionDrain => "session_drain",
            Self::Manual => "manual",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SummaryJobInput {
    pub session_id: String,
    pub project: Option<ProjectIdentity>,
    pub project_trusted: bool,
    pub active_leaf_id: Option<String>,
    /// Full active projection entry ids in model-visible order.
    pub projected_entry_ids: Vec<String>,
    /// Entry ids in the projection that correspond to user-authored messages.
    pub user_message_entry_ids: Vec<String>,
    /// Minimum new user messages required before a job becomes pending.
    pub min_new_user_messages: usize,
    pub request_id: String,
    pub source: SummarySource,
}

/// Durable summary queue outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryJobRecord {
    pub job_id: String,
    pub status: String,
    pub coalesced: bool,
}

/// Claimed summary job ready for processing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingSummaryJob {
    pub job_id: String,
    pub session_id: String,
    pub project: Option<ProjectIdentity>,
    pub trusted_project: bool,
    pub active_leaf_id: Option<String>,
    pub projected_entry_hash: String,
    pub high_water_entry_ids: Vec<String>,
    pub request_id: String,
    pub source: SummarySource,
}
