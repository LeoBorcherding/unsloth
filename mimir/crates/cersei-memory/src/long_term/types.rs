use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{
    util::{git_root, stable_hash},
    validation::default_confidence,
};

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
    Consolidation,
}

impl MemoryOrigin {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Consolidation => "consolidation",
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

/// Request to remember or update a fact.
#[derive(Debug, Clone)]
pub struct RememberFact {
    pub key: String,
    pub value: String,
    pub scope: MemoryScope,
    pub project: Option<ProjectIdentity>,
    pub origin: MemoryOrigin,
    pub confidence: f32,
    pub source_session_id: Option<String>,
}

impl RememberFact {
    /// Creates a user-authored fact write.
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
            confidence: 1.0,
            source_session_id,
        }
    }
}

/// Durable fact row.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryFact {
    pub id: String,
    pub key: String,
    pub value: String,
    pub scope: MemoryScope,
    pub project_id: Option<String>,
    pub project_label: Option<String>,
    pub origin: MemoryOrigin,
    pub confidence: f32,
}

/// Durable lesson row.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryLesson {
    pub id: String,
    pub rule: String,
    pub category: String,
    pub negative: bool,
    pub scope: MemoryScope,
    pub project_id: Option<String>,
    pub project_label: Option<String>,
    pub origin: MemoryOrigin,
    pub confidence: f32,
}

/// Result of a memory write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryWriteOutcome {
    Created { id: String },
    Updated { id: String },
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

/// Bounded memory block rendered for agent context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub session_id: String,
    pub rendered: String,
    pub included_fact_ids: Vec<String>,
    pub included_lesson_ids: Vec<String>,
    pub renderer_version: i64,
}

/// Request to render a session memory block.
#[derive(Debug, Clone)]
pub struct SnapshotRequest {
    pub session_id: String,
    pub project: Option<ProjectIdentity>,
    pub project_trusted: bool,
}

/// Search hit returned by long-term memory lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct MemorySearchHit {
    pub kind: MemorySearchKind,
    pub id: String,
    pub title: String,
    pub content: String,
    pub scope: MemoryScope,
    pub project_label: Option<String>,
    pub origin: MemoryOrigin,
    pub score: f32,
}

/// Type of memory search hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySearchKind {
    Fact,
    Lesson,
}

/// Aggregate memory stats for UI and diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub facts: usize,
    pub lessons: usize,
    pub tombstones: usize,
    pub pending_jobs: usize,
}

/// Source of a durable consolidation queue request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsolidationSource {
    SessionDrain,
    Manual,
}

impl ConsolidationSource {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionDrain => "session_drain",
            Self::Manual => "manual",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConsolidationJobInput {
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
    pub source: ConsolidationSource,
}

/// Durable consolidation queue outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsolidationJobRecord {
    pub job_id: String,
    pub status: String,
    pub coalesced: bool,
}

/// Claimed consolidation job ready for processing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingConsolidationJob {
    pub job_id: String,
    pub session_id: String,
    pub project: Option<ProjectIdentity>,
    pub trusted_project: bool,
    pub active_leaf_id: Option<String>,
    pub projected_entry_hash: String,
    pub high_water_entry_ids: Vec<String>,
    pub request_id: String,
    pub source: ConsolidationSource,
}

/// Strict LLM extraction document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationExtraction {
    #[serde(default)]
    pub facts: Vec<ExtractedFact>,
    #[serde(default)]
    pub lessons: Vec<ExtractedLesson>,
}

/// Fact candidate extracted by the LLM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedFact {
    pub key: String,
    pub value: String,
    pub scope: MemoryScope,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
}

/// Lesson candidate extracted by the LLM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedLesson {
    pub rule: String,
    pub category: String,
    #[serde(default)]
    pub negative: bool,
    pub scope: MemoryScope,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
}
