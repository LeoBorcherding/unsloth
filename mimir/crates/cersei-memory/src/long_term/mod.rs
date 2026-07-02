//! SQLite-backed long-term memory for Mimir.
//!
//! The store owns durable facts, lessons, tombstones, and the consolidation
//! queue used by the Mimir runtime.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use cersei_types::{CerseiError, Result};
use parking_lot::Mutex;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

const DB_FILE_NAME: &str = "mimir-memory.sqlite3";
const RENDERER_VERSION: i64 = 1;
const SNAPSHOT_CAP_BYTES: usize = 8 * 1024;
const SNAPSHOT_ITEM_LIMIT: usize = 96;
const CONSOLIDATION_CONTEXT_ITEM_LIMIT: usize = 24;
const CONSOLIDATION_CONTEXT_CAP_BYTES: usize = 2 * 1024;
const MAX_FACT_VALUE_BYTES: usize = 1_000;
const MAX_LESSON_BYTES: usize = 800;
const MAX_SEARCH_LIMIT: usize = 50;

const STALE_RUNNING_CONSOLIDATION: Duration = Duration::from_secs(10 * 60);

mod extraction;
mod persistence;
mod schema;
mod search;
mod snapshot;
#[cfg(test)]
mod tests;
mod util;
mod validation;

pub use extraction::{consolidation_system_prompt, parse_consolidation_extraction};

use persistence::*;
use schema::*;
use search::*;
use snapshot::*;
use util::*;
use validation::*;

/// SQLite-backed long-term memory owned by Mimir.
#[derive(Clone)]
pub struct MimirMemory {
    inner: Arc<MimirMemoryInner>,
}

struct MimirMemoryInner {
    path: PathBuf,
    connection: Mutex<Connection>,
    fts_available: bool,
}

impl std::fmt::Debug for MimirMemory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MimirMemory")
            .field("path", &self.inner.path)
            .field("fts_available", &self.inner.fts_available)
            .finish_non_exhaustive()
    }
}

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

fn recover_stale_running_consolidations(tx: &rusqlite::Transaction<'_>) -> Result<()> {
    let cutoff = (chrono::Utc::now()
        - chrono::Duration::from_std(STALE_RUNNING_CONSOLIDATION)
            .unwrap_or_else(|_| chrono::Duration::minutes(10)))
    .to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    tx.execute(
        "UPDATE memory_consolidation_jobs SET status = 'pending', coalesced = 1, \
         error_summary = 'recovered stale running job', updated_at = ?1 \
         WHERE status = 'running' AND updated_at < ?2",
        params![timestamp(), cutoff],
    )
    .map_err(db_error)?;
    Ok(())
}

fn decode_entry_ids(json: &str) -> Result<Vec<String>> {
    serde_json::from_str(json).map_err(Into::into)
}

fn consolidation_known_entry_ids(
    tx: &rusqlite::Transaction<'_>,
    session_id: &str,
) -> Result<HashSet<String>> {
    let row = tx
        .query_row(
            "SELECT high_water_entry_ids, inherited_entry_ids, inflight_entry_ids FROM session_consolidation_state \
             WHERE session_id = ?1",
            params![session_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            },
        )
        .optional()
        .map_err(db_error)?;
    let Some((high_water_json, inherited_json, inflight_json)) = row else {
        return Ok(HashSet::new());
    };
    let mut ids = decode_entry_ids(&high_water_json)?;
    ids.extend(decode_entry_ids(&inherited_json)?);
    ids.extend(decode_entry_ids(&inflight_json)?);
    Ok(ids.into_iter().collect())
}

fn delta_entry_ids(projected_entry_ids: &[String], known_ids: &HashSet<String>) -> Vec<String> {
    projected_entry_ids
        .iter()
        .filter(|id| !known_ids.contains(id.as_str()))
        .cloned()
        .collect()
}

fn count_user_delta(delta_entry_ids: &[String], user_message_entry_ids: &[String]) -> usize {
    let user_ids = user_message_entry_ids
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    delta_entry_ids
        .iter()
        .filter(|id| user_ids.contains(id.as_str()))
        .count()
}

fn ordered_union_for_projection(
    left: &[String],
    right: &[String],
    projection: &[String],
) -> Vec<String> {
    let wanted = left
        .iter()
        .chain(right.iter())
        .map(String::as_str)
        .collect::<HashSet<_>>();
    projection
        .iter()
        .filter(|id| wanted.contains(id.as_str()))
        .cloned()
        .collect()
}

fn upsert_consolidation_state(
    tx: &rusqlite::Transaction<'_>,
    session_id: &str,
    active_leaf_id: Option<&str>,
    projected_entry_hash: &str,
    pending_state: &str,
) -> Result<()> {
    tx.execute(
        "INSERT INTO session_consolidation_state \
         (session_id, active_leaf_id, projected_entry_hash, high_water_entry_ids, inherited_entry_ids, inflight_entry_ids, pending_state) \
         VALUES (?1, ?2, ?3, '[]', '[]', '[]', ?4) \
         ON CONFLICT(session_id) DO UPDATE SET active_leaf_id = excluded.active_leaf_id, \
          projected_entry_hash = excluded.projected_entry_hash, pending_state = excluded.pending_state",
        params![session_id, active_leaf_id, projected_entry_hash, pending_state],
    )
    .map_err(db_error)?;
    Ok(())
}

fn merge_completed_entry_ids(
    tx: &rusqlite::Transaction<'_>,
    session_id: &str,
    completed_entry_ids: &[String],
) -> Result<Vec<String>> {
    let current = tx
        .query_row(
            "SELECT high_water_entry_ids FROM session_consolidation_state WHERE session_id = ?1",
            params![session_id],
            |row| row.get::<_, String>(0),
        )
        .optional()
        .map_err(db_error)?;
    let mut merged = current
        .as_deref()
        .map(decode_entry_ids)
        .transpose()?
        .unwrap_or_default();
    let mut seen = merged.iter().cloned().collect::<HashSet<_>>();
    for id in completed_entry_ids {
        if seen.insert(id.clone()) {
            merged.push(id.clone());
        }
    }
    Ok(merged)
}

fn has_pending_consolidation_job(tx: &rusqlite::Transaction<'_>, session_id: &str) -> Result<bool> {
    let pending = tx
        .query_row(
            "SELECT 1 FROM memory_consolidation_jobs \
             WHERE session_id = ?1 AND status = 'pending' LIMIT 1",
            params![session_id],
            |_| Ok(()),
        )
        .optional()
        .map_err(db_error)?;
    Ok(pending.is_some())
}

fn source_from_str(source: &str) -> ConsolidationSource {
    match source {
        "manual" => ConsolidationSource::Manual,
        _ => ConsolidationSource::SessionDrain,
    }
}

fn consolidation_job_from_row(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<PendingConsolidationJob> {
    let project_id = row.get::<_, String>(2)?;
    let project_label = row.get::<_, Option<String>>(3)?;
    let high_water_entry_ids_json = row.get::<_, String>(7)?;
    let source = row.get::<_, String>(9)?;
    let high_water_entry_ids =
        serde_json::from_str(&high_water_entry_ids_json).map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                7,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    let project = if project_id.is_empty() {
        None
    } else {
        Some(ProjectIdentity {
            project_id,
            label: project_label.unwrap_or_else(|| "project".to_string()),
            root: PathBuf::new(),
        })
    };
    Ok(PendingConsolidationJob {
        job_id: row.get(0)?,
        session_id: row.get(1)?,
        project,
        trusted_project: row.get::<_, i64>(4)? != 0,
        active_leaf_id: row.get(5)?,
        projected_entry_hash: row.get(6)?,
        high_water_entry_ids,
        request_id: row.get(8)?,
        source: source_from_str(&source),
    })
}

fn write_fact(
    connection: &Connection,
    fts_available: bool,
    request: RememberFact,
) -> Result<MemoryWriteOutcome> {
    let request = normalize_fact_request(request)?;
    if let Some(reason) = privacy_rejection(&request.value) {
        return Ok(MemoryWriteOutcome::Rejected { reason });
    }

    let project_id = project_id_for_write(request.scope, request.project.as_ref())?;
    let project_label = project_label_for_write(request.scope, request.project.as_ref());
    let content_hash = content_hash(&request.value);
    if request.origin == MemoryOrigin::Consolidation
        && tombstone_exists(
            connection,
            "fact",
            &request.key,
            &content_hash,
            request.scope,
            &project_id,
        )?
    {
        record_event(
            connection,
            "fact_rejected_tombstone",
            None,
            Some(&request.key),
            Some(request.scope),
            &project_id,
            serde_json::json!({"origin": request.origin.as_str()}),
        )?;
        return Ok(MemoryWriteOutcome::Rejected {
            reason: "memory was forgotten by the user".to_string(),
        });
    }

    let existing = connection
        .query_row(
            "SELECT id, origin, confidence FROM facts \
             WHERE key = ?1 AND scope = ?2 AND project_id = ?3 AND deleted_at IS NULL",
            params![request.key, request.scope.as_str(), project_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f32>(2)?,
                ))
            },
        )
        .optional()
        .map_err(db_error)?;
    let now = timestamp();
    let outcome = if let Some((id, origin, _confidence)) = existing {
        if origin == MemoryOrigin::User.as_str() && request.origin == MemoryOrigin::Consolidation {
            record_event(
                connection,
                "fact_rejected_user_precedence",
                Some(&id),
                Some(&request.key),
                Some(request.scope),
                &project_id,
                serde_json::json!({"incoming_confidence": request.confidence}),
            )?;
            MemoryWriteOutcome::Rejected {
                reason: "user-authored memory has higher precedence".to_string(),
            }
        } else {
            connection
                .execute(
                    "UPDATE facts SET value = ?1, origin = ?2, confidence = ?3, \
                     source_session_id = ?4, updated_at = ?5, content_hash = ?6 \
                     WHERE id = ?7",
                    params![
                        request.value,
                        request.origin.as_str(),
                        request.confidence,
                        request.source_session_id,
                        now,
                        content_hash,
                        id
                    ],
                )
                .map_err(db_error)?;
            refresh_fact_fts(connection, fts_available, &id)?;
            record_event(
                connection,
                "fact_updated",
                Some(&id),
                Some(&request.key),
                Some(request.scope),
                &project_id,
                serde_json::json!({"origin": request.origin.as_str()}),
            )?;
            MemoryWriteOutcome::Updated { id }
        }
    } else {
        let id = uuid::Uuid::new_v4().to_string();
        connection
            .execute(
                "INSERT INTO facts \
                 (id, key, value, scope, project_id, project_label, origin, confidence, \
                  source_session_id, created_at, updated_at, content_hash) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?10, ?11)",
                params![
                    id,
                    request.key,
                    request.value,
                    request.scope.as_str(),
                    project_id,
                    project_label,
                    request.origin.as_str(),
                    request.confidence,
                    request.source_session_id,
                    now,
                    content_hash
                ],
            )
            .map_err(db_error)?;
        refresh_fact_fts(connection, fts_available, &id)?;
        record_event(
            connection,
            "fact_created",
            Some(&id),
            Some(&request.key),
            Some(request.scope),
            &project_id,
            serde_json::json!({"origin": request.origin.as_str()}),
        )?;
        MemoryWriteOutcome::Created { id }
    };
    Ok(outcome)
}

fn write_lesson(
    connection: &Connection,
    fts_available: bool,
    lesson: ExtractedLesson,
    project: Option<ProjectIdentity>,
    origin: MemoryOrigin,
    source_session_id: Option<String>,
) -> Result<MemoryWriteOutcome> {
    let lesson = normalize_lesson(lesson)?;
    if let Some(reason) = privacy_rejection(&lesson.rule) {
        return Ok(MemoryWriteOutcome::Rejected { reason });
    }
    let project_id = project_id_for_write(lesson.scope, project.as_ref())?;
    let project_label = project_label_for_write(lesson.scope, project.as_ref());
    let hash = content_hash(&format!(
        "{}\n{}\n{}",
        lesson.category, lesson.negative, lesson.rule
    ));
    if origin == MemoryOrigin::Consolidation
        && tombstone_exists(
            connection,
            "lesson",
            &lesson.category,
            &hash,
            lesson.scope,
            &project_id,
        )?
    {
        return Ok(MemoryWriteOutcome::Rejected {
            reason: "lesson was forgotten by the user".to_string(),
        });
    }
    let existing = connection
        .query_row(
            "SELECT id, origin, confidence FROM lessons \
             WHERE content_hash = ?1 AND scope = ?2 AND project_id = ?3 AND deleted_at IS NULL",
            params![hash, lesson.scope.as_str(), project_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f32>(2)?,
                ))
            },
        )
        .optional()
        .map_err(db_error)?;
    let now = timestamp();
    let outcome = if let Some((id, existing_origin, _confidence)) = existing {
        if existing_origin == MemoryOrigin::User.as_str() && origin == MemoryOrigin::Consolidation {
            MemoryWriteOutcome::Rejected {
                reason: "user-authored lesson has higher precedence".to_string(),
            }
        } else {
            connection
                .execute(
                    "UPDATE lessons SET rule = ?1, category = ?2, negative = ?3, origin = ?4, \
                     confidence = ?5, source_session_id = ?6, updated_at = ?7 WHERE id = ?8",
                    params![
                        lesson.rule,
                        lesson.category,
                        i64::from(lesson.negative),
                        origin.as_str(),
                        lesson.confidence,
                        source_session_id,
                        now,
                        id
                    ],
                )
                .map_err(db_error)?;
            refresh_lesson_fts(connection, fts_available, &id)?;
            MemoryWriteOutcome::Updated { id }
        }
    } else {
        let id = uuid::Uuid::new_v4().to_string();
        connection
            .execute(
                "INSERT INTO lessons \
                 (id, rule, category, negative, scope, project_id, project_label, origin, \
                  confidence, source_session_id, created_at, updated_at, content_hash) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?11, ?12)",
                params![
                    id,
                    lesson.rule,
                    lesson.category,
                    i64::from(lesson.negative),
                    lesson.scope.as_str(),
                    project_id,
                    project_label,
                    origin.as_str(),
                    lesson.confidence,
                    source_session_id,
                    now,
                    hash
                ],
            )
            .map_err(db_error)?;
        refresh_lesson_fts(connection, fts_available, &id)?;
        MemoryWriteOutcome::Created { id }
    };
    Ok(outcome)
}

impl MimirMemory {
    /// Opens the SQLite memory DB under a Mimir agent directory.
    ///
    /// # Errors
    /// Returns an error if the database directory cannot be created or SQLite
    /// cannot open or migrate the database.
    pub fn for_agent_dir(agent_dir: impl AsRef<Path>) -> Result<Self> {
        Self::open(agent_dir.as_ref().join(DB_FILE_NAME))
    }

    /// Opens a SQLite memory DB at an explicit path.
    ///
    /// # Errors
    /// Returns an error if the database directory cannot be created or SQLite
    /// cannot open or migrate the database.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let connection = Connection::open(&path).map_err(db_error)?;
        configure_connection(&connection)?;
        migrate(&connection)?;
        let fts_available = create_fts_tables(&connection).is_ok();
        Ok(Self {
            inner: Arc::new(MimirMemoryInner {
                path,
                connection: Mutex::new(connection),
                fts_available,
            }),
        })
    }

    /// Returns the database path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    /// Inserts or updates a durable fact.
    ///
    /// # Errors
    /// Returns an error if validation or SQLite persistence fails.
    pub fn remember_fact(&self, request: RememberFact) -> Result<MemoryWriteOutcome> {
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let outcome = write_fact(&tx, self.inner.fts_available, request)?;
        tx.commit().map_err(db_error)?;
        Ok(outcome)
    }

    /// Stores a durable lesson candidate.
    ///
    /// # Errors
    /// Returns an error if validation or SQLite persistence fails.
    pub fn remember_lesson(
        &self,
        lesson: ExtractedLesson,
        project: Option<ProjectIdentity>,
        origin: MemoryOrigin,
        source_session_id: Option<String>,
    ) -> Result<MemoryWriteOutcome> {
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let outcome = write_lesson(
            &tx,
            self.inner.fts_available,
            lesson,
            project,
            origin,
            source_session_id,
        )?;
        tx.commit().map_err(db_error)?;
        Ok(outcome)
    }

    /// Creates tombstones and soft-deletes matching facts and lessons.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
    pub fn forget(&self, request: ForgetMemory) -> Result<usize> {
        let target = request.target.trim();
        if target.is_empty() {
            return Err(CerseiError::Config(
                "memory forget target cannot be empty".to_string(),
            ));
        }
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let now = timestamp();
        let scope_filter = request.scope.map(MemoryScope::as_str);
        let project_filter = request
            .project
            .as_ref()
            .map(|project| project.project_id.as_str());
        let mut changed = 0usize;

        let fact_targets =
            matching_fact_tombstone_targets(&tx, target, scope_filter, project_filter)?;
        for fact in &fact_targets {
            insert_tombstone(
                &tx,
                &fact.tombstone,
                request.authoring_session_id.as_deref(),
                request.reason.as_deref(),
                &now,
            )?;
            tx.execute(
                "UPDATE facts SET deleted_at = ?1 WHERE id = ?2",
                params![now, fact.id],
            )
            .map_err(db_error)?;
            delete_fact_fts(&tx, self.inner.fts_available, &fact.id)?;
        }
        changed = changed.saturating_add(fact_targets.len());

        let lesson_targets =
            matching_lesson_tombstone_targets(&tx, target, scope_filter, project_filter)?;
        for lesson in &lesson_targets {
            insert_tombstone(
                &tx,
                &lesson.tombstone,
                request.authoring_session_id.as_deref(),
                request.reason.as_deref(),
                &now,
            )?;
            tx.execute(
                "UPDATE lessons SET deleted_at = ?1 WHERE id = ?2",
                params![now, lesson.id],
            )
            .map_err(db_error)?;
            delete_lesson_fts(&tx, self.inner.fts_available, &lesson.id)?;
        }
        changed = changed.saturating_add(lesson_targets.len());

        if changed == 0 {
            let scope = request.scope.unwrap_or(MemoryScope::Global);
            let project_id = request
                .project
                .as_ref()
                .map_or_else(String::new, |project| project.project_id.clone());
            let fallback = TombstoneWrite {
                kind: "any".to_string(),
                key: target.to_string(),
                content_hash: content_hash(target),
                scope,
                project_id,
            };
            insert_tombstone(
                &tx,
                &fallback,
                request.authoring_session_id.as_deref(),
                request.reason.as_deref(),
                &now,
            )?;
        }
        tx.commit().map_err(db_error)?;
        Ok(changed)
    }

    /// Renders current memory for a session.
    ///
    /// # Errors
    /// Returns an error if SQLite reads fail.
    pub fn snapshot_for_session(&self, request: SnapshotRequest) -> Result<MemorySnapshot> {
        if request.session_id.trim().is_empty() {
            return Err(CerseiError::Config(
                "session id cannot be empty".to_string(),
            ));
        }
        if !request.project_trusted {
            return Ok(empty_memory_snapshot(&request.session_id));
        }
        let connection = self.inner.connection.lock();
        let facts = visible_facts(
            &connection,
            request.project.as_ref(),
            request.project_trusted,
            SNAPSHOT_ITEM_LIMIT,
        )?;
        let lessons = visible_lessons(
            &connection,
            request.project.as_ref(),
            request.project_trusted,
            SNAPSHOT_ITEM_LIMIT,
        )?;
        render_snapshot(&request, &facts, &lessons)
    }

    /// Renders bounded current memory for consolidation de-duplication.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub fn consolidation_context(
        &self,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<String> {
        if !include_project {
            return Ok(String::new());
        }
        let connection = self.inner.connection.lock();
        let facts = visible_facts(
            &connection,
            project,
            include_project,
            CONSOLIDATION_CONTEXT_ITEM_LIMIT,
        )?;
        let lessons = visible_lessons(
            &connection,
            project,
            include_project,
            CONSOLIDATION_CONTEXT_ITEM_LIMIT,
        )?;
        Ok(render_consolidation_context(&facts, &lessons))
    }

    pub fn search(
        &self,
        query: &str,
        limit: usize,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<Vec<MemorySearchHit>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = limit.min(MAX_SEARCH_LIMIT);
        let connection = self.inner.connection.lock();
        if self.inner.fts_available {
            let Some(fts_query) = fts_query(query) else {
                return Ok(Vec::new());
            };
            return search_fts(&connection, &fts_query, limit, project, include_project);
        }
        if fts_query(query).is_none() {
            return Ok(Vec::new());
        }
        search_like(&connection, query, limit, project, include_project)
    }
    /// Returns aggregate memory stats.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub fn stats(&self) -> Result<MemoryStats> {
        let connection = self.inner.connection.lock();
        Ok(MemoryStats {
            facts: count(&connection, "facts", "deleted_at IS NULL")?,
            lessons: count(&connection, "lessons", "deleted_at IS NULL")?,
            tombstones: count(&connection, "memory_tombstones", "1 = 1")?,
            pending_jobs: count(
                &connection,
                "memory_consolidation_jobs",
                "status IN ('pending', 'running')",
            )?,
        })
    }

    /// Marks a session projection dirty without enqueueing provider work.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
    pub fn mark_consolidation_dirty(
        &self,
        session_id: &str,
        active_leaf_id: Option<&str>,
        projected_entry_ids: &[String],
    ) -> Result<bool> {
        if session_id.trim().is_empty() || projected_entry_ids.is_empty() {
            return Ok(false);
        }
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let known_ids = consolidation_known_entry_ids(&tx, session_id)?;
        if delta_entry_ids(projected_entry_ids, &known_ids).is_empty() {
            tx.commit().map_err(db_error)?;
            return Ok(false);
        }
        upsert_consolidation_state(
            &tx,
            session_id,
            active_leaf_id,
            &projected_entry_hash(projected_entry_ids),
            "dirty",
        )?;
        tx.commit().map_err(db_error)?;
        Ok(true)
    }

    pub fn enqueue_consolidation(
        &self,
        input: ConsolidationJobInput,
    ) -> Result<ConsolidationJobRecord> {
        if input.session_id.trim().is_empty() {
            return Err(CerseiError::Config(
                "consolidation session id cannot be empty".to_string(),
            ));
        }
        let projected_entry_hash = projected_entry_hash(&input.projected_entry_ids);
        let project_id = input
            .project
            .as_ref()
            .map_or_else(String::new, |project| project.project_id.clone());
        let project_label = input.project.as_ref().map(|project| project.label.clone());
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        recover_stale_running_consolidations(&tx)?;
        if !input.project_trusted {
            record_event(
                &tx,
                "consolidation_skipped_untrusted",
                None,
                None,
                None,
                &project_id,
                serde_json::json!({"session_id": input.session_id, "source": input.source.as_str()}),
            )?;
            tx.commit().map_err(db_error)?;
            return Ok(ConsolidationJobRecord {
                job_id: String::new(),
                status: "skipped_untrusted".to_string(),
                coalesced: false,
            });
        }

        let known_ids = consolidation_known_entry_ids(&tx, &input.session_id)?;
        let delta_entry_ids = delta_entry_ids(&input.projected_entry_ids, &known_ids);
        upsert_consolidation_state(
            &tx,
            &input.session_id,
            input.active_leaf_id.as_deref(),
            &projected_entry_hash,
            "dirty",
        )?;
        if delta_entry_ids.is_empty() {
            tx.commit().map_err(db_error)?;
            return Ok(ConsolidationJobRecord {
                job_id: String::new(),
                status: "skipped_no_delta".to_string(),
                coalesced: false,
            });
        }

        let user_delta_count = count_user_delta(&delta_entry_ids, &input.user_message_entry_ids);
        if user_delta_count < input.min_new_user_messages {
            tx.commit().map_err(db_error)?;
            return Ok(ConsolidationJobRecord {
                job_id: String::new(),
                status: "skipped_low_activity".to_string(),
                coalesced: false,
            });
        }

        let existing = tx
            .query_row(
                "SELECT id, high_water_entry_ids FROM memory_consolidation_jobs \
                 WHERE session_id = ?1 AND status = 'pending' \
                 ORDER BY created_at LIMIT 1",
                params![input.session_id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()
            .map_err(db_error)?;
        let now = timestamp();
        let record = if let Some((id, existing_ids_json)) = existing {
            let existing_ids = decode_entry_ids(&existing_ids_json)?;
            let queued_ids = ordered_union_for_projection(
                &existing_ids,
                &delta_entry_ids,
                &input.projected_entry_ids,
            );
            let queued_ids_json = serde_json::to_string(&queued_ids)?;
            tx.execute(
                "UPDATE memory_consolidation_jobs SET project_id = ?1, project_label = ?2, \
                 trusted_project = ?3, active_leaf_id = ?4, projected_entry_hash = ?5, \
                 high_water_entry_ids = ?6, request_id = ?7, source = ?8, coalesced = 1, \
                 updated_at = ?9 WHERE id = ?10",
                params![
                    project_id,
                    project_label,
                    i64::from(input.project_trusted),
                    input.active_leaf_id,
                    projected_entry_hash,
                    queued_ids_json,
                    input.request_id,
                    input.source.as_str(),
                    now,
                    id
                ],
            )
            .map_err(db_error)?;
            ConsolidationJobRecord {
                job_id: id,
                status: "pending".to_string(),
                coalesced: true,
            }
        } else {
            let id = uuid::Uuid::new_v4().to_string();
            let delta_entry_ids_json = serde_json::to_string(&delta_entry_ids)?;
            tx.execute(
                "INSERT INTO memory_consolidation_jobs \
                 (id, session_id, project_id, project_label, trusted_project, active_leaf_id, \
                  projected_entry_hash, request_id, high_water_entry_ids, source, status, \
                  attempts, coalesced, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 'pending', 0, 0, ?11, ?11)",
                params![
                    id,
                    input.session_id,
                    project_id,
                    project_label,
                    i64::from(input.project_trusted),
                    input.active_leaf_id,
                    projected_entry_hash,
                    input.request_id,
                    delta_entry_ids_json,
                    input.source.as_str(),
                    now
                ],
            )
            .map_err(db_error)?;
            ConsolidationJobRecord {
                job_id: id,
                status: "pending".to_string(),
                coalesced: false,
            }
        };
        upsert_consolidation_state(
            &tx,
            &input.session_id,
            input.active_leaf_id.as_deref(),
            &projected_entry_hash,
            "queued",
        )?;
        tx.commit().map_err(db_error)?;
        Ok(record)
    }
    /// Claims a specific pending consolidation job for processing.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence or job decoding fails.
    pub fn claim_consolidation_job(&self, job_id: &str) -> Result<Option<PendingConsolidationJob>> {
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        recover_stale_running_consolidations(&tx)?;
        let row = tx
            .query_row(
                "SELECT id, session_id, project_id, project_label, trusted_project, active_leaf_id, \
                 projected_entry_hash, high_water_entry_ids, request_id, source \
                 FROM memory_consolidation_jobs WHERE id = ?1 AND status = 'pending'",
                params![job_id],
                consolidation_job_from_row,
            )
            .optional()
            .map_err(db_error)?;
        let Some(job) = row else {
            tx.commit().map_err(db_error)?;
            return Ok(None);
        };
        tx.execute(
            "UPDATE memory_consolidation_jobs SET status = 'running', attempts = attempts + 1, \
             coalesced = 0, updated_at = ?1 WHERE id = ?2",
            params![timestamp(), job.job_id],
        )
        .map_err(db_error)?;
        tx.execute(
            "UPDATE session_consolidation_state SET last_attempted_at = ?1, pending_state = 'running' \
             , inflight_entry_ids = ?2 WHERE session_id = ?3",
            params![
                timestamp(),
                serde_json::to_string(&job.high_water_entry_ids)?,
                job.session_id
            ],
        )
        .map_err(db_error)?;
        tx.commit().map_err(db_error)?;
        Ok(Some(job))
    }

    pub fn complete_consolidation(
        &self,
        job: &PendingConsolidationJob,
        writes: usize,
    ) -> Result<()> {
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let now = timestamp();
        let merged_high_water =
            merge_completed_entry_ids(&tx, &job.session_id, &job.high_water_entry_ids)?;
        let has_pending = has_pending_consolidation_job(&tx, &job.session_id)?;
        tx.execute(
            "INSERT INTO session_consolidation_state \
             (session_id, active_leaf_id, projected_entry_hash, high_water_entry_ids, inherited_entry_ids, \
              last_completed_at, failure_count, inflight_entry_ids, pending_state) \
             VALUES (?1, ?2, ?3, ?4, '[]', ?5, 0, '[]', ?6) \
             ON CONFLICT(session_id) DO UPDATE SET active_leaf_id = excluded.active_leaf_id, \
              projected_entry_hash = excluded.projected_entry_hash, \
              high_water_entry_ids = excluded.high_water_entry_ids, last_completed_at = excluded.last_completed_at, \
              failure_count = 0, inflight_entry_ids = '[]', pending_state = excluded.pending_state",
            params![
                job.session_id,
                job.active_leaf_id,
                job.projected_entry_hash,
                serde_json::to_string(&merged_high_water)?,
                now,
                if has_pending { "queued" } else { "idle" }
            ],
        )
        .map_err(db_error)?;
        tx.execute(
            "UPDATE memory_consolidation_jobs SET status = 'completed', error_summary = NULL, \
             updated_at = ?1 WHERE id = ?2",
            params![now, job.job_id],
        )
        .map_err(db_error)?;
        record_event(
            &tx,
            "consolidation_completed",
            None,
            None,
            None,
            "",
            serde_json::json!({"job_id": job.job_id, "writes": writes, "queued": has_pending}),
        )?;
        tx.commit().map_err(db_error)?;
        Ok(())
    }
    pub fn fail_consolidation(&self, job_id: &str, error: &str) -> Result<()> {
        let summary = error.chars().take(500).collect::<String>();
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let row = tx
            .query_row(
                "SELECT session_id FROM memory_consolidation_jobs WHERE id = ?1",
                params![job_id],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(db_error)?;
        let Some(session_id) = row else {
            tx.commit().map_err(db_error)?;
            return Ok(());
        };
        let pending_state = if has_pending_consolidation_job(&tx, &session_id)? {
            "queued"
        } else {
            "failed"
        };
        tx.execute(
            "UPDATE memory_consolidation_jobs SET status = 'failed', coalesced = 0, error_summary = ?1, \
             updated_at = ?2 WHERE id = ?3",
            params![summary, timestamp(), job_id],
        )
        .map_err(db_error)?;
        tx.execute(
            "UPDATE session_consolidation_state SET failure_count = failure_count + 1, \
             inflight_entry_ids = '[]', pending_state = ?1 WHERE session_id = ?2",
            params![pending_state, session_id],
        )
        .map_err(db_error)?;
        record_event(
            &tx,
            "consolidation_failed",
            None,
            None,
            None,
            "",
            serde_json::json!({"job_id": job_id}),
        )?;
        tx.commit().map_err(db_error)?;
        Ok(())
    }

    /// Copies completed high-water state into a forked session.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
    pub fn inherit_consolidation_state(
        &self,
        source_session_id: &str,
        target_session_id: &str,
        target_projected_entry_ids: &[String],
        active_leaf_id: Option<&str>,
    ) -> Result<()> {
        if source_session_id == target_session_id {
            return Ok(());
        }
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let source = tx
            .query_row(
                "SELECT high_water_entry_ids, inherited_entry_ids FROM session_consolidation_state \
                 WHERE session_id = ?1",
                params![source_session_id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()
            .map_err(db_error)?;
        let Some((high_water_json, inherited_json)) = source else {
            tx.commit().map_err(db_error)?;
            return Ok(());
        };
        let mut inherited = decode_entry_ids(&high_water_json)?;
        inherited.extend(decode_entry_ids(&inherited_json)?);
        let inherited_set = inherited.into_iter().collect::<HashSet<_>>();
        let inherited_entry_ids = target_projected_entry_ids
            .iter()
            .filter(|id| inherited_set.contains(id.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        if inherited_entry_ids.is_empty() {
            tx.commit().map_err(db_error)?;
            return Ok(());
        }
        tx.execute(
            "INSERT INTO session_consolidation_state \
             (session_id, active_leaf_id, projected_entry_hash, high_water_entry_ids, inherited_entry_ids, inflight_entry_ids, pending_state) \
             VALUES (?1, ?2, ?3, '[]', ?4, '[]', 'idle') \
             ON CONFLICT(session_id) DO UPDATE SET active_leaf_id = excluded.active_leaf_id, \
              projected_entry_hash = excluded.projected_entry_hash, inherited_entry_ids = excluded.inherited_entry_ids",
            params![
                target_session_id,
                active_leaf_id,
                projected_entry_hash(target_projected_entry_ids),
                serde_json::to_string(&inherited_entry_ids)?
            ],
        )
        .map_err(db_error)?;
        tx.commit().map_err(db_error)?;
        Ok(())
    }
    /// Applies a strict extraction result transactionally.
    ///
    /// # Errors
    /// Returns an error if validation or SQLite persistence fails.
    pub fn apply_consolidation(
        &self,
        extraction: ConsolidationExtraction,
        project: Option<ProjectIdentity>,
        trusted_project: bool,
        source_session_id: Option<String>,
    ) -> Result<usize> {
        if !trusted_project {
            return Ok(0);
        }
        let mut connection = self.inner.connection.lock();
        let tx = connection.transaction().map_err(db_error)?;
        let mut writes = 0usize;
        for fact in extraction.facts {
            let outcome = write_fact(
                &tx,
                self.inner.fts_available,
                RememberFact {
                    key: fact.key,
                    value: fact.value,
                    scope: fact.scope,
                    project: project.clone(),
                    origin: MemoryOrigin::Consolidation,
                    confidence: fact.confidence,
                    source_session_id: source_session_id.clone(),
                },
            )?;
            if matches!(
                outcome,
                MemoryWriteOutcome::Created { .. } | MemoryWriteOutcome::Updated { .. }
            ) {
                writes = writes.saturating_add(1);
            }
        }
        for lesson in extraction.lessons {
            let outcome = write_lesson(
                &tx,
                self.inner.fts_available,
                lesson,
                project.clone(),
                MemoryOrigin::Consolidation,
                source_session_id.clone(),
            )?;
            if matches!(
                outcome,
                MemoryWriteOutcome::Created { .. } | MemoryWriteOutcome::Updated { .. }
            ) {
                writes = writes.saturating_add(1);
            }
        }
        tx.commit().map_err(db_error)?;
        Ok(writes)
    }
}
