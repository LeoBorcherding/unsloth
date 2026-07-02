use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei_types::{CerseiError, Result};
use parking_lot::Mutex;
use rusqlite::Connection;

use super::{
    CONSOLIDATION_CONTEXT_ITEM_LIMIT, DB_FILE_NAME, MAX_SEARCH_LIMIT, SNAPSHOT_ITEM_LIMIT,
    schema::{configure_connection, create_fts_tables, migrate},
    search::{fts_query, search_fts, search_like},
    snapshot::{
        empty_memory_snapshot, render_consolidation_context, render_snapshot, visible_facts,
        visible_lessons,
    },
    types::{MemorySearchHit, MemorySnapshot, MemoryStats, ProjectIdentity, SnapshotRequest},
    util::{count, db_error},
};

/// SQLite-backed long-term memory owned by Mimir.
#[derive(Clone)]
pub struct MimirMemory {
    pub(super) inner: Arc<MimirMemoryInner>,
}

pub(super) struct MimirMemoryInner {
    pub(super) path: PathBuf,
    pub(super) connection: Mutex<Connection>,
    pub(super) fts_available: bool,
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

    /// Searches durable memory.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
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
}
