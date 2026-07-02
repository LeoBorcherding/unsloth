use std::time::Duration;

use cersei_types::Result;
use rusqlite::Connection;

use super::util::db_error;

pub(super) fn configure_connection(connection: &Connection) -> Result<()> {
    connection
        .busy_timeout(Duration::from_secs(5))
        .map_err(db_error)?;
    connection
        .pragma_update(None, "journal_mode", "WAL")
        .map_err(db_error)?;
    connection
        .pragma_update(None, "foreign_keys", "ON")
        .map_err(db_error)?;
    Ok(())
}

pub(super) fn migrate(connection: &Connection) -> Result<()> {
    connection
        .execute_batch(
            "CREATE TABLE IF NOT EXISTS facts (
            id TEXT PRIMARY KEY,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            scope TEXT NOT NULL CHECK(scope IN ('global', 'project')),
            project_id TEXT NOT NULL DEFAULT '',
            project_label TEXT,
            origin TEXT NOT NULL CHECK(origin IN ('user', 'consolidation')),
            confidence REAL NOT NULL,
            source_session_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_accessed_at TEXT,
            deleted_at TEXT,
            content_hash TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS facts_live_key_scope_project
            ON facts(key, scope, project_id) WHERE deleted_at IS NULL;
        CREATE INDEX IF NOT EXISTS facts_visible_idx
            ON facts(scope, project_id, deleted_at, key);

        CREATE TABLE IF NOT EXISTS lessons (
            id TEXT PRIMARY KEY,
            rule TEXT NOT NULL,
            category TEXT NOT NULL,
            negative INTEGER NOT NULL DEFAULT 0,
            scope TEXT NOT NULL CHECK(scope IN ('global', 'project')),
            project_id TEXT NOT NULL DEFAULT '',
            project_label TEXT,
            origin TEXT NOT NULL CHECK(origin IN ('user', 'consolidation')),
            confidence REAL NOT NULL,
            source_session_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            deleted_at TEXT,
            content_hash TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS lessons_live_hash_scope_project
            ON lessons(content_hash, scope, project_id) WHERE deleted_at IS NULL;
        CREATE INDEX IF NOT EXISTS lessons_visible_idx
            ON lessons(scope, project_id, deleted_at, category);

        CREATE TABLE IF NOT EXISTS memory_tombstones (
            id TEXT PRIMARY KEY,
            target_kind TEXT NOT NULL,
            target_key TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            scope TEXT NOT NULL,
            project_id TEXT NOT NULL DEFAULT '',
            authoring_session_id TEXT,
            reason TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS tombstones_lookup_idx
            ON memory_tombstones(target_kind, target_key, content_hash, scope, project_id);

        CREATE TABLE IF NOT EXISTS memory_events (
            id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            fact_id TEXT,
            lesson_id TEXT,
            key TEXT,
            scope TEXT,
            project_id TEXT NOT NULL DEFAULT '',
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        DROP TABLE IF EXISTS session_memory_snapshots;

        CREATE TABLE IF NOT EXISTS session_consolidation_state (
            session_id TEXT PRIMARY KEY,
            active_leaf_id TEXT,
            projected_entry_hash TEXT,
            high_water_entry_ids TEXT NOT NULL DEFAULT '[]',
            inherited_entry_ids TEXT NOT NULL DEFAULT '[]',
            inflight_entry_ids TEXT NOT NULL DEFAULT '[]',
            last_attempted_at TEXT,
            last_completed_at TEXT,
            failure_count INTEGER NOT NULL DEFAULT 0,
            pending_state TEXT NOT NULL DEFAULT 'idle'
        );

        CREATE TABLE IF NOT EXISTS memory_consolidation_jobs (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            project_id TEXT NOT NULL DEFAULT '',
            project_label TEXT,
            trusted_project INTEGER NOT NULL,
            active_leaf_id TEXT,
            projected_entry_hash TEXT NOT NULL,
            request_id TEXT NOT NULL,
            high_water_entry_ids TEXT NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            coalesced INTEGER NOT NULL DEFAULT 0,
            error_summary TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS consolidation_jobs_session_status_idx
            ON memory_consolidation_jobs(session_id, status, updated_at);",
        )
        .map_err(db_error)?;
    ensure_column(
        connection,
        "session_consolidation_state",
        "inflight_entry_ids",
        "TEXT NOT NULL DEFAULT '[]'",
    )?;
    Ok(())
}

fn ensure_column(
    connection: &Connection,
    table: &str,
    column: &str,
    definition: &str,
) -> Result<()> {
    let mut statement = connection
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(db_error)?;
    let columns = statement
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(db_error)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(db_error)?;
    if columns.iter().any(|existing| existing == column) {
        return Ok(());
    }
    connection
        .execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"),
            [],
        )
        .map_err(db_error)?;
    Ok(())
}

pub(super) fn create_fts_tables(connection: &Connection) -> Result<()> {
    connection
        .execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts
            USING fts5(id UNINDEXED, key, value, scope UNINDEXED, project_id UNINDEXED);
         CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts
            USING fts5(id UNINDEXED, rule, category, scope UNINDEXED, project_id UNINDEXED);",
        )
        .map_err(db_error)?;
    Ok(())
}
