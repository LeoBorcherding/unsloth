use cersei_types::Result;
use rusqlite::{Connection, params};

use super::{
    types::MemoryScope,
    util::{collect_rows, content_hash, db_error, scope_from_str},
};

pub(super) fn refresh_fact_fts(
    connection: &Connection,
    fts_available: bool,
    id: &str,
) -> Result<()> {
    if !fts_available {
        return Ok(());
    }
    delete_fact_fts(connection, true, id)?;
    connection
        .execute(
            "INSERT INTO facts_fts(id, key, value, scope, project_id)
             SELECT id, key, value, scope, project_id FROM facts
             WHERE id = ?1 AND deleted_at IS NULL",
            params![id],
        )
        .map_err(db_error)?;
    Ok(())
}

pub(super) fn delete_fact_fts(
    connection: &Connection,
    fts_available: bool,
    id: &str,
) -> Result<()> {
    if fts_available {
        connection
            .execute("DELETE FROM facts_fts WHERE id = ?1", params![id])
            .map_err(db_error)?;
    }
    Ok(())
}

pub(super) fn refresh_lesson_fts(
    connection: &Connection,
    fts_available: bool,
    id: &str,
) -> Result<()> {
    if !fts_available {
        return Ok(());
    }
    delete_lesson_fts(connection, true, id)?;
    connection
        .execute(
            "INSERT INTO lessons_fts(id, rule, category, scope, project_id)
             SELECT id, rule, category, scope, project_id FROM lessons
             WHERE id = ?1 AND deleted_at IS NULL",
            params![id],
        )
        .map_err(db_error)?;
    Ok(())
}

pub(super) fn delete_lesson_fts(
    connection: &Connection,
    fts_available: bool,
    id: &str,
) -> Result<()> {
    if fts_available {
        connection
            .execute("DELETE FROM lessons_fts WHERE id = ?1", params![id])
            .map_err(db_error)?;
    }
    Ok(())
}

pub(super) struct TombstoneTarget {
    pub(super) id: String,
    pub(super) tombstone: TombstoneWrite,
}

pub(super) struct TombstoneWrite {
    pub(super) kind: String,
    pub(super) key: String,
    pub(super) content_hash: String,
    pub(super) scope: MemoryScope,
    pub(super) project_id: String,
}

pub(super) fn insert_tombstone(
    connection: &Connection,
    tombstone: &TombstoneWrite,
    authoring_session_id: Option<&str>,
    reason: Option<&str>,
    now: &str,
) -> Result<()> {
    connection
        .execute(
            "INSERT INTO memory_tombstones \
             (id, target_kind, target_key, content_hash, scope, project_id, authoring_session_id, reason, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                uuid::Uuid::new_v4().to_string(),
                tombstone.kind,
                tombstone.key,
                tombstone.content_hash,
                tombstone.scope.as_str(),
                tombstone.project_id,
                authoring_session_id,
                reason,
                now
            ],
        )
        .map_err(db_error)?;
    Ok(())
}

pub(super) fn matching_fact_tombstone_targets(
    connection: &Connection,
    target: &str,
    scope: Option<&str>,
    project_id: Option<&str>,
) -> Result<Vec<TombstoneTarget>> {
    let mut stmt = connection
        .prepare(
            "SELECT id, key, content_hash, scope, project_id FROM facts WHERE deleted_at IS NULL
             AND (id = ?1 OR key = ?1 OR content_hash = ?2)
             AND (?3 IS NULL OR scope = ?3)
             AND (?4 IS NULL OR project_id = ?4)",
        )
        .map_err(db_error)?;
    let rows = stmt
        .query_map(
            params![target, content_hash(target), scope, project_id],
            |row| {
                let scope_text: String = row.get(3)?;
                Ok(TombstoneTarget {
                    id: row.get(0)?,
                    tombstone: TombstoneWrite {
                        kind: "fact".to_string(),
                        key: row.get(1)?,
                        content_hash: row.get(2)?,
                        scope: scope_from_str(&scope_text),
                        project_id: row.get(4)?,
                    },
                })
            },
        )
        .map_err(db_error)?;
    collect_rows(rows)
}

pub(super) fn matching_lesson_tombstone_targets(
    connection: &Connection,
    target: &str,
    scope: Option<&str>,
    project_id: Option<&str>,
) -> Result<Vec<TombstoneTarget>> {
    let mut stmt = connection
        .prepare(
            "SELECT id, category, content_hash, scope, project_id FROM lessons WHERE deleted_at IS NULL
             AND (id = ?1 OR category = ?1 OR content_hash = ?2)
             AND (?3 IS NULL OR scope = ?3)
             AND (?4 IS NULL OR project_id = ?4)",
        )
        .map_err(db_error)?;
    let rows = stmt
        .query_map(
            params![target, content_hash(target), scope, project_id],
            |row| {
                let scope_text: String = row.get(3)?;
                Ok(TombstoneTarget {
                    id: row.get(0)?,
                    tombstone: TombstoneWrite {
                        kind: "lesson".to_string(),
                        key: row.get(1)?,
                        content_hash: row.get(2)?,
                        scope: scope_from_str(&scope_text),
                        project_id: row.get(4)?,
                    },
                })
            },
        )
        .map_err(db_error)?;
    collect_rows(rows)
}
