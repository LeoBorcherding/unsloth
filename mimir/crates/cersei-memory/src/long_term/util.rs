use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use cersei_types::{CerseiError, Result};
use rusqlite::Connection;
use sha2::{Digest, Sha256};

use super::types::{MemoryFact, MemoryLesson, MemoryOrigin, MemoryScope};
pub(super) fn memory_fact_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryFact> {
    let project_id: String = row.get(4)?;
    Ok(MemoryFact {
        id: row.get(0)?,
        key: row.get(1)?,
        value: row.get(2)?,
        scope: scope_from_str(&row.get::<_, String>(3)?),
        project_id: (!project_id.is_empty()).then_some(project_id),
        project_label: row.get(5)?,
        origin: origin_from_str(&row.get::<_, String>(6)?),
        confidence: row.get(7)?,
    })
}

pub(super) fn memory_lesson_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryLesson> {
    let project_id: String = row.get(5)?;
    Ok(MemoryLesson {
        id: row.get(0)?,
        rule: row.get(1)?,
        category: row.get(2)?,
        negative: row.get::<_, i64>(3)? != 0,
        scope: scope_from_str(&row.get::<_, String>(4)?),
        project_id: (!project_id.is_empty()).then_some(project_id),
        project_label: row.get(6)?,
        origin: origin_from_str(&row.get::<_, String>(7)?),
        confidence: row.get(8)?,
    })
}

pub(super) fn scope_from_str(scope: &str) -> MemoryScope {
    if scope == "project" {
        MemoryScope::Project
    } else {
        MemoryScope::Global
    }
}

pub(super) fn origin_from_str(origin: &str) -> MemoryOrigin {
    if origin == "user" {
        MemoryOrigin::User
    } else {
        MemoryOrigin::Consolidation
    }
}

pub(super) fn count(connection: &Connection, table: &str, predicate: &str) -> Result<usize> {
    let sql = format!("SELECT COUNT(*) FROM {table} WHERE {predicate}");
    let value = connection
        .query_row(&sql, [], |row| row.get::<_, i64>(0))
        .map_err(db_error)?;
    Ok(usize::try_from(value).unwrap_or_default())
}

pub(super) fn collect_rows<T>(
    rows: rusqlite::MappedRows<'_, impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>>,
) -> Result<Vec<T>> {
    rows.collect::<rusqlite::Result<Vec<_>>>().map_err(db_error)
}

pub(super) fn projected_entry_hash(entry_ids: &[String]) -> String {
    stable_hash(entry_ids.join("\n").as_bytes())
}

pub(super) fn content_hash(text: &str) -> String {
    stable_hash(text.trim().as_bytes())
}

pub(super) fn stable_hash(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut text = String::with_capacity(64);
    for byte in digest {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

pub(super) fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

pub(super) fn strip_json_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```json")
        && let Some((body, _)) = rest.split_once("```")
    {
        return body.trim();
    }
    if let Some(rest) = trimmed.strip_prefix("```")
        && let Some((body, _)) = rest.split_once("```")
    {
        return body.trim();
    }
    trimmed
}

pub(super) fn git_root(cwd: &Path) -> Option<PathBuf> {
    let mut current = cwd.to_path_buf();
    loop {
        if current.join(".git").exists() {
            return Some(current);
        }
        if !current.pop() {
            return None;
        }
    }
}

pub(super) fn db_error(error: rusqlite::Error) -> CerseiError {
    CerseiError::Config(format!("memory database error: {error}"))
}
