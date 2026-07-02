use cersei_types::Result;
use rusqlite::{Connection, params};

use super::{
    types::{MemorySearchHit, MemorySearchKind, ProjectIdentity},
    util::{collect_rows, db_error, origin_from_str, scope_from_str},
};

pub(super) fn search_fts(
    connection: &Connection,
    query: &str,
    limit: usize,
    project: Option<&ProjectIdentity>,
    include_project: bool,
) -> Result<Vec<MemorySearchHit>> {
    let mut hits = Vec::new();
    let project_id = project
        .map(|project| project.project_id.as_str())
        .unwrap_or("");
    let mut fact_stmt = connection
        .prepare(
            "SELECT f.id, f.key, f.value, f.scope, f.project_id, f.project_label, f.origin, f.confidence,
                    -bm25(facts_fts) AS score
             FROM facts_fts JOIN facts f ON f.id = facts_fts.id
             WHERE facts_fts MATCH ?1 AND f.deleted_at IS NULL
               AND (f.scope = 'global' OR (?2 = 1 AND f.scope = 'project' AND f.project_id = ?3))
             ORDER BY score DESC LIMIT ?4",
        )
        .map_err(db_error)?;
    let fact_rows = fact_stmt
        .query_map(
            params![query, i64::from(include_project), project_id, limit as i64],
            |row| {
                Ok(MemorySearchHit {
                    kind: MemorySearchKind::Fact,
                    id: row.get(0)?,
                    title: row.get(1)?,
                    content: row.get(2)?,
                    scope: scope_from_str(&row.get::<_, String>(3)?),
                    project_label: row.get(5)?,
                    origin: origin_from_str(&row.get::<_, String>(6)?),
                    score: row.get::<_, f32>(8)?,
                })
            },
        )
        .map_err(db_error)?;
    hits.extend(collect_rows(fact_rows)?);

    let mut lesson_stmt = connection
        .prepare(
            "SELECT l.id, l.category, l.rule, l.scope, l.project_id, l.project_label, l.origin, l.confidence,
                    -bm25(lessons_fts) AS score
             FROM lessons_fts JOIN lessons l ON l.id = lessons_fts.id
             WHERE lessons_fts MATCH ?1 AND l.deleted_at IS NULL
               AND (l.scope = 'global' OR (?2 = 1 AND l.scope = 'project' AND l.project_id = ?3))
             ORDER BY score DESC LIMIT ?4",
        )
        .map_err(db_error)?;
    let lesson_rows = lesson_stmt
        .query_map(
            params![query, i64::from(include_project), project_id, limit as i64],
            |row| {
                Ok(MemorySearchHit {
                    kind: MemorySearchKind::Lesson,
                    id: row.get(0)?,
                    title: row.get(1)?,
                    content: row.get(2)?,
                    scope: scope_from_str(&row.get::<_, String>(3)?),
                    project_label: row.get(5)?,
                    origin: origin_from_str(&row.get::<_, String>(6)?),
                    score: row.get::<_, f32>(8)?,
                })
            },
        )
        .map_err(db_error)?;
    hits.extend(collect_rows(lesson_rows)?);
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.title.cmp(&b.title))
    });
    hits.truncate(limit);
    Ok(hits)
}

pub(super) fn search_like(
    connection: &Connection,
    query: &str,
    limit: usize,
    project: Option<&ProjectIdentity>,
    include_project: bool,
) -> Result<Vec<MemorySearchHit>> {
    let pattern = format!("%{}%", query.to_ascii_lowercase());
    let project_id = project
        .map(|project| project.project_id.as_str())
        .unwrap_or("");
    let mut hits = Vec::new();
    let mut fact_stmt = connection
        .prepare(
            "SELECT id, key, value, scope, project_label, origin, confidence
             FROM facts
             WHERE deleted_at IS NULL
               AND (scope = 'global' OR (?1 = 1 AND scope = 'project' AND project_id = ?2))
               AND lower(key || ' ' || value) LIKE ?3
             ORDER BY scope, key, id LIMIT ?4",
        )
        .map_err(db_error)?;
    let fact_rows = fact_stmt
        .query_map(
            params![
                i64::from(include_project),
                project_id,
                pattern,
                limit as i64
            ],
            |row| {
                Ok(MemorySearchHit {
                    kind: MemorySearchKind::Fact,
                    id: row.get(0)?,
                    title: row.get(1)?,
                    content: row.get(2)?,
                    scope: scope_from_str(&row.get::<_, String>(3)?),
                    project_label: row.get(4)?,
                    origin: origin_from_str(&row.get::<_, String>(5)?),
                    score: row.get::<_, f32>(6)?,
                })
            },
        )
        .map_err(db_error)?;
    hits.extend(collect_rows(fact_rows)?);
    let mut lesson_stmt = connection
        .prepare(
            "SELECT id, category, rule, scope, project_label, origin, confidence
             FROM lessons
             WHERE deleted_at IS NULL
               AND (scope = 'global' OR (?1 = 1 AND scope = 'project' AND project_id = ?2))
               AND lower(category || ' ' || rule) LIKE ?3
             ORDER BY scope, category, id LIMIT ?4",
        )
        .map_err(db_error)?;
    let lesson_rows = lesson_stmt
        .query_map(
            params![
                i64::from(include_project),
                project_id,
                pattern,
                limit as i64
            ],
            |row| {
                Ok(MemorySearchHit {
                    kind: MemorySearchKind::Lesson,
                    id: row.get(0)?,
                    title: row.get(1)?,
                    content: row.get(2)?,
                    scope: scope_from_str(&row.get::<_, String>(3)?),
                    project_label: row.get(4)?,
                    origin: origin_from_str(&row.get::<_, String>(5)?),
                    score: row.get::<_, f32>(6)?,
                })
            },
        )
        .map_err(db_error)?;
    hits.extend(collect_rows(lesson_rows)?);
    hits.truncate(limit);
    Ok(hits)
}

pub(super) fn fts_query(query: &str) -> Option<String> {
    let terms = query
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .filter(|term| !term.is_empty())
        .take(8)
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    (!terms.is_empty()).then(|| terms.join(" AND "))
}
