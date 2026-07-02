use cersei_types::{CerseiError, Result};
use rusqlite::{Connection, OptionalExtension, params};

use super::{
    MAX_FACT_VALUE_BYTES, MAX_LESSON_BYTES,
    types::{ExtractedLesson, MemoryScope, ProjectIdentity, RememberFact},
    util::{db_error, timestamp},
};

pub(super) fn normalize_fact_request(mut request: RememberFact) -> Result<RememberFact> {
    request.key = request.key.trim().to_lowercase();
    request.value = request.value.trim().to_string();
    validate_key(&request.key)?;
    validate_fact_value(&request.value)?;
    validate_confidence(request.confidence)?;
    if request.scope == MemoryScope::Global {
        request.project = None;
    }
    Ok(request)
}

pub(super) fn normalize_lesson(mut lesson: ExtractedLesson) -> Result<ExtractedLesson> {
    lesson.rule = lesson.rule.trim().to_string();
    lesson.category = lesson.category.trim().to_lowercase();
    if lesson.category.is_empty() {
        lesson.category = "general".to_string();
    }
    validate_lesson_rule(&lesson.rule)?;
    validate_confidence(lesson.confidence)?;
    Ok(lesson)
}

pub(super) fn validate_key(key: &str) -> Result<()> {
    if key.is_empty() || key.len() > 160 {
        return Err(CerseiError::Config(
            "memory key must be 1-160 characters".to_string(),
        ));
    }
    if !key
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(CerseiError::Config(
            "memory key may only contain letters, digits, dot, underscore, or dash".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn validate_fact_value(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_FACT_VALUE_BYTES {
        return Err(CerseiError::Config(
            "memory value must be 1-1000 bytes".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn validate_lesson_rule(rule: &str) -> Result<()> {
    if rule.is_empty() || rule.len() > MAX_LESSON_BYTES {
        return Err(CerseiError::Config(
            "memory lesson must be 1-800 bytes".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn validate_confidence(confidence: f32) -> Result<()> {
    if !(0.0..=1.0).contains(&confidence) || !confidence.is_finite() {
        return Err(CerseiError::Config(
            "memory confidence must be between 0.0 and 1.0".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn default_confidence() -> f32 {
    0.7
}

pub(super) fn project_id_for_write(
    scope: MemoryScope,
    project: Option<&ProjectIdentity>,
) -> Result<String> {
    match (scope, project) {
        (MemoryScope::Global, _) => Ok(String::new()),
        (MemoryScope::Project, Some(project)) => Ok(project.project_id.clone()),
        (MemoryScope::Project, None) => Err(CerseiError::Config(
            "project-scoped memory requires a project identity".to_string(),
        )),
    }
}

pub(super) fn project_label_for_write(
    scope: MemoryScope,
    project: Option<&ProjectIdentity>,
) -> Option<String> {
    match (scope, project) {
        (MemoryScope::Project, Some(project)) => Some(project.label.clone()),
        _ => None,
    }
}

pub(super) fn privacy_rejection(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let direct_secret_markers = [
        "-----begin ",
        "aws_secret_access_key=",
        "api_key=",
        "apikey=",
        "password=",
        "authorization: bearer ",
        "ghp_",
        "xoxb-",
        "sk-",
    ];
    if direct_secret_markers
        .iter()
        .any(|marker| lower.contains(marker))
    {
        return Some("memory appears to contain a secret or credential".to_string());
    }
    if text.lines().count() > 20 {
        return Some("memory is too large and resembles raw file content".to_string());
    }
    None
}

pub(super) fn tombstone_exists(
    connection: &Connection,
    target_kind: &str,
    target_key: &str,
    hash: &str,
    scope: MemoryScope,
    project_id: &str,
) -> Result<bool> {
    let exact = connection
        .query_row(
            "SELECT 1 FROM memory_tombstones \
             WHERE (target_kind = ?1 OR target_kind = 'any') \
               AND (target_key = ?2 OR content_hash = ?3) \
               AND scope = ?4 AND project_id = ?5 LIMIT 1",
            params![target_kind, target_key, hash, scope.as_str(), project_id],
            |_| Ok(()),
        )
        .optional()
        .map_err(db_error)?;
    Ok(exact.is_some())
}

pub(super) fn record_event(
    connection: &Connection,
    event_type: &str,
    fact_id: Option<&str>,
    key: Option<&str>,
    scope: Option<MemoryScope>,
    project_id: &str,
    details: serde_json::Value,
) -> Result<()> {
    connection
        .execute(
            "INSERT INTO memory_events \
             (id, event_type, fact_id, key, scope, project_id, details_json, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                uuid::Uuid::new_v4().to_string(),
                event_type,
                fact_id,
                key,
                scope.map(MemoryScope::as_str),
                project_id,
                details.to_string(),
                timestamp()
            ],
        )
        .map_err(db_error)?;
    Ok(())
}
