use cersei_types::{CerseiError, Result};
use rusqlite::{Connection, OptionalExtension, params};

use super::{
    persistence::{
        TombstoneWrite, delete_fact_fts, delete_lesson_fts, insert_tombstone,
        matching_fact_tombstone_targets, matching_lesson_tombstone_targets, refresh_fact_fts,
        refresh_lesson_fts,
    },
    store::MimirMemory,
    types::{
        ConsolidationExtraction, ExtractedLesson, ForgetMemory, MemoryOrigin, MemoryScope,
        MemoryWriteOutcome, ProjectIdentity, RememberFact,
    },
    util::{content_hash, db_error, timestamp},
    validation::{
        normalize_fact_request, normalize_lesson, privacy_rejection, project_id_for_write,
        project_label_for_write, record_event, tombstone_exists,
    },
};

impl MimirMemory {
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
