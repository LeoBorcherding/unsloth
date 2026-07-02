use std::{collections::HashSet, path::PathBuf};

use cersei_types::{CerseiError, Result};
use rusqlite::{OptionalExtension, params};

use super::{
    STALE_RUNNING_CONSOLIDATION,
    store::MimirMemory,
    types::{
        ConsolidationJobInput, ConsolidationJobRecord, ConsolidationSource,
        PendingConsolidationJob, ProjectIdentity,
    },
    util::{db_error, projected_entry_hash, timestamp},
    validation::record_event,
};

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

impl MimirMemory {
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

    /// Enqueues a consolidation job if a session has enough new user activity.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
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

    /// Marks a consolidation job completed and advances high-water state.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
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

    /// Marks a consolidation job failed without losing queued state.
    ///
    /// # Errors
    /// Returns an error if SQLite persistence fails.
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
}
