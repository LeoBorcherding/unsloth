use std::collections::HashSet;

use cersei_types::{CerseiError, Result};

use super::{
    state::{ProjectState, SessionState, SummaryJob},
    store::MimirMemory,
    types::{PendingSummaryJob, SummaryJobInput, SummaryJobRecord},
    util::{projected_entry_hash, timestamp},
};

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

impl MimirMemory {
    /// Marks a session projection dirty without enqueueing provider work.
    ///
    /// # Errors
    /// Returns an error if summary state cannot be saved.
    pub fn mark_summary_dirty(
        &self,
        session_id: &str,
        active_leaf_id: Option<&str>,
        projected_entry_ids: &[String],
    ) -> Result<bool> {
        if session_id.trim().is_empty() || projected_entry_ids.is_empty() {
            return Ok(false);
        }
        let _guard = self.inner.lock.lock();
        let mut state = self.inner.state.load()?;
        let known_ids = state.known_entry_ids(session_id);
        if delta_entry_ids(projected_entry_ids, &known_ids).is_empty() {
            return Ok(false);
        }
        state.upsert_session(
            session_id,
            active_leaf_id.map(ToOwned::to_owned),
            projected_entry_hash(projected_entry_ids),
            "dirty",
        );
        self.inner.state.save(&state)?;
        Ok(true)
    }

    /// Enqueues a summary job if a session has enough new user activity.
    ///
    /// # Errors
    /// Returns an error if summary state cannot be saved.
    pub fn enqueue_summary(&self, input: SummaryJobInput) -> Result<SummaryJobRecord> {
        if input.session_id.trim().is_empty() {
            return Err(CerseiError::Config(
                "summary session id cannot be empty".to_string(),
            ));
        }
        let projected_hash = projected_entry_hash(&input.projected_entry_ids);
        let _guard = self.inner.lock.lock();
        let mut state = self.inner.state.load()?;
        state.recover_stale_running();
        if !input.project_trusted {
            self.inner.state.save(&state)?;
            return Ok(SummaryJobRecord {
                job_id: String::new(),
                status: "skipped_untrusted".to_string(),
                coalesced: false,
            });
        }

        let known_ids = state.known_entry_ids(&input.session_id);
        let delta_entry_ids = delta_entry_ids(&input.projected_entry_ids, &known_ids);
        state.upsert_session(
            &input.session_id,
            input.active_leaf_id.clone(),
            projected_hash.clone(),
            "dirty",
        );
        if delta_entry_ids.is_empty() {
            self.inner.state.save(&state)?;
            return Ok(SummaryJobRecord {
                job_id: String::new(),
                status: "skipped_no_delta".to_string(),
                coalesced: false,
            });
        }

        let user_delta_count = count_user_delta(&delta_entry_ids, &input.user_message_entry_ids);
        if user_delta_count < input.min_new_user_messages {
            self.inner.state.save(&state)?;
            return Ok(SummaryJobRecord {
                job_id: String::new(),
                status: "skipped_low_activity".to_string(),
                coalesced: false,
            });
        }

        let now = timestamp();
        let record = if let Some(job) = state
            .jobs
            .iter_mut()
            .find(|job| job.session_id == input.session_id && job.status == "pending")
        {
            job.project = input.project.as_ref().map(ProjectState::from);
            job.trusted_project = input.project_trusted;
            job.active_leaf_id.clone_from(&input.active_leaf_id);
            job.projected_entry_hash.clone_from(&projected_hash);
            job.high_water_entry_ids = ordered_union_for_projection(
                &job.high_water_entry_ids,
                &delta_entry_ids,
                &input.projected_entry_ids,
            );
            job.request_id.clone_from(&input.request_id);
            job.source = input.source;
            job.coalesced = true;
            job.updated_at.clone_from(&now);
            SummaryJobRecord {
                job_id: job.id.clone(),
                status: "pending".to_string(),
                coalesced: true,
            }
        } else {
            let id = uuid::Uuid::new_v4().to_string();
            state.jobs.push(SummaryJob {
                id: id.clone(),
                session_id: input.session_id.clone(),
                project: input.project.as_ref().map(ProjectState::from),
                trusted_project: input.project_trusted,
                active_leaf_id: input.active_leaf_id.clone(),
                projected_entry_hash: projected_hash.clone(),
                request_id: input.request_id.clone(),
                high_water_entry_ids: delta_entry_ids,
                source: input.source,
                status: "pending".to_string(),
                attempts: 0,
                coalesced: false,
                error_summary: None,
                created_at: now.clone(),
                updated_at: now,
            });
            SummaryJobRecord {
                job_id: id,
                status: "pending".to_string(),
                coalesced: false,
            }
        };
        state.upsert_session(
            &input.session_id,
            input.active_leaf_id,
            projected_hash,
            "queued",
        );
        self.inner.state.save(&state)?;
        Ok(record)
    }

    /// Claims a specific pending summary job for processing.
    ///
    /// # Errors
    /// Returns an error if summary state cannot be saved.
    pub fn claim_summary_job(&self, job_id: &str) -> Result<Option<PendingSummaryJob>> {
        let _guard = self.inner.lock.lock();
        let mut state = self.inner.state.load()?;
        state.recover_stale_running();
        let Some(index) = state
            .jobs
            .iter()
            .position(|job| job.id == job_id && job.status == "pending")
        else {
            self.inner.state.save(&state)?;
            return Ok(None);
        };
        let job = state.jobs[index].pending_job();
        let now = timestamp();
        let stored = &mut state.jobs[index];
        stored.status = "running".to_string();
        stored.attempts = stored.attempts.saturating_add(1);
        stored.coalesced = false;
        stored.updated_at.clone_from(&now);

        let session = state.sessions.entry(job.session_id.clone()).or_default();
        session.last_attempted_at = Some(now);
        session.pending_state = "running".to_string();
        session
            .inflight_entry_ids
            .clone_from(&job.high_water_entry_ids);
        self.inner.state.save(&state)?;
        Ok(Some(job))
    }

    /// Marks a summary job completed and advances high-water state.
    ///
    /// # Errors
    /// Returns an error if summary state cannot be saved.
    pub fn complete_summary(&self, job: &PendingSummaryJob, _writes: usize) -> Result<()> {
        let _guard = self.inner.lock.lock();
        let mut state = self.inner.state.load()?;
        let now = timestamp();
        let merged_high_water =
            state.merge_completed_entry_ids(&job.session_id, &job.high_water_entry_ids);
        if let Some(stored) = state.jobs.iter_mut().find(|stored| stored.id == job.job_id) {
            stored.status = "completed".to_string();
            stored.error_summary = None;
            stored.updated_at.clone_from(&now);
        }
        let has_pending = state.has_pending_job(&job.session_id);
        let session = state.sessions.entry(job.session_id.clone()).or_default();
        session.active_leaf_id.clone_from(&job.active_leaf_id);
        session
            .projected_entry_hash
            .clone_from(&job.projected_entry_hash);
        session.high_water_entry_ids = merged_high_water;
        session.last_completed_at = Some(now);
        session.failure_count = 0;
        session.inflight_entry_ids.clear();
        session.pending_state = if has_pending { "queued" } else { "idle" }.to_string();
        self.inner.state.save(&state)?;
        Ok(())
    }

    /// Marks a summary job failed without losing queued state.
    ///
    /// # Errors
    /// Returns an error if summary state cannot be saved.
    pub fn fail_summary(&self, job_id: &str, error: &str) -> Result<()> {
        let summary = error.chars().take(500).collect::<String>();
        let _guard = self.inner.lock.lock();
        let mut state = self.inner.state.load()?;
        let Some(session_id) = state
            .jobs
            .iter()
            .find(|job| job.id == job_id)
            .map(|job| job.session_id.clone())
        else {
            return Ok(());
        };
        if let Some(job) = state.jobs.iter_mut().find(|job| job.id == job_id) {
            job.status = "failed".to_string();
            job.coalesced = false;
            job.error_summary = Some(summary);
            job.updated_at = timestamp();
        }
        let has_pending = state.has_pending_job(&session_id);
        let session = state.sessions.entry(session_id).or_default();
        session.failure_count = session.failure_count.saturating_add(1);
        session.inflight_entry_ids.clear();
        session.pending_state = if has_pending { "queued" } else { "failed" }.to_string();
        self.inner.state.save(&state)?;
        Ok(())
    }

    /// Copies completed high-water state into a forked session.
    ///
    /// # Errors
    /// Returns an error if summary state cannot be saved.
    pub fn inherit_summary_state(
        &self,
        source_session_id: &str,
        target_session_id: &str,
        target_projected_entry_ids: &[String],
        active_leaf_id: Option<&str>,
    ) -> Result<()> {
        if source_session_id == target_session_id {
            return Ok(());
        }
        let _guard = self.inner.lock.lock();
        let mut state = self.inner.state.load()?;
        let Some(source) = state.sessions.get(source_session_id) else {
            return Ok(());
        };
        let mut inherited = source.high_water_entry_ids.clone();
        inherited.extend(source.inherited_entry_ids.clone());
        let inherited_set = inherited.into_iter().collect::<HashSet<_>>();
        let inherited_entry_ids = target_projected_entry_ids
            .iter()
            .filter(|id| inherited_set.contains(id.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        if inherited_entry_ids.is_empty() {
            return Ok(());
        }
        let session = state
            .sessions
            .entry(target_session_id.to_string())
            .or_insert_with(SessionState::default);
        session.active_leaf_id = active_leaf_id.map(ToOwned::to_owned);
        session.projected_entry_hash = projected_entry_hash(target_projected_entry_ids);
        session.inherited_entry_ids = inherited_entry_ids;
        session.pending_state = "idle".to_string();
        self.inner.state.save(&state)?;
        Ok(())
    }
}
