//! File-backed lifecycle summary queue state.

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

use cersei_types::Result;
use serde::{Deserialize, Serialize};

use super::{
    STALE_RUNNING_SUMMARY,
    types::{PendingSummaryJob, ProjectIdentity, SummarySource},
    util::timestamp,
};

const STATE_DIR_NAME: &str = "state";
const SUMMARY_STATE_FILE_NAME: &str = "summaries.json";

#[derive(Debug, Clone)]
pub(super) struct SummaryStateStore {
    path: PathBuf,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct SummaryState {
    #[serde(default)]
    pub(super) sessions: BTreeMap<String, SessionState>,
    #[serde(default)]
    pub(super) jobs: Vec<SummaryJob>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct SessionState {
    #[serde(default)]
    pub active_leaf_id: Option<String>,
    #[serde(default)]
    pub projected_entry_hash: String,
    #[serde(default)]
    pub high_water_entry_ids: Vec<String>,
    #[serde(default)]
    pub inherited_entry_ids: Vec<String>,
    #[serde(default)]
    pub inflight_entry_ids: Vec<String>,
    #[serde(default)]
    pub last_attempted_at: Option<String>,
    #[serde(default)]
    pub last_completed_at: Option<String>,
    #[serde(default)]
    pub failure_count: u32,
    #[serde(default = "idle_state")]
    pub pending_state: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct SummaryJob {
    pub id: String,
    pub session_id: String,
    #[serde(default)]
    pub project: Option<ProjectState>,
    pub trusted_project: bool,
    #[serde(default)]
    pub active_leaf_id: Option<String>,
    pub projected_entry_hash: String,
    pub request_id: String,
    #[serde(default)]
    pub high_water_entry_ids: Vec<String>,
    pub source: SummarySource,
    pub status: String,
    pub attempts: u32,
    pub coalesced: bool,
    #[serde(default)]
    pub error_summary: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ProjectState {
    pub project_id: String,
    pub label: String,
    pub root: PathBuf,
}

impl From<&ProjectIdentity> for ProjectState {
    fn from(project: &ProjectIdentity) -> Self {
        Self {
            project_id: project.project_id.clone(),
            label: project.label.clone(),
            root: project.root.clone(),
        }
    }
}

impl From<ProjectState> for ProjectIdentity {
    fn from(project: ProjectState) -> Self {
        Self {
            project_id: project.project_id,
            label: project.label,
            root: project.root,
        }
    }
}

impl SummaryStateStore {
    pub(super) fn new(memory_root: &Path) -> Self {
        Self {
            path: memory_root
                .join(STATE_DIR_NAME)
                .join(SUMMARY_STATE_FILE_NAME),
        }
    }

    pub(super) fn load(&self) -> Result<SummaryState> {
        match fs::read_to_string(&self.path) {
            Ok(content) if content.trim().is_empty() => Ok(SummaryState::default()),
            Ok(content) => Ok(serde_json::from_str(&content)?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(SummaryState::default())
            }
            Err(error) => Err(error.into()),
        }
    }

    pub(super) fn save(&self, state: &SummaryState) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temp = self
            .path
            .with_extension(format!("tmp-{}", uuid::Uuid::new_v4()));
        fs::write(&temp, serde_json::to_vec_pretty(state)?)?;
        fs::rename(temp, &self.path)?;
        Ok(())
    }
}

impl SummaryState {
    pub(super) fn recover_stale_running(&mut self) {
        let cutoff = chrono::Utc::now()
            - chrono::Duration::from_std(STALE_RUNNING_SUMMARY)
                .unwrap_or_else(|_| chrono::Duration::minutes(10));
        for job in &mut self.jobs {
            if job.status != "running" {
                continue;
            }
            let updated_at = chrono::DateTime::parse_from_rfc3339(&job.updated_at)
                .map(|time| time.with_timezone(&chrono::Utc));
            if updated_at.is_ok_and(|updated_at| updated_at >= cutoff) {
                continue;
            }
            job.status = "pending".to_string();
            job.coalesced = true;
            job.error_summary = Some("recovered stale running job".to_string());
            job.updated_at = timestamp();
        }
    }

    pub(super) fn known_entry_ids(&self, session_id: &str) -> HashSet<String> {
        let Some(session) = self.sessions.get(session_id) else {
            return HashSet::new();
        };
        session
            .high_water_entry_ids
            .iter()
            .chain(session.inherited_entry_ids.iter())
            .chain(session.inflight_entry_ids.iter())
            .cloned()
            .collect()
    }

    pub(super) fn pending_jobs(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| matches!(job.status.as_str(), "pending" | "running"))
            .count()
    }

    pub(super) fn has_pending_job(&self, session_id: &str) -> bool {
        self.jobs
            .iter()
            .any(|job| job.session_id == session_id && job.status == "pending")
    }

    pub(super) fn upsert_session(
        &mut self,
        session_id: &str,
        active_leaf_id: Option<String>,
        projected_entry_hash: String,
        pending_state: &str,
    ) {
        let session = self.sessions.entry(session_id.to_string()).or_default();
        session.active_leaf_id = active_leaf_id;
        session.projected_entry_hash = projected_entry_hash;
        session.pending_state = pending_state.to_string();
    }

    pub(super) fn merge_completed_entry_ids(
        &self,
        session_id: &str,
        completed_entry_ids: &[String],
    ) -> Vec<String> {
        let mut merged = self
            .sessions
            .get(session_id)
            .map(|session| session.high_water_entry_ids.clone())
            .unwrap_or_default();
        let mut seen = merged.iter().cloned().collect::<HashSet<_>>();
        for id in completed_entry_ids {
            if seen.insert(id.clone()) {
                merged.push(id.clone());
            }
        }
        merged
    }
}

impl SummaryJob {
    pub(super) fn pending_job(&self) -> PendingSummaryJob {
        PendingSummaryJob {
            job_id: self.id.clone(),
            session_id: self.session_id.clone(),
            project: self.project.clone().map(Into::into),
            trusted_project: self.trusted_project,
            active_leaf_id: self.active_leaf_id.clone(),
            projected_entry_hash: self.projected_entry_hash.clone(),
            high_water_entry_ids: self.high_water_entry_ids.clone(),
            request_id: self.request_id.clone(),
            source: self.source,
        }
    }
}

fn idle_state() -> String {
    "idle".to_string()
}
