//! Parent-scoped durable delegation attempt journal.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei_types::{CerseiError, DelegationAttemptRecord, Result};
use tokio::{fs::OpenOptions, io::AsyncWriteExt, sync::Mutex};

/// Append-only storage for one parent session's delegation attempts.
#[derive(Debug, Clone)]
pub struct DelegationStore {
    path: PathBuf,
    write_lock: Arc<Mutex<()>>,
}

impl DelegationStore {
    /// Creates a journal below a parent-scoped directory.
    pub fn new(root: impl AsRef<Path>, parent_session_id: &str) -> Result<Self> {
        if parent_session_id.is_empty()
            || parent_session_id.contains(['/', '\\'])
            || parent_session_id == "."
            || parent_session_id == ".."
        {
            return Err(CerseiError::Config(
                "delegation parent session id must be a safe non-empty filename".to_string(),
            ));
        }
        Ok(Self {
            path: root.as_ref().join(format!("{parent_session_id}.jsonl")),
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    /// Appends the latest complete snapshot for one immutable attempt.
    pub async fn append(&self, record: &DelegationAttemptRecord) -> Result<()> {
        let _guard = self.write_lock.lock().await;
        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .await?;
        let mut encoded = serde_json::to_vec(record)?;
        encoded.push(b'\n');
        file.write_all(&encoded).await?;
        file.flush().await?;
        Ok(())
    }

    /// Loads the latest snapshot for each attempt in first-seen assignment order.
    pub fn load(&self) -> Result<Vec<DelegationAttemptRecord>> {
        let contents = match std::fs::read_to_string(&self.path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut order = Vec::<(String, u32)>::new();
        let mut latest = HashMap::<(String, u32), DelegationAttemptRecord>::new();
        for line in contents.lines().filter(|line| !line.trim().is_empty()) {
            let record = serde_json::from_str::<DelegationAttemptRecord>(line)?;
            let key = (record.assignment_id.clone(), record.attempt);
            if !latest.contains_key(&key) {
                order.push(key.clone());
            }
            latest.insert(key, record);
        }
        Ok(order
            .into_iter()
            .filter_map(|key| latest.remove(&key))
            .collect())
    }

    /// Returns the journal path for diagnostics and focused tests.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use cersei_types::{
        DelegationAttemptRef, DelegationAttemptStatus, DelegationOperationKind, SubagentBrief,
        Usage,
    };

    use super::*;

    fn record(status: DelegationAttemptStatus) -> DelegationAttemptRecord {
        DelegationAttemptRecord {
            assignment_id: "assignment-a".to_string(),
            attempt: 1,
            worker_id: "agent-a".to_string(),
            agent: "general-purpose".to_string(),
            description: "Implement parser fix".to_string(),
            brief: SubagentBrief {
                objective: "Implement parser fix".to_string(),
                scope: None,
                known_findings: Vec::new(),
                constraints: Vec::new(),
                acceptance_criteria: Vec::new(),
                verification: Vec::new(),
            },
            operation: DelegationOperationKind::Launch,
            predecessor: Some(DelegationAttemptRef {
                worker_id: "agent-predecessor".to_string(),
                attempt: 3,
            }),
            step: None,
            reviews: Some(DelegationAttemptRef {
                worker_id: "agent-reviewed".to_string(),
                attempt: 4,
            }),
            depends_on: vec![DelegationAttemptRef {
                worker_id: "agent-dependency".to_string(),
                attempt: 5,
            }],
            status,
            report: None,

            result: None,
            changed_files: Vec::new(),
            usage: Usage::default(),
            error: None,
        }
    }

    #[tokio::test]
    async fn journal_reduces_attempt_updates_and_interrupts_active_records_explicitly() {
        let temp = tempfile::tempdir().unwrap();
        let store = DelegationStore::new(temp.path(), "parent-a").unwrap();
        store
            .append(&record(DelegationAttemptStatus::Queued))
            .await
            .unwrap();
        store
            .append(&record(DelegationAttemptStatus::Running))
            .await
            .unwrap();

        let loaded = store.load().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].status, DelegationAttemptStatus::Running);

        assert_eq!(loaded[0].predecessor.as_ref().unwrap().attempt, 3);
        assert_eq!(loaded[0].reviews.as_ref().unwrap().attempt, 4);
        assert_eq!(loaded[0].depends_on[0].attempt, 5);
        assert_eq!(
            loaded[0].clone().interrupt_after_restart().status,
            DelegationAttemptStatus::Interrupted
        );
        assert!(store.path().starts_with(temp.path()));
    }
}
