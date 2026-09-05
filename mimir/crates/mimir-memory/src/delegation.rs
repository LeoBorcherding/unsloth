//! Parent-scoped durable delegation attempt journal.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, Weak},
};

use mimir_types::{DelegationAttemptRecord, DelegationAttemptStatus, MimirError, Result};
use parking_lot::Mutex;

use fs2::FileExt;

const MIN_SUPERSEDED_ROWS: usize = 64;
const COMPACTION_REDUNDANCY_DIVISOR: usize = 4;

type AttemptKey = (String, u32);

type SharedJournalState = Arc<Mutex<JournalState>>;

static JOURNAL_STATES: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<JournalState>>>>> =
    OnceLock::new();

/// Durable storage for one parent session's delegation attempts.
#[derive(Debug, Clone)]
pub struct DelegationStore {
    path: PathBuf,
    state: Arc<Mutex<JournalState>>,

    #[cfg(test)]
    compaction_fault: Arc<Mutex<Option<TestCompactionFault>>>,
}

#[derive(Debug, Default)]
struct JournalState {
    loaded: bool,
    deleted: bool,
    revision: u64,
    physical_rows: usize,
    order: Vec<AttemptKey>,
    latest: HashMap<AttemptKey, DelegationAttemptRecord>,
}

struct JournalFileLock {
    file: File,
    revision: u64,
}

impl JournalFileLock {
    fn acquire(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path(path))?;
        FileExt::lock_exclusive(&file)?;
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        let revision = if contents.trim().is_empty() {
            0
        } else {
            contents.trim().parse::<u64>().map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid delegation lock revision: {error}"),
                )
            })?
        };
        Ok(Self { file, revision })
    }

    const fn revision(&self) -> u64 {
        self.revision
    }

    fn advance(&mut self) -> Result<u64> {
        let revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| io::Error::other("delegation lock revision exhausted"))?;
        self.file.set_len(0)?;
        self.file.seek(SeekFrom::Start(0))?;
        writeln!(self.file, "{revision}")?;
        self.file.flush()?;
        self.file.sync_all()?;
        self.revision = revision;
        Ok(revision)
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
enum TestCompactionFault {
    Replace,
    ParentSync,
}

impl DelegationStore {
    /// Creates a journal below a parent-scoped directory.
    ///
    /// # Errors
    ///
    /// Returns an error if `parent_session_id` is not a valid session identity.
    pub fn new(root: impl AsRef<Path>, parent_session_id: &str) -> Result<Self> {
        crate::validate_session_id(parent_session_id)?;
        let path = root.as_ref().join(format!("{parent_session_id}.jsonl"));
        Ok(Self {
            state: shared_journal_state(&path),

            #[cfg(test)]
            compaction_fault: Arc::new(Mutex::new(None)),
            path,
        })
    }

    /// Appends a monotonic complete snapshot for one immutable attempt.
    ///
    /// # Errors
    ///
    /// Returns an error if the journal cannot be locked, read, serialized, or written, or its blocking task fails.
    pub async fn append(&self, record: &DelegationAttemptRecord) -> Result<()> {
        let store = self.clone();
        let record = record.clone();
        tokio::task::spawn_blocking(move || store.append_blocking(record))
            .await
            .map_err(|error| {
                MimirError::Config(format!("Delegation journal task failed: {error}"))
            })?
    }

    /// Loads the latest monotonic snapshot for each attempt in first-seen order.
    ///
    /// # Errors
    ///
    /// Returns an error if the journal cannot be locked or synchronized from disk.
    pub fn load(&self) -> Result<Vec<DelegationAttemptRecord>> {
        let mut state = self.state.lock();
        if state.deleted {
            return Ok(Vec::new());
        }
        let mut file_lock = JournalFileLock::acquire(&self.path)?;
        self.synchronize(&mut state, file_lock.revision())?;
        if should_compact(&state)
            && let Ok(revision) = file_lock.advance()
            && self.compact(&mut state).is_ok()
        {
            state.revision = revision;
        }
        Ok(state
            .order
            .iter()
            .filter_map(|key| state.latest.get(key).cloned())
            .collect())
    }

    /// Deletes journals for one exact session id across persisted cwd roots.
    ///
    /// This also finds orphan journals whose transcript was already removed.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid session identity, filesystem failure, or failed blocking task.
    pub async fn delete_session(
        sessions_root: impl AsRef<Path>,
        parent_session_id: &str,
    ) -> Result<usize> {
        crate::validate_session_id(parent_session_id)?;
        let sessions_root = sessions_root.as_ref().to_path_buf();
        let parent_session_id = parent_session_id.to_string();
        tokio::task::spawn_blocking(move || {
            let entries = match std::fs::read_dir(sessions_root) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
                Err(error) => return Err(error.into()),
            };
            let mut deleted = 0;
            for entry in entries {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                let store = Self::new(entry.path().join("delegations"), &parent_session_id)?;
                deleted += usize::from(store.delete_blocking()?);
            }
            Ok(deleted)
        })
        .await
        .map_err(|error| {
            MimirError::Config(format!("Delegation journal discovery task failed: {error}"))
        })?
    }

    fn append_blocking(&self, record: DelegationAttemptRecord) -> Result<()> {
        let mut state = self.state.lock();
        if state.deleted {
            return Ok(());
        }
        let mut file_lock = JournalFileLock::acquire(&self.path)?;
        self.synchronize(&mut state, file_lock.revision())?;
        let key = attempt_key(&record);
        if state
            .latest
            .get(&key)
            .is_some_and(|current| !accepts_update(current.status, record.status))
        {
            return Ok(());
        }

        let revision = file_lock.advance()?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        serde_json::to_writer(&mut file, &record)?;
        file.write_all(b"\n")?;
        file.flush()?;

        state.revision = revision;
        state.physical_rows = state.physical_rows.saturating_add(1);
        if !state.latest.contains_key(&key) {
            state.order.push(key.clone());
        }
        let terminal = record.status.is_terminal();
        state.latest.insert(key, record);
        if terminal && should_compact(&state) {
            let _ = self.compact(&mut state);
        }
        Ok(())
    }

    fn delete_blocking(&self) -> Result<bool> {
        let mut state = self.state.lock();
        if state.deleted {
            return Ok(false);
        }
        let mut file_lock = JournalFileLock::acquire(&self.path)?;
        let revision = file_lock.advance()?;
        let journal_deleted = remove_file_if_present(&self.path)?;
        let temporary_deleted = remove_file_if_present(&self.compaction_path())?;
        *state = JournalState {
            loaded: true,
            deleted: true,
            revision,
            ..JournalState::default()
        };
        Ok(journal_deleted || temporary_deleted)
    }

    fn synchronize(&self, state: &mut JournalState, revision: u64) -> Result<()> {
        if state.deleted || state.loaded && state.revision == revision {
            return Ok(());
        }
        let mut loaded = JournalState {
            loaded: true,
            revision,
            ..JournalState::default()
        };
        let contents = match std::fs::read_to_string(&self.path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                *state = loaded;
                return Ok(());
            }
            Err(error) => return Err(error.into()),
        };
        for line in contents.lines().filter(|line| !line.trim().is_empty()) {
            loaded.physical_rows = loaded.physical_rows.saturating_add(1);
            let record = serde_json::from_str::<DelegationAttemptRecord>(line)?;
            let key = attempt_key(&record);
            if !loaded.latest.contains_key(&key) {
                loaded.order.push(key.clone());
            }
            if loaded
                .latest
                .get(&key)
                .is_none_or(|current| accepts_update(current.status, record.status))
            {
                loaded.latest.insert(key, record);
            }
        }
        *state = loaded;
        Ok(())
    }

    fn compact(&self, state: &mut JournalState) -> Result<()> {
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let temp_path = self.compaction_path();
        match std::fs::remove_file(&temp_path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }

        let commit = (|| -> Result<()> {
            let mut temp = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)?;
            for key in &state.order {
                if let Some(record) = state.latest.get(key) {
                    serde_json::to_writer(&mut temp, record)?;
                    temp.write_all(b"\n")?;
                }
            }
            temp.flush()?;
            temp.sync_all()?;
            #[cfg(test)]
            self.fail_compaction_if_requested(TestCompactionFault::Replace)?;
            crate::atomic_file::replace(&temp_path, &self.path)?;
            #[cfg(test)]
            self.fail_compaction_if_requested(TestCompactionFault::ParentSync)?;
            crate::atomic_file::sync_parent(parent)?;
            state.physical_rows = state.latest.len();
            Ok(())
        })();
        if commit.is_err() {
            let _ = std::fs::remove_file(temp_path);
        }
        commit
    }

    fn compaction_path(&self) -> PathBuf {
        let file_name = self
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("delegation.jsonl");
        self.path
            .with_file_name(format!(".{file_name}.compact.tmp"))
    }

    #[cfg(test)]
    fn fail_compaction_if_requested(&self, fault: TestCompactionFault) -> Result<()> {
        let mut requested = self.compaction_fault.lock();
        if requested.is_some_and(|requested| {
            std::mem::discriminant(&requested) == std::mem::discriminant(&fault)
        }) {
            *requested = None;
            return Err(io::Error::other(format!("injected {fault:?} compaction failure")).into());
        }
        Ok(())
    }

    #[cfg(test)]
    fn inject_compaction_fault(&self, fault: TestCompactionFault) {
        *self.compaction_fault.lock() = Some(fault);
    }
}

fn lock_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("delegation.jsonl");
    path.with_file_name(format!(".{file_name}.lock"))
}

fn shared_journal_state(path: &Path) -> SharedJournalState {
    let registry = JOURNAL_STATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry.lock();
    registry.retain(|_, state| state.strong_count() > 0);
    if let Some(state) = registry.get(path).and_then(Weak::upgrade) {
        return state;
    }
    let state = Arc::new(Mutex::new(JournalState::default()));
    registry.insert(path.to_path_buf(), Arc::downgrade(&state));
    state
}

fn remove_file_if_present(path: &Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn attempt_key(record: &DelegationAttemptRecord) -> AttemptKey {
    (record.assignment_id.clone(), record.attempt)
}

fn accepts_update(current: DelegationAttemptStatus, incoming: DelegationAttemptStatus) -> bool {
    !current.is_terminal() && status_rank(incoming) >= status_rank(current)
}

const fn status_rank(status: DelegationAttemptStatus) -> u8 {
    match status {
        DelegationAttemptStatus::Queued => 0,
        DelegationAttemptStatus::Running => 1,
        DelegationAttemptStatus::Completed
        | DelegationAttemptStatus::Failed
        | DelegationAttemptStatus::Deadline
        | DelegationAttemptStatus::Stopped
        | DelegationAttemptStatus::Interrupted => 2,
    }
}

fn should_compact(state: &JournalState) -> bool {
    let redundant = state.physical_rows.saturating_sub(state.latest.len());
    redundant >= MIN_SUPERSEDED_ROWS
        && redundant.saturating_mul(COMPACTION_REDUNDANCY_DIVISOR) >= state.physical_rows
}

#[cfg(test)]
mod tests {
    use mimir_types::{DelegationAttemptRef, DelegationOperationKind, SubagentBrief, Usage};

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

    fn record_for(
        assignment_id: &str,
        attempt: u32,
        status: DelegationAttemptStatus,
    ) -> DelegationAttemptRecord {
        let mut record = record(status);
        record.assignment_id = assignment_id.to_string();
        record.attempt = attempt;
        record.worker_id = format!("agent-{assignment_id}-{attempt}");
        record
    }

    fn physical_rows(store: &DelegationStore) -> usize {
        std::fs::read_to_string(&store.path)
            .unwrap_or_default()
            .lines()
            .filter(|line| !line.trim().is_empty())
            .count()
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
        assert!(store.path.starts_with(temp.path()));
    }

    #[tokio::test]
    async fn terminal_attempts_reject_stale_and_concurrent_nonterminal_updates() {
        let temp = tempfile::tempdir().unwrap();
        let store = DelegationStore::new(temp.path(), "parent-a").unwrap();
        store
            .append(&record(DelegationAttemptStatus::Queued))
            .await
            .unwrap();

        let terminal = record(DelegationAttemptStatus::Completed);
        let stale = record(DelegationAttemptStatus::Queued);
        let (terminal_result, stale_result) =
            tokio::join!(store.append(&terminal), store.append(&stale),);
        terminal_result.unwrap();
        stale_result.unwrap();
        store.append(&stale).await.unwrap();

        let restarted = DelegationStore::new(temp.path(), "parent-a").unwrap();
        let loaded = restarted.load().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].status, DelegationAttemptStatus::Completed);
        assert!(physical_rows(&restarted) <= 3);
    }

    #[tokio::test]
    async fn compaction_waits_for_both_thresholds_then_preserves_order_and_future_appends() {
        let temp = tempfile::tempdir().unwrap();
        let below = DelegationStore::new(temp.path(), "below").unwrap();
        below
            .append(&record_for("a", 1, DelegationAttemptStatus::Queued))
            .await
            .unwrap();
        for _ in 0..62 {
            below
                .append(&record_for("a", 1, DelegationAttemptStatus::Running))
                .await
                .unwrap();
        }
        below
            .append(&record_for("a", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        assert_eq!(
            physical_rows(&below),
            64,
            "63 redundant rows stay below threshold"
        );

        let store = DelegationStore::new(temp.path(), "compact").unwrap();
        store
            .append(&record_for("a", 1, DelegationAttemptStatus::Queued))
            .await
            .unwrap();
        store
            .append(&record_for("b", 1, DelegationAttemptStatus::Queued))
            .await
            .unwrap();
        for _ in 0..64 {
            store
                .append(&record_for("a", 1, DelegationAttemptStatus::Running))
                .await
                .unwrap();
        }
        store
            .append(&record_for("a", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        assert_eq!(physical_rows(&store), 2);

        store
            .append(&record_for("c", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        let restarted = DelegationStore::new(temp.path(), "compact").unwrap();
        let loaded = restarted.load().unwrap();
        assert_eq!(
            loaded
                .iter()
                .map(|record| record.assignment_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b", "c"]
        );
        assert_eq!(physical_rows(&restarted), 3);
    }

    #[tokio::test]
    async fn failed_compaction_keeps_the_journal_readable_and_retries_later() {
        let temp = tempfile::tempdir().unwrap();
        let store = DelegationStore::new(temp.path(), "parent-a").unwrap();
        store
            .append(&record_for("a", 1, DelegationAttemptStatus::Queued))
            .await
            .unwrap();
        for _ in 0..64 {
            store
                .append(&record_for("a", 1, DelegationAttemptStatus::Running))
                .await
                .unwrap();
        }
        std::fs::create_dir(store.compaction_path()).unwrap();
        store
            .append(&record_for("a", 1, DelegationAttemptStatus::Completed))
            .await
            .expect("successful terminal append must ignore compaction failure");

        let restarted = DelegationStore::new(temp.path(), "parent-a").unwrap();
        assert_eq!(
            restarted.load().unwrap()[0].status,
            DelegationAttemptStatus::Completed
        );
        assert!(physical_rows(&restarted) > 1);

        std::fs::remove_dir(store.compaction_path()).unwrap();
        restarted
            .append(&record_for("b", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        assert_eq!(physical_rows(&restarted), 2);
    }

    #[tokio::test]
    async fn replacement_and_parent_sync_failures_remain_readable_and_retryable() {
        for fault in [
            TestCompactionFault::Replace,
            TestCompactionFault::ParentSync,
        ] {
            let temp = tempfile::tempdir().unwrap();
            let store = DelegationStore::new(temp.path(), "faulted").unwrap();
            store
                .append(&record_for("a", 1, DelegationAttemptStatus::Queued))
                .await
                .unwrap();
            for _ in 0..64 {
                store
                    .append(&record_for("a", 1, DelegationAttemptStatus::Running))
                    .await
                    .unwrap();
            }
            store.inject_compaction_fault(fault);
            store
                .append(&record_for("a", 1, DelegationAttemptStatus::Completed))
                .await
                .expect("terminal append remains successful when compaction fails");

            assert_eq!(
                DelegationStore::new(temp.path(), "faulted")
                    .unwrap()
                    .load()
                    .unwrap()[0]
                    .status,
                DelegationAttemptStatus::Completed
            );
            store
                .append(&record_for("b", 1, DelegationAttemptStatus::Completed))
                .await
                .unwrap();
            assert_eq!(physical_rows(&store), 2);
        }
    }

    #[tokio::test]
    async fn load_compacts_superseded_rows_and_exact_deletion_preserves_siblings() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("cwd-a").join("delegations");
        std::fs::create_dir_all(&root).unwrap();
        let store = DelegationStore::new(&root, "parent-a").unwrap();
        let mut journal = Vec::new();
        for _ in 0..65 {
            serde_json::to_writer(
                &mut journal,
                &record_for("a", 1, DelegationAttemptStatus::Running),
            )
            .unwrap();
            journal.push(b'\n');
        }
        std::fs::write(&store.path, journal).unwrap();
        assert_eq!(store.load().unwrap().len(), 1);
        assert_eq!(physical_rows(&store), 1);

        let sibling = DelegationStore::new(&root, "parent-b").unwrap();
        sibling
            .append(&record_for("b", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        assert!(store.delete_blocking().unwrap());
        assert!(!store.delete_blocking().unwrap());
        assert!(sibling.path.exists());

        drop(store);

        let orphan = DelegationStore::new(&root, "parent-a").unwrap();
        orphan
            .append(&record_for("a", 2, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        assert_eq!(
            DelegationStore::delete_session(temp.path(), "parent-a")
                .await
                .unwrap(),
            1
        );
        assert!(!orphan.path.exists());
        assert!(sibling.path.exists());
        assert_eq!(
            DelegationStore::delete_session(temp.path(), "parent-a")
                .await
                .unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn independently_cached_stores_refresh_under_the_file_lock() {
        let temp = tempfile::tempdir().unwrap();
        let first = DelegationStore::new(temp.path(), "parent-a").unwrap();
        let mut second = DelegationStore::new(temp.path(), "parent-a").unwrap();
        second.state = Arc::new(Mutex::new(JournalState::default()));

        assert!(first.load().unwrap().is_empty());
        second
            .append(&record_for("a", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        first
            .append(&record_for("b", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();

        assert_eq!(
            first
                .load()
                .unwrap()
                .iter()
                .map(|record| record.assignment_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b"]
        );
    }

    #[tokio::test]
    async fn stores_for_one_path_share_ordering_and_deletion_fences_late_appends() {
        let temp = tempfile::tempdir().unwrap();
        let first = DelegationStore::new(temp.path(), "parent-a").unwrap();
        let second = DelegationStore::new(temp.path(), "parent-a").unwrap();

        first
            .append(&record(DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        second
            .append(&record(DelegationAttemptStatus::Queued))
            .await
            .unwrap();
        assert_eq!(
            second.load().unwrap()[0].status,
            DelegationAttemptStatus::Completed
        );

        std::fs::write(first.compaction_path(), b"private residue").unwrap();
        assert!(first.delete_blocking().unwrap());
        second
            .append(&record_for("late", 1, DelegationAttemptStatus::Completed))
            .await
            .unwrap();
        assert!(!first.path.exists());
        assert!(!first.compaction_path().exists());
        assert!(second.load().unwrap().is_empty());
    }
}
