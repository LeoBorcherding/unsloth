//! Session-scoped file context tracking.

use notify::event::{AccessKind, AccessMode};
use notify::{EventKind, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

/// A persisted observation about one file in session context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileContextRecord {
    pub path: PathBuf,
    pub content_fingerprint: String,
    pub source: FileContextSource,
    pub observed_at: String,
    pub requires_reread: bool,
}

/// Source of a file-context observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileContextSource {
    ReadTool,
    MimirEdited,
    UserEdited,
    FileMentioned,
}

/// Tracks session file context and lazy filesystem watchers.
#[derive(Clone, Default)]
pub struct FileContextStore {
    inner: Arc<FileContextStoreInner>,
}

#[derive(Default)]
struct FileContextStoreInner {
    contexts: dashmap::DashMap<String, FileContextRecord>,
    keys_by_path: dashmap::DashMap<PathBuf, HashSet<String>>,
    pending: parking_lot::Mutex<HashMap<String, Vec<FileContextRecord>>>,
    mimir_writes: parking_lot::Mutex<HashMap<String, usize>>,
    watchers: parking_lot::Mutex<HashMap<PathBuf, notify::RecommendedWatcher>>,
}

/// Guard that marks one session file write as Mimir-owned for watcher events.
pub struct MimirFileWriteGuard {
    inner: Arc<FileContextStoreInner>,
    key: String,
}

impl FileContextStore {
    /// Marks an in-flight Mimir write so watcher events do not stale the editing session.
    #[must_use]
    pub fn begin_mimir_write(&self, session_id: &str, path: &Path) -> MimirFileWriteGuard {
        let path = canonical_runtime_path(path);
        let key = file_context_key(session_id, &path);
        *self
            .inner
            .mimir_writes
            .lock()
            .entry(key.clone())
            .or_default() += 1;
        MimirFileWriteGuard {
            inner: Arc::clone(&self.inner),
            key,
        }
    }

    /// Records visible or newly written file content.
    pub fn record_content(
        &self,
        session_id: &str,
        path: &Path,
        content: &str,
        source: FileContextSource,
    ) {
        self.record_fingerprint(
            session_id,
            path,
            sha256_hex(content.as_bytes()),
            source,
            false,
        );
    }

    /// Records an already-computed file fingerprint.
    pub fn record_fingerprint(
        &self,
        session_id: &str,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
        requires_reread: bool,
    ) {
        if session_id.trim().is_empty() || content_fingerprint.trim().is_empty() {
            return;
        }
        let path = canonical_runtime_path(path);
        let record = FileContextRecord {
            path,
            content_fingerprint,
            source,
            observed_at: timestamp(),
            requires_reread,
        };
        self.record_for_session(session_id, record, true);
    }

    /// Replaces restored file context for one session without marking it pending.
    pub fn restore_session(
        &self,
        session_id: &str,
        records: impl IntoIterator<Item = FileContextRecord>,
    ) {
        let prefix = file_context_session_prefix(session_id);
        let keys = self
            .inner
            .contexts
            .iter()
            .filter(|entry| entry.key().starts_with(&prefix))
            .map(|entry| entry.key().clone())
            .collect::<Vec<_>>();
        for key in keys {
            if let Some((_, record)) = self.inner.contexts.remove(&key) {
                self.inner.remove_path_index(&record.path, &key);
            }
        }
        self.inner.pending.lock().remove(session_id);

        for mut record in records {
            record.path = canonical_runtime_path(&record.path);
            self.record_for_session(session_id, record, false);
        }
    }

    /// Marks any tracked files whose current content differs from stored state.
    pub fn refresh_stale_files(&self, session_id: &str) {
        let prefix = file_context_session_prefix(session_id);
        let keys = self
            .inner
            .contexts
            .iter()
            .filter(|entry| entry.key().starts_with(&prefix))
            .map(|entry| entry.key().clone())
            .collect::<Vec<_>>();
        for key in keys {
            self.inner.mark_stale_if_changed(&key);
        }
    }

    /// Returns files that must be reread before further edits.
    #[must_use]
    pub fn stale_paths(&self, session_id: &str) -> Vec<PathBuf> {
        self.refresh_stale_files(session_id);
        let prefix = file_context_session_prefix(session_id);
        let mut paths = self
            .inner
            .contexts
            .iter()
            .filter(|entry| entry.key().starts_with(&prefix))
            .filter(|entry| entry.value().requires_reread)
            .map(|entry| entry.value().path.clone())
            .collect::<Vec<_>>();
        paths.sort();
        paths.dedup();
        paths
    }

    /// Returns the latest tracked context for compaction snapshots.
    #[must_use]
    pub fn snapshot(&self, session_id: &str) -> Vec<FileContextRecord> {
        let prefix = file_context_session_prefix(session_id);
        let mut records = self
            .inner
            .contexts
            .iter()
            .filter(|entry| entry.key().starts_with(&prefix))
            .map(|entry| entry.value().clone())
            .collect::<Vec<_>>();
        records.sort_by(|left, right| left.path.cmp(&right.path));
        records
    }

    /// Drains records that should be appended to ordered session storage.
    #[must_use]
    pub fn drain_pending(&self, session_id: &str) -> Vec<FileContextRecord> {
        self.inner
            .pending
            .lock()
            .remove(session_id)
            .unwrap_or_default()
    }

    /// Requeues records that were drained but not persisted.
    pub fn requeue_pending_front(&self, session_id: &str, mut records: Vec<FileContextRecord>) {
        if records.is_empty() {
            return;
        }
        let mut pending = self.inner.pending.lock();
        if let Some(existing) = pending.remove(session_id) {
            records.extend(existing);
        }
        pending.insert(session_id.to_string(), records);
    }

    fn record_for_session(&self, session_id: &str, record: FileContextRecord, pending: bool) {
        let key = file_context_key(session_id, &record.path);
        if pending
            && self
                .inner
                .contexts
                .get(&key)
                .is_some_and(|current| same_observation(current.value(), &record))
        {
            return;
        }

        if pending {
            self.inner
                .pending
                .lock()
                .entry(session_id.to_string())
                .or_default()
                .push(record.clone());
        }
        self.inner.ensure_watching(&record.path);
        self.inner
            .keys_by_path
            .entry(record.path.clone())
            .or_default()
            .insert(key.clone());
        self.inner.contexts.insert(key, record);
    }
}

impl FileContextStoreInner {
    fn ensure_watching(self: &Arc<Self>, path: &Path) {
        let Some(parent) = path.parent().map(Path::to_path_buf) else {
            return;
        };
        let mut watchers = self.watchers.lock();
        if watchers.contains_key(&parent) {
            return;
        }

        let weak = Arc::downgrade(self);
        let mut watcher =
            match notify::recommended_watcher(move |result: notify::Result<notify::Event>| {
                if let Some(inner) = Weak::upgrade(&weak) {
                    inner.handle_notify_result(result);
                }
            }) {
                Ok(watcher) => watcher,
                Err(error) => {
                    tracing::warn!(
                        file.directory = %parent.display(),
                        error.message = %error,
                        "failed to create file context watcher"
                    );
                    return;
                }
            };
        if let Err(error) = watcher.watch(&parent, RecursiveMode::NonRecursive) {
            tracing::warn!(
                file.directory = %parent.display(),
                error.message = %error,
                "failed to watch file context directory"
            );
            return;
        }
        watchers.insert(parent, watcher);
    }

    fn handle_notify_result(&self, result: notify::Result<notify::Event>) {
        match result {
            Ok(event) if is_file_context_change(event.kind) => self.handle_event(&event),
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(
                    error.message = %error,
                    "file context watcher event failed"
                );
            }
        }
    }

    fn handle_event(&self, event: &notify::Event) {
        let keys = event
            .paths
            .iter()
            .flat_map(|path| self.keys_for_event_path(path))
            .collect::<HashSet<_>>();
        for key in keys {
            self.mark_stale_if_changed(&key);
        }
    }

    fn keys_for_event_path(&self, path: &Path) -> Vec<String> {
        let path = canonical_runtime_path(path);
        self.keys_by_path
            .get(&path)
            .map(|keys| keys.iter().cloned().collect())
            .unwrap_or_default()
    }

    fn remove_path_index(&self, path: &Path, key: &str) {
        let remove_path = if let Some(mut keys) = self.keys_by_path.get_mut(path) {
            keys.remove(key);
            keys.is_empty()
        } else {
            false
        };
        if remove_path {
            self.keys_by_path.remove(path);
        }
    }

    fn mark_stale_if_changed(&self, key: &str) {
        let Some(mut tracked) = self.contexts.get_mut(key) else {
            return;
        };
        if tracked.requires_reread {
            return;
        }
        if self.mimir_writes.lock().contains_key(key) {
            return;
        }

        let current_fingerprint = match std::fs::read(&tracked.path) {
            Ok(current) => sha256_hex(&current),
            Err(_) => unreadable_fingerprint(&tracked.path),
        };
        if current_fingerprint == tracked.content_fingerprint {
            return;
        }

        tracked.content_fingerprint = current_fingerprint;
        tracked.source = FileContextSource::UserEdited;
        tracked.observed_at = timestamp();
        tracked.requires_reread = true;
        let record = tracked.clone();
        let Some(session_id) = session_id_from_key(key) else {
            return;
        };
        self.pending
            .lock()
            .entry(session_id)
            .or_default()
            .push(record);
    }
}

impl Drop for MimirFileWriteGuard {
    fn drop(&mut self) {
        let mut writes = self.inner.mimir_writes.lock();
        if let Some(count) = writes.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                writes.remove(&self.key);
            }
        }
    }
}

fn canonical_runtime_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn file_context_session_prefix(session_id: &str) -> String {
    format!("{session_id}\0")
}

fn file_context_key(session_id: &str, path: &Path) -> String {
    format!(
        "{}{}",
        file_context_session_prefix(session_id),
        path.to_string_lossy().replace('\\', "/")
    )
}

fn session_id_from_key(key: &str) -> Option<String> {
    key.split_once('\0')
        .map(|(session_id, _)| session_id.to_string())
}

fn same_observation(left: &FileContextRecord, right: &FileContextRecord) -> bool {
    left.path == right.path
        && left.content_fingerprint == right.content_fingerprint
        && left.source == right.source
        && left.requires_reread == right.requires_reread
}

/// Returns a deterministic lowercase SHA-256 hex digest.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut text = String::with_capacity(64);
    for byte in digest {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn unreadable_fingerprint(path: &Path) -> String {
    sha256_hex(format!("unreadable:{}", path.display()).as_bytes())
}

fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn is_file_context_change(kind: EventKind) -> bool {
    matches!(
        kind,
        EventKind::Any
            | EventKind::Other
            | EventKind::Create(_)
            | EventKind::Modify(_)
            | EventKind::Remove(_)
            | EventKind::Access(AccessKind::Close(AccessMode::Write))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn records_latest_context_by_session_and_path() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("a.txt");
        std::fs::write(&file, "one").expect("fixture should be written");
        let store = FileContextStore::default();

        store.record_content("s1", &file, "one", FileContextSource::ReadTool);
        store.record_content("s1", &file, "two", FileContextSource::MimirEdited);

        let snapshot = store.snapshot("s1");
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0].source, FileContextSource::MimirEdited);
        assert_eq!(store.drain_pending("s1").len(), 2);
    }

    #[test]
    fn repeated_identical_context_is_not_pending_again() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("a.txt");
        std::fs::write(&file, "one").expect("fixture should be written");
        let store = FileContextStore::default();

        store.record_content("s1", &file, "one", FileContextSource::ReadTool);
        store.record_content("s1", &file, "one", FileContextSource::ReadTool);

        assert_eq!(store.drain_pending("s1").len(), 1);

        store.record_content("s1", &file, "one", FileContextSource::ReadTool);

        assert!(store.drain_pending("s1").is_empty());
    }

    #[test]
    fn refresh_marks_external_edit_stale_and_mimir_edit_clears_it() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("a.txt");
        std::fs::write(&file, "one").expect("fixture should be written");
        let store = FileContextStore::default();

        store.record_content("s1", &file, "one", FileContextSource::ReadTool);
        let _ = store.drain_pending("s1");
        std::fs::write(&file, "two").expect("external edit should be written");
        store.refresh_stale_files("s1");

        let stale = store.snapshot("s1");
        assert_eq!(stale.len(), 1);
        assert!(stale[0].requires_reread);
        assert_eq!(stale[0].source, FileContextSource::UserEdited);

        store.record_content("s1", &file, "two", FileContextSource::MimirEdited);

        assert!(store.stale_paths("s1").is_empty());
        let cleared = store.snapshot("s1");
        assert_eq!(cleared[0].source, FileContextSource::MimirEdited);
        assert!(!cleared[0].requires_reread);
    }

    #[test]
    fn mimir_write_suppression_is_session_scoped() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("a.txt");
        std::fs::write(&file, "one").expect("fixture should be written");
        let store = FileContextStore::default();

        store.record_content("s1", &file, "one", FileContextSource::ReadTool);
        store.record_content("s2", &file, "one", FileContextSource::ReadTool);
        let _ = store.drain_pending("s1");
        let _ = store.drain_pending("s2");

        let mimir_write = store.begin_mimir_write("s1", &file);
        std::fs::write(&file, "two").expect("mimir edit should be written");
        store.refresh_stale_files("s1");
        store.refresh_stale_files("s2");

        assert!(!store.snapshot("s1")[0].requires_reread);
        assert!(store.snapshot("s2")[0].requires_reread);
        store.record_content("s1", &file, "two", FileContextSource::MimirEdited);
        drop(mimir_write);

        assert!(store.stale_paths("s1").is_empty());
        assert_eq!(
            store.snapshot("s2")[0].source,
            FileContextSource::UserEdited
        );
    }

    #[test]
    fn requeue_pending_records_preserves_order_before_new_records() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let first = temp.path().join("first.txt");
        let second = temp.path().join("second.txt");
        std::fs::write(&first, "one").expect("first fixture should be written");
        std::fs::write(&second, "two").expect("second fixture should be written");
        let store = FileContextStore::default();

        store.record_content("s1", &first, "one", FileContextSource::ReadTool);
        let drained = store.drain_pending("s1");
        store.record_content("s1", &second, "two", FileContextSource::FileMentioned);
        store.requeue_pending_front("s1", drained);

        let pending = store.drain_pending("s1");
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0].path, first);
        assert_eq!(pending[1].path, second);
    }

    #[test]
    fn watcher_marks_external_edit_stale() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("a.txt");
        std::fs::write(&file, "one").expect("fixture should be written");
        let store = FileContextStore::default();

        store.record_content("s1", &file, "one", FileContextSource::ReadTool);
        let _ = store.drain_pending("s1");
        std::fs::write(&file, "two").expect("external edit should be written");

        let deadline = Instant::now() + Duration::from_secs(2);

        // Keep the test deterministic on filesystems that coalesce or drop notify events.
        loop {
            store.refresh_stale_files("s1");
            let snapshot = store.snapshot("s1");
            if snapshot
                .first()
                .is_some_and(|record| record.requires_reread)
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "watcher did not mark tracked file stale"
            );
            thread::sleep(Duration::from_millis(25));
        }

        let pending = store.drain_pending("s1");
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].source, FileContextSource::UserEdited);
        assert!(pending[0].requires_reread);
    }
}
