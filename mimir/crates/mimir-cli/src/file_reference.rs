// Mimir adapted file search under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    fmt, fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use color_eyre::eyre::{Result, eyre};
use crossbeam_channel::{Receiver, Sender, after, never, select, unbounded};
use ignore::WalkBuilder;
use nucleo::{
    Config, Injector, Matcher, Nucleo, Utf32String,
    pattern::{CaseMatching, Normalization},
};

use cersei::RunReferenceKind;

use crate::state::ReferenceToken;

const SEARCH_LIMIT: usize = 20;
const SEARCH_THREADS: usize = 2;
const TICK_TIMEOUT_MS: u64 = 10;
// ponytail: one-frame debounce; tune only if fast typing still flickers.
const QUERY_UPDATE_DELAY_MS: u64 = 40;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileReferenceMatch {
    pub(crate) score: u32,
    pub(crate) path: PathBuf,
    pub(crate) kind: RunReferenceKind,
    pub(crate) root: PathBuf,
    pub(crate) indices: Vec<u32>,
}

impl FileReferenceMatch {
    pub(crate) fn display_path(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileReferenceSnapshot {
    pub(crate) query: String,
    pub(crate) matches: Vec<FileReferenceMatch>,
    pub(crate) total_match_count: usize,
    pub(crate) scanned_file_count: usize,
    pub(crate) walk_complete: bool,
    pub(crate) directory: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FileReferencePicker {
    active_token: Option<ReferenceToken>,
    snapshot: FileReferenceSnapshot,
    selected: usize,
}

impl FileReferencePicker {
    pub(crate) const fn is_active(&self) -> bool {
        self.active_token.is_some()
    }

    pub(crate) fn open_or_update(&mut self, token: ReferenceToken) -> bool {
        let query = token.search_query.clone();
        let was_inactive = self.active_token.is_none();
        let query_changed = self
            .active_token
            .as_ref()
            .is_none_or(|previous| previous.search_query != query);
        self.active_token = Some(token);
        if query_changed {
            self.selected = 0;
            if was_inactive || self.snapshot.matches.is_empty() {
                self.snapshot = FileReferenceSnapshot {
                    query,
                    ..FileReferenceSnapshot::default()
                };
            }
        }
        query_changed
    }

    pub(crate) fn close(&mut self) {
        self.active_token = None;
        self.snapshot = FileReferenceSnapshot::default();
        self.selected = 0;
    }

    pub(crate) fn update_snapshot(&mut self, snapshot: FileReferenceSnapshot) {
        let Some(token) = self.active_token.as_ref() else {
            return;
        };
        let token_directory = is_directory_query(&token.search_query);
        let stale = if token_directory {
            !snapshot.directory || snapshot.query != token.search_query
        } else {
            snapshot.directory || !token.search_query.starts_with(&snapshot.query)
        };
        if stale {
            return;
        }
        let FileReferenceSnapshot {
            query,
            matches,
            total_match_count,
            scanned_file_count,
            walk_complete,
            directory,
        } = snapshot;
        self.selected = self.selected.min(matches.len().saturating_sub(1));
        self.snapshot = FileReferenceSnapshot {
            query,
            matches,
            total_match_count,
            scanned_file_count,
            walk_complete,
            directory,
        };
    }

    pub(crate) fn select_next(&mut self) {
        let len = self.snapshot.matches.len();
        if len > 0 {
            self.selected = (self.selected + 1) % len;
        }
    }

    pub(crate) fn select_previous(&mut self) {
        let len = self.snapshot.matches.len();
        if len > 0 {
            self.selected = if self.selected == 0 {
                len - 1
            } else {
                self.selected - 1
            };
        }
    }

    pub(crate) const fn selected_index(&self) -> usize {
        self.selected
    }

    pub(crate) fn selected_match(&self) -> Option<&FileReferenceMatch> {
        self.snapshot.matches.get(self.selected)
    }

    pub(crate) const fn active_token(&self) -> Option<&ReferenceToken> {
        self.active_token.as_ref()
    }

    pub(crate) const fn snapshot(&self) -> &FileReferenceSnapshot {
        &self.snapshot
    }
}

pub(crate) struct FileReferenceSearchSession {
    inner: Arc<SearchInner>,
    updates: Receiver<FileReferenceSnapshot>,
}

impl fmt::Debug for FileReferenceSearchSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileReferenceSearchSession")
            .finish_non_exhaustive()
    }
}

impl FileReferenceSearchSession {
    pub(crate) fn new(root: PathBuf) -> Self {
        let (work_tx, work_rx) = unbounded();
        let (updates_tx, updates) = unbounded();
        let notify_tx = work_tx.clone();
        let notify = Arc::new(move || {
            let _ = notify_tx.send(WorkSignal::NucleoNotify);
        });
        let nucleo = Nucleo::new(
            Config::DEFAULT.match_paths(),
            notify,
            Some(SEARCH_THREADS),
            1,
        );
        let injector = nucleo.injector();
        let inner = Arc::new(SearchInner {
            root,
            work_tx,
            updates_tx,
            shutdown: Arc::new(AtomicBool::new(false)),
        });

        let matcher_inner = Arc::clone(&inner);
        thread::spawn(move || matcher_worker(matcher_inner, work_rx, nucleo));

        let walker_inner = Arc::clone(&inner);
        thread::spawn(move || walker_worker(walker_inner, injector));

        Self { inner, updates }
    }

    pub(crate) fn update_query(&self, query: &str) {
        if let Some(snapshot) = directory_snapshot(&self.inner.root, query) {
            let _ = self
                .inner
                .work_tx
                .send(WorkSignal::DirectoryQuery(query.to_string()));
            let _ = self.inner.updates_tx.send(snapshot);
            return;
        }
        let _ = self
            .inner
            .work_tx
            .send(WorkSignal::QueryUpdated(query.to_string()));
    }

    pub(crate) fn drain_latest(&self) -> Option<FileReferenceSnapshot> {
        let mut latest = None;
        while let Ok(snapshot) = self.updates.try_recv() {
            latest = Some(snapshot);
        }
        latest
    }
}

impl Drop for FileReferenceSearchSession {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Relaxed);
        let _ = self.inner.work_tx.send(WorkSignal::Shutdown);
    }
}

struct SearchInner {
    root: PathBuf,
    work_tx: Sender<WorkSignal>,
    updates_tx: Sender<FileReferenceSnapshot>,
    shutdown: Arc<AtomicBool>,
}

enum WorkSignal {
    DirectoryQuery(String),
    QueryUpdated(String),
    NucleoNotify,
    WalkComplete,
    Shutdown,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "thread entrypoint owns shared search handles for the worker lifetime"
)]
fn walker_worker(inner: Arc<SearchInner>, injector: Injector<Arc<str>>) {
    let mut walk_builder = WalkBuilder::new(&inner.root);
    walk_builder
        .threads(SEARCH_THREADS)
        .hidden(false)
        .follow_links(true)
        .require_git(true);

    let walker = walk_builder.build_parallel();
    walker.run(|| {
        const CHECK_INTERVAL: usize = 1_024;
        let root = inner.root.clone();
        let injector = injector.clone();
        let shutdown = Arc::clone(&inner.shutdown);
        let mut checked = 0usize;

        Box::new(move |entry| {
            let Ok(entry) = entry else {
                return ignore::WalkState::Continue;
            };
            let path = entry.path();
            if is_hidden_directory_path(path, &root) {
                return ignore::WalkState::Skip;
            }
            if let Some(relative_path) = relative_utf8_path(path, &root)
                && let Some(full_path) = path.to_str()
            {
                injector.push(Arc::from(full_path), |_, cols| {
                    cols[0] = Utf32String::from(relative_path);
                });
            }

            checked = checked.saturating_add(1);
            if checked >= CHECK_INTERVAL {
                if shutdown.load(Ordering::Relaxed) {
                    return ignore::WalkState::Quit;
                }
                checked = 0;
            }
            ignore::WalkState::Continue
        })
    });
    let _ = inner.work_tx.send(WorkSignal::WalkComplete);
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "thread entrypoint owns channels and matcher state for the worker lifetime"
)]
fn matcher_worker(
    inner: Arc<SearchInner>,
    work_rx: Receiver<WorkSignal>,
    mut nucleo: Nucleo<Arc<str>>,
) {
    let config = Config::DEFAULT.match_paths();
    let mut indices_matcher = Matcher::new(config);
    let mut last_query = String::new();
    let mut next_notify = never();
    let mut will_notify = false;
    let mut walk_complete = false;
    let mut directory_mode = false;

    loop {
        select! {
            recv(work_rx) -> signal => {
                let Ok(signal) = signal else {
                    break;
                };
                match signal {
                    WorkSignal::DirectoryQuery(query) => {
                        last_query = query;
                        directory_mode = true;
                        will_notify = false;
                        next_notify = never();
                    }
                    WorkSignal::QueryUpdated(query) => {
                        directory_mode = false;
                        let append = query.starts_with(&last_query);
                        nucleo.pattern.reparse(
                            0,
                            &query,
                            CaseMatching::Ignore,
                            Normalization::Smart,
                            append,
                        );
                        last_query = query;
                        will_notify = true;
                        next_notify = after(Duration::from_millis(QUERY_UPDATE_DELAY_MS));
                    }
                    WorkSignal::NucleoNotify => {
                        if !directory_mode && !will_notify {
                            will_notify = true;
                            next_notify = after(Duration::from_millis(TICK_TIMEOUT_MS));
                        }
                    }
                    WorkSignal::WalkComplete => {
                        walk_complete = true;
                        if !directory_mode && !will_notify {
                            will_notify = true;
                            next_notify = after(Duration::from_millis(0));
                        }
                    }
                    WorkSignal::Shutdown => break,
                }
            }
            recv(next_notify) -> _ => {
                will_notify = false;
                if directory_mode {
                    continue;
                }
                let status = nucleo.tick(TICK_TIMEOUT_MS);
                if status.changed {
                    let snapshot = nucleo.snapshot();
                    let pattern = snapshot.pattern().column_pattern(0);
                    let limit = SEARCH_LIMIT.min(snapshot.matched_item_count() as usize);
                    let matches = snapshot
                        .matches()
                        .iter()
                        .take(limit)
                        .filter_map(|match_| {
                            let item = snapshot.get_item(match_.idx)?;
                            let full_path = Path::new(item.data.as_ref());
                            let relative_path = relative_utf8_path(full_path, &inner.root)?;
                            let mut indices = Vec::new();
                            let haystack = item.matcher_columns[0].slice(..);
                            let _ = pattern.indices(haystack, &mut indices_matcher, &mut indices);
                            indices.sort_unstable();
                            indices.dedup();
                            Some(FileReferenceMatch {
                                score: match_.score,
                                path: PathBuf::from(relative_path),
                                kind: path_kind(full_path),
                                root: inner.root.clone(),
                                indices,
                            })
                        })
                        .collect::<Vec<_>>();
                    let _ = inner.updates_tx.send(FileReferenceSnapshot {
                        query: last_query.clone(),
                        matches,
                        total_match_count: snapshot.matched_item_count() as usize,
                        scanned_file_count: snapshot.item_count() as usize,
                        walk_complete,
                        directory: false,
                    });
                }
            }
            default(Duration::from_millis(100)) => {}
        }

        if inner.shutdown.load(Ordering::Relaxed) {
            break;
        }
    }
}

fn directory_snapshot(root: &Path, query: &str) -> Option<FileReferenceSnapshot> {
    let (directory, prefix) = directory_query(query)?;
    let directory_path = root.join(directory);
    let Ok(canonical_directory) = fs::canonicalize(&directory_path) else {
        return Some(empty_directory_snapshot(query));
    };
    if !canonical_directory.starts_with(root) || !canonical_directory.is_dir() {
        return Some(empty_directory_snapshot(query));
    }

    let prefix_lower = prefix.to_lowercase();
    let mut matches = fs::read_dir(&canonical_directory)
        .ok()?
        .filter_map(std::result::Result::ok)
        .filter_map(|entry| {
            let entry_path = entry.path();
            if is_hidden_directory_path(&entry_path, root) {
                return None;
            }
            let file_name = entry.file_name().to_string_lossy().into_owned();
            if !prefix_lower.is_empty() && !file_name.to_lowercase().starts_with(&prefix_lower) {
                return None;
            }
            let path = if directory.is_empty() {
                PathBuf::from(file_name)
            } else {
                Path::new(directory).join(file_name)
            };
            Some(FileReferenceMatch {
                score: 0,
                kind: path_kind(&entry_path),
                root: root.to_path_buf(),
                indices: Vec::new(),
                path,
            })
        })
        .collect::<Vec<_>>();

    matches.sort_by(|left, right| {
        matches!(right.kind, RunReferenceKind::Directory)
            .cmp(&matches!(left.kind, RunReferenceKind::Directory))
            .then_with(|| left.path.cmp(&right.path))
    });
    let count = matches.len();

    Some(FileReferenceSnapshot {
        query: query.to_string(),
        matches,
        total_match_count: count,
        scanned_file_count: count,
        walk_complete: true,
        directory: true,
    })
}

fn directory_query(query: &str) -> Option<(&str, &str)> {
    if query.is_empty() {
        return Some(("", ""));
    }
    let (directory, prefix) = query.rsplit_once('/')?;
    Some((directory, prefix))
}

fn is_directory_query(query: &str) -> bool {
    directory_query(query).is_some()
}

fn empty_directory_snapshot(query: &str) -> FileReferenceSnapshot {
    FileReferenceSnapshot {
        query: query.to_string(),
        matches: Vec::new(),
        total_match_count: 0,
        scanned_file_count: 0,
        walk_complete: true,
        directory: true,
    }
}

fn relative_utf8_path(path: &Path, root: &Path) -> Option<String> {
    let relative = path.strip_prefix(root).ok()?;
    if relative.as_os_str().is_empty() {
        return None;
    }
    relative.to_str().map(ToString::to_string)
}

fn is_hidden_directory_path(path: &Path, root: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        let is_last = components.peek().is_none();
        let name = component.as_os_str().to_string_lossy();
        if name.starts_with('.') && (!is_last || path.is_dir()) {
            return true;
        }
    }
    false
}

fn path_kind(path: &Path) -> RunReferenceKind {
    if path.is_dir() {
        RunReferenceKind::Directory
    } else {
        RunReferenceKind::File
    }
}

pub(crate) fn checked_search_root(root: &Path) -> Result<PathBuf> {
    root.canonicalize()
        .map_err(|error| eyre!("failed to resolve search root {}: {error}", root.display()))
}

#[cfg(test)]
mod tests {
    use std::{fs, time::Instant};

    use tempfile::tempdir;

    use super::*;

    #[test]
    fn picker_ignores_stale_snapshots() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(ReferenceToken::new(0, 5, "src".to_string()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: "old".to_string(),
            ..FileReferenceSnapshot::default()
        });

        assert_eq!(picker.snapshot().query, "src");
    }

    #[test]
    fn picker_accepts_prefix_snapshots_like_chatgpt() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(ReferenceToken::new(0, 4, "samp".to_string()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: "sam".to_string(),
            matches: vec![FileReferenceMatch {
                score: 10,
                path: PathBuf::from("sample.txt"),
                kind: RunReferenceKind::File,
                root: PathBuf::from("."),
                indices: vec![0, 1, 2],
            }],
            total_match_count: 1,
            scanned_file_count: 1,
            walk_complete: false,
            directory: false,
        });

        assert_eq!(picker.snapshot().query, "sam");
        assert_eq!(
            picker
                .selected_match()
                .map(FileReferenceMatch::display_path),
            Some("sample.txt".to_string())
        );
    }

    #[test]
    fn picker_keeps_previous_matches_while_next_query_loads() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(ReferenceToken::new(0, 4, "sam".to_string()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: "sam".to_string(),
            matches: vec![FileReferenceMatch {
                score: 10,
                path: PathBuf::from("sample.txt"),
                kind: RunReferenceKind::File,
                root: PathBuf::from("."),
                indices: vec![0, 1, 2],
            }],
            total_match_count: 1,
            scanned_file_count: 1,
            walk_complete: false,
            directory: false,
        });

        picker.open_or_update(ReferenceToken::new(0, 5, "samp".to_string()));

        assert_eq!(
            picker
                .selected_match()
                .map(FileReferenceMatch::display_path),
            Some("sample.txt".to_string())
        );
    }

    #[test]
    fn picker_keeps_root_snapshot_separate_from_fuzzy_results() {
        let mut picker = FileReferencePicker::default();
        picker.open_or_update(ReferenceToken::new(0, 1, String::new()));
        picker.update_snapshot(FileReferenceSnapshot {
            query: String::new(),
            matches: vec![FileReferenceMatch {
                score: 10,
                path: PathBuf::from("docs"),
                kind: RunReferenceKind::Directory,
                root: PathBuf::from("."),
                indices: vec![0, 1, 2],
            }],
            total_match_count: 1,
            scanned_file_count: 1,
            walk_complete: true,
            directory: false,
        });

        assert!(picker.snapshot().matches.is_empty());
    }

    #[test]
    fn directory_query_lists_root_entries() {
        let temp = tempdir().expect("temp dir");
        fs::create_dir(temp.path().join("docs")).expect("create docs");
        fs::create_dir(temp.path().join(".git")).expect("create git");
        fs::write(temp.path().join(".gitignore"), "target\n").expect("write gitignore");
        fs::write(temp.path().join("c.sh"), "echo ok").expect("write script");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("");
        let snapshot = wait_for_snapshot(&session, |candidate| candidate.directory);

        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "docs")
        );
        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "c.sh")
        );
        assert!(
            !snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == ".git")
        );
        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == ".gitignore")
        );
    }

    #[test]
    fn slash_query_lists_directory_entries() {
        let temp = tempdir().expect("temp dir");
        fs::create_dir_all(temp.path().join("docs/content")).expect("create docs");
        fs::write(temp.path().join("docs/content/readme.md"), "hello").expect("write readme");
        fs::write(temp.path().join("docs/guide.md"), "hello").expect("write guide");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("docs/");
        let snapshot = wait_for_snapshot(&session, |candidate| candidate.directory);

        assert_eq!(snapshot.query, "docs/");
        assert!(snapshot.directory);
        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "docs/content")
        );
        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "docs/guide.md")
        );
        assert!(
            !snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "docs/content/readme.md")
        );
    }

    #[test]
    fn slash_query_filters_directory_entries_by_prefix() {
        let temp = tempdir().expect("temp dir");
        fs::create_dir_all(temp.path().join("docs/content")).expect("create docs");
        fs::write(temp.path().join("docs/guide.md"), "hello").expect("write guide");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("docs/gui");
        let snapshot = wait_for_snapshot(&session, |candidate| candidate.directory);

        assert_eq!(snapshot.query, "docs/gui");
        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "docs/guide.md")
        );
        assert!(
            !snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "docs/content")
        );
    }

    #[test]
    fn nucleo_session_finds_files_with_indices() {
        let temp = tempdir().expect("temp dir");
        fs::write(temp.path().join("sample.txt"), "hello").expect("write sample");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("samp");
        let snapshot = wait_for_snapshot(&session, |candidate| {
            candidate
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "sample.txt")
        });
        let file_match = snapshot
            .matches
            .iter()
            .find(|file_match| file_match.display_path() == "sample.txt")
            .expect("sample");
        assert_eq!(file_match.kind, RunReferenceKind::File);
        assert!(!file_match.indices.is_empty());
    }

    #[test]
    fn nucleo_session_empty_query_returns_initial_files() {
        let temp = tempdir().expect("temp dir");
        fs::write(temp.path().join("alpha.txt"), "alpha").expect("write alpha");
        fs::write(temp.path().join("beta.txt"), "beta").expect("write beta");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("");
        let snapshot = wait_for_snapshot(&session, |candidate| {
            candidate
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "alpha.txt")
        });

        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "beta.txt")
        );
    }

    #[test]
    fn nucleo_session_includes_hidden_paths_like_chatgpt() {
        let temp = tempdir().expect("temp dir");
        fs::write(temp.path().join(".hidden-sample"), "hello").expect("write hidden sample");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("hidden");
        let snapshot = wait_for_snapshot(&session, |candidate| {
            candidate
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == ".hidden-sample")
        });

        assert!(
            snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == ".hidden-sample")
        );
    }

    #[test]
    fn nucleo_session_skips_hidden_directories() {
        let temp = tempdir().expect("temp dir");
        fs::create_dir(temp.path().join(".cache")).expect("create hidden dir");
        fs::write(temp.path().join(".cache/hidden-sample"), "hello").expect("write hidden sample");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("hidden");
        let snapshot = wait_for_snapshot(&session, |candidate| candidate.walk_complete);

        assert!(
            !snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == ".cache/hidden-sample")
        );
    }

    #[test]
    fn nucleo_session_respects_repo_gitignore_like_chatgpt() {
        let temp = tempdir().expect("temp dir");
        fs::create_dir(temp.path().join(".git")).expect("create git dir");
        fs::write(temp.path().join(".gitignore"), "ignored.txt\n").expect("write gitignore");
        fs::write(temp.path().join("ignored.txt"), "hidden by gitignore").expect("write ignored");
        let session =
            FileReferenceSearchSession::new(checked_search_root(temp.path()).expect("root"));

        session.update_query("ignored");
        let snapshot = wait_for_snapshot(&session, |candidate| candidate.walk_complete);

        assert!(
            !snapshot
                .matches
                .iter()
                .any(|file_match| file_match.display_path() == "ignored.txt")
        );
    }

    fn wait_for_snapshot(
        session: &FileReferenceSearchSession,
        predicate: impl Fn(&FileReferenceSnapshot) -> bool,
    ) -> FileReferenceSnapshot {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Some(candidate) = session.drain_latest()
                && predicate(&candidate)
            {
                return candidate;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for file reference snapshot");
    }
}
