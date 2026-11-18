//! Cross-working-directory session discovery and stable pagination.

use super::{
    ContainedDir, HashMap, JsonlSessionStore, MimirError, Path, PathBuf, Result,
    SessionFileDiagnostic, SessionInfo, SessionListing, is_valid_session_id,
};
use std::{
    collections::VecDeque,
    ffi::OsString,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

const DEFAULT_PAGE_SIZE: usize = 50;
const MAX_PAGE_SIZE: usize = 500;
const MAX_INVENTORIES: usize = 8;
const MAX_METADATA_BYTES: usize = 32 * 1024 * 1024;
const INVENTORY_LIFETIME: Duration = Duration::from_secs(300);

/// Inputs for cross-working-directory session discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionListRequest {
    pub cwd: Option<PathBuf>,
    pub cursor: Option<String>,
    pub limit: usize,
}

impl Default for SessionListRequest {
    fn default() -> Self {
        Self {
            cwd: None,
            cursor: None,
            limit: DEFAULT_PAGE_SIZE,
        }
    }
}

/// Runtime-owned, bounded pagination inventories for one sessions root.
///
/// First pages always read durable metadata. Continuations reuse the immutable
/// inventory for at most five minutes. Dropping this owner invalidates its cursors.
/// Inventories contain listing facts only, never authority or journal bodies.
#[derive(Debug)]
pub struct SessionDiscovery {
    root: PathBuf,
    inventories: Mutex<VecDeque<SessionInventory>>,
    metadata_budget: usize,
}

#[derive(Debug)]
struct SessionInventory {
    id: Uuid,
    cwd: Option<PathBuf>,
    created: Instant,
    bytes: usize,
    listing: SessionListing,
}

impl SessionDiscovery {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            inventories: Mutex::new(VecDeque::new()),
            metadata_budget: MAX_METADATA_BYTES,
        }
    }

    /// The filesystem root shared by discovery and fresh durable lookups.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Lists sessions across cwd directories with stable, inventory-bound cursors.
    ///
    /// Duplicate ids are excluded and malformed files retain deterministic diagnostics.
    /// New inventories are serialized to bound concurrent scan memory.
    ///
    /// A first page stops reading journals once `cancellation` fires.
    ///
    /// # Errors
    /// Returns an error for an invalid limit, mismatched, expired, or evicted cursor,
    /// metadata exceeding the 32 MiB budget, failure to scan the root, or cancellation.
    pub async fn list(
        &self,
        request: SessionListRequest,
        cancellation: &CancellationToken,
    ) -> Result<SessionListing> {
        if request.limit == 0 || request.limit > MAX_PAGE_SIZE {
            return Err(MimirError::Config(format!(
                "Session page limit must be between 1 and {MAX_PAGE_SIZE}"
            )));
        }
        let cursor = request.cursor.as_deref().map(decode_cursor).transpose()?;
        let mut inventories = self.inventories.lock().await;
        inventories.retain(|inventory| inventory.created.elapsed() < INVENTORY_LIFETIME);
        if let Some((id, start)) = cursor {
            let inventory = inventories
                .iter()
                .find(|inventory| inventory.id == id)
                .ok_or_else(stale_cursor)?;
            if inventory.cwd != request.cwd {
                return Err(MimirError::Config(
                    "Session cursor does not match the cwd filter".into(),
                ));
            }
            if start == 0 || start >= inventory.listing.sessions.len() {
                return Err(stale_cursor());
            }
            return Ok(inventory.page(start, request.limit));
        }

        let mut listing = scan_sessions_root(
            &self.root,
            request.cwd.as_deref(),
            None,
            self.metadata_budget,
            cancellation,
        )
        .await?;
        isolate_duplicate_ids(&mut listing);
        listing.sessions.sort_by(|left, right| {
            right
                .updated_at
                .cmp(&left.updated_at)
                .then_with(|| left.path.cmp(&right.path))
        });
        listing.diagnostics.sort_by(|left, right| {
            left.path
                .cmp(&right.path)
                .then_with(|| left.message.cmp(&right.message))
        });
        let bytes = listing_bytes(&listing)
            + request.cwd.as_ref().map_or(0, PathBuf::capacity)
            + std::mem::size_of::<SessionInventory>();
        if bytes > self.metadata_budget {
            return Err(metadata_budget_error());
        }
        if listing.sessions.len() <= request.limit {
            return Ok(listing);
        }
        let inventory = SessionInventory {
            id: Uuid::new_v4(),
            cwd: request.cwd,
            created: Instant::now(),
            bytes,
            listing,
        };
        let page = inventory.page(0, request.limit);
        while inventories.len() >= MAX_INVENTORIES
            || inventories
                .iter()
                .map(|inventory| inventory.bytes)
                .sum::<usize>()
                + bytes
                > self.metadata_budget
        {
            inventories.pop_front();
        }
        inventories.push_back(inventory);
        Ok(page)
    }
}

impl SessionInventory {
    fn page(&self, start: usize, limit: usize) -> SessionListing {
        let end = start.saturating_add(limit).min(self.listing.sessions.len());
        SessionListing {
            sessions: self.listing.sessions[start..end].to_vec(),
            diagnostics: self.listing.diagnostics.clone(),
            next_cursor: (end < self.listing.sessions.len())
                .then(|| format!("m2:{}:{end}", self.id)),
        }
    }
}

fn stale_cursor() -> MimirError {
    MimirError::Config("Session cursor is stale or invalid; restart listing".into())
}

fn decode_cursor(value: &str) -> Result<(Uuid, usize)> {
    if value.len() > 80 {
        return Err(stale_cursor());
    }
    let (id, offset) = value
        .strip_prefix("m2:")
        .and_then(|value| value.split_once(':'))
        .ok_or_else(stale_cursor)?;
    Ok((
        Uuid::parse_str(id).map_err(|_| stale_cursor())?,
        offset.parse().map_err(|_| stale_cursor())?,
    ))
}

fn metadata_budget_error() -> MimirError {
    MimirError::Config(
        "Session inventory exceeds the 32 MiB metadata budget; use a cwd filter".into(),
    )
}

fn session_bytes(session: &SessionInfo) -> usize {
    session.id.capacity()
        + session.title.capacity()
        + session.model.as_ref().map_or(0, String::capacity)
        + session.path.as_ref().map_or(0, PathBuf::capacity)
        + session.cwd.as_ref().map_or(0, PathBuf::capacity)
}

fn diagnostic_bytes(diagnostic: &SessionFileDiagnostic) -> usize {
    diagnostic.path.capacity() + diagnostic.message.capacity()
}

fn listing_bytes(listing: &SessionListing) -> usize {
    listing.sessions.capacity() * std::mem::size_of::<SessionInfo>()
        + listing.diagnostics.capacity() * std::mem::size_of::<SessionFileDiagnostic>()
        + listing.sessions.iter().map(session_bytes).sum::<usize>()
        + listing
            .diagnostics
            .iter()
            .map(diagnostic_bytes)
            .sum::<usize>()
}

struct ScanBudget(usize);

impl ScanBudget {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or_else(metadata_budget_error)?;
        Ok(())
    }

    fn diagnostic(
        &mut self,
        listing: &mut SessionListing,
        diagnostic: SessionFileDiagnostic,
    ) -> Result<()> {
        self.charge(
            2 * std::mem::size_of::<SessionFileDiagnostic>() + diagnostic_bytes(&diagnostic),
        )?;
        listing.diagnostics.push(diagnostic);
        Ok(())
    }
}

impl JsonlSessionStore {
    /// Finds one session id across cwd roots, optionally constrained to one cwd.
    ///
    /// # Errors
    /// Returns deterministic diagnostics for malformed data or duplicate matching ids.
    pub async fn discover_session(
        sessions_root: impl AsRef<Path>,
        session_id: &str,
        cwd: Option<&Path>,
    ) -> Result<Option<SessionInfo>> {
        crate::validate_session_id(session_id)?;
        let mut listing = scan_sessions_root(
            sessions_root.as_ref(),
            cwd,
            Some(session_id),
            usize::MAX,
            &CancellationToken::new(),
        )
        .await?;
        listing.diagnostics.sort_by(|left, right| {
            left.path
                .cmp(&right.path)
                .then_with(|| left.message.cmp(&right.message))
        });
        if let Some(diagnostic) = listing.diagnostics.iter().find(|diagnostic| {
            diagnostic.path.extension().and_then(|value| value.to_str()) != Some("jsonl")
                || diagnostic.path.file_stem().and_then(|value| value.to_str()) == Some(session_id)
        }) {
            return Err(MimirError::Config(format!(
                "Session lookup cannot establish uniqueness because '{}': {}",
                diagnostic.path.display(),
                diagnostic.message
            )));
        }
        listing.sessions.retain(|session| session.id == session_id);
        listing
            .sessions
            .sort_by(|left, right| left.path.cmp(&right.path));
        match listing.sessions.as_slice() {
            [] => Ok(None),
            [session] => Ok(Some(session.clone())),
            sessions => Err(MimirError::Config(ambiguous_message(session_id, sessions))),
        }
    }
}

async fn scan_sessions_root(
    root_path: &Path,
    cwd_filter: Option<&Path>,
    id_filter: Option<&str>,
    max_metadata_bytes: usize,
    cancellation: &CancellationToken,
) -> Result<SessionListing> {
    let mut listing = SessionListing::default();
    let mut budget = ScanBudget(max_metadata_bytes);
    let Some(root) = ContainedDir::open(root_path, false)? else {
        return Ok(listing);
    };
    let mut root_names = match cwd_filter {
        Some(cwd) => vec![OsString::from(crate::sanitize_session_cwd(cwd))],
        None => root.entry_names("")?,
    };
    root_names.sort();
    for root_name in root_names {
        let display_root = root_path.join(&root_name);
        let child = match root.open_child(&root_name) {
            Ok(child) => child,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                budget.diagnostic(
                    &mut listing,
                    SessionFileDiagnostic {
                        path: display_root,
                        message: format!("Malformed session cwd root: {error}"),
                    },
                )?;
                continue;
            }
        };
        scan_cwd_root(
            &child,
            &root_name,
            cwd_filter,
            id_filter,
            &mut listing,
            &mut budget,
            cancellation,
        )
        .await?;
    }
    Ok(listing)
}

async fn scan_cwd_root(
    root: &ContainedDir,
    root_name: &OsString,
    cwd_filter: Option<&Path>,
    id_filter: Option<&str>,
    listing: &mut SessionListing,
    budget: &mut ScanBudget,
    cancellation: &CancellationToken,
) -> Result<()> {
    let mut names = match root.entry_names("") {
        Ok(names) => names,
        Err(error) => {
            budget.diagnostic(
                listing,
                SessionFileDiagnostic {
                    path: root.display_path().to_path_buf(),
                    message: format!("Malformed session cwd root: {error}"),
                },
            )?;
            return Ok(());
        }
    };
    names.sort();
    let store = JsonlSessionStore::new(root.display_path());
    for name in names {
        let relative = PathBuf::from(&name);
        if relative.extension().and_then(|value| value.to_str()) != Some("jsonl") {
            continue;
        }
        let id = relative
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        if !is_valid_session_id(id) || id_filter.is_some_and(|selected| selected != id) {
            continue;
        }
        if cancellation.is_cancelled() {
            return Err(MimirError::Cancelled);
        }
        let path = root.display_path().join(&name);
        let result = read_discovered_session(&store, id, root_name, cancellation).await;
        match result {
            Ok(session) if cwd_filter.is_none_or(|cwd| session.cwd.as_deref() == Some(cwd)) => {
                budget.charge(2 * std::mem::size_of::<SessionInfo>() + session_bytes(&session))?;
                listing.sessions.push(session);
            }
            Ok(_) => {}
            Err(MimirError::Cancelled) => return Err(MimirError::Cancelled),
            Err(error) => budget.diagnostic(
                listing,
                SessionFileDiagnostic {
                    path,
                    message: error.to_string(),
                },
            )?,
        }
    }
    Ok(())
}

async fn read_discovered_session(
    store: &JsonlSessionStore,
    id: &str,
    root_name: &OsString,
    cancellation: &CancellationToken,
) -> Result<SessionInfo> {
    let session = store
        .indexed_session(id, cancellation)
        .await?
        .ok_or_else(|| MimirError::Config(format!("Session '{id}' disappeared during discovery")))?
        .info;
    let cwd = session
        .cwd
        .as_deref()
        .ok_or_else(|| MimirError::Config(format!("Session '{id}' header cwd is empty")))?;
    if crate::sanitize_session_cwd(cwd) != root_name.to_string_lossy() {
        return Err(MimirError::Config(format!(
            "Session '{id}' header cwd '{}' does not match containing cwd root '{}'",
            cwd.display(),
            root_name.to_string_lossy()
        )));
    }
    Ok(session)
}

fn isolate_duplicate_ids(listing: &mut SessionListing) {
    let mut by_id = HashMap::<String, Vec<SessionInfo>>::new();
    for session in listing.sessions.drain(..) {
        by_id.entry(session.id.clone()).or_default().push(session);
    }
    for (id, mut sessions) in by_id {
        sessions.sort_by(|left, right| left.path.cmp(&right.path));
        if sessions.len() == 1 {
            listing.sessions.push(sessions.pop().expect("one session"));
        } else {
            listing.diagnostics.push(SessionFileDiagnostic {
                path: sessions[0]
                    .path
                    .clone()
                    .unwrap_or_else(|| PathBuf::from(&id)),
                message: ambiguous_message(&id, &sessions),
            });
        }
    }
}

fn ambiguous_message(id: &str, sessions: &[SessionInfo]) -> String {
    let paths = sessions
        .iter()
        .filter_map(|session| session.path.as_ref())
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("Session id '{id}' is ambiguous across: {paths}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SessionAppendItem, SessionAppendParent, SessionLeafTarget};
    use mimir_types::SessionBranchState;

    fn store(root: &Path, cwd: &Path) -> JsonlSessionStore {
        JsonlSessionStore::with_cwd(root.join(crate::sanitize_session_cwd(cwd)), cwd)
    }

    #[tokio::test]
    async fn zero_turn_branch_state_and_cwd_validation_round_trip() {
        let root = tempfile::tempdir().unwrap();
        let cwd = Path::new("/workspace/a");
        let memory = store(root.path(), cwd);
        memory.checkpoint("empty", &[], &[]).await.unwrap();
        let empty = store(root.path(), cwd)
            .load_transcript("empty")
            .await
            .unwrap();
        assert!(empty.entries.is_empty());
        assert_eq!(empty.header.unwrap().cwd, cwd.display().to_string());
        let wrong = JsonlSessionStore::with_cwd(
            root.path().join(crate::sanitize_session_cwd(cwd)),
            "/workspace/other",
        );
        assert!(
            wrong
                .load_transcript("empty")
                .await
                .unwrap_err()
                .to_string()
                .contains("header cwd")
        );

        let state = SessionBranchState {
            preserve_thinking: None,
            provider: "anthropic".to_string(),
            model: "claude".to_string(),
            reasoning: Some("high".to_string()),
        };
        memory
            .append_entries(
                "state",
                SessionAppendParent::Active,
                &[SessionAppendItem::BranchState(state.clone())],
            )
            .await
            .unwrap();
        let projection = store(root.path(), cwd)
            .project_session("state", SessionLeafTarget::Default)
            .await
            .unwrap();
        assert_eq!(projection.branch_state, Some(state));
    }

    #[tokio::test]
    async fn cross_cwd_discovery_is_deterministic_and_paginated() {
        let root = tempfile::tempdir().unwrap();
        let cwd_a = Path::new("/workspace/a");
        let cwd_b = Path::new("/workspace/b");
        let a = store(root.path(), cwd_a);
        let b = store(root.path(), cwd_b);
        for id in ["a-1", "a-2", "duplicate"] {
            a.checkpoint(id, &[], &[]).await.unwrap();
        }
        for id in ["b-1", "duplicate"] {
            b.checkpoint(id, &[], &[]).await.unwrap();
        }
        std::fs::write(root.path().join("malformed-root"), b"not a directory").unwrap();

        let complete = SessionDiscovery::new(root.path())
            .list(
                SessionListRequest {
                    limit: 10,
                    ..SessionListRequest::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(complete.sessions.len(), 3);
        assert!(
            complete.diagnostics.iter().any(
                |item| item.message.contains("ambiguous") && item.message.contains("duplicate")
            )
        );
        assert!(
            complete
                .diagnostics
                .iter()
                .any(|item| item.message.contains("Malformed session cwd root"))
        );

        let discovery = SessionDiscovery::new(root.path());
        let first = discovery
            .list(
                SessionListRequest {
                    limit: 2,
                    ..SessionListRequest::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let second = discovery
            .list(
                SessionListRequest {
                    cursor: first.next_cursor.clone(),
                    limit: 2,
                    ..SessionListRequest::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let paged = first
            .sessions
            .iter()
            .chain(&second.sessions)
            .map(|session| session.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            paged,
            complete
                .sessions
                .iter()
                .map(|session| session.id.as_str())
                .collect::<Vec<_>>()
        );

        let malformed = JsonlSessionStore::discover_session(root.path(), "a-1", None)
            .await
            .unwrap_err();
        assert!(
            malformed
                .to_string()
                .contains("cannot establish uniqueness")
        );
        std::fs::remove_file(root.path().join("malformed-root")).unwrap();

        assert!(
            JsonlSessionStore::discover_session(root.path(), "duplicate", None)
                .await
                .unwrap_err()
                .to_string()
                .contains("ambiguous across")
        );
        let resolved = JsonlSessionStore::discover_session(root.path(), "duplicate", Some(cwd_a))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved.cwd.as_deref(), Some(cwd_a));
    }

    #[tokio::test]
    async fn delete_is_idempotent_and_exact() {
        let root = tempfile::tempdir().unwrap();
        let cwd = Path::new("/workspace/a");
        let memory = store(root.path(), cwd);
        memory.checkpoint("delete-me", &[], &[]).await.unwrap();
        let unrelated = memory.dir.join("delete-me.notes");
        std::fs::write(&unrelated, b"owned elsewhere").unwrap();
        memory.delete_session("delete-me").await.unwrap();
        memory.delete_session("delete-me").await.unwrap();
        assert!(!memory.session_path("delete-me").exists());
        assert_eq!(std::fs::read(unrelated).unwrap(), b"owned elsewhere");
    }

    #[tokio::test]
    async fn cwd_filter_does_not_scan_unrelated_roots_and_id_lookup_still_rejects_duplicates() {
        let root = tempfile::tempdir().unwrap();
        let cwd_a = Path::new("/workspace/a");
        let cwd_b = Path::new("/workspace/b");
        let a = store(root.path(), cwd_a);
        let b = store(root.path(), cwd_b);
        a.checkpoint("selected", &[], &[]).await.unwrap();
        b.checkpoint("unrelated", &[], &[]).await.unwrap();
        std::fs::write(
            b.session_path("unrelated"),
            "malformed unrelated transcript",
        )
        .unwrap();
        let malformed = root.path().join("malformed-root");
        std::fs::write(&malformed, "not a directory").unwrap();
        let listing = SessionDiscovery::new(root.path())
            .list(
                SessionListRequest {
                    cwd: Some(cwd_a.to_path_buf()),
                    ..Default::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(listing.sessions.len(), 1);
        assert_eq!(listing.sessions[0].id, "selected");
        assert!(listing.diagnostics.is_empty());
        std::fs::remove_file(malformed).unwrap();
        assert!(
            JsonlSessionStore::discover_session(root.path(), "selected", None)
                .await
                .unwrap()
                .is_some()
        );
        b.checkpoint("selected", &[], &[]).await.unwrap();
        assert!(
            JsonlSessionStore::discover_session(root.path(), "selected", None)
                .await
                .unwrap_err()
                .to_string()
                .contains("ambiguous")
        );
        let absent = SessionDiscovery::new(root.path())
            .list(
                SessionListRequest {
                    cwd: Some(PathBuf::from("/workspace/absent")),
                    ..Default::default()
                },
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(absent.sessions.is_empty());
        assert!(absent.diagnostics.is_empty());
    }

    async fn small_inventory() -> (tempfile::TempDir, SessionDiscovery) {
        let root = tempfile::tempdir().unwrap();
        let memory = store(root.path(), Path::new("/workspace/app"));
        for id in ["a", "b", "c"] {
            memory.checkpoint(id, &[], &[]).await.unwrap();
        }
        let discovery = SessionDiscovery::new(root.path());
        (root, discovery)
    }

    #[tokio::test]
    async fn cancelled_listing_stops_before_reading_journals() {
        let (root, discovery) = small_inventory().await;
        let cancelled = CancellationToken::new();
        cancelled.cancel();

        let result = discovery.list(small_page(None), &cancelled).await;

        assert!(matches!(result, Err(MimirError::Cancelled)), "{result:?}");
        let fresh = discovery
            .list(small_page(None), &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            fresh.sessions.len(),
            1,
            "a cancelled scan leaves no inventory behind"
        );
        drop(root);
    }

    fn small_page(cursor: Option<String>) -> SessionListRequest {
        SessionListRequest {
            cursor,
            limit: 1,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn expiry_is_absolute_and_does_not_silently_rescan() {
        let (_root, discovery) = small_inventory().await;
        let first = discovery
            .list(
                small_page(None),
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let cursor = first.next_cursor.unwrap();
        assert_eq!(
            discovery
                .list(
                    small_page(Some(cursor.clone())),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap()
                .sessions
                .len(),
            1
        );
        discovery.inventories.lock().await[0].created =
            Instant::now().checked_sub(INVENTORY_LIFETIME).unwrap();
        assert!(
            discovery
                .list(
                    small_page(Some(cursor)),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("stale")
        );
        assert_eq!(
            discovery
                .list(
                    small_page(None),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap()
                .sessions
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn oldest_inventory_is_evicted_by_count_and_newest_cursor_survives() {
        let (_root, discovery) = small_inventory().await;
        let first = discovery
            .list(
                small_page(None),
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let mut newest = None;
        for _ in 0..8 {
            newest = discovery
                .list(
                    small_page(None),
                    &tokio_util::sync::CancellationToken::new(),
                )
                .await
                .unwrap()
                .next_cursor;
        }
        assert!(
            discovery
                .list(
                    small_page(first.next_cursor),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("stale")
        );
        assert_eq!(
            discovery
                .list(
                    small_page(newest),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap()
                .sessions
                .len(),
            1
        );
        assert_eq!(discovery.inventories.lock().await.len(), 8);
    }

    #[tokio::test]
    async fn metadata_budget_evicts_old_inventories_and_rejects_oversized_scans() {
        let (_root, mut discovery) = small_inventory().await;
        let first = discovery
            .list(
                small_page(None),
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let bytes = discovery.inventories.lock().await[0].bytes;
        discovery.metadata_budget = bytes * 2;
        discovery
            .list(
                small_page(None),
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        let newest = discovery
            .list(
                small_page(None),
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(
            discovery
                .list(
                    small_page(first.next_cursor),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("stale")
        );
        assert_eq!(
            discovery
                .list(
                    small_page(newest.next_cursor),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap()
                .sessions
                .len(),
            1
        );
        assert!(
            discovery
                .inventories
                .lock()
                .await
                .iter()
                .map(|inventory| inventory.bytes)
                .sum::<usize>()
                <= bytes * 2
        );
        discovery.metadata_budget = 1;
        assert!(
            discovery
                .list(
                    small_page(None),
                    &tokio_util::sync::CancellationToken::new()
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("metadata budget")
        );
    }
}
