//! Cross-working-directory session discovery and stable pagination.

use super::{
    ContainedDir, HashMap, JsonlSessionStore, MimirError, Path, PathBuf, Result,
    SessionFileDiagnostic, SessionInfo, SessionListing, is_valid_session_id,
    session_info_from_jsonl_file, system_time_to_utc,
};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;

const DEFAULT_PAGE_SIZE: usize = 50;
const MAX_PAGE_SIZE: usize = 500;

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct SessionCursor {
    version: u8,
    cwd: Option<String>,
    updated_at: String,
    path: String,
}

impl JsonlSessionStore {
    /// Lists sessions from every cwd directory immediately below `sessions_root`.
    ///
    /// Malformed cwd roots and transcripts are isolated as deterministic diagnostics.
    /// Duplicate ids are excluded because they cannot be looked up unambiguously.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid page size, mismatched or stale cursor, or failure to scan the sessions root.
    pub async fn discover_sessions(
        sessions_root: impl AsRef<Path>,
        request: SessionListRequest,
    ) -> Result<SessionListing> {
        if request.limit == 0 || request.limit > MAX_PAGE_SIZE {
            return Err(MimirError::Config(format!(
                "Session page limit must be between 1 and {MAX_PAGE_SIZE}"
            )));
        }
        let filter = request.cwd.as_deref().map(|cwd| cwd.display().to_string());
        let cursor = request.cursor.as_deref().map(decode_cursor).transpose()?;
        if cursor.as_ref().is_some_and(|cursor| cursor.cwd != filter) {
            return Err(MimirError::Config(
                "Session cursor does not match the cwd filter".to_string(),
            ));
        }

        let mut listing =
            scan_sessions_root(sessions_root.as_ref(), request.cwd.as_deref(), None).await?;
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

        let start = if let Some(cursor) = cursor {
            listing
                .sessions
                .iter()
                .position(|session| cursor_matches(&cursor, session))
                .map(|index| index.saturating_add(1))
                .ok_or_else(|| {
                    MimirError::Config("Session cursor is stale or invalid".to_string())
                })?
        } else {
            0
        };
        let end = start
            .saturating_add(request.limit)
            .min(listing.sessions.len());
        let has_more = end < listing.sessions.len();
        listing.sessions = listing.sessions[start..end].to_vec();
        listing.next_cursor = has_more
            .then(|| listing.sessions.last())
            .flatten()
            .map(|session| encode_cursor(filter.clone(), session))
            .transpose()?;
        Ok(listing)
    }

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
        let mut listing = scan_sessions_root(sessions_root.as_ref(), cwd, Some(session_id)).await?;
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
) -> Result<SessionListing> {
    let mut listing = SessionListing::default();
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
                listing.diagnostics.push(SessionFileDiagnostic {
                    path: display_root,
                    message: format!("Malformed session cwd root: {error}"),
                });
                continue;
            }
        };
        scan_cwd_root(&child, &root_name, cwd_filter, id_filter, &mut listing).await;
    }
    Ok(listing)
}

async fn scan_cwd_root(
    root: &ContainedDir,
    root_name: &OsString,
    cwd_filter: Option<&Path>,
    id_filter: Option<&str>,
    listing: &mut SessionListing,
) {
    let mut names = match root.entry_names("") {
        Ok(names) => names,
        Err(error) => {
            listing.diagnostics.push(SessionFileDiagnostic {
                path: root.display_path().to_path_buf(),
                message: format!("Malformed session cwd root: {error}"),
            });
            return;
        }
    };
    names.sort();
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
        let path = root.display_path().join(&name);
        let result = read_discovered_session(root, &name, id, &path, root_name).await;
        match result {
            Ok(session) if cwd_filter.is_none_or(|cwd| session.cwd.as_deref() == Some(cwd)) => {
                listing.sessions.push(session);
            }
            Ok(_) => {}
            Err(error) => listing.diagnostics.push(SessionFileDiagnostic {
                path,
                message: error.to_string(),
            }),
        }
    }
}

async fn read_discovered_session(
    root: &ContainedDir,
    name: &OsString,
    id: &str,
    path: &Path,
    root_name: &OsString,
) -> Result<SessionInfo> {
    let file = root.open_read(name)?;
    let metadata = file.metadata()?;
    let created_at = metadata.created().ok().and_then(system_time_to_utc);
    let updated_at = metadata.modified().ok().and_then(system_time_to_utc);
    let session = session_info_from_jsonl_file(
        id,
        path,
        tokio::fs::File::from_std(file),
        created_at,
        updated_at,
    )
    .await?;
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

fn cursor_matches(cursor: &SessionCursor, session: &SessionInfo) -> bool {
    cursor.updated_at == session.updated_at.to_rfc3339()
        && session
            .path
            .as_ref()
            .is_some_and(|path| cursor.path == path.display().to_string())
}

fn encode_cursor(cwd: Option<String>, session: &SessionInfo) -> Result<String> {
    let cursor = SessionCursor {
        version: 1,
        cwd,
        updated_at: session.updated_at.to_rfc3339(),
        path: session
            .path
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_default(),
    };
    let bytes = serde_json::to_vec(&cursor)?;
    Ok(format!("m1:{}", hex_encode(&bytes)))
}

fn decode_cursor(value: &str) -> Result<SessionCursor> {
    let encoded = value
        .strip_prefix("m1:")
        .ok_or_else(|| MimirError::Config("Session cursor is invalid".to_string()))?;
    let bytes = hex_decode(encoded)?;
    let cursor: SessionCursor = serde_json::from_slice(&bytes)
        .map_err(|_| MimirError::Config("Session cursor is invalid".to_string()))?;
    if cursor.version != 1 {
        return Err(MimirError::Config("Session cursor is invalid".to_string()));
    }
    Ok(cursor)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    encoded
}

fn hex_decode(value: &str) -> Result<Vec<u8>> {
    if !value.len().is_multiple_of(2) {
        return Err(MimirError::Config("Session cursor is invalid".to_string()));
    }
    let (pairs, remainder) = value.as_bytes().as_chunks::<2>();
    debug_assert!(remainder.is_empty(), "odd length rejected above");
    pairs
        .iter()
        .map(|pair| {
            let high = hex_digit(pair[0])?;
            let low = hex_digit(pair[1])?;
            Ok((high << 4) | low)
        })
        .collect()
}

fn hex_digit(value: u8) -> Result<u8> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        _ => Err(MimirError::Config("Session cursor is invalid".to_string())),
    }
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

        let complete = JsonlSessionStore::discover_sessions(
            root.path(),
            SessionListRequest {
                limit: 10,
                ..SessionListRequest::default()
            },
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

        let first = JsonlSessionStore::discover_sessions(
            root.path(),
            SessionListRequest {
                limit: 2,
                ..SessionListRequest::default()
            },
        )
        .await
        .unwrap();
        let second = JsonlSessionStore::discover_sessions(
            root.path(),
            SessionListRequest {
                cursor: first.next_cursor.clone(),
                limit: 2,
                ..SessionListRequest::default()
            },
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
        let listing = JsonlSessionStore::discover_sessions(
            root.path(),
            SessionListRequest {
                cwd: Some(cwd_a.to_path_buf()),
                ..Default::default()
            },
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
        let absent = JsonlSessionStore::discover_sessions(
            root.path(),
            SessionListRequest {
                cwd: Some(PathBuf::from("/workspace/absent")),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(absent.sessions.is_empty());
        assert!(absent.diagnostics.is_empty());
    }
}
