//! Startup session selection for `--continue` and `--resume`.

use std::path::Path;

use mimir_memory::{JsonlSessionStore, SessionDiscovery, SessionListRequest, SessionListing};
use tokio_util::sync::CancellationToken;

use super::SessionListItem;
use crate::headless::ResumeRequest;

const PAGE_SIZE: usize = 500;

/// What the TUI opens at startup instead of a fresh session.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StartupSession {
    /// Reopen this saved session in its own folder.
    Open(SessionListItem),
    /// Show the session picker, searching for the text when there is one.
    Pick(Option<String>),
}

/// Resolves a resume request against saved sessions. `--continue` only considers
/// `cwd`; `--resume` matches an exact session ID, its UUID part, or a unique title
/// in any folder, and otherwise searches for the text in the picker.
///
/// # Errors
/// Returns a message for the user when there is nothing to continue or the saved
/// sessions cannot be read.
pub(crate) async fn resolve(
    request: ResumeRequest,
    discovery: &SessionDiscovery,
    cwd: &Path,
) -> Result<StartupSession, String> {
    match request {
        ResumeRequest::Latest => {
            let folder = discovery
                .root()
                .join(mimir_memory::sanitize_session_cwd(cwd));
            let listing = JsonlSessionStore::with_cwd(folder, cwd)
                .sessions(CancellationToken::new())
                .await
                .map_err(|error| format!("Could not read saved sessions: {error}"))?;
            listing
                .sessions
                .into_iter()
                .max_by_key(|session| session.updated_at)
                .map(StartupSession::Open)
                .ok_or_else(|| format!("No saved session to continue in {}", cwd.display()))
        }
        ResumeRequest::Pick(None) => Ok(StartupSession::Pick(None)),
        ResumeRequest::Pick(Some(value)) => {
            let sessions = list_all_sessions(discovery, &CancellationToken::new())
                .await?
                .sessions;
            Ok(match_session(&sessions, &value)
                .cloned()
                .map_or(StartupSession::Pick(Some(value)), StartupSession::Open))
        }
    }
}

/// Every saved session with history in any folder, newest first, with the diagnostics
/// for files that could not be read.
///
/// # Errors
/// Returns a message for the user when the sessions root cannot be scanned.
pub(crate) async fn list_all_sessions(
    discovery: &SessionDiscovery,
    cancellation: &CancellationToken,
) -> Result<SessionListing, String> {
    let mut listing = SessionListing::default();
    let mut cursor = None;
    loop {
        let first = cursor.is_none();
        let page = discovery
            .list(
                SessionListRequest {
                    cwd: None,
                    cursor,
                    limit: PAGE_SIZE,
                },
                cancellation,
            )
            .await
            .map_err(|error| format!("Could not read saved sessions: {error}"))?;
        if first {
            listing.diagnostics = page.diagnostics;
        }
        listing.sessions.extend(
            page.sessions
                .into_iter()
                .filter(|session| session.message_count > 0),
        );
        match page.next_cursor {
            Some(next) => cursor = Some(next),
            None => return Ok(listing),
        }
    }
}

fn match_session<'a>(sessions: &'a [SessionListItem], value: &str) -> Option<&'a SessionListItem> {
    let value = value.trim();
    let by_id = sessions.iter().find(|session| {
        session.id == value
            || session
                .id
                .rsplit_once('_')
                .is_some_and(|(_, uuid)| uuid.eq_ignore_ascii_case(value))
    });
    by_id.or_else(|| {
        let mut titled = sessions
            .iter()
            .filter(|session| session.title.trim().eq_ignore_ascii_case(value));
        let first = titled.next()?;
        titled.next().is_none().then_some(first)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(id: &str, title: &str) -> SessionListItem {
        let now = chrono::Utc::now();
        SessionListItem {
            id: id.to_string(),
            path: None,
            cwd: None,
            created_at: now,
            last_request_tokens: None,
            updated_at: now,
            title: title.to_string(),
            message_count: 1,
            model: None,
        }
    }

    #[test]
    fn resume_value_matches_ids_their_uuid_and_unique_titles() {
        let sessions = [
            session(
                "2026-11-18T17-49-47-879Z_f2a62343-b6c4-49a0-af4e-6fe5537553fa",
                "Parser bug",
            ),
            session(
                "2026-11-18T18-13-32-298Z_a2eadabe-4f7b-4cb2-8968-4fb028e5eb12",
                "Untitled session",
            ),
            session(
                "2026-11-18T18-13-55-317Z_44286538-4d3b-4047-89c9-131e0d218712",
                "Untitled session",
            ),
        ];
        let id =
            |value: &str| match_session(&sessions, value).map(|session| session.title.as_str());

        assert_eq!(
            id("2026-11-18T17-49-47-879Z_f2a62343-b6c4-49a0-af4e-6fe5537553fa"),
            Some("Parser bug")
        );
        assert_eq!(
            id("F2A62343-B6C4-49A0-AF4E-6FE5537553FA"),
            Some("Parser bug")
        );
        assert_eq!(id(" parser BUG "), Some("Parser bug"));
        assert_eq!(
            id("untitled session"),
            None,
            "an ambiguous title opens the picker"
        );
        assert_eq!(
            id("f2a62343"),
            None,
            "a partial id is a search, not a match"
        );
    }
}
