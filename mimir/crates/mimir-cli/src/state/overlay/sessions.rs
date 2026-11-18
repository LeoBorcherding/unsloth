use std::{collections::HashMap, sync::Arc};

use mimir_memory::{SessionSearch, SessionSearchCandidate, fields_match, search_terms};

use crate::session::SessionListItem;
use crate::state::ListTop;
use crate::state::TextEditor;
use crate::state::choice_index;

#[derive(Debug, Clone)]
pub struct SessionsOverlay {
    pub filter: TextEditor,
    pub sessions: Vec<SessionListItem>,
    pub selected: usize,
    pub error: Option<String>,
    pub loading: bool,
    pub request_id: Option<u64>,
    /// The open session, marked `current` and never resumed again.
    pub current_session_id: String,
    pub notice: Option<String>,
    /// Scroll offset of the F3 details view when it is open.
    pub details: Option<u16>,
    /// Lists sessions saved in every folder instead of only the current one.
    pub all_folders: bool,
    /// A conversation search is running for the current filter.
    pub searching: bool,
    /// Owned by this picker visit, so closing the picker frees the journal text it read.
    pub search: Arc<SessionSearch>,
    /// Sessions whose conversation matches `content_query`, with an excerpt each. While
    /// a newer search runs they stay listed, so typing does not blank the list.
    content_matches: HashMap<String, String>,
    content_query: String,
    reselect: Option<String>,
    top: ListTop<String>,
    filtered_sessions: Vec<usize>,
    filter_key: String,
}

impl SessionsOverlay {
    pub fn new(sessions: Vec<SessionListItem>) -> Self {
        let mut overlay = Self {
            filter: TextEditor::new(),
            sessions,
            selected: 0,
            error: None,
            loading: false,
            request_id: None,
            current_session_id: String::new(),
            notice: None,
            details: None,
            all_folders: false,
            searching: false,
            search: Arc::default(),
            content_matches: HashMap::new(),
            content_query: String::new(),
            reselect: None,
            top: ListTop::default(),
            filtered_sessions: Vec::new(),
            filter_key: String::new(),
        };
        overlay.rebuild_filter_cache();
        overlay
    }

    pub fn loading(request_id: u64, current_session_id: impl Into<String>) -> Self {
        Self {
            loading: true,
            request_id: Some(request_id),
            current_session_id: current_session_id.into(),
            ..Self::new(Vec::new())
        }
    }

    /// Starts an F5 reload that keeps the query and, when it survives, the highlighted session.
    pub fn begin_reload(&mut self, request_id: u64) {
        self.reselect = self.selected_session().map(|session| session.id);
        self.loading = true;
        self.request_id = Some(request_id);
        self.error = None;
        self.notice = None;
        self.details = None;
    }

    pub fn finish_loading(&mut self, request_id: u64, sessions: Vec<SessionListItem>) -> bool {
        if !self.loading || self.request_id != Some(request_id) {
            return false;
        }
        self.sessions = sessions;
        self.selected = 0;
        self.error = None;
        self.loading = false;
        self.request_id = None;
        self.rebuild_filter_cache();
        if let Some(id) = self.reselect.take()
            && let Some(index) = self
                .filtered_sessions
                .iter()
                .position(|index| self.sessions[*index].id == id)
        {
            self.selected = index;
        }
        true
    }

    /// The normalized filter a conversation search should run for, if any.
    pub fn search_query(&self) -> String {
        filter_key(&self.filter.text())
    }

    /// Listed sessions with journals, and the fields the filter already matches.
    pub fn search_candidates(&self) -> Vec<SessionSearchCandidate> {
        self.sessions
            .iter()
            .filter_map(|session| {
                Some(SessionSearchCandidate {
                    id: session.id.clone(),
                    path: session.path.clone()?,
                    fields: self
                        .fields(session)
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                })
            })
            .collect()
    }

    /// Title and ID, plus the folder name when sessions from every folder are listed.
    fn fields<'a>(&self, session: &'a SessionListItem) -> Vec<&'a str> {
        let folder = self
            .all_folders
            .then(|| session.cwd.as_deref()?.file_name()?.to_str())
            .flatten();
        [
            Some(session.title.as_str()),
            Some(session.id.as_str()),
            folder,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Switches between this folder and every folder. The folder name becomes a filter
    /// field, so the visible rows follow at once; the caller reloads the list.
    pub fn toggle_all_folders(&mut self) {
        self.all_folders = !self.all_folders;
        self.rebuild_filter_cache();
    }

    /// Marks a conversation search as running for the current filter; earlier
    /// conversation matches stay listed until it finishes.
    pub fn begin_content_search(&mut self) {
        self.searching = true;
        self.rebuild_filter_cache();
    }

    /// Applies conversation matches when they still belong to the current filter,
    /// keeping the highlighted session when it stays visible.
    pub fn finish_content_search(&mut self, query: &str, matches: HashMap<String, String>) {
        if query != self.search_query() {
            return;
        }
        let highlighted = self.selected_session().map(|session| session.id);
        self.searching = false;
        self.content_query = query.to_string();
        self.content_matches = matches;
        self.rebuild_filter_cache();
        if let Some(id) = highlighted
            && let Some(index) = self
                .filtered_sessions
                .iter()
                .position(|index| self.sessions[*index].id == id)
        {
            self.selected = index;
        }
    }

    /// The conversation excerpt that matched the current filter.
    pub fn excerpt(&self, session_id: &str) -> Option<&str> {
        (self.content_query == self.filter_key)
            .then(|| self.content_matches.get(session_id))
            .flatten()
            .map(String::as_str)
    }

    pub fn fail_loading(&mut self, request_id: u64, error: impl Into<String>) -> bool {
        if !self.loading || self.request_id != Some(request_id) {
            return false;
        }
        self.sessions.clear();
        self.selected = 0;
        self.error = Some(error.into());
        self.loading = false;
        self.request_id = None;
        self.reselect = None;
        self.rebuild_filter_cache();
        true
    }

    pub fn filtered_sessions(&self) -> Vec<&SessionListItem> {
        if self.loading {
            return Vec::new();
        }
        self.filtered_sessions
            .iter()
            .filter_map(|index| self.sessions.get(*index))
            .collect()
    }

    pub fn selected_session(&self) -> Option<SessionListItem> {
        if self.loading {
            return None;
        }
        self.filtered_sessions
            .get(self.selected)
            .and_then(|index| self.sessions.get(*index))
            .cloned()
    }

    /// First visible row of a `rows`-high list that keeps the highlighted session in view.
    pub fn list_start(&self, rows: usize) -> usize {
        self.top.start(
            self.filtered_sessions().iter().map(|session| &session.id),
            self.selected,
            rows,
        )
    }

    /// Commits the window that navigation just moved; a reload in flight keeps the old anchor.
    pub fn reveal(&mut self, rows: usize) {
        if self.loading {
            return;
        }
        let top = self.top.revealed(
            self.filtered_sessions().iter().map(|session| &session.id),
            self.selected,
            rows,
        );
        self.top = top;
    }

    pub fn is_current(&self, session: &SessionListItem) -> bool {
        session.id == self.current_session_id
    }

    pub fn move_selection(&mut self, delta: isize) {
        let len = self.filtered_len();
        if len == 0 {
            return;
        }
        self.selected = if delta < 0 {
            self.selected.saturating_sub(delta.unsigned_abs())
        } else {
            self.selected
                .saturating_add(delta.unsigned_abs())
                .min(len - 1)
        };
    }

    pub fn select_previous(&mut self) {
        let len = self.filtered_len();
        self.selected = choice_index::previous(self.selected, len);
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_len();
        self.selected = choice_index::next(self.selected, len);
    }

    pub fn clamp_selection(&mut self) {
        self.refresh_filter_cache();
        let len = self.filtered_sessions.len();
        self.selected = choice_index::clamp(self.selected, len);
    }

    fn filtered_len(&mut self) -> usize {
        self.refresh_filter_cache();
        self.filtered_sessions.len()
    }

    fn refresh_filter_cache(&mut self) {
        if self.search_query() != self.filter_key {
            self.rebuild_filter_cache();
        }
    }

    fn rebuild_filter_cache(&mut self) {
        let terms = search_terms(&self.filter.text());
        self.filter_key = terms.join(" ");
        let content_current = self.content_query == self.filter_key || self.searching;
        self.filtered_sessions = self
            .sessions
            .iter()
            .enumerate()
            .filter_map(|(index, session)| {
                (fields_match(&self.fields(session), &terms)
                    || (content_current && self.content_matches.contains_key(&session.id)))
                .then_some(index)
            })
            .collect();
        self.selected = choice_index::clamp(self.selected, self.filtered_sessions.len());
    }
}

/// The filter's folded terms, which identify the search they belong to.
fn filter_key(filter: &str) -> String {
    search_terms(filter).join(" ")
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
    fn conversation_matches_apply_only_to_the_query_they_answer() {
        let mut overlay = SessionsOverlay::new(vec![
            session("a", "Parser work"),
            session("b", "Untitled"),
            session("c", "Other"),
        ]);
        let ids = |overlay: &SessionsOverlay| {
            overlay
                .filtered_sessions()
                .into_iter()
                .map(|session| session.id.clone())
                .collect::<Vec<_>>()
        };
        overlay.filter.insert_str("tokenize");
        overlay.clamp_selection();
        assert!(ids(&overlay).is_empty(), "titles alone do not match");

        overlay.finish_content_search(
            "older query",
            HashMap::from([("c".to_string(), "stale".to_string())]),
        );
        assert!(ids(&overlay).is_empty(), "a superseded search is ignored");

        overlay.finish_content_search(
            "tokenize",
            HashMap::from([("b".to_string(), "…fn tokenize()…".to_string())]),
        );
        assert_eq!(ids(&overlay), ["b"]);
        assert_eq!(overlay.excerpt("b"), Some("…fn tokenize()…"));

        overlay.filter.insert_str(" more");
        overlay.clamp_selection();
        assert!(
            ids(&overlay).is_empty(),
            "matches end when the query changes"
        );
        assert_eq!(overlay.excerpt("b"), None);

        overlay.begin_content_search();
        assert_eq!(
            ids(&overlay),
            ["b"],
            "earlier matches stay listed while searching"
        );
        assert_eq!(overlay.excerpt("b"), None, "but their excerpt is stale");
    }

    #[test]
    fn filter_words_match_title_id_and_folder_in_any_order() {
        let mut elsewhere = session("2026-11-18_abc", "Parser bug");
        elsewhere.cwd = Some(std::path::PathBuf::from("/work/unsloth"));
        let mut overlay = SessionsOverlay::new(vec![elsewhere, session("other", "Über cleanup")]);
        let ids = |overlay: &mut SessionsOverlay, query: &str| {
            overlay.filter.clear();
            overlay.filter.insert_str(query);
            overlay.clamp_selection();
            overlay
                .filtered_sessions()
                .into_iter()
                .map(|session| session.id.clone())
                .collect::<Vec<_>>()
        };

        assert_eq!(ids(&mut overlay, "BUG parser"), ["2026-11-18_abc"]);
        assert_eq!(ids(&mut overlay, "abc parser"), ["2026-11-18_abc"]);
        assert_eq!(ids(&mut overlay, "ÜBER"), ["other"]);
        assert!(
            ids(&mut overlay, "unsloth parser").is_empty(),
            "folders match only when listed"
        );
        overlay.toggle_all_folders();
        assert_eq!(ids(&mut overlay, "unsloth parser"), ["2026-11-18_abc"]);
    }

    #[test]
    fn reload_keeps_query_and_reselects_the_surviving_session() {
        let mut overlay = SessionsOverlay::loading(1, "current");
        assert!(overlay.finish_loading(
            1,
            vec![
                session("a", "Fix it"),
                session("b", "Fix more"),
                session("c", "Other")
            ]
        ));
        overlay.filter.insert_str("fix");
        overlay.clamp_selection();
        overlay.select_next();
        assert_eq!(overlay.selected_session().map(|s| s.id), Some("b".into()));

        overlay.begin_reload(2);
        assert!(
            overlay.selected_session().is_none(),
            "loading rows are not actionable"
        );
        assert!(
            !overlay.finish_loading(1, Vec::new()),
            "stale result is rejected"
        );
        assert!(overlay.finish_loading(
            2,
            vec![
                session("z", "Fix new"),
                session("a", "Fix it"),
                session("b", "Fix more")
            ]
        ));

        assert_eq!(overlay.filter.text(), "fix");
        assert_eq!(overlay.selected_session().map(|s| s.id), Some("b".into()));
    }
}
