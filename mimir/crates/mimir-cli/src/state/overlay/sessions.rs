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
        let filter_key = normalized_filter(&self.filter.text());
        if filter_key != self.filter_key {
            self.rebuild_filter_cache();
        }
    }

    fn rebuild_filter_cache(&mut self) {
        self.filter_key = normalized_filter(&self.filter.text());
        self.filtered_sessions = self
            .sessions
            .iter()
            .enumerate()
            .filter_map(|(index, session)| {
                session_matches_filter(session, &self.filter_key).then_some(index)
            })
            .collect();
        self.selected = choice_index::clamp(self.selected, self.filtered_sessions.len());
    }
}

fn normalized_filter(filter: &str) -> String {
    filter.trim().to_lowercase()
}

fn session_matches_filter(session: &SessionListItem, filter: &str) -> bool {
    filter.is_empty()
        || session.title.to_lowercase().contains(filter)
        || session.id.to_lowercase().contains(filter)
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
