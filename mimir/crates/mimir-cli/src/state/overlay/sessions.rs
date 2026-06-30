use crate::session::SessionListItem;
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
            filtered_sessions: Vec::new(),
            filter_key: String::new(),
        };
        overlay.rebuild_filter_cache();
        overlay
    }

    pub fn loading(request_id: u64) -> Self {
        Self {
            loading: true,
            request_id: Some(request_id),
            ..Self::new(Vec::new())
        }
    }

    pub fn with_error(error: impl Into<String>) -> Self {
        Self {
            error: Some(error.into()),
            ..Self::new(Vec::new())
        }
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
        self.filtered_sessions
            .get(self.selected)
            .and_then(|index| self.sessions.get(*index))
            .cloned()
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
