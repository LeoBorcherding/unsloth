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
}

impl SessionsOverlay {
    pub fn new(sessions: Vec<SessionListItem>) -> Self {
        Self {
            filter: TextEditor::new(),
            sessions,
            selected: 0,
            error: None,
            loading: false,
            request_id: None,
        }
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
        true
    }

    pub fn filtered_sessions(&self) -> Vec<&SessionListItem> {
        if self.loading {
            return Vec::new();
        }
        let filter = self.filter.text().to_lowercase();
        self.sessions
            .iter()
            .filter(|session| {
                filter.trim().is_empty()
                    || session.title.to_lowercase().contains(&filter)
                    || session.id.to_lowercase().contains(&filter)
            })
            .collect()
    }

    pub fn selected_session(&self) -> Option<SessionListItem> {
        self.filtered_sessions()
            .get(self.selected)
            .map(|session| (*session).clone())
    }

    pub fn select_previous(&mut self) {
        let len = self.filtered_sessions().len();
        self.selected = choice_index::previous(self.selected, len);
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_sessions().len();
        self.selected = choice_index::next(self.selected, len);
    }

    pub fn clamp_selection(&mut self) {
        let len = self.filtered_sessions().len();
        self.selected = choice_index::clamp(self.selected, len);
    }
}
