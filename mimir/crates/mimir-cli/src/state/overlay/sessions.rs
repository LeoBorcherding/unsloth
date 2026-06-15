use crate::session::SessionListItem;
use crate::state::PromptEditor;
use crate::state::selection;

#[derive(Debug, Clone)]
pub struct SessionsOverlay {
    pub filter: PromptEditor,
    pub sessions: Vec<SessionListItem>,
    pub selected: usize,
    pub error: Option<String>,
}

impl SessionsOverlay {
    pub fn new(sessions: Vec<SessionListItem>) -> Self {
        Self {
            filter: PromptEditor::new(),
            sessions,
            selected: 0,
            error: None,
        }
    }

    pub fn with_error(error: impl Into<String>) -> Self {
        Self {
            error: Some(error.into()),
            ..Self::new(Vec::new())
        }
    }

    pub fn filtered_sessions(&self) -> Vec<&SessionListItem> {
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
        self.selected = selection::previous_index(self.selected, len);
    }

    pub fn select_next(&mut self) {
        let len = self.filtered_sessions().len();
        self.selected = selection::next_index(self.selected, len);
    }

    pub fn clamp_selection(&mut self) {
        let len = self.filtered_sessions().len();
        self.selected = selection::clamp_index(self.selected, len);
    }
}
