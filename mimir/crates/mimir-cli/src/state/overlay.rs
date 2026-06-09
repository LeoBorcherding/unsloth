use crate::commands::CommandPalette;
use crate::llm::openai_compatible;
use crate::session::SessionListItem;
use crate::state::PromptEditor;

use super::selection;

#[derive(Debug, Clone, Default)]
pub enum Overlay {
    #[default]
    None,
    CommandMenu(Box<CommandPalette>),
    Commands(Box<CommandPalette>),
    Login(Box<LoginOverlay>),
    Sessions(Box<SessionsOverlay>),
    ToolOutput(Box<ToolOutputOverlay>),
}

impl Overlay {
    pub const fn is_open(&self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutputOverlay {
    pub title: String,
    pub content: String,
    pub scroll_offset: u16,
}

impl ToolOutputOverlay {
    pub const fn new(title: String, content: String) -> Self {
        Self {
            title,
            content,
            scroll_offset: 0,
        }
    }

    pub const fn scroll_up(&mut self, rows: u16) {
        self.scroll_offset = self.scroll_offset.saturating_sub(rows);
    }

    pub const fn scroll_down(&mut self, rows: u16) {
        self.scroll_offset = self.scroll_offset.saturating_add(rows);
    }
}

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

#[derive(Debug, Clone)]
pub struct LoginOverlay {
    pub base_url: PromptEditor,
    pub api_key: PromptEditor,
    pub active_field: LoginField,
    pub stage: LoginStage,
    pub request_id: u64,
    pub model_filter: PromptEditor,
    pub models: Vec<String>,
    pub selected_model: usize,
    pub error: Option<String>,
}

impl LoginOverlay {
    pub fn new(request_id: u64) -> Self {
        Self {
            base_url: PromptEditor::new(),
            api_key: PromptEditor::new(),
            active_field: LoginField::BaseUrl,
            stage: LoginStage::Credentials,
            request_id,
            model_filter: PromptEditor::new(),
            models: Vec::new(),
            selected_model: 0,
            error: None,
        }
    }

    pub const fn active_editor_mut(&mut self) -> &mut PromptEditor {
        match self.active_field {
            LoginField::BaseUrl => &mut self.base_url,
            LoginField::ApiKey => &mut self.api_key,
        }
    }

    pub const fn next_field(&mut self) {
        self.active_field = match self.active_field {
            LoginField::BaseUrl => LoginField::ApiKey,
            LoginField::ApiKey => LoginField::BaseUrl,
        };
    }

    pub fn credentials(&self) -> Result<openai_compatible::Credentials, String> {
        openai_compatible::Credentials::new(self.base_url.text(), self.api_key.text())
    }

    pub fn begin_validating(&mut self, request_id: u64) {
        self.request_id = request_id;
        self.stage = LoginStage::Validating;
        self.error = None;
    }

    pub fn show_models(&mut self, models: Vec<String>) {
        self.stage = LoginStage::ModelPicker;
        self.models = models;
        self.selected_model = 0;
        self.model_filter.clear();
        self.error = None;
    }

    pub fn show_error(&mut self, error: impl Into<String>) {
        self.stage = LoginStage::Credentials;
        self.error = Some(error.into());
    }

    pub fn filtered_models(&self) -> Vec<&str> {
        let filter = self.model_filter.text().to_lowercase();
        self.models
            .iter()
            .map(String::as_str)
            .filter(|model| filter.trim().is_empty() || model.to_lowercase().contains(&filter))
            .collect()
    }

    pub fn selected_model(&self) -> Option<String> {
        self.filtered_models()
            .get(self.selected_model)
            .map(|model| (*model).to_string())
    }

    pub fn select_previous_model(&mut self) {
        let len = self.filtered_models().len();
        self.selected_model = selection::previous_index(self.selected_model, len);
    }

    pub fn select_next_model(&mut self) {
        let len = self.filtered_models().len();
        self.selected_model = selection::next_index(self.selected_model, len);
    }

    pub fn clamp_model_selection(&mut self) {
        let len = self.filtered_models().len();
        self.selected_model = selection::clamp_index(self.selected_model, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn login_api_key_is_visible_text() {
        let overlay = LoginOverlay::new(1);

        assert_eq!(overlay.api_key.mask_char(), None);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginField {
    BaseUrl,
    ApiKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginStage {
    Credentials,
    Validating,
    ModelPicker,
}
