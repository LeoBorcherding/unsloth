use crate::codebase::{CodebaseSettings, CodebaseStatus};
use crate::commands::CommandPalette;
use crate::llm::{
    connection::{Connection, ConnectionDraft},
    openai_compatible,
};
use crate::session::{ModelSettings, SessionListItem};
use crate::state::PromptEditor;

use super::selection;
use cersei::provider::{
    registry::{self, ProviderEntry},
    router::RegistryAuth,
};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default)]
pub enum Overlay {
    #[default]
    None,
    CommandMenu(Box<CommandPalette>),
    Commands(Box<CommandPalette>),
    Codebase(Box<CodebaseOverlay>),
    Login(Box<LoginOverlay>),
    Model(Box<ModelOverlay>),
    Sessions(Box<SessionsOverlay>),
}

impl Overlay {
    pub const fn is_open(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn insert_paste_text(&mut self, text: &str) -> bool {
        match self {
            Self::CommandMenu(commands) | Self::Commands(commands) => {
                commands.filter.insert_str(text);
                commands.clamp_selection();
                true
            }
            Self::Login(login) => login.insert_paste_text(text),
            Self::Sessions(sessions) => {
                sessions.filter.insert_str(text);
                sessions.clamp_selection();
                true
            }
            Self::None | Self::Codebase(_) | Self::Model(_) => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CodebaseOverlay {
    pub settings: CodebaseSettings,
    pub status: CodebaseStatus,
    pub selected: usize,
}

impl CodebaseOverlay {
    pub fn new(settings: CodebaseSettings, status: CodebaseStatus) -> Self {
        Self {
            settings,
            status,
            selected: 0,
        }
    }

    pub const fn selected_item(&self) -> CodebaseOverlayItem {
        match self.selected {
            0 => CodebaseOverlayItem::Enabled,
            _ => CodebaseOverlayItem::AutoIndex,
        }
    }

    pub fn select_previous(&mut self) {
        self.selected = selection::previous_index(self.selected, CODEBASE_ITEM_COUNT);
    }

    pub fn select_next(&mut self) {
        self.selected = selection::next_index(self.selected, CODEBASE_ITEM_COUNT);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodebaseOverlayItem {
    Enabled,
    AutoIndex,
}

#[derive(Debug, Clone)]
pub struct ModelOverlay {
    pub settings: ModelSettings,
    pub selected: usize,
}

impl ModelOverlay {
    pub fn new(settings: ModelSettings) -> Self {
        Self {
            settings,
            selected: 0,
        }
    }

    pub const fn selected_item(&self) -> ModelOverlayItem {
        ModelOverlayItem::ContextWindow
    }

    pub fn increase_context_window(&mut self) {
        self.settings.increase_context_window();
    }

    pub fn decrease_context_window(&mut self) {
        self.settings.decrease_context_window();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelOverlayItem {
    ContextWindow,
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
    pub selected_connection_option: usize,
    pub selected_provider: usize,
    pub model_filter: PromptEditor,
    pub models: Vec<String>,
    pub selected_model: usize,
    pub provider_api_keys: HashMap<String, String>,
    pub pending_connection: Option<ConnectionDraft>,
    pub error: Option<String>,
    env_configured: HashSet<String>,
    local_reachability: HashMap<String, bool>,
}

impl LoginOverlay {
    pub fn new(request_id: u64) -> Self {
        Self::with_provider_api_keys(request_id, HashMap::new())
    }

    pub fn with_provider_api_keys(
        request_id: u64,
        provider_api_keys: HashMap<String, String>,
    ) -> Self {
        let env_configured = registry::all()
            .iter()
            .filter(|entry| entry.requires_key() && entry.api_key_from_env().is_some())
            .map(|entry| entry.id.to_string())
            .collect();
        let local_reachability = registry::all()
            .iter()
            .filter(|entry| !entry.requires_key())
            .map(|entry| (entry.id.to_string(), entry.is_reachable()))
            .collect();

        Self {
            base_url: PromptEditor::new(),
            api_key: PromptEditor::new(),
            active_field: LoginField::BaseUrl,
            stage: LoginStage::ConnectionMenu,
            request_id,
            selected_connection_option: 0,
            selected_provider: 0,
            model_filter: PromptEditor::new(),
            models: Vec::new(),
            selected_model: 0,
            provider_api_keys,
            pending_connection: None,
            error: None,
            env_configured,
            local_reachability,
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

    pub fn custom_credentials(&self) -> Result<openai_compatible::Credentials, String> {
        openai_compatible::Credentials::new(self.base_url.text(), self.api_key.text())
    }

    pub fn begin_validating(&mut self, request_id: u64, draft: ConnectionDraft) {
        self.request_id = request_id;
        self.stage = LoginStage::Validating;
        self.pending_connection = Some(draft);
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
        self.stage = self.error_return_stage();
        self.pending_connection = None;
        self.error = Some(error.into());
    }

    pub fn show_subscription_placeholder(&mut self) {
        self.error = Some("Subscription login is coming soon".to_string());
    }

    pub const fn selected_connection_option(&self) -> LoginConnectionOption {
        match self.selected_connection_option {
            0 => LoginConnectionOption::Subscription,
            1 => LoginConnectionOption::ApiKey,
            _ => LoginConnectionOption::Custom,
        }
    }

    pub fn select_previous_connection_option(&mut self) {
        self.selected_connection_option =
            selection::previous_index(self.selected_connection_option, LOGIN_CONNECTION_COUNT);
    }

    pub fn select_next_connection_option(&mut self) {
        self.selected_connection_option =
            selection::next_index(self.selected_connection_option, LOGIN_CONNECTION_COUNT);
    }

    pub fn open_provider_list(&mut self) {
        self.stage = LoginStage::ProviderList;
        self.error = None;
    }

    pub fn open_custom_connection(&mut self) {
        self.stage = LoginStage::CustomCredentials;
        self.active_field = LoginField::BaseUrl;
        self.error = None;
    }

    pub fn open_provider_api_key(&mut self) {
        self.stage = LoginStage::ProviderApiKey;
        self.active_field = LoginField::ApiKey;
        self.api_key.clear();
        self.error = None;
    }

    pub fn return_to_connection_menu(&mut self) {
        self.stage = LoginStage::ConnectionMenu;
        self.pending_connection = None;
        self.error = None;
    }

    pub fn return_from_model_picker(&mut self) {
        self.stage = match self.pending_connection {
            Some(ConnectionDraft::CustomOpenAi { .. }) => LoginStage::CustomCredentials,
            Some(ConnectionDraft::Registry { .. }) | None => LoginStage::ProviderList,
        };
    }

    pub fn providers(&self) -> &'static [ProviderEntry] {
        registry::all()
    }

    pub fn selected_provider_entry(&self) -> Option<&'static ProviderEntry> {
        self.providers().get(self.selected_provider)
    }

    pub fn select_previous_provider(&mut self) {
        self.selected_provider =
            selection::previous_index(self.selected_provider, self.providers().len());
    }

    pub fn select_next_provider(&mut self) {
        self.selected_provider =
            selection::next_index(self.selected_provider, self.providers().len());
    }

    pub fn selected_provider_connection_draft(&self) -> Result<ConnectionDraft, String> {
        let entry = self
            .selected_provider_entry()
            .ok_or_else(|| "No provider selected".to_string())?;
        self.provider_connection_draft(entry)
    }

    pub fn entered_provider_api_key(&self) -> Result<(String, String), String> {
        let entry = self
            .selected_provider_entry()
            .ok_or_else(|| "No provider selected".to_string())?;
        let key_text = self.api_key.text();
        let key = key_text.trim();
        if key.is_empty() {
            return Err(format!("API key is required for {}", entry.name));
        }
        Ok((entry.id.to_string(), key.to_string()))
    }

    pub fn remember_provider_api_key(&mut self, provider_id: String, api_key: String) {
        self.provider_api_keys.insert(provider_id, api_key);
    }

    pub fn provider_status(&self, entry: &ProviderEntry) -> ProviderStatus {
        if entry.requires_key() {
            if self.provider_configured(entry) {
                ProviderStatus::Configured
            } else {
                ProviderStatus::Unconfigured
            }
        } else if self
            .local_reachability
            .get(entry.id)
            .copied()
            .unwrap_or(false)
        {
            ProviderStatus::Reachable
        } else {
            ProviderStatus::Unreachable
        }
    }

    pub fn provider_status_label(&self, entry: &ProviderEntry) -> &'static str {
        self.provider_status(entry).label()
    }

    pub fn provider_configured(&self, entry: &ProviderEntry) -> bool {
        self.env_configured.contains(entry.id)
            || self
                .provider_api_keys
                .get(entry.id)
                .is_some_and(|key| !key.trim().is_empty())
    }

    pub fn filtered_models(&self) -> Vec<&str> {
        let filter = self.model_filter.text().to_lowercase();
        self.models
            .iter()
            .map(String::as_str)
            .filter(|model| {
                filter.trim().is_empty()
                    || model.to_lowercase().contains(&filter)
                    || self.model_display(model).to_lowercase().contains(&filter)
            })
            .collect()
    }

    pub fn model_display(&self, model: &str) -> String {
        self.pending_connection
            .as_ref()
            .map_or_else(|| model.to_string(), |draft| draft.model_display(model))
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

    pub fn connection_for_model(&self, model: &str) -> Result<Connection, String> {
        self.pending_connection
            .as_ref()
            .map(|draft| draft.with_model(model))
            .ok_or_else(|| "No connection is pending".to_string())
    }

    fn insert_paste_text(&mut self, text: &str) -> bool {
        match self.stage {
            LoginStage::ProviderApiKey => {
                self.api_key.insert_str(text);
                true
            }
            LoginStage::CustomCredentials => {
                self.active_editor_mut().insert_str(text);
                true
            }
            LoginStage::ModelPicker => {
                self.model_filter.insert_str(text);
                self.clamp_model_selection();
                true
            }
            LoginStage::ConnectionMenu | LoginStage::ProviderList | LoginStage::Validating => false,
        }
    }

    fn provider_connection_draft(&self, entry: &ProviderEntry) -> Result<ConnectionDraft, String> {
        let auth = if entry.requires_key() {
            if let Some(key) = self
                .provider_api_keys
                .get(entry.id)
                .filter(|key| !key.trim().is_empty())
            {
                RegistryAuth::ApiKey(key.clone())
            } else if self.env_configured.contains(entry.id) {
                RegistryAuth::Environment
            } else {
                return Err(format!("API key is required for {}", entry.name));
            }
        } else {
            RegistryAuth::NoAuth
        };

        Ok(ConnectionDraft::Registry {
            provider_id: entry.id.to_string(),
            auth,
        })
    }

    fn error_return_stage(&self) -> LoginStage {
        match self.pending_connection {
            Some(ConnectionDraft::CustomOpenAi { .. }) => LoginStage::CustomCredentials,
            Some(ConnectionDraft::Registry { .. }) | None => LoginStage::ProviderList,
        }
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

    #[test]
    fn connection_menu_is_default_stage() {
        let overlay = LoginOverlay::new(1);

        assert_eq!(overlay.stage, LoginStage::ConnectionMenu);
        assert_eq!(
            overlay.selected_connection_option(),
            LoginConnectionOption::Subscription
        );
    }

    #[test]
    fn subscription_placeholder_stays_in_connection_menu() {
        let mut overlay = LoginOverlay::new(1);

        overlay.show_subscription_placeholder();

        assert_eq!(overlay.stage, LoginStage::ConnectionMenu);
        assert_eq!(
            overlay.error.as_deref(),
            Some("Subscription login is coming soon")
        );
    }

    #[test]
    fn unconfigured_provider_requires_key_entry() {
        let mut overlay = LoginOverlay::new(1);
        overlay.env_configured.clear();
        overlay.selected_provider = overlay
            .providers()
            .iter()
            .position(|entry| entry.id == "openrouter")
            .unwrap();
        let entry = overlay.selected_provider_entry().unwrap();

        assert_eq!(overlay.provider_status(entry), ProviderStatus::Unconfigured);
        assert!(overlay.selected_provider_connection_draft().is_err());

        overlay.open_provider_api_key();
        overlay.api_key.insert_str("key");

        assert_eq!(
            overlay.entered_provider_api_key().unwrap(),
            ("openrouter".to_string(), "key".to_string())
        );
    }

    #[test]
    fn env_configured_provider_uses_environment_auth() {
        let mut overlay = LoginOverlay::new(1);
        overlay.env_configured.clear();
        overlay.env_configured.insert("openrouter".to_string());
        overlay.selected_provider = overlay
            .providers()
            .iter()
            .position(|entry| entry.id == "openrouter")
            .unwrap();

        let draft = overlay.selected_provider_connection_draft().unwrap();

        assert_eq!(
            draft,
            ConnectionDraft::Registry {
                provider_id: "openrouter".to_string(),
                auth: RegistryAuth::Environment,
            }
        );
    }

    #[test]
    fn custom_connection_blank_key_uses_no_key() {
        let mut overlay = LoginOverlay::new(1);
        overlay.open_custom_connection();
        overlay.base_url.insert_str("http://localhost:11434");

        let credentials = overlay.custom_credentials().unwrap();

        assert_eq!(credentials.api_key, "no-key");
    }

    #[test]
    fn overlay_paste_updates_filter_overlays() {
        let mut overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));

        assert!(overlay.insert_paste_text("plan refactor"));

        let Overlay::CommandMenu(commands) = overlay else {
            panic!("expected command menu overlay");
        };
        assert_eq!(commands.filter.text(), "/plan refactor");
    }

    #[test]
    fn overlay_paste_updates_login_editing_stage() {
        let mut login = LoginOverlay::new(1);
        login.open_custom_connection();
        let mut overlay = Overlay::Login(Box::new(login));

        assert!(overlay.insert_paste_text("http://localhost:11434"));

        let Overlay::Login(login) = overlay else {
            panic!("expected login overlay");
        };
        assert_eq!(login.base_url.text(), "http://localhost:11434");
    }

    #[test]
    fn overlay_paste_ignores_non_editing_stage() {
        let mut overlay = Overlay::Codebase(Box::new(CodebaseOverlay::new(
            CodebaseSettings::default(),
            CodebaseStatus::disabled(),
        )));

        assert!(!overlay.insert_paste_text("ignored"));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginField {
    BaseUrl,
    ApiKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginStage {
    ConnectionMenu,
    ProviderList,
    ProviderApiKey,
    CustomCredentials,
    Validating,
    ModelPicker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginConnectionOption {
    Subscription,
    ApiKey,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderStatus {
    Configured,
    Unconfigured,
    Reachable,
    Unreachable,
}

impl ProviderStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::Unconfigured => "unconfigured",
            Self::Reachable => "reachable",
            Self::Unreachable => "unreachable",
        }
    }
}

const LOGIN_CONNECTION_COUNT: usize = 3;
const CODEBASE_ITEM_COUNT: usize = 2;
