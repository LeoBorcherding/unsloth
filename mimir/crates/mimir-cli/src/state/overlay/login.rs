#[cfg(test)]
use mimir_provider::registry::ProviderRegistry;
use std::collections::{HashMap, HashSet};

use mimir_provider::registry::{
    ApiFormat, AuthRequirement, AuthStore, ProviderCredential, ProviderSpec,
    normalize_openai_chat_base_url,
};

use crate::oauth::chatgpt::{AuthorizationFlow, DeviceCodeInfo};

use crate::llm::connection::{Connection, ConnectionDraft};
use crate::state::TextEditor;
use crate::state::choice_index;

#[derive(Debug, Clone)]
pub struct LoginOverlay {
    pub name: TextEditor,
    pub base_url: TextEditor,
    pub api_key: TextEditor,
    pub active_field: LoginField,
    pub stage: LoginStage,
    pub request_id: u64,
    pub selected_provider: usize,

    pub provider_filter: TextEditor,
    pub model_filter: TextEditor,
    pub models: Vec<String>,
    pub selected_model: usize,
    pub provider_credentials: HashMap<String, ProviderCredential>,
    pub oauth_device_code: Option<DeviceCodeInfo>,

    pub oauth_method: OAuthLoginMethod,
    pub oauth_authorization_url: Option<String>,
    pub oauth_authorization_verifier: Option<String>,
    pub oauth_authorization_state: Option<String>,

    pub pending_connection: Option<ConnectionDraft>,
    pub error: Option<String>,
    providers: Vec<ProviderSpec>,
    env_configured: HashSet<String>,
    local_reachability: HashMap<String, bool>,
}

impl LoginOverlay {
    #[cfg(test)]
    pub fn new(request_id: u64) -> Self {
        Self::with_provider_credentials(request_id, HashMap::new())
    }

    #[cfg(test)]
    pub fn with_provider_credentials(
        request_id: u64,
        provider_credentials: HashMap<String, ProviderCredential>,
    ) -> Self {
        let registry = ProviderRegistry::builtin();
        Self::with_provider_credentials_and_providers(
            request_id,
            provider_credentials,
            registry.providers().to_vec(),
        )
    }

    pub fn with_provider_credentials_and_providers(
        request_id: u64,
        provider_credentials: HashMap<String, ProviderCredential>,
        providers: Vec<ProviderSpec>,
    ) -> Self {
        let env_configured = providers
            .iter()
            .filter(|entry| entry.requires_auth() && entry.api_key_from_env().is_some())
            .map(|entry| entry.id.clone())
            .collect();
        Self {
            name: TextEditor::new(),
            base_url: TextEditor::new(),
            api_key: TextEditor::new(),
            active_field: LoginField::Name,
            stage: LoginStage::ProviderList,
            request_id,
            selected_provider: 0,

            provider_filter: TextEditor::new(),
            model_filter: TextEditor::new(),
            models: Vec::new(),
            selected_model: 0,
            provider_credentials,
            oauth_device_code: None,

            oauth_method: OAuthLoginMethod::BrowserCode,
            oauth_authorization_url: None,
            oauth_authorization_verifier: None,
            oauth_authorization_state: None,

            pending_connection: None,
            error: None,
            providers,
            env_configured,
            local_reachability: HashMap::new(),
        }
    }

    pub const fn active_editor_mut(&mut self) -> &mut TextEditor {
        match self.active_field {
            LoginField::Name => &mut self.name,
            LoginField::BaseUrl => &mut self.base_url,
            LoginField::ApiKey => &mut self.api_key,
        }
    }

    pub const fn select_previous_oauth_method(&mut self) {
        self.oauth_method = self.oauth_method.previous();
    }

    pub const fn select_next_oauth_method(&mut self) {
        self.oauth_method = self.oauth_method.next();
    }

    pub const fn next_field(&mut self) {
        self.active_field = match self.active_field {
            LoginField::Name => LoginField::BaseUrl,
            LoginField::BaseUrl => LoginField::ApiKey,
            LoginField::ApiKey => LoginField::Name,
        };
    }

    pub fn custom_connection_draft(&self) -> Result<ConnectionDraft, String> {
        let provider_id = self.custom_provider_id()?;
        let name = self.custom_provider_name()?;
        let base_url = normalize_openai_chat_base_url(&self.base_url.text())
            .map_err(|error| error.to_string())?;
        let api_key = self.custom_api_key();
        let auth = if api_key.is_some() {
            AuthRequirement::Required
        } else {
            AuthRequirement::None
        };
        let mut auth_store = AuthStore::no_credentials();
        if let Some(api_key) = api_key {
            auth_store.insert_provider_key(provider_id.clone(), api_key);
        }
        Ok(ConnectionDraft::new(
            ProviderSpec {
                id: provider_id,
                name,
                base_url,
                api_format: ApiFormat::OpenAiChatCompletions,

                credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
                auth,
                env_keys: Vec::new(),
                headers: Vec::new(),
                cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
                cache_hints_configured: false,
                default_model: String::new(),
                models: Vec::new(),
            },
            auth_store,
        ))
    }

    pub fn custom_provider_name(&self) -> Result<String, String> {
        let name_text = self.name.text();
        let name = name_text.trim();
        if name.is_empty() {
            Err("Name is required".to_string())
        } else {
            Ok(name.to_string())
        }
    }

    pub fn custom_provider_id(&self) -> Result<String, String> {
        let slug = self
            .custom_provider_name()?
            .chars()
            .filter_map(|ch| {
                if ch.is_ascii_alphanumeric() {
                    Some(ch.to_ascii_lowercase())
                } else if ch.is_ascii_whitespace() || matches!(ch, '-' | '_') {
                    Some('-')
                } else {
                    None
                }
            })
            .collect::<String>()
            .trim_matches('-')
            .to_string();
        if slug.is_empty() {
            Err("Name needs letters or numbers".to_string())
        } else {
            Ok(format!("custom-{slug}"))
        }
    }

    pub fn custom_api_key(&self) -> Option<String> {
        let api_key_text = self.api_key.text();
        let api_key = api_key_text.trim();
        (!api_key.is_empty()).then(|| api_key.to_string())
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
    pub fn open_oauth_method_picker(&mut self) {
        self.stage = LoginStage::OAuthMethod;
        self.oauth_method = OAuthLoginMethod::BrowserCode;
        self.oauth_device_code = None;
        self.oauth_authorization_url = None;
        self.oauth_authorization_verifier = None;
        self.oauth_authorization_state = None;
        self.api_key.clear();
        self.error = None;
    }

    pub fn begin_oauth_device_login(&mut self, request_id: u64) {
        self.request_id = request_id;
        self.stage = LoginStage::OAuthDeviceCode;
        self.oauth_device_code = None;
        self.oauth_authorization_url = None;
        self.oauth_authorization_verifier = None;
        self.oauth_authorization_state = None;
        self.error = None;
    }

    pub fn begin_oauth_browser_login(&mut self, request_id: u64, flow: AuthorizationFlow) {
        self.request_id = request_id;
        self.stage = LoginStage::OAuthBrowserCode;
        self.oauth_device_code = None;
        self.oauth_authorization_url = Some(flow.url);
        self.oauth_authorization_verifier = Some(flow.verifier);
        self.oauth_authorization_state = Some(flow.state);
        self.api_key.clear();
        self.error = None;
    }

    pub fn show_oauth_device_code(&mut self, request_id: u64, info: DeviceCodeInfo) {
        if self.request_id == request_id && self.stage == LoginStage::OAuthDeviceCode {
            self.oauth_device_code = Some(info);
        }
    }

    pub fn remember_provider_credential(
        &mut self,
        provider_id: String,
        credential: ProviderCredential,
    ) {
        self.provider_credentials.insert(provider_id, credential);
    }

    pub fn show_error(&mut self, error: impl Into<String>) {
        self.stage = self.error_return_stage();
        self.pending_connection = None;
        self.error = Some(error.into());
    }

    pub fn open_provider_list(&mut self) {
        self.stage = LoginStage::ProviderList;
        self.error = None;
    }

    pub fn open_custom_connection(&mut self) {
        self.stage = LoginStage::CustomCredentials;
        self.active_field = LoginField::Name;
        self.error = None;
    }

    pub fn open_provider_api_key(&mut self) {
        self.stage = LoginStage::ProviderApiKey;
        self.active_field = LoginField::ApiKey;
        self.api_key.clear();
        self.error = None;
    }

    pub fn return_from_model_picker(&mut self) {
        self.stage = match self.pending_connection {
            Some(ref draft) if draft.provider_id().starts_with("custom-") => {
                LoginStage::CustomCredentials
            }
            Some(_) | None => LoginStage::ProviderList,
        };
    }

    pub fn providers(&self) -> &[ProviderSpec] {
        &self.providers
    }

    pub fn filtered_providers(&self) -> Vec<&ProviderSpec> {
        let filter = self.provider_filter.text().trim().to_lowercase();
        self.providers()
            .iter()
            .filter(|entry| {
                filter.is_empty()
                    || entry.name.to_lowercase().contains(&filter)
                    || entry.id.to_lowercase().contains(&filter)
                    || (entry.id == "chatgpt" && "openai".contains(&filter))
            })
            .collect()
    }

    pub fn custom_provider_is_visible(&self) -> bool {
        let filter = self.provider_filter.text().trim().to_lowercase();
        filter.is_empty() || "custom provider".contains(&filter)
    }

    pub fn provider_choice_count(&self) -> usize {
        self.filtered_providers().len() + usize::from(self.custom_provider_is_visible())
    }

    pub fn selected_provider_is_custom(&self) -> bool {
        self.custom_provider_is_visible()
            && self.selected_provider == self.filtered_providers().len()
    }

    pub fn selected_provider_entry(&self) -> Option<&ProviderSpec> {
        self.filtered_providers()
            .get(self.selected_provider)
            .copied()
    }

    pub fn select_previous_provider(&mut self) {
        self.selected_provider =
            choice_index::previous(self.selected_provider, self.provider_choice_count());
    }

    pub fn select_next_provider(&mut self) {
        self.selected_provider =
            choice_index::next(self.selected_provider, self.provider_choice_count());
    }

    pub fn clamp_provider_selection(&mut self) {
        self.selected_provider =
            choice_index::clamp(self.selected_provider, self.provider_choice_count());
    }

    pub fn selected_provider_connection_draft(&self) -> Result<ConnectionDraft, String> {
        let entry = self
            .selected_provider_entry()
            .ok_or_else(|| "No provider selected".to_string())?;
        self.provider_connection_draft(entry)
    }

    pub fn entered_oauth_authorization_input(&self) -> Result<String, String> {
        let value = self.api_key.text();
        let trimmed = value.trim();
        if trimmed.is_empty() {
            Err("Paste the ChatGPT callback URL or authorization code".to_string())
        } else {
            Ok(trimmed.to_string())
        }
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
        Ok((entry.id.clone(), key.to_string()))
    }

    pub fn remember_provider_api_key(&mut self, provider_id: String, api_key: String) {
        self.provider_credentials
            .insert(provider_id, ProviderCredential::api_key(api_key));
    }

    pub fn provider_status(&self, entry: &ProviderSpec) -> ProviderStatus {
        if entry.requires_auth() {
            if self.provider_configured(entry) {
                ProviderStatus::Configured
            } else {
                ProviderStatus::Unconfigured
            }
        } else {
            match self.local_reachability.get(entry.id.as_str()).copied() {
                Some(true) => ProviderStatus::Reachable,
                Some(false) => ProviderStatus::Unreachable,
                None => ProviderStatus::Checking,
            }
        }
    }

    pub fn update_provider_reachability(&mut self, provider_id: &str, reachable: bool) {
        self.local_reachability
            .insert(provider_id.to_string(), reachable);
    }

    pub fn provider_status_label(&self, entry: &ProviderSpec) -> &'static str {
        self.provider_status(entry).label()
    }

    pub fn provider_configured(&self, entry: &ProviderSpec) -> bool {
        self.env_configured.contains(entry.id.as_str())
            || self
                .provider_credentials
                .get(entry.id.as_str())
                .is_some_and(ProviderCredential::has_auth_material)
    }

    pub fn provider_uses_chatgpt_oauth(entry: &ProviderSpec) -> bool {
        entry.id == "chatgpt" && entry.api_format == ApiFormat::ChatGptResponses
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
        self.selected_model = choice_index::previous(self.selected_model, len);
    }

    pub fn select_next_model(&mut self) {
        let len = self.filtered_models().len();
        self.selected_model = choice_index::next(self.selected_model, len);
    }

    pub fn clamp_model_selection(&mut self) {
        let len = self.filtered_models().len();
        self.selected_model = choice_index::clamp(self.selected_model, len);
    }

    pub fn connection_for_model(&self, model: &str) -> Result<Connection, String> {
        self.pending_connection
            .as_ref()
            .ok_or_else(|| "No connection is pending".to_string())
            .and_then(|draft| draft.with_model(model))
    }

    pub fn pending_connection(&self) -> Option<&ConnectionDraft> {
        self.pending_connection.as_ref()
    }

    pub fn replace_pending_connection(&mut self, draft: ConnectionDraft) {
        self.pending_connection = Some(draft);
    }

    pub(super) fn insert_paste_text(&mut self, text: &str) -> bool {
        match self.stage {
            LoginStage::ProviderApiKey | LoginStage::OAuthBrowserCode => {
                self.api_key.insert_str(text);
                true
            }
            LoginStage::ProviderList => {
                self.provider_filter.insert_str(text);
                self.clamp_provider_selection();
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
            LoginStage::Validating | LoginStage::OAuthMethod | LoginStage::OAuthDeviceCode => false,
        }
    }

    fn provider_connection_draft(&self, entry: &ProviderSpec) -> Result<ConnectionDraft, String> {
        let auth = if entry.requires_auth() {
            if let Some(credential) = self.provider_credentials.get(entry.id.as_str()) {
                let mut auth = AuthStore::no_credentials();
                auth.insert_provider_credential(entry.id.clone(), credential.clone());
                auth
            } else if self.env_configured.contains(entry.id.as_str()) {
                AuthStore::environment()
            } else {
                return Err(format!("Credentials are required for {}", entry.name));
            }
        } else {
            AuthStore::no_credentials()
        };

        Ok(ConnectionDraft::new(entry.clone(), auth))
    }

    fn error_return_stage(&self) -> LoginStage {
        match self.pending_connection {
            Some(ref draft) if draft.provider_id().starts_with("custom-") => {
                LoginStage::CustomCredentials
            }
            Some(_) | None => LoginStage::ProviderList,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthLoginMethod {
    DeviceCode,
    BrowserCode,
}

impl OAuthLoginMethod {
    const fn previous(self) -> Self {
        match self {
            Self::DeviceCode => Self::BrowserCode,
            Self::BrowserCode => Self::DeviceCode,
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::DeviceCode => Self::BrowserCode,
            Self::BrowserCode => Self::DeviceCode,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::DeviceCode => "Device code login (headless)",
            Self::BrowserCode => "Browser login (default)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginField {
    Name,
    BaseUrl,
    ApiKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginStage {
    ProviderList,
    ProviderApiKey,

    OAuthMethod,
    OAuthBrowserCode,
    CustomCredentials,
    Validating,

    OAuthDeviceCode,
    ModelPicker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderStatus {
    Configured,
    Unconfigured,
    Checking,
    Reachable,
    Unreachable,
}

impl ProviderStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::Unconfigured => "unconfigured",
            Self::Checking => "checking",
            Self::Reachable => "reachable",
            Self::Unreachable => "unreachable",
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
    fn provider_list_is_default_stage() {
        let overlay = LoginOverlay::new(1);

        assert_eq!(overlay.stage, LoginStage::ProviderList);
    }

    #[test]
    fn provider_filter_limits_choices_and_clamps_selection() {
        let mut overlay = LoginOverlay::new(1);
        overlay.selected_provider = overlay.provider_choice_count() - 1;
        overlay.provider_filter.insert_str("openrouter");

        overlay.clamp_provider_selection();

        let providers = overlay.filtered_providers();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].id, "openrouter");
        assert_eq!(overlay.selected_provider, 0);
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

        assert_eq!(draft.provider_id(), "openrouter");
    }

    #[test]
    fn custom_connection_blank_key_uses_no_auth() {
        let mut overlay = LoginOverlay::new(1);
        overlay.open_custom_connection();
        overlay.name.insert_str("Local");
        overlay.base_url.insert_str("http://localhost:11434");

        let draft = overlay.custom_connection_draft().unwrap();

        assert_eq!(draft.provider().auth, AuthRequirement::None);
    }
}
