use mimir_provider::registry::{
    ApiFormat, AuthRequirement, AuthStore, ProviderCredential, ProviderSpec,
    normalize_openai_chat_base_url,
};

use crate::oauth::chatgpt::{AuthorizationFlow, DeviceCodeInfo};

use crate::llm::connection::ConnectionDraft;
use crate::state::TextEditor;

const CUSTOM_PROVIDER_PREFIX: &str = "custom-";

/// Provider setup inside the model dialog. A native provider stays pinned for the whole setup;
/// `provider` is `None` for a custom provider.
#[derive(Debug, Clone)]
pub struct LoginOverlay {
    pub provider: Option<ProviderSpec>,
    /// The saved custom provider this form edits. Its ID stays fixed when the name changes.
    pub editing: Option<ProviderSpec>,
    pub name: TextEditor,
    pub base_url: TextEditor,
    pub api_key: TextEditor,
    pub active_field: LoginField,
    pub stage: LoginStage,
    pub request_id: u64,
    /// Models validated for a custom draft. The draft is saved only when one is selected.
    pub models: Vec<mimir_provider::DiscoveredModel>,
    pub oauth_device_code: Option<DeviceCodeInfo>,

    pub oauth_method: OAuthLoginMethod,
    pub oauth_authorization_url: Option<String>,
    pub oauth_authorization_verifier: Option<String>,
    pub oauth_authorization_state: Option<String>,

    pub pending_connection: Option<ConnectionDraft>,
    pub error: Option<String>,
}

impl LoginOverlay {
    pub fn for_provider(provider: ProviderSpec) -> Self {
        let oauth = Self::provider_uses_chatgpt_oauth(&provider);
        let mut login = Self::blank(Some(provider));
        if oauth {
            login.open_oauth_method_picker();
        } else {
            login.open_provider_api_key();
        }
        login
    }

    pub fn custom() -> Self {
        let mut login = Self::blank(None);
        login.open_custom_connection();
        login
    }

    /// Whether the custom form can round-trip a saved provider: one it created, still in the
    /// only API format it writes.
    pub fn edits_custom(provider: &ProviderSpec) -> bool {
        provider.id.starts_with(CUSTOM_PROVIDER_PREFIX)
            && provider.api_format == ApiFormat::OpenAiChatCompletions
    }

    /// The custom form prefilled from a saved provider. The key field starts blank because the
    /// saved key is never shown; leaving it blank keeps that key.
    pub fn edit_custom(provider: ProviderSpec) -> Self {
        let mut login = Self::blank(None);
        login.name.insert_str(&provider.name);
        login.base_url.insert_str(&provider.base_url);
        login.editing = Some(provider);
        login.open_custom_connection();
        login
    }

    fn blank(provider: Option<ProviderSpec>) -> Self {
        Self {
            provider,
            editing: None,
            name: TextEditor::new(),
            base_url: TextEditor::new(),
            api_key: TextEditor::new(),
            active_field: LoginField::Name,
            stage: LoginStage::CustomCredentials,
            request_id: 0,
            models: Vec::new(),
            oauth_device_code: None,

            oauth_method: OAuthLoginMethod::BrowserCode,
            oauth_authorization_url: None,
            oauth_authorization_verifier: None,
            oauth_authorization_state: None,

            pending_connection: None,
            error: None,
        }
    }

    pub fn provider_name(&self) -> String {
        self.provider
            .as_ref()
            .or(self.editing.as_ref())
            .map_or_else(
                || {
                    self.custom_provider_name()
                        .unwrap_or_else(|_| "Custom provider".to_string())
                },
                |provider| provider.name.clone(),
            )
    }

    pub const fn is_custom(&self) -> bool {
        self.provider.is_none()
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

    /// The provider the form describes. An edit keeps the saved provider's other settings, and
    /// `saved` is its stored credential, which a blank key field keeps. Only a live listing
    /// validates it, so models saved for an old endpoint never vouch for a new one.
    pub fn custom_connection_draft(
        &self,
        saved: Option<ProviderCredential>,
    ) -> Result<ConnectionDraft, String> {
        let provider_id = self.custom_provider_id()?;
        let name = self.custom_provider_name()?;
        let base_url = normalize_openai_chat_base_url(&self.base_url.text())
            .map_err(|error| error.to_string())?;
        let (mut provider, mut auth_store) = match &self.editing {
            Some(provider) => (provider.clone(), AuthStore::environment()),
            None => (
                ProviderSpec {
                    id: String::new(),
                    name: String::new(),
                    base_url: String::new(),
                    api_format: ApiFormat::OpenAiChatCompletions,

                    credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
                    auth: AuthRequirement::None,
                    env_keys: Vec::new(),
                    headers: Vec::new(),
                    cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
                    cache_hints_configured: false,
                    default_model: String::new(),
                    models: std::sync::Arc::default(),
                },
                AuthStore::no_credentials(),
            ),
        };
        provider.id = provider_id;
        provider.name = name;
        provider.base_url = base_url;
        if let Some(credential) = self
            .custom_api_key()
            .map(ProviderCredential::api_key)
            .or(saved)
        {
            provider.auth = AuthRequirement::Required;
            auth_store.insert_provider_credential(provider.id.clone(), credential);
        }
        Ok(ConnectionDraft::new(provider, auth_store).require_live_models())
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
        if let Some(provider) = &self.editing {
            return Ok(provider.id.clone());
        }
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
            Ok(format!("{CUSTOM_PROVIDER_PREFIX}{slug}"))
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

    /// Returns to the stage that collects this provider's input and reports the error there.
    pub fn show_error(&mut self, error: impl Into<String>) {
        self.stage = self.form_stage();
        self.pending_connection = None;
        self.error = Some(error.into());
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

    pub fn provider_uses_chatgpt_oauth(entry: &ProviderSpec) -> bool {
        entry.id == "chatgpt" && entry.api_format == ApiFormat::ChatGptResponses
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
            .provider
            .as_ref()
            .ok_or_else(|| "No provider selected".to_string())?;
        let key_text = self.api_key.text();
        let key = key_text.trim();
        if key.is_empty() {
            return Err(format!("API key is required for {}", entry.name));
        }
        Ok((entry.id.clone(), key.to_string()))
    }

    /// The pinned provider with a credential that has already been saved.
    pub fn provider_draft(
        &self,
        credential: ProviderCredential,
    ) -> Result<ConnectionDraft, String> {
        let entry = self
            .provider
            .as_ref()
            .ok_or_else(|| "No provider selected".to_string())?;
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_credential(entry.id.clone(), credential);
        Ok(ConnectionDraft::new(entry.clone(), auth))
    }

    pub fn pending_connection(&self) -> Option<&ConnectionDraft> {
        self.pending_connection.as_ref()
    }

    pub(super) fn insert_paste_text(&mut self, text: &str) -> bool {
        match self.stage {
            LoginStage::ProviderApiKey | LoginStage::OAuthBrowserCode => {
                self.api_key.insert_str(text);
                true
            }
            LoginStage::CustomCredentials => {
                self.active_editor_mut().insert_str(text);
                true
            }
            LoginStage::Validating | LoginStage::OAuthMethod | LoginStage::OAuthDeviceCode => false,
        }
    }

    pub(crate) fn form_stage(&self) -> LoginStage {
        match &self.provider {
            None => LoginStage::CustomCredentials,
            Some(provider) if Self::provider_uses_chatgpt_oauth(provider) => {
                LoginStage::OAuthMethod
            }
            Some(_) => LoginStage::ProviderApiKey,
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
    ProviderApiKey,

    OAuthMethod,
    OAuthBrowserCode,
    CustomCredentials,
    Validating,

    OAuthDeviceCode,
}

#[cfg(test)]
mod tests {
    use mimir_provider::registry::ProviderRegistry;

    use super::*;

    fn builtin(id: &str) -> ProviderSpec {
        ProviderRegistry::builtin()
            .provider(id)
            .expect("builtin provider should exist")
            .clone()
    }

    #[test]
    fn login_api_key_is_visible_text() {
        let overlay = LoginOverlay::custom();

        assert_eq!(overlay.api_key.mask_char(), None);
    }

    #[test]
    fn provider_setup_starts_at_its_credential_stage() {
        assert_eq!(
            LoginOverlay::for_provider(builtin("openrouter")).stage,
            LoginStage::ProviderApiKey
        );
        assert_eq!(
            LoginOverlay::for_provider(builtin("chatgpt")).stage,
            LoginStage::OAuthMethod
        );
        assert_eq!(LoginOverlay::custom().stage, LoginStage::CustomCredentials);
    }

    #[test]
    fn pinned_provider_requires_key_entry() {
        let mut overlay = LoginOverlay::for_provider(builtin("openrouter"));
        assert_eq!(
            overlay.entered_provider_api_key().unwrap_err(),
            "API key is required for OpenRouter"
        );

        overlay.api_key.insert_str(" key ");

        assert_eq!(
            overlay.entered_provider_api_key().unwrap(),
            ("openrouter".to_string(), "key".to_string())
        );
        let draft = overlay
            .provider_draft(ProviderCredential::api_key("key"))
            .unwrap();
        assert_eq!(draft.provider_id(), "openrouter");
    }

    #[test]
    fn custom_connection_blank_key_uses_no_auth() {
        let mut overlay = LoginOverlay::custom();
        overlay.name.insert_str("Local");
        overlay.base_url.insert_str("http://localhost:11434");

        let draft = overlay.custom_connection_draft(None).unwrap();

        assert_eq!(draft.provider().auth, AuthRequirement::None);
        assert_eq!(draft.provider_id(), "custom-local");
    }

    fn saved_custom() -> ProviderSpec {
        let mut provider = builtin("openrouter");
        provider.id = "custom-local".to_string();
        provider.name = "Local".to_string();
        provider.base_url = "http://localhost:11434/v1".to_string();
        provider.api_format = ApiFormat::OpenAiChatCompletions;
        provider.auth = AuthRequirement::Required;
        provider.models = vec![mimir_provider::registry::ModelSpec::new("model-a")].into();
        provider
    }

    fn resolved_key(draft: &ConnectionDraft) -> String {
        let connection = draft.with_model("model-a").unwrap();
        match &connection.resolved().unwrap().auth {
            mimir_provider::registry::ResolvedAuth::ApiKey(key)
            | mimir_provider::registry::ResolvedAuth::Bearer(key) => key.clone(),
            other => panic!("expected an API key, got {other:?}"),
        }
    }

    #[test]
    fn only_form_created_chat_providers_are_editable() {
        assert!(LoginOverlay::edits_custom(&saved_custom()));
        assert!(!LoginOverlay::edits_custom(&builtin("openrouter")));
        let mut responses = saved_custom();
        responses.api_format = ApiFormat::OpenAiResponses;
        assert!(!LoginOverlay::edits_custom(&responses));
    }

    #[test]
    fn custom_edit_keeps_its_id_and_the_saved_key_when_the_key_is_blank() {
        let mut edit = LoginOverlay::edit_custom(saved_custom());
        assert_eq!(edit.name.text(), "Local");
        assert_eq!(edit.base_url.text(), "http://localhost:11434/v1");
        assert_eq!(edit.api_key.text(), "", "the saved key is never shown");
        edit.name.clear();
        edit.name.insert_str("Renamed box");
        edit.base_url.clear();
        edit.base_url.insert_str("http://10.0.0.2:8080");

        let draft = edit
            .custom_connection_draft(Some(ProviderCredential::api_key("sk-saved")))
            .unwrap();

        assert_eq!(draft.provider_id(), "custom-local");
        assert_eq!(draft.provider().name, "Renamed box");
        assert_eq!(draft.provider().base_url, "http://10.0.0.2:8080/v1");
        assert_eq!(draft.provider().auth, AuthRequirement::Required);
        assert_eq!(
            edit.provider_name(),
            "Local",
            "the title keeps the saved name"
        );
        assert_eq!(resolved_key(&draft), "sk-saved");

        edit.api_key.insert_str("sk-new");
        let draft = edit
            .custom_connection_draft(Some(ProviderCredential::api_key("sk-saved")))
            .unwrap();
        assert_eq!(resolved_key(&draft), "sk-new");
    }

    #[test]
    fn errors_return_to_the_form_that_collects_input() {
        let mut custom = LoginOverlay::custom();
        custom.name.insert_str("Local");
        custom.base_url.insert_str("http://localhost:11434");
        let draft = custom.custom_connection_draft(None).unwrap();
        custom.begin_validating(3, draft);
        custom.show_error("unreachable");
        assert_eq!(custom.stage, LoginStage::CustomCredentials);
        assert_eq!(custom.name.text(), "Local");
        assert!(custom.pending_connection.is_none());

        let mut oauth = LoginOverlay::for_provider(builtin("chatgpt"));
        oauth.begin_oauth_device_login(4);
        oauth.show_error("denied");
        assert_eq!(oauth.stage, LoginStage::OAuthMethod);
        assert_eq!(oauth.error.as_deref(), Some("denied"));
    }
}
