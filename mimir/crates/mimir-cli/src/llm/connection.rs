use std::{collections::HashMap, hash::BuildHasher};

use cersei_provider::{
    Provider,
    registry::{
        ApiFormat, AuthRequirement, AuthStore, ModelRow, ProviderCredential, ProviderRegistry,
        ProviderSpec, ResolvedModel,
    },
};
use cersei_types::CerseiError;

#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionDraft {
    provider: ProviderSpec,
    auth: AuthStore,
    accept_listed_models: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Connection {
    resolved: ResolvedModel,
}

impl ConnectionDraft {
    pub fn new(provider: ProviderSpec, auth: AuthStore) -> Self {
        Self {
            provider,
            auth,
            accept_listed_models: false,
        }
    }

    pub fn accept_listed_models(mut self) -> Self {
        self.accept_listed_models = true;
        self
    }

    pub fn provider_id(&self) -> &str {
        &self.provider.id
    }

    pub fn provider(&self) -> &ProviderSpec {
        &self.provider
    }

    pub fn with_model(&self, model: impl Into<String>) -> Result<Connection, String> {
        let model = model.into();
        let registry = ProviderRegistry::with_configured([self.provider.clone()]);
        let resolved = registry
            .resolve_model(&self.provider.id, &model, &self.auth)
            .map_err(|error| error.to_string())?;
        Ok(Connection { resolved })
    }

    pub fn status_label(&self) -> String {
        self.provider.name.clone()
    }

    pub fn model_display(&self, model: &str) -> String {
        if self.provider.id == "openrouter" {
            format!("{}/{model}", self.provider.id)
        } else {
            model.to_string()
        }
    }
}

impl Connection {
    pub fn provider_id(&self) -> &str {
        self.resolved.provider_id()
    }

    pub fn model(&self) -> &str {
        self.resolved.model_id()
    }

    pub fn resolved(&self) -> &ResolvedModel {
        &self.resolved
    }

    pub fn context_window(&self) -> u64 {
        self.resolved.context_window().unwrap_or_default()
    }

    pub fn max_output_tokens(&self) -> Option<u32> {
        self.resolved.max_output_tokens()
    }

    pub fn display_label(&self) -> String {
        format!("{}/{}", self.provider_id(), self.model())
    }

    pub fn build_provider(&self) -> Box<dyn Provider> {
        ProviderRegistry::build_provider(&self.resolved)
    }

    pub fn model_supports_thinking(&self) -> bool {
        self.resolved.capabilities().thinking
    }

    pub fn model_supports_image_input(&self) -> bool {
        self.resolved.supports_image_input()
    }
}

pub fn registry_for_session(session_config: &crate::session::SessionConfig) -> ProviderRegistry {
    ProviderRegistry::with_configured(session_config.custom_providers.values().cloned())
}

pub fn environment_default_connection_for_session(
    session_config: &crate::session::SessionConfig,
) -> Result<Connection, String> {
    let registry = registry_for_session(session_config);
    environment_default_connection_from_registry(&registry)
}

fn environment_default_connection_from_registry(
    registry: &ProviderRegistry,
) -> Result<Connection, String> {
    let auth = AuthStore::environment();
    environment_default_connection_with_auth(registry, &auth)
}

fn environment_default_connection_with_auth(
    registry: &ProviderRegistry,
    auth: &AuthStore,
) -> Result<Connection, String> {
    let available = registry
        .available_providers(auth)
        .into_iter()
        .filter(|entry| environment_default_model(entry).is_some())
        .collect::<Vec<_>>();
    let entry = available
        .iter()
        .copied()
        .find(|entry| entry.requires_auth())
        .or_else(|| available.first().copied())
        .ok_or_else(|| no_environment_default_message(registry))?;
    let model = environment_default_model(entry)
        .ok_or_else(|| format!("No models registered for {}", entry.name))?;
    let resolved = registry
        .resolve_model(&entry.id, &model, auth)
        .map_err(|error| error.to_string())?;
    Ok(Connection { resolved })
}

pub fn saved_default_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Result<Option<Connection>, String> {
    let Some(provider_id) = session_config.default_provider.as_deref() else {
        return Ok(None);
    };
    let Some(model) = session_config.default_model.as_deref() else {
        return Ok(None);
    };

    connection_for_saved_model(provider_id, model, session_config, credentials).map(Some)
}

pub fn classifier_connection<S: BuildHasher>(
    main: &Connection,
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Result<Option<Connection>, String> {
    let Some(classifier) = &session_config.classifier else {
        return Ok(Some(main.clone()));
    };
    let provider_id = classifier.provider.as_deref().unwrap_or(main.provider_id());
    connection_for_saved_model(provider_id, &classifier.model, session_config, credentials)
        .map(Some)
}

pub fn configured_summary_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> (Option<Connection>, Option<String>) {
    let Some(summary_model) = &session_config.summary_model else {
        return (None, None);
    };
    match connection_for_saved_model(
        &summary_model.provider,
        &summary_model.model,
        session_config,
        credentials,
    ) {
        Ok(connection) => (Some(connection), None),
        Err(error) => (
            None,
            Some(format!(
                "summary model {}/{} unavailable; using active model: {error}",
                summary_model.provider, summary_model.model
            )),
        ),
    }
}

pub fn first_available_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Option<Connection> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let mut rows = registry.available_model_rows(&auth);
    rows.sort_by_key(|row| {
        (
            !row.is_default,
            row.provider_name.clone(),
            row.model_name
                .clone()
                .unwrap_or_else(|| row.model_id.clone()),
        )
    });
    for row in rows {
        if session_config
            .hidden_models
            .get(&row.provider_id)
            .is_some_and(|models| models.iter().any(|model| model == &row.model_id))
        {
            continue;
        }
        if let Ok(resolved) = registry.resolve_model(&row.provider_id, &row.model_id, &auth) {
            return Some(Connection { resolved });
        }
    }
    None
}

pub fn connection_for_saved_model<SAuth: BuildHasher>(
    provider_id: &str,
    model: &str,
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Result<Connection, String> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let resolved = registry
        .resolve_model(provider_id, model, &auth)
        .map_err(|error| error.to_string())?;
    Ok(Connection { resolved })
}

pub fn selectable_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    registry.available_model_rows(&auth)
}

#[cfg(test)]
pub fn registry_model_ids(provider_id: &str) -> Result<Vec<String>, String> {
    let registry = ProviderRegistry::builtin();
    let provider = registry
        .provider(provider_id)
        .ok_or_else(|| format!("Unknown provider: '{provider_id}'"))?;
    let models = registry_model_rows(provider);
    if models.is_empty() {
        Err(format!("No models registered for {}", provider.name))
    } else {
        Ok(models)
    }
}

fn environment_default_model(entry: &ProviderSpec) -> Option<String> {
    let default_model = entry.default_model.trim();
    if !default_model.is_empty() && entry.model(default_model).is_some() {
        return Some(default_model.to_string());
    }
    entry.models.first().map(|model| model.id.clone())
}

fn no_environment_default_message(registry: &ProviderRegistry) -> String {
    let env_keys = registry
        .providers()
        .iter()
        .flat_map(|entry| entry.env_keys.iter().map(String::as_str))
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        "No provider is configured. Set one of: {env_keys}. Local providers must be running before Mimir can auto-select them."
    )
}

pub async fn fetch_models(draft: ConnectionDraft) -> Result<Vec<String>, String> {
    if supports_live_model_listing(draft.provider.api_format) {
        match list_provider_models(&draft).await {
            Ok(models) => {
                if !models.is_empty() {
                    return Ok(models);
                }
            }
            Err(error) if blocks_model_fallback(&draft.provider, &error) => {
                return Err(format!(
                    "Could not authenticate with {} while fetching models: {error}",
                    draft.provider.name
                ));
            }
            Err(_) => {}
        }
    }

    let models = registry_model_rows(&draft.provider);
    if models.is_empty() {
        Err(format!("No models registered for {}", draft.provider.name))
    } else {
        Ok(models)
    }
}

pub async fn fetch_listed_models(draft: ConnectionDraft) -> Result<Vec<String>, String> {
    if !supports_live_model_listing(draft.provider.api_format) {
        return Err(format!(
            "{} does not expose an OpenAI-compatible model listing",
            draft.provider.name
        ));
    }
    let models = list_provider_models(&draft)
        .await
        .map_err(|error| error.to_string())?;
    if models.is_empty() {
        Err(format!(
            "{} returned an empty model listing",
            draft.provider.name
        ))
    } else {
        Ok(models)
    }
}

async fn list_provider_models(draft: &ConnectionDraft) -> cersei_types::Result<Vec<String>> {
    let mut provider = draft.provider.clone();
    provider.api_format = ApiFormat::OpenAiChatCompletions;
    let listing = ProviderRegistry::build_provider_for_listing(&provider, &draft.auth)?;
    listing
        .list_models()
        .await
        .map(|models| listed_model_rows(draft, models))
}

pub(crate) const fn supports_live_model_listing(api_format: ApiFormat) -> bool {
    matches!(
        api_format,
        ApiFormat::OpenAiChatCompletions | ApiFormat::OpenAiResponses
    )
}

fn registry_model_rows(provider: &ProviderSpec) -> Vec<String> {
    normalize_models(provider.models.iter().map(|model| model.id.clone()))
}

fn listed_model_rows(
    draft: &ConnectionDraft,
    models: impl IntoIterator<Item = String>,
) -> Vec<String> {
    if draft.accept_listed_models {
        normalize_models(models)
    } else {
        filter_registered_models(&draft.provider, models)
    }
}

fn filter_registered_models(
    provider: &ProviderSpec,
    models: impl IntoIterator<Item = String>,
) -> Vec<String> {
    normalize_models(models)
        .into_iter()
        .filter(|model| provider.model(model).is_some())
        .collect()
}

fn normalize_models(models: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut models = models
        .into_iter()
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty())
        .collect::<Vec<_>>();
    models.sort();
    models.dedup();
    models
}

fn blocks_model_fallback(provider: &ProviderSpec, error: &CerseiError) -> bool {
    provider.auth == AuthRequirement::Required && is_auth_error(error)
}

fn is_auth_error(error: &CerseiError) -> bool {
    matches!(
        error,
        CerseiError::Auth(_)
            | CerseiError::ProviderStatus {
                status: 401 | 403,
                ..
            }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_provider::registry::ModelSpec;

    fn openai_proxy_provider() -> ProviderSpec {
        ProviderSpec {
            id: "openai".to_string(),
            name: "OpenAI Proxy".to_string(),
            base_url: "http://localhost:11434/v1".to_string(),
            api_format: ApiFormat::OpenAiChatCompletions,

            credential_kind: cersei_provider::registry::CredentialKind::ApiKey,
            auth: AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: cersei_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: "custom-default".to_string(),
            models: vec![ModelSpec::new("custom-default")],
        }
    }

    #[test]
    fn discovered_models_are_filtered_to_catalog_rows() {
        let provider = openai_proxy_provider();

        let models = filter_registered_models(
            &provider,
            [
                "custom-default".to_string(),
                "custom-default".to_string(),
                " custom-default ".to_string(),
                "unknown-live-model".to_string(),
            ],
        );

        assert_eq!(models, ["custom-default"]);
    }

    #[test]
    fn listed_models_require_draft_opt_in() {
        let mut provider = openai_proxy_provider();
        provider.default_model.clear();
        provider.models.clear();
        let draft = ConnectionDraft::new(provider, AuthStore::no_credentials());

        let filtered = listed_model_rows(
            &draft,
            [
                "live-b".to_string(),
                " live-a ".to_string(),
                "live-b".to_string(),
            ],
        );
        let accepted = listed_model_rows(
            &draft.accept_listed_models(),
            [
                "live-b".to_string(),
                " live-a ".to_string(),
                "live-b".to_string(),
            ],
        );

        assert!(filtered.is_empty());
        assert_eq!(accepted, ["live-a", "live-b"]);
    }

    #[tokio::test]
    async fn responses_custom_provider_fetch_uses_live_model_listing() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let addr = listener
            .local_addr()
            .expect("test server address should be available");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener
                .accept()
                .await
                .expect("test server should accept one request");
            let mut request = [0_u8; 1024];
            let _ = stream
                .read(&mut request)
                .await
                .expect("request should be readable");
            let body = r#"{"data":[{"id":"live-b"},{"id":" live-a "},{"id":"live-b"},{"id":""}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should be written");
        });
        let mut provider = openai_proxy_provider();
        provider.id = "custom-anyllm".to_string();
        provider.name = "AnyLLM".to_string();
        provider.base_url = format!("http://{addr}/v1");
        provider.api_format = ApiFormat::OpenAiResponses;
        provider.default_model.clear();
        provider.models.clear();
        let draft =
            ConnectionDraft::new(provider, AuthStore::no_credentials()).accept_listed_models();

        let models = fetch_models(draft)
            .await
            .expect("live model listing should be used");

        assert_eq!(models, ["live-a", "live-b"]);
        server.await.expect("test server should finish");
    }

    #[test]
    fn connection_preserves_raw_openrouter_model_id() {
        let mut provider = openai_proxy_provider();
        provider.id = "openrouter".to_string();
        provider.name = "OpenRouter".to_string();
        provider.default_model = "anthropic/claude-sonnet-4.5".to_string();
        provider.models = vec![ModelSpec::new("anthropic/claude-sonnet-4.5")];
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        let draft = ConnectionDraft::new(provider, auth);

        let connection = draft.with_model("anthropic/claude-sonnet-4.5").unwrap();

        assert_eq!(connection.model(), "anthropic/claude-sonnet-4.5");
        assert_eq!(
            connection.display_label(),
            "openrouter/anthropic/claude-sonnet-4.5"
        );
        assert_eq!(
            draft.model_display("anthropic/claude-sonnet-4.5"),
            "openrouter/anthropic/claude-sonnet-4.5"
        );
    }

    #[test]
    fn selectable_rows_replace_builtin_provider_ids() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.auth = AuthRequirement::Required;
        provider.env_keys = vec!["OPENAI_API_KEY".to_string()];
        config
            .custom_providers
            .insert("openai".to_string(), provider);
        let mut credentials = HashMap::<String, ProviderCredential>::new();
        credentials.insert("openai".to_string(), ProviderCredential::api_key("key"));

        let rows = selectable_model_rows(&config, &credentials);
        let openai_models = rows
            .iter()
            .filter(|row| row.provider_id == "openai")
            .map(|row| row.model_id.as_str())
            .collect::<Vec<_>>();

        assert!(!openai_models.contains(&"gpt-4o"));
        assert!(openai_models.contains(&"custom-default"));
        assert!(rows.iter().any(|row| row.provider_id == "openai"
            && row.model_id == "custom-default"
            && row.is_default));
    }

    #[test]
    fn first_available_connection_prefers_provider_default() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.auth = AuthRequirement::Required;
        provider.env_keys = vec!["OPENAI_API_KEY".to_string()];
        config
            .custom_providers
            .insert("openai".to_string(), provider);
        let mut credentials = HashMap::<String, ProviderCredential>::new();
        credentials.insert("openai".to_string(), ProviderCredential::api_key("key"));

        let connection = first_available_connection(&config, &credentials).unwrap();

        assert_eq!(connection.provider_id(), "openai");
        assert_eq!(connection.model(), "custom-default");
        assert_eq!(
            connection.resolved().api_format,
            ApiFormat::OpenAiChatCompletions
        );
    }

    #[test]
    fn classifier_connection_defaults_to_main_connection() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        config
            .custom_providers
            .insert("openai".to_string(), openai_proxy_provider());
        let auth = HashMap::<String, ProviderCredential>::new();
        let main = connection_for_saved_model("openai", "custom-default", &config, &auth)
            .expect("main connection should resolve");

        let classifier = classifier_connection(&main, &config, &auth)
            .expect("classifier connection should resolve")
            .expect("classifier should default to the main connection");

        assert_eq!(classifier, main);
    }
    #[test]
    fn absent_summary_connection_preserves_active_model_fallback() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let auth = HashMap::<String, ProviderCredential>::new();

        let (summary, warning) = configured_summary_connection(&config, &auth);

        assert!(summary.is_none());
        assert!(warning.is_none());
    }

    #[test]
    fn explicit_summary_connection_uses_configured_saved_model() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let main_provider = openai_proxy_provider();
        let mut summary_provider = openai_proxy_provider();
        summary_provider.id = "summary-provider".to_string();
        summary_provider.name = "Summary Provider".to_string();
        summary_provider.default_model = "summary-model".to_string();
        let mut summary_model = ModelSpec::new("summary-model");
        summary_model.max_output_tokens = Some(128);
        summary_provider.models = vec![summary_model];
        config
            .custom_providers
            .insert(main_provider.id.clone(), main_provider);
        config
            .custom_providers
            .insert(summary_provider.id.clone(), summary_provider);
        config.summary_model = Some(crate::session::SummaryModelSettings {
            provider: "summary-provider".to_string(),
            model: "summary-model".to_string(),
            thinking_effort: None,
        });
        let auth = HashMap::<String, ProviderCredential>::new();
        let main = connection_for_saved_model("openai", "custom-default", &config, &auth)
            .expect("main connection should resolve");

        let (summary, warning) = configured_summary_connection(&config, &auth);
        let summary = summary.expect("explicit summary model should resolve");

        assert_eq!(summary.provider_id(), "summary-provider");
        assert_eq!(summary.model(), "summary-model");
        assert_eq!(summary.max_output_tokens(), Some(128));
        assert!(warning.is_none());
        assert_eq!(main.provider_id(), "openai");
        assert_eq!(main.model(), "custom-default");
    }

    #[test]
    fn invalid_explicit_summary_connection_warns_and_preserves_active_model_fallback() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        config.summary_model = Some(crate::session::SummaryModelSettings {
            provider: "missing-provider".to_string(),
            model: "missing-model".to_string(),
            thinking_effort: None,
        });
        let auth = HashMap::<String, ProviderCredential>::new();

        let (summary, warning) = configured_summary_connection(&config, &auth);

        assert!(summary.is_none());
        assert_eq!(
            warning.as_deref(),
            Some(
                "summary model missing-provider/missing-model unavailable; using active model: Configuration error: Unknown provider: 'missing-provider'"
            )
        );
    }

    #[test]
    fn builtin_transport_profiles_do_not_invent_models() {
        let error = registry_model_ids("openrouter").unwrap_err();

        assert!(error.contains("No models registered"));
    }

    #[test]
    fn listing_provider_builds_without_registered_models() {
        let mut provider = openai_proxy_provider();
        provider.default_model.clear();
        provider.models.clear();

        let listing_provider =
            ProviderRegistry::build_provider_for_listing(&provider, &AuthStore::no_credentials());

        assert!(listing_provider.is_ok());
    }

    #[test]
    fn environment_default_model_comes_from_catalog_metadata() {
        let entry = openai_proxy_provider();

        assert_eq!(
            environment_default_model(&entry).as_deref(),
            Some("custom-default")
        );
    }

    #[test]
    fn credentialed_provider_without_models_is_not_an_environment_default() {
        let mut provider = openai_proxy_provider();
        provider.default_model.clear();
        provider.models.clear();
        let registry = ProviderRegistry::with_configured([provider]);
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openai", "key");

        let error = environment_default_connection_with_auth(&registry, &auth)
            .expect_err("an empty provider must be skipped");

        assert!(error.contains("No provider is configured"));
    }

    #[test]
    fn keyed_auth_errors_block_model_fallback() {
        let registry = ProviderRegistry::builtin();
        let entry = registry.provider("openrouter").unwrap();
        let error = CerseiError::ProviderStatus {
            status: 401,
            message: "missing auth".to_string(),
        };

        assert!(blocks_model_fallback(entry, &error));
    }

    #[test]
    fn keyed_non_auth_errors_allow_model_fallback() {
        let registry = ProviderRegistry::builtin();
        let entry = registry.provider("openrouter").unwrap();
        let error = CerseiError::ProviderStatus {
            status: 503,
            message: "try later".to_string(),
        };

        assert!(!blocks_model_fallback(entry, &error));
    }
}
