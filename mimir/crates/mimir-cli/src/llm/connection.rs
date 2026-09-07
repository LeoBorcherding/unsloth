use std::{
    collections::HashMap,
    hash::BuildHasher,
    sync::{Arc, OnceLock},
    time::Duration,
};

use mimir_provider::{
    Provider,
    registry::{
        ApiFormat, AuthStore, ModelRow, ProviderCredential, ProviderRegistry, ProviderSpec,
        ResolvedModel,
    },
};
use mimir_types::MimirError;

use tokio_util::sync::CancellationToken;

const MODEL_LIST_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionDraft {
    provider: ProviderSpec,
    auth: AuthStore,
    refresh_live_models: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedModels {
    pub models: Vec<String>,
    pub live: bool,
}

#[derive(Clone)]
pub struct Connection {
    resolved: ResolvedModel,
    provider: Arc<OnceLock<Arc<dyn Provider>>>,
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connection")
            .field("resolved", &self.resolved)
            .finish_non_exhaustive()
    }
}

impl PartialEq for Connection {
    fn eq(&self, other: &Self) -> bool {
        self.resolved == other.resolved
    }
}

impl ConnectionDraft {
    pub fn new(provider: ProviderSpec, auth: AuthStore) -> Self {
        Self {
            provider,
            auth,
            refresh_live_models: true,
        }
    }

    pub fn use_cached_models(mut self) -> Self {
        self.refresh_live_models = false;
        self
    }

    pub fn with_provider(&self, provider: ProviderSpec) -> Self {
        Self {
            provider,
            auth: self.auth.clone(),
            refresh_live_models: self.refresh_live_models,
        }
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
        Ok(Connection {
            resolved,
            provider: Arc::default(),
        })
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

    pub fn provider(&self) -> Arc<dyn Provider> {
        Arc::clone(
            self.provider
                .get_or_init(|| Arc::from(ProviderRegistry::build_provider(&self.resolved))),
        )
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

const PERPLEXITY_PROVIDER_ID: &str = "perplexity";

pub(crate) fn model_provider_is_enabled<S: BuildHasher>(
    provider_id: &str,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> bool {
    provider_id != PERPLEXITY_PROVIDER_ID
        || credentials
            .get(provider_id)
            .is_some_and(ProviderCredential::has_auth_material)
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
        .filter(|entry| entry.id != PERPLEXITY_PROVIDER_ID)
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
    Ok(Connection {
        resolved,
        provider: Arc::default(),
    })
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

    rows.retain(|row| model_provider_is_enabled(&row.provider_id, credentials));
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
            return Some(Connection {
                resolved,
                provider: Arc::default(),
            });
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
    Ok(Connection {
        resolved,
        provider: Arc::default(),
    })
}

pub fn selectable_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    registry
        .available_model_rows(&auth)
        .into_iter()
        .filter(|row| model_provider_is_enabled(&row.provider_id, credentials))
        .collect()
}
pub async fn saved_default_connection_with_discovery<S: BuildHasher>(
    store: &crate::config::ConfigStore,
    session_config: &mut crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
    cancellation: &CancellationToken,
) -> Result<(Option<Connection>, Vec<String>), String> {
    let has_saved_default =
        session_config.default_provider.is_some() && session_config.default_model.is_some();
    if has_saved_default {
        if let Ok(Some(connection)) = saved_default_connection(session_config, credentials) {
            return Ok((Some(connection), Vec::new()));
        }
    } else if let Some(connection) = first_available_connection(session_config, credentials) {
        return Ok((Some(connection), Vec::new()));
    }

    let (settings, mut warnings) = match store.refresh_models_dev_catalog(cancellation).await {
        Ok(Some(snapshot)) => store.load_settings_with_snapshot(
            &session_config.cwd,
            session_config.project_trusted,
            &snapshot,
        ),
        Ok(None) => {
            store.load_settings_with_project(&session_config.cwd, session_config.project_trusted)
        }
        Err(error) if cancellation.is_cancelled() => return Err(error),
        Err(error) => {
            let (settings, mut warnings) = store
                .load_settings_with_project(&session_config.cwd, session_config.project_trusted);
            warnings.push(format!("models.dev refresh failed: {error}"));
            (settings, warnings)
        }
    };
    session_config.apply_settings(settings);
    if has_saved_default {
        if let Ok(Some(connection)) = saved_default_connection(session_config, credentials) {
            return Ok((Some(connection), warnings));
        }
    } else {
        return Ok((
            first_available_connection(session_config, credentials),
            warnings,
        ));
    }

    let resolution_error = saved_default_connection(session_config, credentials)
        .and_then(|connection| {
            connection.ok_or_else(|| "saved provider and model must both be configured".to_string())
        })
        .expect_err("saved default was checked before provider discovery");
    let provider_id = session_config
        .default_provider
        .as_deref()
        .expect("saved provider presence was checked");
    let registry = registry_for_session(session_config);
    let provider = registry
        .provider(provider_id)
        .cloned()
        .ok_or_else(|| resolution_error.clone())?;
    if !supports_live_model_listing(provider.api_format) {
        return Err(resolution_error);
    }

    let draft = ConnectionDraft::new(provider.clone(), AuthStore::with_credentials(credentials));
    let models = fetch_listed_models_cancellable(draft, cancellation)
        .await
        .map_err(|error| format!("{resolution_error}; model discovery failed: {error}"))?;
    store
        .replace_discovered_provider_models(&provider, models)
        .map_err(|error| format!("failed to cache models discovered for {provider_id}: {error}"))?;
    let (settings, refresh_warnings) =
        store.load_settings_with_project(&session_config.cwd, session_config.project_trusted);
    session_config.apply_settings(settings);
    warnings.extend(refresh_warnings);
    saved_default_connection(session_config, credentials)
        .and_then(|connection| {
            connection.ok_or_else(|| "saved provider and model must both be configured".to_string())
        })
        .map(|connection| (Some(connection), warnings))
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

pub async fn fetch_models_detailed(draft: ConnectionDraft) -> Result<FetchedModels, String> {
    if draft.refresh_live_models && supports_live_model_listing(draft.provider.api_format) {
        match bounded_list_provider_models(&draft, &CancellationToken::new()).await {
            Ok(models) => return Ok(FetchedModels { models, live: true }),
            Err(error) if is_auth_error(&error) => {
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
        Ok(FetchedModels {
            models,
            live: false,
        })
    }
}

pub async fn fetch_listed_models(draft: ConnectionDraft) -> Result<Vec<String>, String> {
    fetch_listed_models_cancellable(draft, &CancellationToken::new()).await
}

pub async fn fetch_listed_models_cancellable(
    draft: ConnectionDraft,
    cancellation: &CancellationToken,
) -> Result<Vec<String>, String> {
    if !supports_live_model_listing(draft.provider.api_format) {
        return Err(format!(
            "{} does not expose an OpenAI-compatible model listing",
            draft.provider.name
        ));
    }
    bounded_list_provider_models(&draft, cancellation)
        .await
        .map_err(|error| error.to_string())
}

async fn bounded_list_provider_models(
    draft: &ConnectionDraft,
    cancellation: &CancellationToken,
) -> mimir_types::Result<Vec<String>> {
    tokio::select! {
        () = cancellation.cancelled() => Err(MimirError::Cancelled),
        result = tokio::time::timeout(MODEL_LIST_TIMEOUT, list_provider_models(draft)) => {
            result.map_err(|_| MimirError::Config("provider model listing timed out".to_string()))?
        }
    }
}

async fn list_provider_models(draft: &ConnectionDraft) -> mimir_types::Result<Vec<String>> {
    let mut provider = draft.provider.clone();
    provider.api_format = ApiFormat::OpenAiChatCompletions;
    let listing = ProviderRegistry::build_provider_for_listing(&provider, &draft.auth)?;
    listing.list_models().await.map(normalize_models)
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

fn is_auth_error(error: &MimirError) -> bool {
    matches!(
        error,
        MimirError::Auth(_)
            | MimirError::ProviderStatus {
                status: 401 | 403,
                ..
            }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_provider::registry::{AuthRequirement, ModelSpec};

    async fn model_list_server(
        status: &str,
        body: &'static str,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let address = listener
            .local_addr()
            .expect("test server address should be available");
        let status = status.to_string();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener
                .accept()
                .await
                .expect("test server should accept one request");
            let mut request = [0_u8; 2048];
            let _ = stream
                .read(&mut request)
                .await
                .expect("request should be readable");
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should be written");
        });
        (address, server)
    }
    fn openai_proxy_provider() -> ProviderSpec {
        ProviderSpec {
            id: "openai".to_string(),
            name: "OpenAI Proxy".to_string(),
            base_url: "http://localhost:11434/v1".to_string(),
            api_format: ApiFormat::OpenAiChatCompletions,

            credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
            auth: AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: "custom-default".to_string(),
            models: vec![ModelSpec::new("custom-default")],
        }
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
        let draft = ConnectionDraft::new(provider, AuthStore::no_credentials());

        let models = fetch_models_detailed(draft)
            .await
            .expect("live model listing should be used")
            .models;

        assert_eq!(models, ["live-a", "live-b"]);
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn optional_auth_failure_with_credential_blocks_registered_fallback() {
        let (address, server) =
            model_list_server("401 Unauthorized", r#"{"error":{"message":"bad key"}}"#).await;
        let mut provider = openai_proxy_provider();
        provider.base_url = format!("http://{address}/v1");
        provider.auth = AuthRequirement::Optional;
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key(&provider.id, "bad-key");

        let error = fetch_models_detailed(ConnectionDraft::new(provider, auth))
            .await
            .expect_err("an authentication failure must not use registered rows");

        assert!(error.contains("Could not authenticate"), "{error}");
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn successful_empty_live_listing_is_authoritative() {
        let (address, server) = model_list_server("200 OK", r#"{"data":[]}"#).await;
        let mut provider = openai_proxy_provider();
        provider.base_url = format!("http://{address}/v1");

        let models =
            fetch_listed_models(ConnectionDraft::new(provider, AuthStore::no_credentials()))
                .await
                .expect("an empty successful listing should replace stale discovery");

        assert!(models.is_empty());
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn missing_saved_default_refreshes_catalog_before_fallback() {
        use std::fs;

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = crate::config::ConfigStore::from_agent_dir(tempdir.path());
        fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
        fs::write(
            store.models_dev_cache_path(),
            r#"{"providers":{"fresh-provider":{"id":"fresh-provider","name":"Fresh Provider","env":["FRESH_API_KEY"],"api":"https://example.test/v1","npm":"@ai-sdk/openai-compatible","models":{"fresh-model":{"name":"Fresh Model","tool_call":true,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":100000,"output":1000}}}}},"models":{}}"#,
        )
        .expect("combined catalog should be written");
        let mut session = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let credentials = HashMap::from([(
            "fresh-provider".to_string(),
            ProviderCredential::api_key("test-key"),
        )]);

        let (connection, warnings) = saved_default_connection_with_discovery(
            &store,
            &mut session,
            &credentials,
            &CancellationToken::new(),
        )
        .await
        .expect("catalog fallback should resolve");
        let connection = connection.expect("catalog fallback should select a model");

        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(connection.provider_id(), "fresh-provider");
        assert_eq!(connection.model(), "fresh-model");
    }

    #[tokio::test]
    async fn saved_default_discovers_alibaba_model_from_live_listing_and_canonical_catalog() {
        use std::fs;
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let addr = listener.local_addr().expect("test server address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("listing request");
            let mut request = [0_u8; 2048];
            let read = stream
                .read(&mut request)
                .await
                .expect("request should read");
            let request = String::from_utf8_lossy(&request[..read]);
            assert!(request.starts_with("GET /v1/models "));
            let body = r#"{"data":[{"id":"deepseek-v4-pro"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should write");
        });

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = crate::config::ConfigStore::from_agent_dir(tempdir.path());
        fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
        fs::write(
            store.models_dev_cache_path(),
            format!(
                r#"{{"providers":{{"alibaba":{{"id":"alibaba","name":"Alibaba","env":["DASHSCOPE_API_KEY"],"api":"http://{addr}/v1","npm":"@ai-sdk/openai-compatible","models":{{"deepseek-v4-flash-0731":{{"name":"Flash","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}}}}}}}}}},"models":{{"deepseek/deepseek-v4-pro":{{"name":"DeepSeek V4 Pro","reasoning":true,"tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":1000000,"output":384000}}}}}}}}"#
            ),
        )
        .expect("combined catalog should be written");
        store
            .save_global_default_model("alibaba", "deepseek-v4-pro")
            .expect("default should save");
        let (settings, warnings) = store.load_global_settings();
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

        let alibaba = settings.custom_providers["alibaba"].clone();
        store
            .replace_discovered_provider_models(&alibaba, ["older-live-model".to_string()])
            .expect("fresh prior discovery should be cached");
        let mut session = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        session.apply_settings(settings);
        let mut credentials = HashMap::new();
        credentials.insert(
            "alibaba".to_string(),
            ProviderCredential::api_key("secret-test-key"),
        );

        let (connection, warnings) = saved_default_connection_with_discovery(
            &store,
            &mut session,
            &credentials,
            &CancellationToken::new(),
        )
        .await
        .expect("live saved default should resolve");
        let connection = connection.expect("saved default should be present");

        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(connection.provider_id(), "alibaba");
        assert_eq!(connection.model(), "deepseek-v4-pro");
        assert_eq!(connection.context_window(), 1_000_000);
        assert_eq!(connection.max_output_tokens(), Some(384_000));
        assert!(connection.model_supports_thinking());
        assert!(!store.models_path().exists());
        let discovery = fs::read_to_string(store.provider_discovery_cache_path()).unwrap();
        assert!(discovery.contains("deepseek-v4-pro"));
        assert!(!discovery.contains("secret-test-key"));
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn cancelled_live_listing_returns_without_mutating_discovery_state() {
        let mut provider = openai_proxy_provider();
        provider.base_url = "http://127.0.0.1:9/v1".to_string();
        let draft = ConnectionDraft::new(provider, AuthStore::no_credentials());
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error = fetch_listed_models_cancellable(draft, &cancellation)
            .await
            .expect_err("cancelled listing should fail");

        assert_eq!(error, "Cancelled");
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
    fn ambient_perplexity_provider_is_hidden_without_explicit_model_credential() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.id = "perplexity".to_string();
        provider.name = "Perplexity".to_string();
        provider.auth = AuthRequirement::Required;
        provider.env_keys = vec!["HOME".to_string()];
        config
            .custom_providers
            .insert(provider.id.clone(), provider);

        let mut credentials = HashMap::<String, ProviderCredential>::new();
        assert!(
            selectable_model_rows(&config, &credentials)
                .iter()
                .all(|row| row.provider_id != "perplexity"),
            "a web-search credential must not expose Perplexity models"
        );
        assert!(first_available_connection(&config, &credentials).is_none());

        credentials.insert(
            "perplexity".to_string(),
            ProviderCredential::api_key("explicit-model-key"),
        );
        assert!(
            selectable_model_rows(&config, &credentials)
                .iter()
                .any(|row| row.provider_id == "perplexity")
        );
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
    fn auth_errors_are_detected() {
        let error = MimirError::ProviderStatus {
            status: 401,
            message: "missing auth".to_string(),
        };

        assert!(is_auth_error(&error));
    }

    #[test]
    fn non_auth_errors_are_not_detected_as_authentication_failures() {
        let error = MimirError::ProviderStatus {
            status: 503,
            message: "try later".to_string(),
        };

        assert!(!is_auth_error(&error));
    }
}
