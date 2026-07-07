use std::{collections::HashMap, hash::BuildHasher};

use cersei_provider::{
    Provider,
    registry::{
        ApiFormat, AuthRequirement, AuthStore, ModelRow, ProviderCredential, ProviderRegistry,
        ProviderSpec, ResolvedModel,
    },
};
use cersei_types::CerseiError;

/// Headless `OpenRouter` default requested for Mimir script runs.
///
/// `OpenRouter`'s registry default is `openrouter/auto`, but headless runs need a
/// stable model for repeatable script output and cost comparisons.
const HEADLESS_OPENROUTER_MODEL: &str = "minimax/minimax-m3";

#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionDraft {
    provider: ProviderSpec,
    auth: AuthStore,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Connection {
    resolved: ResolvedModel,
}

impl ConnectionDraft {
    pub fn new(provider: ProviderSpec, auth: AuthStore) -> Self {
        Self { provider, auth }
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

    pub fn configured_context_window_tokens(&self) -> Option<u64> {
        self.resolved.context_window()
    }

    pub fn max_output_tokens(&self) -> Option<u32> {
        self.resolved.max_output_tokens()
    }

    pub fn display_label(&self) -> String {
        format!("{}/{}", self.provider_id(), self.model())
    }

    pub fn build_provider(&self) -> cersei_types::Result<Box<dyn Provider>> {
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
    registry_from_parts(
        session_config.models_dev_catalog.as_deref(),
        &session_config.custom_providers,
    )
}

fn registry_from_parts<SCustom: BuildHasher>(
    models_dev_catalog: Option<&str>,
    custom_providers: &HashMap<String, ProviderSpec, SCustom>,
) -> ProviderRegistry {
    if let Some(catalog) = models_dev_catalog
        && let Ok(registry) = ProviderRegistry::from_models_dev_json_with_configured(
            catalog,
            custom_providers.values().cloned(),
        )
    {
        return registry;
    }
    ProviderRegistry::with_configured(custom_providers.values().cloned())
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
    let entry = registry
        .available_providers(&auth)
        .into_iter()
        .find(|entry| entry.requires_auth())
        .or_else(|| registry.available_providers(&auth).into_iter().next())
        .ok_or_else(|| no_environment_default_message(registry))?;
    let model = environment_default_model(entry);
    let resolved = registry
        .resolve_model(&entry.id, &model, &auth)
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

pub fn first_configured_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Option<Connection> {
    let registry = registry_for_session(session_config);
    let rows = registry.model_rows();
    let mut custom_provider_ids = session_config
        .custom_providers
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    custom_provider_ids.sort_unstable();
    for provider_id in custom_provider_ids {
        let default_model = registry
            .provider(provider_id)
            .map(|provider| provider.default_model.trim())
            .filter(|model| !model.is_empty());
        if let Some(default_model) = default_model
            && let Ok(connection) =
                connection_for_saved_model(provider_id, default_model, session_config, credentials)
        {
            return Some(connection);
        }
        for row in rows.iter().filter(|row| row.provider_id == provider_id) {
            if Some(row.model_id.as_str()) == default_model {
                continue;
            }
            if let Ok(connection) =
                connection_for_saved_model(provider_id, &row.model_id, session_config, credentials)
            {
                return Some(connection);
            }
        }
    }

    let auth = AuthStore::with_credentials(credentials);
    for row in registry.available_model_rows(&auth) {
        if session_config
            .custom_providers
            .contains_key(&row.provider_id)
        {
            continue;
        }
        if let Ok(connection) =
            connection_for_saved_model(&row.provider_id, &row.model_id, session_config, credentials)
        {
            return Some(connection);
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

pub fn configured_provider_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    let registry = registry_for_session(session_config);
    let mut rows = registry
        .model_rows()
        .into_iter()
        .filter(|row| {
            session_config
                .custom_providers
                .contains_key(&row.provider_id)
        })
        .collect::<Vec<_>>();
    let auth = AuthStore::with_credentials(credentials);
    rows.extend(
        registry
            .available_model_rows(&auth)
            .into_iter()
            .filter(|row| {
                !session_config
                    .custom_providers
                    .contains_key(&row.provider_id)
            }),
    );
    rows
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

fn environment_default_model(entry: &ProviderSpec) -> String {
    if entry.id == "openrouter" {
        HEADLESS_OPENROUTER_MODEL.to_string()
    } else {
        entry.default_model.clone()
    }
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
    if draft.provider.api_format == ApiFormat::OpenAiChatCompletions {
        let provider = draft
            .with_model(draft.provider.default_model.clone())?
            .build_provider()
            .map_err(|error| error.to_string())?;
        match provider.list_models().await {
            Ok(models) => {
                let models = normalize_models(models);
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

fn registry_model_rows(provider: &ProviderSpec) -> Vec<String> {
    let mut models = provider
        .models
        .iter()
        .map(|model| model.id.clone())
        .collect::<Vec<_>>();
    if !models.iter().any(|model| model == &provider.default_model) {
        models.insert(0, provider.default_model.clone());
    }
    normalize_models(models)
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

fn normalize_models(mut models: Vec<String>) -> Vec<String> {
    models.retain(|model| !model.trim().is_empty());
    models.sort();
    models.dedup();
    models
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
            default_model: "custom-default".to_string(),
            models: vec![ModelSpec::new("custom-default")],
        }
    }

    #[test]
    fn connection_preserves_raw_openrouter_model_id() {
        let provider = ProviderRegistry::builtin()
            .provider("openrouter")
            .unwrap()
            .clone();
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
    fn configured_rows_replace_builtin_provider_ids() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        config
            .custom_providers
            .insert("openai".to_string(), openai_proxy_provider());

        let rows = configured_provider_rows(&config, &HashMap::<String, ProviderCredential>::new());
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
    fn first_configured_connection_prefers_configured_provider_default() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        config
            .custom_providers
            .insert("openai".to_string(), openai_proxy_provider());

        let connection =
            first_configured_connection(&config, &HashMap::<String, ProviderCredential>::new())
                .unwrap();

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
    fn registry_models_include_openrouter_auto_default() {
        assert_eq!(
            registry_model_ids("openrouter").unwrap(),
            vec!["openrouter/auto".to_string()]
        );
    }

    #[test]
    fn environment_default_model_uses_minimax_for_openrouter() {
        let registry = ProviderRegistry::builtin();
        let entry = registry.provider("openrouter").unwrap();

        assert_eq!(environment_default_model(entry), "minimax/minimax-m3");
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
