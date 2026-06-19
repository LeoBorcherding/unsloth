use crate::llm::openai_compatible;
use std::{collections::HashMap, hash::BuildHasher};

use cersei::provider::{
    Provider,
    registry::{self, ApiFormat},
    router::{self, RegistryAuth},
};
use cersei::types::CerseiError;

use crate::{config::CustomProvider, session::SessionConfig};

/// Headless `OpenRouter` default requested for Mimir script runs.
///
/// `OpenRouter`'s registry default is `openrouter/auto`, but headless runs need a
/// stable model for repeatable script output and cost comparisons.
const HEADLESS_OPENROUTER_MODEL: &str = "minimax/minimax-m3";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionDraft {
    Registry {
        provider_id: String,
        auth: RegistryAuth,
    },
    CustomOpenAi {
        credentials: openai_compatible::Credentials,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Connection {
    Registry {
        provider_id: String,
        auth: RegistryAuth,
        model: String,
    },
    CustomOpenAi {
        credentials: openai_compatible::Credentials,
        model: String,
        context_window_tokens: Option<u64>,
    },
}

impl ConnectionDraft {
    pub fn with_model(&self, model: impl Into<String>) -> Connection {
        let model = model.into();
        match self {
            Self::Registry { provider_id, auth } => Connection::Registry {
                provider_id: provider_id.clone(),
                auth: auth.clone(),
                model,
            },
            Self::CustomOpenAi { credentials } => Connection::CustomOpenAi {
                credentials: credentials.clone(),
                model,
                context_window_tokens: None,
            },
        }
    }

    pub fn status_label(&self) -> String {
        match self {
            Self::Registry { provider_id, .. } => registry::lookup(provider_id)
                .map_or_else(|| provider_id.clone(), |entry| entry.name.to_string()),
            Self::CustomOpenAi { .. } => "Custom".to_string(),
        }
    }

    pub fn model_display(&self, model: &str) -> String {
        match self {
            Self::Registry { provider_id, .. } if provider_id == "openrouter" => {
                format!("{provider_id}/{model}")
            }
            _ => model.to_string(),
        }
    }
}

impl Connection {
    pub fn model(&self) -> &str {
        match self {
            Self::Registry { model, .. } | Self::CustomOpenAi { model, .. } => model,
        }
    }

    pub fn configured_context_window_tokens(&self) -> Option<u64> {
        match self {
            Self::CustomOpenAi {
                context_window_tokens,
                ..
            } => *context_window_tokens,
            Self::Registry { .. } => None,
        }
    }

    pub fn display_label(&self) -> String {
        match self {
            Self::Registry {
                provider_id, model, ..
            } => format!("{provider_id}/{model}"),
            Self::CustomOpenAi { model, .. } => format!("custom/{model}"),
        }
    }

    pub fn build_provider(&self) -> cersei::types::Result<Box<dyn Provider>> {
        match self {
            Self::Registry {
                provider_id,
                auth,
                model,
            } => {
                let entry = registry::lookup(provider_id).ok_or_else(|| {
                    cersei::types::CerseiError::Config(format!("Unknown provider: '{provider_id}'"))
                })?;
                router::build_registry_provider(entry, model, auth)
            }
            Self::CustomOpenAi {
                credentials, model, ..
            } => Ok(Box::new(credentials.build_provider(model)?)),
        }
    }

    pub fn model_supports_thinking(&self) -> cersei::types::Result<bool> {
        Ok(self.build_provider()?.capabilities(self.model()).thinking)
    }
}

pub fn environment_default_connection() -> Result<Connection, String> {
    let available = registry::available();
    let entry = available
        .iter()
        .copied()
        .find(|entry| entry.requires_key())
        .or_else(|| available.first().copied())
        .ok_or_else(no_environment_default_message)?;
    let auth = if entry.requires_key() {
        RegistryAuth::Environment
    } else {
        RegistryAuth::NoAuth
    };

    Ok(Connection::Registry {
        provider_id: entry.id.to_string(),
        auth,
        model: environment_default_model(entry).to_string(),
    })
}

pub fn saved_default_connection<S: BuildHasher>(
    session_config: &SessionConfig,
    auth_keys: &HashMap<String, String, S>,
) -> Result<Option<Connection>, String> {
    let Some(provider_id) = session_config.default_provider.as_deref() else {
        return Ok(None);
    };
    let Some(model) = session_config.default_model.as_deref() else {
        return Ok(None);
    };

    connection_for_saved_model(
        provider_id,
        model,
        &session_config.custom_providers,
        auth_keys,
    )
    .map(Some)
}

pub fn first_configured_connection<S: BuildHasher>(
    session_config: &SessionConfig,
    auth_keys: &HashMap<String, String, S>,
) -> Option<Connection> {
    let mut custom_provider_ids = session_config
        .custom_providers
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    custom_provider_ids.sort_unstable();
    for provider_id in custom_provider_ids {
        let provider = &session_config.custom_providers[provider_id];
        for model in &provider.models {
            if let Ok(connection) = connection_for_saved_model(
                provider_id,
                &model.id,
                &session_config.custom_providers,
                auth_keys,
            ) {
                return Some(connection);
            }
        }
    }

    for entry in configured_registry_providers(auth_keys) {
        if session_config.custom_providers.contains_key(entry.id) {
            continue;
        }
        for model in registry_models(entry) {
            if let Ok(connection) = connection_for_saved_model(
                entry.id,
                &model,
                &session_config.custom_providers,
                auth_keys,
            ) {
                return Some(connection);
            }
        }
    }
    None
}

pub fn connection_for_saved_model<SCustom: BuildHasher, SAuth: BuildHasher>(
    provider_id: &str,
    model: &str,
    custom_providers: &HashMap<String, CustomProvider, SCustom>,
    auth_keys: &HashMap<String, String, SAuth>,
) -> Result<Connection, String> {
    if let Some(provider) = custom_providers.get(provider_id) {
        let api_key = auth_keys
            .get(provider_id)
            .cloned()
            .unwrap_or_else(|| "no-key".to_string());
        let credentials = openai_compatible::Credentials::new(&provider.base_url, api_key)?;
        let context_window_tokens = provider
            .models
            .iter()
            .find(|entry| entry.id == model)
            .and_then(|entry| entry.context_window);
        return Ok(Connection::CustomOpenAi {
            credentials,
            model: model.to_string(),
            context_window_tokens,
        });
    }

    let entry = registry::lookup(provider_id)
        .ok_or_else(|| format!("Unknown provider: '{provider_id}'"))?;
    let auth = registry_auth(entry, auth_keys).ok_or_else(|| {
        if entry.requires_key() {
            format!("API key is required for {}", entry.name)
        } else {
            format!("{} is not reachable", entry.name)
        }
    })?;
    Ok(Connection::Registry {
        provider_id: provider_id.to_string(),
        auth,
        model: model.to_string(),
    })
}

pub fn configured_registry_providers<S: BuildHasher>(
    auth_keys: &HashMap<String, String, S>,
) -> Vec<&'static registry::ProviderEntry> {
    registry::all()
        .iter()
        .filter(|entry| registry_auth(entry, auth_keys).is_some())
        .collect()
}

pub fn registry_model_ids(provider_id: &str) -> Result<Vec<String>, String> {
    let entry = registry::lookup(provider_id)
        .ok_or_else(|| format!("Unknown provider: '{provider_id}'"))?;
    let models = registry_models(entry);
    if models.is_empty() {
        Err(format!("No models registered for {}", entry.name))
    } else {
        Ok(models)
    }
}

fn environment_default_model(entry: &registry::ProviderEntry) -> &'static str {
    if entry.id == "openrouter" {
        HEADLESS_OPENROUTER_MODEL
    } else {
        entry.default_model
    }
}

fn registry_auth<S: BuildHasher>(
    entry: &registry::ProviderEntry,
    auth_keys: &HashMap<String, String, S>,
) -> Option<RegistryAuth> {
    if entry.requires_key() {
        if let Some(key) = auth_keys.get(entry.id).filter(|key| !key.trim().is_empty()) {
            Some(RegistryAuth::ApiKey(key.clone()))
        } else if entry.api_key_from_env().is_some() {
            Some(RegistryAuth::Environment)
        } else {
            None
        }
    } else if entry.is_reachable() {
        Some(RegistryAuth::NoAuth)
    } else {
        None
    }
}

fn no_environment_default_message() -> String {
    let env_keys = registry::all()
        .iter()
        .flat_map(|entry| entry.env_keys.iter().copied())
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        "No provider is configured. Set one of: {env_keys}. Local providers must be running before Mimir can auto-select them."
    )
}

pub async fn fetch_models(draft: ConnectionDraft) -> Result<Vec<String>, String> {
    match draft {
        ConnectionDraft::Registry { provider_id, auth } => {
            fetch_registry_models(&provider_id, auth).await
        }
        ConnectionDraft::CustomOpenAi { credentials } => {
            openai_compatible::fetch_models(credentials).await
        }
    }
}

async fn fetch_registry_models(
    provider_id: &str,
    auth: RegistryAuth,
) -> Result<Vec<String>, String> {
    let entry = registry::lookup(provider_id)
        .ok_or_else(|| format!("Unknown provider: '{provider_id}'"))?;
    if entry.api_format == ApiFormat::OpenAiCompatible {
        let provider = router::build_registry_provider(entry, entry.default_model, &auth)
            .map_err(|error| error.to_string())?;
        match provider.list_models().await {
            Ok(models) => {
                let models = normalize_models(models);
                if !models.is_empty() {
                    return Ok(models);
                }
            }
            Err(error) if blocks_registry_model_fallback(entry, &auth, &error) => {
                return Err(format!(
                    "Could not authenticate with {} while fetching models: {error}",
                    entry.name
                ));
            }
            Err(_) => {}
        }
    }

    let models = registry_models(entry);
    if models.is_empty() {
        Err(format!("No models registered for {}", entry.name))
    } else {
        Ok(models)
    }
}

fn registry_models(entry: &registry::ProviderEntry) -> Vec<String> {
    let mut models = entry
        .models
        .iter()
        .map(|model| model.id.to_string())
        .collect::<Vec<_>>();
    if !models.iter().any(|model| model == entry.default_model) {
        models.insert(0, entry.default_model.to_string());
    }
    normalize_models(models)
}

fn blocks_registry_model_fallback(
    entry: &registry::ProviderEntry,
    auth: &RegistryAuth,
    error: &CerseiError,
) -> bool {
    entry.requires_key()
        && matches!(auth, RegistryAuth::ApiKey(_) | RegistryAuth::Environment)
        && is_auth_error(error)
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

    #[test]
    fn connection_preserves_raw_openrouter_model_id() {
        let draft = ConnectionDraft::Registry {
            provider_id: "openrouter".to_string(),
            auth: RegistryAuth::ApiKey("key".to_string()),
        };

        let connection = draft.with_model("anthropic/claude-sonnet-4.5");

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
    fn registry_models_include_openrouter_auto_default() {
        let entry = registry::lookup("openrouter").unwrap();

        assert_eq!(registry_models(entry), vec!["openrouter/auto".to_string()]);
    }

    #[test]
    fn environment_default_model_uses_minimax_for_openrouter() {
        let entry = registry::lookup("openrouter").unwrap();

        assert_eq!(environment_default_model(entry), "minimax/minimax-m3");
    }

    #[test]
    fn keyed_registry_auth_errors_block_model_fallback() {
        let entry = registry::lookup("openrouter").unwrap();
        let auth = RegistryAuth::ApiKey("key".to_string());
        let error = CerseiError::ProviderStatus {
            status: 401,
            message: "missing auth".to_string(),
        };

        assert!(blocks_registry_model_fallback(entry, &auth, &error));
    }

    #[test]
    fn keyed_registry_non_auth_errors_allow_model_fallback() {
        let entry = registry::lookup("openrouter").unwrap();
        let auth = RegistryAuth::ApiKey("key".to_string());
        let error = CerseiError::ProviderStatus {
            status: 503,
            message: "try later".to_string(),
        };

        assert!(!blocks_registry_model_fallback(entry, &auth, &error));
    }
}
