use crate::llm::openai_compatible;

use cersei::provider::{
    Provider,
    registry::{self, ApiFormat},
    router::{self, RegistryAuth},
};
use cersei::types::CerseiError;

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
            Self::CustomOpenAi { credentials, model } => {
                Ok(Box::new(credentials.build_provider(model)?))
            }
        }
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

fn environment_default_model(entry: &registry::ProviderEntry) -> &'static str {
    if entry.id == "openrouter" {
        HEADLESS_OPENROUTER_MODEL
    } else {
        entry.default_model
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
