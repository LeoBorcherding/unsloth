use crate::Auth;
use cersei_types::{CerseiError, Result};
use std::{
    collections::HashMap,
    fmt::{self, Debug, Formatter},
    hash::BuildHasher,
};

use super::spec::{ApiFormat, AuthRequirement, ProviderSpec};

/// Resolved authentication material for an adapter.
#[derive(Clone, PartialEq, Eq)]
pub enum ResolvedAuth {
    /// API key sent with the provider's native API-key mechanism.
    ApiKey(String),
    /// Bearer token sent with an `Authorization` header.
    Bearer(String),
    /// No authentication is sent.
    None,
}

impl Debug for ResolvedAuth {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey(_) => f.write_str("ApiKey(...)"),
            Self::Bearer(_) => f.write_str("Bearer(...)"),
            Self::None => f.write_str("None"),
        }
    }
}

impl ResolvedAuth {
    pub(super) fn adapter_auth(&self) -> Auth {
        match self {
            Self::ApiKey(key) => Auth::ApiKey(key.clone()),
            Self::Bearer(key) => Auth::Bearer(key.clone()),
            Self::None => Auth::None,
        }
    }
}

/// Authentication sources available to registry resolution.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct AuthStore {
    provider_keys: HashMap<String, String>,
    use_environment: bool,
}

impl Debug for AuthStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthStore")
            .field("provider_keys", &redacted_key_names(&self.provider_keys))
            .field("use_environment", &self.use_environment)
            .finish()
    }
}

impl AuthStore {
    /// Creates an auth store that checks environment variables.
    #[must_use]
    pub fn environment() -> Self {
        Self {
            provider_keys: HashMap::new(),
            use_environment: true,
        }
    }

    /// Creates an auth store from provider-id keyed `auth.json` values.
    #[must_use]
    pub fn with_provider_keys<S: BuildHasher>(keys: &HashMap<String, String, S>) -> Self {
        Self {
            provider_keys: keys
                .iter()
                .filter_map(|(provider, key)| {
                    let key = key.trim();
                    (!key.is_empty()).then(|| (provider.clone(), key.to_string()))
                })
                .collect(),
            use_environment: true,
        }
    }

    /// Creates an auth store that never supplies credentials.
    #[must_use]
    pub fn no_credentials() -> Self {
        Self {
            provider_keys: HashMap::new(),
            use_environment: false,
        }
    }

    /// Adds or replaces a provider API key.
    pub fn insert_provider_key(&mut self, provider_id: impl Into<String>, key: impl Into<String>) {
        let key = key.into();
        if !key.trim().is_empty() {
            self.provider_keys
                .insert(provider_id.into(), key.trim().to_string());
        }
    }

    fn key_for(&self, provider: &ProviderSpec) -> Option<String> {
        self.provider_keys.get(&provider.id).cloned().or_else(|| {
            self.use_environment
                .then(|| provider.api_key_from_env())
                .flatten()
        })
    }
}

pub(super) fn resolve_provider_auth(
    provider: &ProviderSpec,
    auth: &AuthStore,
) -> Result<ResolvedAuth> {
    if provider.auth == AuthRequirement::None {
        return Ok(ResolvedAuth::None);
    }

    if let Some(key) = auth.key_for(provider) {
        return Ok(match provider.api_format {
            ApiFormat::AnthropicMessages | ApiFormat::GoogleGenerativeAi => {
                ResolvedAuth::ApiKey(key)
            }
            ApiFormat::OpenAiChatCompletions | ApiFormat::OpenAiResponses => {
                ResolvedAuth::Bearer(key)
            }
        });
    }

    match provider.auth {
        AuthRequirement::Required => Err(missing_key_error(provider)),
        AuthRequirement::Optional | AuthRequirement::None => Ok(ResolvedAuth::None),
    }
}

fn missing_key_error(provider: &ProviderSpec) -> CerseiError {
    if provider.env_keys.is_empty() {
        CerseiError::Auth(format!("No API key for {}.", provider.name))
    } else {
        CerseiError::Auth(format!(
            "No API key for {}. Set {} in your environment.",
            provider.name,
            provider.env_keys.join(" or ")
        ))
    }
}

fn redacted_key_names<S: BuildHasher>(keys: &HashMap<String, String, S>) -> Vec<String> {
    let mut names = keys.keys().cloned().collect::<Vec<_>>();
    names.sort();
    names
}
