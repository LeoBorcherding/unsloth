use crate::Provider;
use cersei_types::{CerseiError, Result};

use super::{
    auth::{AuthStore, resolve_provider_auth},
    builder::build_provider,
    catalog::{builtin_provider_specs, provider_specs_from_models_dev_json},
    spec::{
        AuthRequirement, CostEstimate, ModelPricing, ModelRow, ModelSpec, ProviderSpec,
        ResolvedModel,
    },
};

/// Provider registry with built-in and configured providers.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderRegistry {
    providers: Vec<ProviderSpec>,
}

impl ProviderRegistry {
    /// Creates a registry containing built-in providers.
    #[must_use]
    pub fn builtin() -> Self {
        Self {
            providers: builtin_provider_specs(),
        }
    }

    /// Creates a registry from a models.dev `api.json` payload.
    ///
    /// # Errors
    /// Returns an error when the payload is not valid models.dev JSON.
    pub fn from_models_dev_json(input: &str) -> Result<Self> {
        let providers = provider_specs_from_models_dev_json(input).map_err(CerseiError::Config)?;
        Ok(Self { providers })
    }

    /// Creates a models.dev registry with configured provider overrides.
    ///
    /// # Errors
    /// Returns an error when the payload is not valid models.dev JSON.
    pub fn from_models_dev_json_with_configured<I>(input: &str, configured: I) -> Result<Self>
    where
        I: IntoIterator<Item = ProviderSpec>,
    {
        let mut registry = Self::from_models_dev_json(input)?;
        for provider in configured {
            registry.insert(provider);
        }
        Ok(registry)
    }

    /// Creates a registry containing built-ins plus configured providers.
    #[must_use]
    pub fn with_configured<I>(configured: I) -> Self
    where
        I: IntoIterator<Item = ProviderSpec>,
    {
        let mut registry = Self::builtin();
        for provider in configured {
            registry.insert(provider);
        }
        registry
    }

    /// Inserts or replaces a provider spec.
    pub fn insert(&mut self, provider: ProviderSpec) {
        if let Some(existing) = self
            .providers
            .iter_mut()
            .find(|existing| existing.id == provider.id)
        {
            merge_provider(existing, provider);
        } else {
            self.providers.push(provider);
        }
    }

    /// Looks up a provider by ID.
    #[must_use]
    pub fn provider(&self, provider_id: &str) -> Option<&ProviderSpec> {
        self.providers
            .iter()
            .find(|provider| provider.id == provider_id)
    }

    /// Returns all provider specs.
    #[must_use]
    pub fn providers(&self) -> &[ProviderSpec] {
        &self.providers
    }

    /// Returns providers available with the supplied auth store.
    #[must_use]
    pub fn available_providers(&self, auth: &AuthStore) -> Vec<&ProviderSpec> {
        self.providers
            .iter()
            .filter(|provider| {
                resolve_provider_auth(provider, provider.api_format, auth).is_ok()
                    && (provider.auth != AuthRequirement::None || provider.is_reachable())
            })
            .collect()
    }

    /// Returns flat model rows for all providers.
    #[must_use]
    pub fn model_rows(&self) -> Vec<ModelRow> {
        self.providers
            .iter()
            .flat_map(provider_model_rows)
            .collect()
    }

    /// Returns flat model rows for auth-configured providers.
    #[must_use]
    pub fn available_model_rows(&self, auth: &AuthStore) -> Vec<ModelRow> {
        self.available_providers(auth)
            .into_iter()
            .flat_map(provider_model_rows)
            .collect()
    }

    /// Resolves a provider/model pair into adapter-ready metadata.
    ///
    /// # Errors
    /// Returns an error when the provider is unknown or required auth is absent.
    pub fn resolve_model(
        &self,
        provider_id: &str,
        model_id: &str,
        auth: &AuthStore,
    ) -> Result<ResolvedModel> {
        let provider = self
            .provider(provider_id)
            .ok_or_else(|| CerseiError::Config(format!("Unknown provider: '{provider_id}'")))?;
        let model_id = if model_id.trim().is_empty() {
            provider.default_model.as_str()
        } else {
            model_id
        };
        let model = provider
            .model(model_id)
            .cloned()
            .unwrap_or_else(|| ModelSpec::dynamic(model_id, provider));
        let api_format = model.api_format.unwrap_or(provider.api_format);
        let resolved_auth = resolve_provider_auth(provider, api_format, auth)?;
        Ok(ResolvedModel {
            provider: provider.clone(),
            model,
            api_format,
            base_url: provider.base_url.clone(),
            auth: resolved_auth,
            headers: provider.headers.clone(),
        })
    }

    /// Builds a concrete provider from a resolved model.
    ///
    /// # Errors
    /// Returns an error when adapter construction fails.
    pub fn build_provider(resolved: &ResolvedModel) -> Result<Box<dyn Provider>> {
        build_provider(resolved)
    }

    /// Looks up static pricing for a known model ID.
    #[must_use]
    pub fn pricing_for_model(&self, model: &str) -> Option<ModelPricing> {
        self.providers.iter().find_map(|provider| {
            let model = provider.model(model)?;
            let pricing = model.pricing.as_ref()?;
            Some(pricing.for_model(&provider.id, &model.id))
        })
    }

    /// Estimates USD cost for known model IDs.
    #[must_use]
    pub fn estimate_cost(
        &self,
        model: &str,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Option<CostEstimate> {
        self.pricing_for_model(model)
            .map(|pricing| pricing.estimate(input_tokens, output_tokens))
    }
}

/// Looks up static pricing in the built-in registry.
#[must_use]
pub fn pricing_for_model(model: &str) -> Option<ModelPricing> {
    ProviderRegistry::builtin().pricing_for_model(model)
}

/// Estimates USD cost using the built-in registry.
#[must_use]
pub fn estimate_cost(model: &str, input_tokens: u64, output_tokens: u64) -> Option<CostEstimate> {
    ProviderRegistry::builtin().estimate_cost(model, input_tokens, output_tokens)
}

fn provider_model_rows(provider: &ProviderSpec) -> Vec<ModelRow> {
    let mut models = provider.models.clone();
    if !provider.default_model.trim().is_empty()
        && !models
            .iter()
            .any(|model| model.id == provider.default_model)
    {
        models.insert(0, ModelSpec::dynamic(&provider.default_model, provider));
    }

    models
        .into_iter()
        .map(|model| ModelRow {
            provider_id: provider.id.clone(),
            provider_name: provider.name.clone(),
            model_id: model.id.clone(),
            model_name: model.name.clone(),
            context_window: model.context_window,
            api_format: model.api_format.unwrap_or(provider.api_format),
            is_default: model.id == provider.default_model,
        })
        .collect()
}

fn merge_provider(existing: &mut ProviderSpec, incoming: ProviderSpec) {
    existing.name = incoming.name;
    existing.base_url = incoming.base_url;
    existing.api_format = incoming.api_format;

    existing.credential_kind = incoming.credential_kind;
    existing.auth = incoming.auth;
    existing.env_keys = incoming.env_keys;
    existing.headers = incoming.headers;
    existing.cache_hints = incoming.cache_hints;
    existing.default_model = incoming.default_model;

    existing.models = incoming.models;
}
