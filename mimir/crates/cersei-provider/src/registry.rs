//! Provider and model registry data.
//!
//! The registry owns provider metadata, resolves provider/model pairs, and
//! centralizes adapter construction.

use crate::{
    Auth, Provider, ProviderCapabilities,
    adapters::{
        anthropic::AnthropicMessages, google::GoogleGenerativeAi,
        openai_chat::OpenAiChatCompletions, openai_responses::OpenAiResponses,
    },
};
use cersei_types::{CerseiError, Result};
use std::{
    collections::HashMap,
    fmt::{self, Debug, Formatter},
    hash::BuildHasher,
    net::ToSocketAddrs,
};

/// API wire format used by a provider or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiFormat {
    /// Anthropic Messages API.
    AnthropicMessages,
    /// OpenAI Chat Completions `/chat/completions` API.
    OpenAiChatCompletions,
    /// OpenAI Responses API.
    OpenAiResponses,
    /// Google Generative AI API.
    GoogleGenerativeAi,
}

impl ApiFormat {
    /// Returns the config spelling for this API format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnthropicMessages => "anthropic-messages",
            Self::OpenAiChatCompletions => "openai-chat-completions",
            Self::OpenAiResponses => "openai-responses",
            Self::GoogleGenerativeAi => "google-generative-ai",
        }
    }

    /// Parses a config API format.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "anthropic-messages" => Some(Self::AnthropicMessages),
            "openai-chat-completions" => Some(Self::OpenAiChatCompletions),
            "openai-responses" => Some(Self::OpenAiResponses),
            "google-generative-ai" => Some(Self::GoogleGenerativeAi),
            _ => None,
        }
    }
}

/// Whether a provider may be used without credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuthRequirement {
    /// Credentials are required.
    Required,
    /// Credentials are used when available.
    Optional,
    /// No credentials are sent.
    None,
}

impl AuthRequirement {
    /// Returns the config spelling for this auth requirement.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Optional => "optional",
            Self::None => "none",
        }
    }

    /// Parses a config auth requirement.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "required" => Some(Self::Required),
            "optional" => Some(Self::Optional),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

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
    pub(crate) fn adapter_auth(&self) -> Auth {
        match self {
            Self::ApiKey(key) => Auth::ApiKey(key.clone()),
            Self::Bearer(key) => Auth::Bearer(key.clone()),
            Self::None => Auth::None,
        }
    }
}

/// Provider header metadata.
#[derive(Clone, PartialEq, Eq)]
pub struct HeaderSpec {
    /// Header name.
    pub name: String,
    /// Header value.
    pub value: String,
}

impl Debug for HeaderSpec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeaderSpec")
            .field("name", &self.name)
            .field("value", &"(...)")
            .finish()
    }
}

/// Per-effort thinking labels for a provider API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingLevelMap {
    /// Provider label for low effort.
    pub low: String,
    /// Provider label for medium effort.
    pub medium: String,
    /// Provider label for high effort.
    pub high: String,
    /// Provider label for maximum effort.
    pub xhigh: String,
}

impl ThinkingLevelMap {
    /// Maps a Mimir effort label to a provider effort label.
    #[must_use]
    pub fn map(&self, effort: &str) -> String {
        match effort {
            "low" => self.low.clone(),
            "medium" => self.medium.clone(),
            "high" => self.high.clone(),
            "xhigh" => self.xhigh.clone(),
            _ => effort.to_string(),
        }
    }
}

/// Token pricing metadata for a known model.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenPricing {
    /// Input-token price in USD per one million tokens.
    pub input_per_million: f64,
    /// Output-token price in USD per one million tokens.
    pub output_per_million: f64,
    /// Human-readable pricing provenance.
    pub source: String,
}

impl TokenPricing {
    fn for_model(&self, provider: &str, model: &str) -> ModelPricing {
        ModelPricing {
            provider: provider.to_string(),
            model: model.to_string(),
            input_per_million: self.input_per_million,
            output_per_million: self.output_per_million,
            source: self.source.clone(),
        }
    }
}

/// Resolved pricing metadata for a model ID.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPricing {
    /// Provider that owns this model metadata.
    pub provider: String,
    /// Canonical model ID this pricing applies to.
    pub model: String,
    /// Input-token price in USD per one million tokens.
    pub input_per_million: f64,
    /// Output-token price in USD per one million tokens.
    pub output_per_million: f64,
    /// Human-readable pricing provenance.
    pub source: String,
}

impl ModelPricing {
    /// Estimates the USD cost for the given token counts.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "cost estimates are approximate telemetry derived from token counts"
    )]
    pub fn estimate(&self, input_tokens: u64, output_tokens: u64) -> CostEstimate {
        let input_usd = (input_tokens as f64 / 1_000_000.0) * self.input_per_million;
        let output_usd = (output_tokens as f64 / 1_000_000.0) * self.output_per_million;
        CostEstimate {
            pricing: self.clone(),
            input_usd,
            output_usd,
            total_usd: input_usd + output_usd,
        }
    }
}

/// USD cost estimate with pricing provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct CostEstimate {
    /// Pricing metadata used for the estimate.
    pub pricing: ModelPricing,
    /// Estimated input-token cost in USD.
    pub input_usd: f64,
    /// Estimated output-token cost in USD.
    pub output_usd: f64,
    /// Estimated total cost in USD.
    pub total_usd: f64,
}

/// A model supported by a provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// Provider-local model ID.
    pub id: String,
    /// Optional display name.
    pub name: Option<String>,
    /// Optional API-format override.
    pub api_format: Option<ApiFormat>,
    /// Context window in tokens.
    pub context_window: Option<u64>,
    /// Maximum output tokens.
    pub max_output_tokens: Option<u32>,
    /// Provider capabilities for this model.
    pub capabilities: ProviderCapabilities,
    /// Provider-specific thinking effort label map.
    pub thinking_level_map: Option<ThinkingLevelMap>,
    /// Optional pricing metadata.
    pub pricing: Option<TokenPricing>,
}

impl ModelSpec {
    /// Creates a model spec with conservative default capabilities.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: None,
            api_format: None,
            context_window: None,
            max_output_tokens: None,
            capabilities: BASIC,
            thinking_level_map: None,
            pricing: None,
        }
    }

    fn dynamic(id: &str, provider: &ProviderSpec) -> Self {
        let mut spec = Self::new(id);
        spec.context_window = Some(128_000);
        spec.max_output_tokens = Some(16_384);
        spec.capabilities = default_capabilities(provider.api_format);
        spec
    }
}

/// A provider supported by the registry.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderSpec {
    /// Stable provider ID.
    pub id: String,
    /// Human-readable provider name.
    pub name: String,
    /// Base URL used by the provider API.
    pub base_url: String,
    /// Provider-level API format.
    pub api_format: ApiFormat,
    /// Authentication requirement.
    pub auth: AuthRequirement,
    /// Environment variables checked for credentials.
    pub env_keys: Vec<String>,
    /// Static headers sent with each request.
    pub headers: Vec<HeaderSpec>,
    /// Default model ID.
    pub default_model: String,
    /// Known models.
    pub models: Vec<ModelSpec>,
}

impl ProviderSpec {
    /// Try to read an API key from this provider's environment keys.
    #[must_use]
    pub fn api_key_from_env(&self) -> Option<String> {
        self.env_keys.iter().find_map(|key| {
            std::env::var(key)
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        })
    }

    /// Whether this provider requires credentials.
    #[must_use]
    pub const fn requires_key(&self) -> bool {
        matches!(self.auth, AuthRequirement::Required)
    }

    /// Whether this provider can be probed without credentials.
    #[must_use]
    pub fn is_reachable(&self) -> bool {
        if self.auth != AuthRequirement::None {
            return true;
        }
        let Some(host_port) = extract_host_port(&self.base_url) else {
            return false;
        };
        let addrs: Vec<std::net::SocketAddr> = match host_port.to_socket_addrs() {
            Ok(it) => it.collect(),
            Err(_) => return false,
        };
        addrs.into_iter().any(|addr| {
            std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(200))
                .is_ok()
        })
    }

    /// Gets the provider-local model spec for a model ID.
    #[must_use]
    pub fn model(&self, model: &str) -> Option<&ModelSpec> {
        let model = self.canonical_model_id(model);
        self.models.iter().find(|entry| entry.id == model)
    }

    /// Gets the context window for a model.
    #[must_use]
    pub fn context_window(&self, model: &str) -> u64 {
        self.model(model)
            .and_then(|model| model.context_window)
            .unwrap_or(128_000)
    }

    fn canonical_model_id<'model>(&self, model: &'model str) -> &'model str {
        let Some((provider, model_id)) = model.split_once('/') else {
            return model;
        };
        if provider == self.id { model_id } else { model }
    }
}

/// Resolved provider/model metadata ready for adapter construction.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    /// Provider metadata.
    pub provider: ProviderSpec,
    /// Model metadata.
    pub model: ModelSpec,
    /// Effective API format.
    pub api_format: ApiFormat,
    /// Effective base URL.
    pub base_url: String,
    /// Resolved authentication material.
    pub auth: ResolvedAuth,
    /// Static request headers.
    pub headers: Vec<HeaderSpec>,
}

impl ResolvedModel {
    /// Returns the provider-local model ID.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model.id
    }

    /// Returns the stable provider ID.
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider.id
    }

    /// Returns model capabilities.
    #[must_use]
    pub const fn capabilities(&self) -> ProviderCapabilities {
        self.model.capabilities
    }

    /// Returns the model context window when configured.
    #[must_use]
    pub const fn context_window(&self) -> Option<u64> {
        self.model.context_window
    }
}

/// A flat row for model pickers.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRow {
    /// Stable provider ID.
    pub provider_id: String,
    /// Human-readable provider name.
    pub provider_name: String,
    /// Provider-local model ID.
    pub model_id: String,
    /// Optional display name.
    pub model_name: Option<String>,
    /// Context window in tokens.
    pub context_window: Option<u64>,
    /// Effective API format.
    pub api_format: ApiFormat,
    /// Whether this is the provider default.
    pub is_default: bool,
}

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

    /// Inserts or merges a provider spec.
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
                resolve_provider_auth(provider, auth).is_ok()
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
        let resolved_auth = resolve_provider_auth(provider, auth)?;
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
    pub fn build_provider(&self, resolved: &ResolvedModel) -> Result<Box<dyn Provider>> {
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

fn build_provider(resolved: &ResolvedModel) -> Result<Box<dyn Provider>> {
    let auth = resolved.auth.adapter_auth();
    let headers = resolved.headers.clone();
    let provider: Box<dyn Provider> = match resolved.api_format {
        ApiFormat::AnthropicMessages => Box::new(
            AnthropicMessages::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .model(resolved.model_id())
                .build()?,
        ),
        ApiFormat::OpenAiChatCompletions => Box::new(
            OpenAiChatCompletions::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .model(resolved.model_id())
                .build()?,
        ),
        ApiFormat::OpenAiResponses => Box::new(
            OpenAiResponses::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .model(resolved.model_id())
                .thinking_level_map(resolved.model.thinking_level_map.clone())
                .build()?,
        ),
        ApiFormat::GoogleGenerativeAi => Box::new(
            GoogleGenerativeAi::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .model(resolved.model_id())
                .build()?,
        ),
    };
    Ok(provider)
}

fn resolve_provider_auth(provider: &ProviderSpec, auth: &AuthStore) -> Result<ResolvedAuth> {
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

fn redacted_key_names<S: BuildHasher>(keys: &HashMap<String, String, S>) -> Vec<String> {
    let mut names = keys.keys().cloned().collect::<Vec<_>>();
    names.sort();
    names
}

fn merge_provider(existing: &mut ProviderSpec, incoming: ProviderSpec) {
    existing.name = incoming.name;
    existing.base_url = incoming.base_url;
    existing.api_format = incoming.api_format;
    existing.auth = incoming.auth;
    existing.env_keys = incoming.env_keys;
    existing.headers = incoming.headers;
    existing.default_model = incoming.default_model;

    for model in incoming.models {
        if let Some(existing_model) = existing
            .models
            .iter_mut()
            .find(|existing_model| existing_model.id == model.id)
        {
            *existing_model = model;
        } else {
            existing.models.push(model);
        }
    }
}

fn extract_host_port(api_base: &str) -> Option<String> {
    let trimmed = api_base
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let authority = trimmed.split('/').next()?;
    if authority.contains(':') {
        Some(authority.to_string())
    } else {
        let port = if api_base.starts_with("https://") {
            443
        } else {
            80
        };
        Some(format!("{authority}:{port}"))
    }
}

const BASIC: ProviderCapabilities = ProviderCapabilities {
    streaming: true,
    tool_use: true,
    vision: false,
    thinking: false,
    system_prompt: true,
    caching: false,
};

const FULL: ProviderCapabilities = ProviderCapabilities {
    streaming: true,
    tool_use: true,
    vision: true,
    thinking: false,
    system_prompt: true,
    caching: false,
};

const FULL_THINKING: ProviderCapabilities = ProviderCapabilities {
    streaming: true,
    tool_use: true,
    vision: true,
    thinking: true,
    system_prompt: true,
    caching: true,
};

const PROVIDER_REGISTRY_PRICING_SOURCE: &str = "cersei provider registry";

fn default_capabilities(api_format: ApiFormat) -> ProviderCapabilities {
    match api_format {
        ApiFormat::AnthropicMessages => FULL_THINKING,
        ApiFormat::OpenAiResponses => FULL_THINKING,
        ApiFormat::OpenAiChatCompletions | ApiFormat::GoogleGenerativeAi => FULL,
    }
}

fn token_pricing(input_per_million: f64, output_per_million: f64) -> TokenPricing {
    TokenPricing {
        input_per_million,
        output_per_million,
        source: PROVIDER_REGISTRY_PRICING_SOURCE.to_string(),
    }
}

fn model(id: &str, context_window: u64, capabilities: ProviderCapabilities) -> ModelSpec {
    ModelSpec {
        id: id.to_string(),
        name: None,
        api_format: None,
        context_window: Some(context_window),
        max_output_tokens: Some(16_384),
        capabilities,
        thinking_level_map: None,
        pricing: None,
    }
}

fn priced_model(
    id: &str,
    context_window: u64,
    capabilities: ProviderCapabilities,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelSpec {
    ModelSpec {
        pricing: Some(token_pricing(input_per_million, output_per_million)),
        ..model(id, context_window, capabilities)
    }
}

fn provider(
    id: &str,
    name: &str,
    base_url: &str,
    env_keys: &[&str],
    api_format: ApiFormat,
    default_model: &str,
    models: Vec<ModelSpec>,
) -> ProviderSpec {
    ProviderSpec {
        id: id.to_string(),
        name: name.to_string(),
        base_url: base_url.to_string(),
        api_format,
        auth: if env_keys.is_empty() {
            AuthRequirement::None
        } else {
            AuthRequirement::Required
        },
        env_keys: env_keys.iter().map(|key| (*key).to_string()).collect(),
        headers: Vec::new(),
        default_model: default_model.to_string(),
        models,
    }
}

fn builtin_provider_specs() -> Vec<ProviderSpec> {
    vec![
        provider(
            "anthropic",
            "Anthropic",
            "https://api.anthropic.com",
            &["ANTHROPIC_API_KEY", "ANTHROPIC_KEY"],
            ApiFormat::AnthropicMessages,
            "claude-sonnet-4-6",
            vec![
                priced_model("claude-opus-4-6", 200_000, FULL_THINKING, 15.0, 75.0),
                priced_model("claude-sonnet-4-6", 200_000, FULL_THINKING, 3.0, 15.0),
                priced_model("claude-haiku-4-5", 200_000, FULL, 0.25, 1.25),
            ],
        ),
        provider(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            &["OPENAI_API_KEY"],
            ApiFormat::OpenAiResponses,
            "gpt-5.4-2026-03-05",
            vec![
                model("gpt-5.4-2026-03-05", 1_000_000, FULL_THINKING),
                priced_model("gpt-5.3-chat-latest", 1_000_000, FULL_THINKING, 2.0, 10.0),
                priced_model("gpt-5.3-chat", 1_000_000, FULL_THINKING, 2.0, 10.0),
                model("gpt-5.3-chatgpt", 1_000_000, FULL_THINKING),
                priced_model("gpt-5-chat", 1_000_000, FULL_THINKING, 2.0, 10.0),
                priced_model("gpt-4o", 128_000, FULL, 2.50, 10.0),
                priced_model("gpt-4-turbo", 128_000, FULL, 10.0, 30.0),
                priced_model("o1", 200_000, FULL_THINKING, 15.0, 60.0),
                priced_model("o3", 200_000, FULL_THINKING, 10.0, 40.0),
                priced_model("o3-pro", 200_000, FULL_THINKING, 10.0, 40.0),
            ],
        ),
        provider(
            "google",
            "Google",
            "https://generativelanguage.googleapis.com/v1beta",
            &["GOOGLE_API_KEY", "GEMINI_API_KEY"],
            ApiFormat::GoogleGenerativeAi,
            "gemini-3.1-pro-preview",
            vec![
                priced_model("gemini-3.1-pro-preview", 2_000_000, FULL, 1.25, 5.0),
                priced_model("gemini-3.0-flash", 1_000_000, FULL, 0.075, 0.30),
                priced_model("gemini-2.0-flash", 1_000_000, FULL, 0.075, 0.30),
                priced_model("gemini-2.0-pro", 1_000_000, FULL, 1.25, 5.0),
                priced_model("gemini-1.5-pro", 2_000_000, FULL, 1.25, 5.0),
                priced_model("gemini-1.5-flash", 1_000_000, FULL, 0.075, 0.30),
            ],
        ),
        provider(
            "mistral",
            "Mistral",
            "https://api.mistral.ai/v1",
            &["MISTRAL_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "mistral-large-latest",
            vec![
                priced_model("mistral-large-latest", 128_000, FULL, 2.0, 6.0),
                model("codestral-latest", 256_000, BASIC),
            ],
        ),
        provider(
            "groq",
            "Groq",
            "https://api.groq.com/openai/v1",
            &["GROQ_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "llama-3.1-70b-versatile",
            vec![
                model("llama-3.1-70b-versatile", 128_000, BASIC),
                model("llama-3.1-8b-instant", 128_000, BASIC),
                model("mixtral-8x7b-32768", 32_768, BASIC),
            ],
        ),
        provider(
            "deepseek",
            "DeepSeek",
            "https://api.deepseek.com/v1",
            &["DEEPSEEK_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "deepseek-chat",
            vec![
                priced_model("deepseek-chat", 64_000, FULL, 0.27, 1.10),
                priced_model("deepseek-coder", 64_000, BASIC, 0.27, 1.10),
            ],
        ),
        provider(
            "xai",
            "xAI",
            "https://api.x.ai/v1",
            &["XAI_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "grok-2",
            vec![model("grok-2", 128_000, FULL)],
        ),
        provider(
            "together",
            "Together",
            "https://api.together.xyz/v1",
            &["TOGETHER_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            vec![model(
                "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                128_000,
                BASIC,
            )],
        ),
        provider(
            "fireworks",
            "Fireworks",
            "https://api.fireworks.ai/inference/v1",
            &["FIREWORKS_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "accounts/fireworks/models/llama-v3p1-70b-instruct",
            vec![model(
                "accounts/fireworks/models/llama-v3p1-70b-instruct",
                128_000,
                BASIC,
            )],
        ),
        provider(
            "perplexity",
            "Perplexity",
            "https://api.perplexity.ai",
            &["PERPLEXITY_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "llama-3.1-sonar-large-128k-online",
            vec![model("llama-3.1-sonar-large-128k-online", 128_000, BASIC)],
        ),
        provider(
            "cerebras",
            "Cerebras",
            "https://api.cerebras.ai/v1",
            &["CEREBRAS_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "llama3.1-70b",
            vec![model("llama3.1-70b", 128_000, BASIC)],
        ),
        provider(
            "ollama",
            "Ollama",
            "http://localhost:11434/v1",
            &[],
            ApiFormat::OpenAiChatCompletions,
            "llama3.1",
            Vec::new(),
        ),
        provider(
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1",
            &["OPENROUTER_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "openrouter/auto",
            Vec::new(),
        ),
        provider(
            "cohere",
            "Cohere",
            "https://api.cohere.com/compatibility/v1",
            &["COHERE_API_KEY", "CO_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "command-r-plus",
            vec![
                model("command-r-plus", 128_000, FULL),
                model("command-r", 128_000, FULL),
                model("command-a", 256_000, FULL),
            ],
        ),
        provider(
            "sambanova",
            "SambaNova",
            "https://api.sambanova.ai/v1",
            &["SAMBANOVA_API_KEY"],
            ApiFormat::OpenAiChatCompletions,
            "Meta-Llama-3.1-70B-Instruct",
            vec![
                model("Meta-Llama-3.1-70B-Instruct", 128_000, BASIC),
                model("Meta-Llama-3.1-405B-Instruct", 128_000, BASIC),
            ],
        ),
    ]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registry_resolves_current_providers() {
        let registry = ProviderRegistry::builtin();
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openai", "key");
        auth.insert_provider_key("anthropic", "key");
        auth.insert_provider_key("google", "key");

        assert_eq!(
            registry
                .resolve_model("openai", "gpt-5.4-2026-03-05", &auth)
                .unwrap()
                .api_format,
            ApiFormat::OpenAiResponses
        );
        assert_eq!(
            registry
                .resolve_model("anthropic", "claude-sonnet-4-6", &auth)
                .unwrap()
                .api_format,
            ApiFormat::AnthropicMessages
        );
        assert_eq!(
            registry
                .resolve_model("google", "gemini-3.1-pro-preview", &auth)
                .unwrap()
                .api_format,
            ApiFormat::GoogleGenerativeAi
        );
    }

    #[test]
    fn custom_provider_specs_override_and_extend_models() {
        let custom = ProviderSpec {
            id: "openai".to_string(),
            name: "OpenAI Proxy".to_string(),
            base_url: "http://localhost:8080/v1".to_string(),
            api_format: ApiFormat::OpenAiChatCompletions,
            auth: AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            default_model: "local-default".to_string(),
            models: vec![ModelSpec {
                id: "local-default".to_string(),
                name: Some("Local Default".to_string()),
                context_window: Some(64_000),
                ..ModelSpec::new("local-default")
            }],
        };

        let registry = ProviderRegistry::with_configured([custom]);
        let provider = registry.provider("openai").unwrap();

        assert_eq!(provider.name, "OpenAI Proxy");
        assert!(provider.model("gpt-4o").is_some());
        assert!(provider.model("local-default").is_some());
    }

    #[test]
    fn auth_resolution_handles_required_optional_and_none() {
        let required = ProviderRegistry::builtin()
            .provider("openai")
            .unwrap()
            .clone();
        let mut optional = required.clone();
        optional.id = "optional".to_string();
        optional.auth = AuthRequirement::Optional;
        let mut none = required.clone();
        none.id = "none".to_string();
        none.auth = AuthRequirement::None;
        let registry = ProviderRegistry::with_configured([optional, none]);
        let empty = AuthStore::no_credentials();

        assert!(registry.resolve_model("openai", "gpt-4o", &empty).is_err());
        assert!(matches!(
            registry
                .resolve_model("optional", "gpt-4o", &empty)
                .unwrap()
                .auth,
            ResolvedAuth::None
        ));
        assert!(matches!(
            registry
                .resolve_model("none", "gpt-4o", &empty)
                .unwrap()
                .auth,
            ResolvedAuth::None
        ));
    }

    #[test]
    fn debug_redacts_auth_store_and_header_values() {
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openai", "sk-secret");
        let auth_debug = format!("{auth:?}");

        assert!(auth_debug.contains("openai"));
        assert!(!auth_debug.contains("sk-secret"));

        let header = HeaderSpec {
            name: "Authorization".to_string(),
            value: "Bearer secret".to_string(),
        };
        let header_debug = format!("{header:?}");

        assert!(header_debug.contains("Authorization"));
        assert!(header_debug.contains("(...)"));
        assert!(!header_debug.contains("Bearer secret"));
    }

    #[test]
    fn pricing_lookup_accepts_first_party_provider_prefix() {
        let estimate = estimate_cost("openai/gpt-4o", 1_000_000, 1_000_000).unwrap();

        assert_eq!(estimate.pricing.provider, "openai");
        assert_eq!(estimate.pricing.model, "gpt-4o");
        assert!((estimate.total_usd - 12.5).abs() < f64::EPSILON);
    }

    #[test]
    fn registry_model_lookup_preserves_model_ids_with_slashes() {
        let registry = ProviderRegistry::builtin();
        let provider = registry.provider("together").unwrap();

        assert!(
            provider
                .model("meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo")
                .is_some()
        );
        assert!(
            provider
                .model("together/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo")
                .is_some()
        );
    }

    #[test]
    fn estimate_cost_unknown_model_is_none() {
        assert!(estimate_cost("custom-provider/my-model", 1_000, 1_000).is_none());
        assert!(estimate_cost("llama3.1", 1_000, 1_000).is_none());
        assert!(estimate_cost("openrouter/anthropic/claude-sonnet-4-6", 1_000, 1_000).is_none());
    }
}
