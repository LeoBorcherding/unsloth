use crate::{ProviderCacheHintPolicy, ProviderCapabilities};
use std::{
    fmt::{self, Debug, Formatter},
    net::ToSocketAddrs,
};

use super::auth::ResolvedAuth;

/// API wire format used by a provider or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiFormat {
    /// Anthropic Messages API.
    AnthropicMessages,
    /// OpenAI Chat Completions `/chat/completions` API.
    OpenAiChatCompletions,
    /// OpenAI Responses API.
    OpenAiResponses,
    /// Responses API through ChatGPT OAuth.
    ChatGptResponses,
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

            Self::ChatGptResponses => "chatgpt-responses",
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

            "chatgpt-responses" => Some(Self::ChatGptResponses),
            "google-generative-ai" => Some(Self::GoogleGenerativeAi),
            _ => None,
        }
    }

    /// Returns the prompt-cache policy for this API format.
    #[must_use]
    pub const fn default_cache_hint_policy(self) -> ProviderCacheHintPolicy {
        match self {
            Self::AnthropicMessages => ProviderCacheHintPolicy::anthropic_messages(),
            Self::OpenAiResponses => ProviderCacheHintPolicy::openai_responses(),
            Self::ChatGptResponses => ProviderCacheHintPolicy::chatgpt_responses(),
            Self::OpenAiChatCompletions | Self::GoogleGenerativeAi => {
                ProviderCacheHintPolicy::disabled()
            }
        }
    }
}

/// Credential material accepted by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CredentialKind {
    /// Provider authenticates with an API key.
    ApiKey,
    /// Provider authenticates with OAuth access and refresh tokens.
    OAuth,
}

impl CredentialKind {
    /// Returns the config spelling for this credential kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::OAuth => "oauth",
        }
    }

    /// Parses a config credential kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "api_key" => Some(Self::ApiKey),
            "oauth" => Some(Self::OAuth),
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

/// Canonical Mimir reasoning effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    /// Disable explicit provider reasoning when the model supports it.
    Off,
    /// Minimal effort reasoning.
    Minimal,
    /// Low effort reasoning.
    Low,
    /// Medium effort reasoning.
    Medium,
    /// High effort reasoning.
    High,
    /// Maximum effort reasoning.
    XHigh,
    /// Provider-native maximum reasoning above extra high.
    Max,
}

impl ReasoningEffort {
    const VALUES: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    /// Converts a legacy token budget into a canonical effort.
    #[must_use]
    pub const fn from_budget_tokens(tokens: u32) -> Self {
        match tokens {
            0..=1_024 => Self::Minimal,
            1_025..=4_096 => Self::Low,
            4_097..=8_192 => Self::Medium,
            8_193..=16_384 => Self::High,
            _ => Self::XHigh,
        }
    }

    fn clamp_candidates(self) -> impl Iterator<Item = Self> {
        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        Self::VALUES[index..]
            .iter()
            .chain(Self::VALUES[..index].iter().rev())
            .copied()
    }
}

/// Provider label override for a reasoning level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkingLevelValue {
    /// Use this provider label.
    Label(String),
    /// This reasoning level is intentionally unavailable.
    Disabled,
}

impl ThinkingLevelValue {
    /// Creates a provider label override.
    #[must_use]
    pub fn label(value: impl Into<String>) -> Self {
        Self::Label(value.into())
    }
}

/// Per-effort reasoning labels for a provider API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingLevelMap {
    /// Provider label for disabled reasoning, when supported.
    pub off: Option<ThinkingLevelValue>,
    /// Provider label for minimal effort, when supported.
    pub minimal: Option<ThinkingLevelValue>,
    /// Provider label for low effort, when supported.
    pub low: Option<ThinkingLevelValue>,
    /// Provider label for medium effort, when supported.
    pub medium: Option<ThinkingLevelValue>,
    /// Provider label for high effort, when supported.
    pub high: Option<ThinkingLevelValue>,
    /// Provider label for maximum effort, when supported.
    pub xhigh: Option<ThinkingLevelValue>,
    /// Provider label for native maximum effort, when supported.
    pub max: Option<ThinkingLevelValue>,
}

impl ThinkingLevelMap {
    /// Creates a map from optional provider labels.
    #[must_use]
    pub fn new(
        off: Option<ThinkingLevelValue>,
        minimal: Option<ThinkingLevelValue>,
        low: Option<ThinkingLevelValue>,
        medium: Option<ThinkingLevelValue>,
        high: Option<ThinkingLevelValue>,
        xhigh: Option<ThinkingLevelValue>,
        max: Option<ThinkingLevelValue>,
    ) -> Self {
        Self {
            off,
            minimal,
            low,
            medium,
            high,
            xhigh,
            max,
        }
    }

    /// Creates a map where all provider labels match Mimir labels.
    #[must_use]
    pub fn canonical() -> Self {
        Self::new(
            None,
            Some(ThinkingLevelValue::label("minimal")),
            Some(ThinkingLevelValue::label("low")),
            Some(ThinkingLevelValue::label("medium")),
            Some(ThinkingLevelValue::label("high")),
            Some(ThinkingLevelValue::label("xhigh")),
            None,
        )
    }

    /// Creates a map that follows the original default reasoning-level semantics.
    #[must_use]
    pub fn provider_default() -> Self {
        Self::new(None, None, None, None, None, None, None)
    }

    /// Creates a map from provider effort labels.
    #[must_use]
    pub fn from_effort_values<'value>(values: impl IntoIterator<Item = &'value str>) -> Self {
        let values = values
            .into_iter()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .collect::<Vec<_>>();
        Self::new(
            first_effort_label(&values, &["none", "off"]).map(ThinkingLevelValue::label),
            Some(effort_value(&values, &["minimal"])),
            Some(effort_value(&values, &["low"])),
            Some(effort_value(&values, &["medium"])),
            Some(effort_value(&values, &["high"])),
            Some(effort_value(&values, &["xhigh"])),
            Some(effort_value(&values, &["max"])),
        )
    }

    /// Maps a Mimir effort to the nearest supported provider label.
    #[must_use]
    pub fn map(&self, effort: ReasoningEffort) -> Option<String> {
        if effort == ReasoningEffort::Off {
            return self.provider_label(ReasoningEffort::Off);
        }
        effort
            .clamp_candidates()
            .filter(|candidate| *candidate != ReasoningEffort::Off)
            .find_map(|candidate| self.provider_label(candidate))
    }

    /// Returns whether the model exposes this effort level.
    #[must_use]
    pub fn supports_effort(&self, effort: ReasoningEffort) -> bool {
        match self.configured_value(effort) {
            Some(ThinkingLevelValue::Label(_)) => true,
            Some(ThinkingLevelValue::Disabled) => false,
            None => !matches!(effort, ReasoningEffort::XHigh | ReasoningEffort::Max),
        }
    }

    fn configured_value(&self, effort: ReasoningEffort) -> Option<&ThinkingLevelValue> {
        match effort {
            ReasoningEffort::Off => self.off.as_ref(),
            ReasoningEffort::Minimal => self.minimal.as_ref(),
            ReasoningEffort::Low => self.low.as_ref(),
            ReasoningEffort::Medium => self.medium.as_ref(),
            ReasoningEffort::High => self.high.as_ref(),
            ReasoningEffort::XHigh => self.xhigh.as_ref(),
            ReasoningEffort::Max => self.max.as_ref(),
        }
    }

    fn provider_label(&self, effort: ReasoningEffort) -> Option<String> {
        match self.configured_value(effort) {
            Some(ThinkingLevelValue::Label(label)) => Some(label.clone()),
            Some(ThinkingLevelValue::Disabled) => None,
            None => default_reasoning_label(effort).map(str::to_string),
        }
    }
}

fn first_effort_label(values: &[&str], candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .find(|candidate| {
            values
                .iter()
                .any(|value| value.eq_ignore_ascii_case(candidate))
        })
        .map(|candidate| (*candidate).to_string())
}

fn effort_value(values: &[&str], candidates: &[&str]) -> ThinkingLevelValue {
    first_effort_label(values, candidates)
        .map_or(ThinkingLevelValue::Disabled, ThinkingLevelValue::label)
}

fn default_reasoning_label(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::Off | ReasoningEffort::XHigh | ReasoningEffort::Max => None,
        ReasoningEffort::Minimal => Some("minimal"),
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
    }
}

/// Input or output modality advertised for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelModality {
    /// Plain text content.
    Text,
    /// Image content.
    Image,
    /// Audio content.
    Audio,
    /// Video content.
    Video,
    /// PDF document content.
    Pdf,
}

impl ModelModality {
    /// Returns the config spelling for this modality.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Pdf => "pdf",
        }
    }

    /// Parses a config modality string.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "text" => Some(Self::Text),
            "image" => Some(Self::Image),
            "audio" => Some(Self::Audio),
            "video" => Some(Self::Video),
            "pdf" => Some(Self::Pdf),
            _ => None,
        }
    }
}

/// A model supported by a provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// Provider-local model ID.
    pub id: String,
    /// Optional display name.
    pub name: Option<String>,
    /// Optional provider API model ID when this row is a catalog alias.
    pub api_model_id: Option<String>,
    /// Optional API-format override.
    pub api_format: Option<ApiFormat>,
    /// Context window in tokens.
    pub context_window: Option<u64>,
    /// Maximum output tokens.
    pub max_output_tokens: Option<u32>,
    /// Modalities accepted as model input.
    pub input_modalities: Vec<ModelModality>,
    /// Modalities emitted as model output.
    pub output_modalities: Vec<ModelModality>,

    /// Provider capabilities for this model.
    pub capabilities: ProviderCapabilities,
    /// Provider-specific thinking effort label map.
    pub thinking_level_map: Option<ThinkingLevelMap>,
    /// Whether this model uses a boolean provider thinking toggle.
    pub thinking_toggle: bool,
    /// Raw reasoning option kinds advertised by the catalog.
    pub reasoning_options: Vec<String>,

    /// Static headers sent only when this model is selected.
    pub headers: Vec<HeaderSpec>,
    /// Static OpenAI-compatible request body parameters.
    pub body_params: serde_json::Map<String, serde_json::Value>,
}

impl ModelSpec {
    /// Creates a model spec with conservative default capabilities.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: None,
            api_model_id: None,
            api_format: None,
            context_window: None,
            max_output_tokens: None,
            input_modalities: vec![ModelModality::Text],
            output_modalities: vec![ModelModality::Text],

            capabilities: ProviderCapabilities {
                streaming: true,
                tool_use: true,
                vision: false,
                thinking: false,
                system_prompt: true,
                caching: false,
            },
            thinking_level_map: None,
            thinking_toggle: false,
            reasoning_options: Vec::new(),

            headers: Vec::new(),
            body_params: serde_json::Map::new(),
        }
    }

    /// Returns true when the model accepts image input.
    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        self.input_modalities.contains(&ModelModality::Image)
    }

    /// Returns the configured maximum output tokens.
    #[must_use]
    pub const fn max_output_tokens(&self) -> Option<u32> {
        self.max_output_tokens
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
    /// Kind of credential accepted when authentication is enabled.
    pub credential_kind: CredentialKind,

    /// Authentication requirement.
    pub auth: AuthRequirement,
    /// Environment variables checked for credentials.
    pub env_keys: Vec<String>,
    /// Static headers sent with each request.
    pub headers: Vec<HeaderSpec>,
    /// Safe automatic prompt-cache hints for this provider.
    pub cache_hints: ProviderCacheHintPolicy,
    /// Whether `cache_hints` came from user config and must not follow API overrides.
    pub cache_hints_configured: bool,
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

    /// Whether this provider requires authentication material.
    #[must_use]
    pub const fn requires_auth(&self) -> bool {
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
    pub fn context_window(&self, model: &str) -> Option<u64> {
        self.model(model).and_then(|model| model.context_window)
    }

    /// Returns the cache policy for an effective model API format.
    #[must_use]
    pub fn effective_cache_hints(&self, api_format: ApiFormat) -> ProviderCacheHintPolicy {
        if self.cache_hints_configured
            || (self.cache_hints.enabled && api_format == self.api_format)
        {
            self.cache_hints
        } else {
            api_format.default_cache_hint_policy()
        }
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
    /// Effective prompt-cache policy for this provider/model transport.
    pub cache_hints: ProviderCacheHintPolicy,
}

impl ResolvedModel {
    /// Returns the provider-local model ID.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model.id
    }

    /// Returns the provider API model ID used on the wire.
    #[must_use]
    pub fn api_model_id(&self) -> &str {
        self.model
            .api_model_id
            .as_deref()
            .unwrap_or(self.model.id.as_str())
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

    /// Returns the model maximum output tokens when configured.
    #[must_use]
    pub const fn max_output_tokens(&self) -> Option<u32> {
        self.model.max_output_tokens
    }

    /// Returns true when this model accepts image input.
    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        self.model.supports_image_input()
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
    /// Effective API format.
    pub api_format: ApiFormat,
    /// Whether this is the provider default.
    pub is_default: bool,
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
