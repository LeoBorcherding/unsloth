//! Static registry of known LLM providers.
//!
//! Each entry contains the provider's API base URL, env var names for auth,
//! API format (Anthropic or OpenAI-compatible), and known models with
//! context windows and capabilities.

use crate::ProviderCapabilities;
use std::net::ToSocketAddrs;

/// API format used by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiFormat {
    /// Anthropic's native API format (different SSE events, system prompt handling).
    Anthropic,
    /// OpenAI-compatible `/v1/chat/completions` format (used by most providers).
    OpenAiCompatible,
    /// Google Gemini native `generateContent` API format.
    Google,
}

/// A known LLM provider.
#[derive(Debug, Clone)]
pub struct ProviderEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub api_base: &'static str,
    pub env_keys: &'static [&'static str],
    pub api_format: ApiFormat,
    pub default_model: &'static str,
    pub models: &'static [ModelEntry],
}

/// A known model within a provider.
#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub id: &'static str,
    pub context_window: u64,
    pub capabilities: ProviderCapabilities,
    pub pricing: Option<TokenPricing>,
}

/// Token pricing metadata for a known model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenPricing {
    /// Input-token price in USD per one million tokens.
    pub input_per_million: f64,
    /// Output-token price in USD per one million tokens.
    pub output_per_million: f64,
    /// Human-readable pricing provenance.
    pub source: &'static str,
}

impl TokenPricing {
    const fn for_model(self, provider: &'static str, model: &'static str) -> ModelPricing {
        ModelPricing {
            provider,
            model,
            input_per_million: self.input_per_million,
            output_per_million: self.output_per_million,
            source: self.source,
        }
    }
}

/// Resolved static pricing metadata for a known model ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPricing {
    /// Provider that owns this model metadata.
    pub provider: &'static str,
    /// Canonical model ID this pricing applies to.
    pub model: &'static str,
    /// Input-token price in USD per one million tokens.
    pub input_per_million: f64,
    /// Output-token price in USD per one million tokens.
    pub output_per_million: f64,
    /// Human-readable pricing provenance.
    pub source: &'static str,
}

impl ModelPricing {
    /// Estimates the USD cost for the given token counts.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "cost estimates are approximate telemetry derived from token counts"
    )]
    pub fn estimate(self, input_tokens: u64, output_tokens: u64) -> CostEstimate {
        let input_usd = (input_tokens as f64 / 1_000_000.0) * self.input_per_million;
        let output_usd = (output_tokens as f64 / 1_000_000.0) * self.output_per_million;
        CostEstimate {
            pricing: self,
            input_usd,
            output_usd,
            total_usd: input_usd + output_usd,
        }
    }
}

/// USD cost estimate with pricing provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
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

impl ProviderEntry {
    /// Try to read an API key from the environment using this provider's env key list.
    #[must_use]
    pub fn api_key_from_env(&self) -> Option<String> {
        for key in self.env_keys {
            if let Ok(val) = std::env::var(key)
                && !val.is_empty()
            {
                return Some(val);
            }
        }
        None
    }

    /// Whether this provider requires an API key (Ollama does not).
    #[must_use]
    pub const fn requires_key(&self) -> bool {
        !self.env_keys.is_empty()
    }

    /// Whether a local provider (one with no `env_keys`, e.g. Ollama) is
    /// actually reachable right now. Does a 200ms TCP probe against the
    /// host:port parsed out of `api_base`. Returns `true` when the probe
    /// succeeds, `false` otherwise. Providers that *do* require a key
    /// return `true` unconditionally (their availability is gated on the
    /// env var, not connectivity).
    #[must_use]
    pub fn is_reachable(&self) -> bool {
        if self.requires_key() {
            return true;
        }
        let host_port = extract_host_port(self.api_base);
        let Some(host_port) = host_port else {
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

    /// Get the context window for a model, falling back to a default.
    #[must_use]
    pub fn context_window(&self, model: &str) -> u64 {
        self.model(model).map_or(128_000, |m| m.context_window)
    }

    /// Look up a model in this provider entry.
    #[must_use]
    pub fn model(&self, model: &str) -> Option<&ModelEntry> {
        let model = self.canonical_model_id(model);
        self.models.iter().find(|entry| entry.id == model)
    }

    fn canonical_model_id<'model>(&self, model: &'model str) -> &'model str {
        let Some((provider, model_id)) = model.split_once('/') else {
            return model;
        };
        if provider == self.id { model_id } else { model }
    }
}

// ─── Capabilities shorthand ────────────────────────────────────────────────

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

const BASIC: ProviderCapabilities = ProviderCapabilities {
    streaming: true,
    tool_use: true,
    vision: false,
    thinking: false,
    system_prompt: true,
    caching: false,
};

const PROVIDER_REGISTRY_PRICING_SOURCE: &str = "cersei provider registry";

const fn token_pricing(input_per_million: f64, output_per_million: f64) -> TokenPricing {
    TokenPricing {
        input_per_million,
        output_per_million,
        source: PROVIDER_REGISTRY_PRICING_SOURCE,
    }
}

const fn model_entry(
    id: &'static str,
    context_window: u64,
    capabilities: ProviderCapabilities,
) -> ModelEntry {
    ModelEntry {
        id,
        context_window,
        capabilities,
        pricing: None,
    }
}

const fn priced_model_entry(
    id: &'static str,
    context_window: u64,
    capabilities: ProviderCapabilities,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelEntry {
    ModelEntry {
        id,
        context_window,
        capabilities,
        pricing: Some(token_pricing(input_per_million, output_per_million)),
    }
}

// ─── Provider Registry ─────────────────────────────────────────────────────

pub static REGISTRY: &[ProviderEntry] = &[
    ProviderEntry {
        id: "anthropic",
        name: "Anthropic",
        api_base: "https://api.anthropic.com",
        env_keys: &["ANTHROPIC_API_KEY", "ANTHROPIC_KEY"],
        api_format: ApiFormat::Anthropic,
        default_model: "claude-sonnet-4-6",
        models: &[
            priced_model_entry("claude-opus-4-6", 200_000, FULL_THINKING, 15.0, 75.0),
            priced_model_entry("claude-sonnet-4-6", 200_000, FULL_THINKING, 3.0, 15.0),
            priced_model_entry("claude-haiku-4-5", 200_000, FULL, 0.25, 1.25),
        ],
    },
    ProviderEntry {
        id: "openai",
        name: "OpenAI",
        api_base: "https://api.openai.com/v1",
        env_keys: &["OPENAI_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "gpt-5.4-2026-03-05",
        models: &[
            model_entry("gpt-5.4-2026-03-05", 1_000_000, FULL),
            priced_model_entry("gpt-5.3-chat-latest", 1_000_000, FULL, 2.0, 10.0),
            priced_model_entry("gpt-5.3-chat", 1_000_000, FULL, 2.0, 10.0),
            model_entry("gpt-5.3-chatgpt", 1_000_000, FULL),
            priced_model_entry("gpt-5-chat", 1_000_000, FULL, 2.0, 10.0),
            priced_model_entry("gpt-4o", 128_000, FULL, 2.50, 10.0),
            priced_model_entry("gpt-4-turbo", 128_000, FULL, 10.0, 30.0),
            priced_model_entry("o1", 200_000, FULL, 15.0, 60.0),
            priced_model_entry("o3", 200_000, FULL, 10.0, 40.0),
            priced_model_entry("o3-pro", 200_000, FULL, 10.0, 40.0),
        ],
    },
    ProviderEntry {
        id: "google",
        name: "Google",
        api_base: "https://generativelanguage.googleapis.com/v1beta",
        env_keys: &["GOOGLE_API_KEY", "GEMINI_API_KEY"],
        api_format: ApiFormat::Google,
        default_model: "gemini-3.1-pro-preview",
        models: &[
            priced_model_entry("gemini-3.1-pro-preview", 2_000_000, FULL, 1.25, 5.0),
            priced_model_entry("gemini-3.0-flash", 1_000_000, FULL, 0.075, 0.30),
            priced_model_entry("gemini-2.0-flash", 1_000_000, FULL, 0.075, 0.30),
            priced_model_entry("gemini-2.0-pro", 1_000_000, FULL, 1.25, 5.0),
            priced_model_entry("gemini-1.5-pro", 2_000_000, FULL, 1.25, 5.0),
            priced_model_entry("gemini-1.5-flash", 1_000_000, FULL, 0.075, 0.30),
        ],
    },
    ProviderEntry {
        id: "mistral",
        name: "Mistral",
        api_base: "https://api.mistral.ai/v1",
        env_keys: &["MISTRAL_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "mistral-large-latest",
        models: &[
            priced_model_entry("mistral-large-latest", 128_000, FULL, 2.0, 6.0),
            model_entry("codestral-latest", 256_000, BASIC),
        ],
    },
    ProviderEntry {
        id: "groq",
        name: "Groq",
        api_base: "https://api.groq.com/openai/v1",
        env_keys: &["GROQ_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "llama-3.1-70b-versatile",
        models: &[
            model_entry("llama-3.1-70b-versatile", 128_000, BASIC),
            model_entry("llama-3.1-8b-instant", 128_000, BASIC),
            model_entry("mixtral-8x7b-32768", 32_768, BASIC),
        ],
    },
    ProviderEntry {
        id: "deepseek",
        name: "DeepSeek",
        api_base: "https://api.deepseek.com/v1",
        env_keys: &["DEEPSEEK_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "deepseek-chat",
        models: &[
            priced_model_entry("deepseek-chat", 64_000, FULL, 0.27, 1.10),
            priced_model_entry("deepseek-coder", 64_000, BASIC, 0.27, 1.10),
        ],
    },
    ProviderEntry {
        id: "xai",
        name: "xAI",
        api_base: "https://api.x.ai/v1",
        env_keys: &["XAI_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "grok-2",
        models: &[model_entry("grok-2", 128_000, FULL)],
    },
    ProviderEntry {
        id: "together",
        name: "Together",
        api_base: "https://api.together.xyz/v1",
        env_keys: &["TOGETHER_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        models: &[model_entry(
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            128_000,
            BASIC,
        )],
    },
    ProviderEntry {
        id: "fireworks",
        name: "Fireworks",
        api_base: "https://api.fireworks.ai/inference/v1",
        env_keys: &["FIREWORKS_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "accounts/fireworks/models/llama-v3p1-70b-instruct",
        models: &[model_entry(
            "accounts/fireworks/models/llama-v3p1-70b-instruct",
            128_000,
            BASIC,
        )],
    },
    ProviderEntry {
        id: "perplexity",
        name: "Perplexity",
        api_base: "https://api.perplexity.ai",
        env_keys: &["PERPLEXITY_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "llama-3.1-sonar-large-128k-online",
        models: &[model_entry(
            "llama-3.1-sonar-large-128k-online",
            128_000,
            BASIC,
        )],
    },
    ProviderEntry {
        id: "cerebras",
        name: "Cerebras",
        api_base: "https://api.cerebras.ai/v1",
        env_keys: &["CEREBRAS_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "llama3.1-70b",
        models: &[model_entry("llama3.1-70b", 128_000, BASIC)],
    },
    ProviderEntry {
        id: "ollama",
        name: "Ollama",
        api_base: "http://localhost:11434/v1",
        env_keys: &[],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "llama3.1",
        models: &[],
    },
    ProviderEntry {
        id: "openrouter",
        name: "OpenRouter",
        api_base: "https://openrouter.ai/api/v1",
        env_keys: &["OPENROUTER_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "openrouter/auto",
        models: &[],
    },
    ProviderEntry {
        id: "cohere",
        name: "Cohere",
        api_base: "https://api.cohere.com/compatibility/v1",
        env_keys: &["COHERE_API_KEY", "CO_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "command-r-plus",
        models: &[
            model_entry("command-r-plus", 128_000, FULL),
            model_entry("command-r", 128_000, FULL),
            model_entry("command-a", 256_000, FULL),
        ],
    },
    ProviderEntry {
        id: "sambanova",
        name: "SambaNova",
        api_base: "https://api.sambanova.ai/v1",
        env_keys: &["SAMBANOVA_API_KEY"],
        api_format: ApiFormat::OpenAiCompatible,
        default_model: "Meta-Llama-3.1-70B-Instruct",
        models: &[
            model_entry("Meta-Llama-3.1-70B-Instruct", 128_000, BASIC),
            model_entry("Meta-Llama-3.1-405B-Instruct", 128_000, BASIC),
        ],
    },
];

/// Look up a provider by ID.
#[must_use]
pub fn lookup(provider_id: &str) -> Option<&'static ProviderEntry> {
    REGISTRY.iter().find(|e| e.id == provider_id)
}

/// All registered providers.
#[must_use]
pub fn all() -> &'static [ProviderEntry] {
    REGISTRY
}

/// Providers that have valid auth configured in the environment **and** — for
/// local providers without an API key (e.g. Ollama) — are actually reachable
/// via a quick TCP probe.
///
/// The probe prevents `from_model_string("auto")` from silently picking Ollama
/// when the daemon is not running, which was causing the CLI to default to
/// `llama3.1` on machines without any LLM installed.
#[must_use]
pub fn available() -> Vec<&'static ProviderEntry> {
    REGISTRY
        .iter()
        .filter(|e| {
            if e.requires_key() {
                e.api_key_from_env().is_some()
            } else {
                e.is_reachable()
            }
        })
        .collect()
}

/// Looks up static pricing for a known model ID.
#[must_use]
pub fn pricing_for_model(model: &str) -> Option<ModelPricing> {
    REGISTRY.iter().find_map(|provider| {
        let model = provider.model(model)?;
        let pricing = model.pricing?;
        Some(pricing.for_model(provider.id, model.id))
    })
}

/// Estimates USD cost for known model IDs.
///
/// Returns `None` when the model is unknown instead of applying a default rate.
#[must_use]
pub fn estimate_cost(model: &str, input_tokens: u64, output_tokens: u64) -> Option<CostEstimate> {
    pricing_for_model(model).map(|pricing| pricing.estimate(input_tokens, output_tokens))
}

/// Extract a `host:port` string from an http(s) URL for TCP probing.
fn extract_host_port(api_base: &str) -> Option<String> {
    let trimmed = api_base
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let authority = trimmed.split('/').next()?;
    if authority.contains(':') {
        Some(authority.to_string())
    } else {
        // default ports based on scheme
        let port = if api_base.starts_with("https://") {
            443
        } else {
            80
        };
        Some(format!("{authority}:{port}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_cost_uses_provider_registry_pricing() {
        let estimate = estimate_cost("claude-sonnet-4-6", 1_000_000, 2_000_000).unwrap();

        assert_eq!(estimate.pricing.provider, "anthropic");
        assert_eq!(estimate.pricing.model, "claude-sonnet-4-6");
        assert!((estimate.input_usd - 3.0).abs() < f64::EPSILON);
        assert!((estimate.output_usd - 30.0).abs() < f64::EPSILON);
        assert!((estimate.total_usd - 33.0).abs() < f64::EPSILON);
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
        let provider = lookup("together").unwrap();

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
