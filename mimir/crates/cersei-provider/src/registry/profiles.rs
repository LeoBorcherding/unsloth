use crate::{ProviderCacheHintPolicy, ProviderCapabilities};

use super::spec::{
    ApiFormat, AuthRequirement, CredentialKind, ModelModality, ModelSpec, ProviderSpec,
    ThinkingLevelMap, TokenPricing,
};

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

const FALLBACK_PRICING_SOURCE: &str = "mimir fallback profile";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProviderProfile {
    pub(super) id: &'static str,
    pub(super) models_dev_id: Option<&'static str>,
    pub(super) name: &'static str,
    pub(super) base_url: &'static str,
    pub(super) env_keys: &'static [&'static str],
    pub(super) api_format: ApiFormat,
    pub(super) credential_kind: CredentialKind,
    pub(super) auth: AuthRequirement,
    pub(super) cache_hints: ProviderCacheHintPolicy,
    pub(super) default_model: &'static str,
}

impl ProviderProfile {
    pub(super) fn base_spec(self, models: Vec<ModelSpec>) -> ProviderSpec {
        ProviderSpec {
            id: self.id.to_string(),
            name: self.name.to_string(),
            base_url: self.base_url.to_string(),
            api_format: self.api_format,
            credential_kind: self.credential_kind,
            auth: self.auth,
            env_keys: self.env_keys.iter().map(|key| (*key).to_string()).collect(),
            headers: Vec::new(),
            cache_hints: self.cache_hints,
            default_model: self.default_model.to_string(),
            models,
        }
    }
}

const PROFILES: &[ProviderProfile] = &[
    ProviderProfile {
        id: "anthropic",
        models_dev_id: Some("anthropic"),
        name: "Anthropic",
        base_url: "https://api.anthropic.com",
        env_keys: &["ANTHROPIC_API_KEY", "ANTHROPIC_KEY"],
        api_format: ApiFormat::AnthropicMessages,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::anthropic_messages(),
        default_model: "claude-sonnet-4-6",
    },
    ProviderProfile {
        id: "openai",
        models_dev_id: Some("openai"),
        name: "OpenAI",
        base_url: "https://api.openai.com/v1",
        env_keys: &["OPENAI_API_KEY"],
        api_format: ApiFormat::OpenAiResponses,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::openai_responses(),
        default_model: "gpt-5.5",
    },
    ProviderProfile {
        id: "chatgpt",
        models_dev_id: None,
        name: "ChatGPT",
        base_url: "https://chatgpt.com/backend-api",
        env_keys: &[],
        api_format: ApiFormat::ChatGptResponses,
        credential_kind: CredentialKind::OAuth,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::chatgpt_responses(),
        default_model: "gpt-5.5",
    },
    ProviderProfile {
        id: "google",
        models_dev_id: Some("google"),
        name: "Google",
        base_url: "https://generativelanguage.googleapis.com/v1beta",
        env_keys: &["GOOGLE_API_KEY", "GEMINI_API_KEY"],
        api_format: ApiFormat::GoogleGenerativeAi,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "gemini-3.1-pro-preview",
    },
    ProviderProfile {
        id: "mistral",
        models_dev_id: Some("mistral"),
        name: "Mistral",
        base_url: "https://api.mistral.ai/v1",
        env_keys: &["MISTRAL_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "mistral-large-latest",
    },
    ProviderProfile {
        id: "groq",
        models_dev_id: Some("groq"),
        name: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        env_keys: &["GROQ_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "llama-3.1-70b-versatile",
    },
    ProviderProfile {
        id: "deepseek",
        models_dev_id: Some("deepseek"),
        name: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        env_keys: &["DEEPSEEK_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "deepseek-chat",
    },
    ProviderProfile {
        id: "xai",
        models_dev_id: Some("xai"),
        name: "xAI",
        base_url: "https://api.x.ai/v1",
        env_keys: &["XAI_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "grok-4.3",
    },
    ProviderProfile {
        id: "together",
        models_dev_id: Some("togetherai"),
        name: "Together",
        base_url: "https://api.together.xyz/v1",
        env_keys: &["TOGETHER_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    },
    ProviderProfile {
        id: "fireworks",
        models_dev_id: Some("fireworks-ai"),
        name: "Fireworks",
        base_url: "https://api.fireworks.ai/inference/v1",
        env_keys: &["FIREWORKS_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "accounts/fireworks/models/llama-v3p1-70b-instruct",
    },
    ProviderProfile {
        id: "perplexity",
        models_dev_id: Some("perplexity"),
        name: "Perplexity",
        base_url: "https://api.perplexity.ai",
        env_keys: &["PERPLEXITY_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "sonar-pro",
    },
    ProviderProfile {
        id: "cerebras",
        models_dev_id: Some("cerebras"),
        name: "Cerebras",
        base_url: "https://api.cerebras.ai/v1",
        env_keys: &["CEREBRAS_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "llama3.1-70b",
    },
    ProviderProfile {
        id: "openrouter",
        models_dev_id: Some("openrouter"),
        name: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        env_keys: &["OPENROUTER_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::sticky_session(),
        default_model: "openrouter/auto",
    },
    ProviderProfile {
        id: "cohere",
        models_dev_id: Some("cohere"),
        name: "Cohere",
        base_url: "https://api.cohere.com/compatibility/v1",
        env_keys: &["COHERE_API_KEY", "CO_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "command-r-plus",
    },
    ProviderProfile {
        id: "sambanova",
        models_dev_id: Some("sambanova"),
        name: "SambaNova",
        base_url: "https://api.sambanova.ai/v1",
        env_keys: &["SAMBANOVA_API_KEY"],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "Meta-Llama-3.1-70B-Instruct",
    },
    ProviderProfile {
        id: "ollama",
        models_dev_id: None,
        name: "Ollama",
        base_url: "http://localhost:11434/v1",
        env_keys: &[],
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: "llama3.1",
    },
];

pub(super) const fn profiles() -> &'static [ProviderProfile] {
    PROFILES
}

pub(super) fn manual_profile_models(profile: ProviderProfile) -> Vec<ModelSpec> {
    match profile.id {
        "anthropic" => vec![
            priced_model(
                "claude-opus-4-6",
                200_000,
                128_000,
                FULL_THINKING,
                15.0,
                75.0,
            ),
            priced_model(
                "claude-sonnet-4-6",
                200_000,
                64_000,
                FULL_THINKING,
                3.0,
                15.0,
            ),
            priced_model("claude-haiku-4-5", 200_000, 64_000, FULL, 1.0, 5.0),
        ],
        "openai" => vec![
            priced_model("gpt-5.5", 1_050_000, 128_000, FULL_THINKING, 5.0, 30.0),
            priced_model(
                "gpt-5.5-pro",
                1_050_000,
                128_000,
                FULL_THINKING,
                30.0,
                180.0,
            ),
            priced_model("gpt-4o", 128_000, 16_384, FULL, 2.5, 10.0),
        ],
        "chatgpt" => vec![
            chatgpt_model("gpt-5.5", "GPT-5.5", 1_050_000, 128_000, 5.0, 30.0),
            chatgpt_model("gpt-5.4", "GPT-5.4", 272_000, 128_000, 2.5, 15.0),
            chatgpt_model("gpt-5.4-mini", "GPT-5.4 mini", 272_000, 128_000, 0.75, 4.5),
            chatgpt_model(
                "gpt-5.3-chatgpt-spark",
                "GPT-5.3 ChatGPT Spark",
                128_000,
                128_000,
                1.75,
                14.0,
            ),
        ],
        "google" => vec![
            priced_model("gemini-3.1-pro-preview", 2_000_000, 65_536, FULL, 1.25, 5.0),
            priced_model("gemini-3.0-flash", 1_000_000, 65_536, FULL, 0.075, 0.30),
        ],
        "mistral" => vec![
            priced_model("mistral-large-latest", 128_000, 16_384, FULL, 2.0, 6.0),
            model_with_context("codestral-latest", 256_000, 16_384, BASIC),
        ],
        "groq" => vec![model_with_context(
            "llama-3.1-70b-versatile",
            128_000,
            16_384,
            BASIC,
        )],
        "deepseek" => vec![priced_model(
            "deepseek-chat",
            64_000,
            8_192,
            FULL,
            0.27,
            1.10,
        )],
        "xai" => vec![model_with_context("grok-4.3", 256_000, 64_000, FULL)],
        "together" => vec![model_with_context(
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            128_000,
            16_384,
            BASIC,
        )],
        "fireworks" => vec![model_with_context(
            "accounts/fireworks/models/llama-v3p1-70b-instruct",
            128_000,
            16_384,
            BASIC,
        )],
        "perplexity" => vec![model_with_context("sonar-pro", 200_000, 8_000, FULL)],
        "cerebras" => vec![model_with_context("llama3.1-70b", 128_000, 16_384, BASIC)],
        "openrouter" => vec![model_with_context("openrouter/auto", 128_000, 16_384, FULL)],
        "cohere" => vec![model_with_context("command-r-plus", 128_000, 16_384, FULL)],
        "sambanova" => vec![model_with_context(
            "Meta-Llama-3.1-70B-Instruct",
            128_000,
            16_384,
            BASIC,
        )],
        "ollama" => Vec::new(),
        _ => Vec::new(),
    }
}

pub(super) fn fallback_provider_specs() -> Vec<ProviderSpec> {
    profiles()
        .iter()
        .copied()
        .map(|profile| profile.base_spec(manual_profile_models(profile)))
        .collect()
}

fn model_with_context(
    id: &str,
    context_window: u64,
    max_output_tokens: u32,
    capabilities: ProviderCapabilities,
) -> ModelSpec {
    let mut model = ModelSpec::new(id);
    model.context_window = Some(context_window);
    model.max_output_tokens = Some(max_output_tokens);
    model.input_modalities = if capabilities.vision {
        vec![ModelModality::Text, ModelModality::Image]
    } else {
        vec![ModelModality::Text]
    };
    model.output_modalities = vec![ModelModality::Text];
    model.capabilities = capabilities;
    if capabilities.thinking {
        model.thinking_level_map = Some(ThinkingLevelMap::canonical());
    }
    model
}

fn priced_model(
    id: &str,
    context_window: u64,
    max_output_tokens: u32,
    capabilities: ProviderCapabilities,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelSpec {
    ModelSpec {
        pricing: Some(TokenPricing {
            input_per_million,
            output_per_million,
            source: FALLBACK_PRICING_SOURCE.to_string(),
        }),
        ..model_with_context(id, context_window, max_output_tokens, capabilities)
    }
}

fn chatgpt_model(
    id: &str,
    name: &str,
    context_window: u64,
    max_output_tokens: u32,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelSpec {
    let mut model = priced_model(
        id,
        context_window,
        max_output_tokens,
        FULL_THINKING,
        input_per_million,
        output_per_million,
    );
    model.name = Some(name.to_string());
    model.thinking_level_map = Some(ThinkingLevelMap::canonical());
    model
}
