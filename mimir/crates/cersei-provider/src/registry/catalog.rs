use crate::{ProviderCacheHintPolicy, ProviderCapabilities};

use super::spec::{
    ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderSpec, ThinkingLevelMap,
    TokenPricing,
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

const FULL_CACHING: ProviderCapabilities = ProviderCapabilities {
    streaming: true,
    tool_use: true,
    vision: true,
    thinking: false,
    system_prompt: true,
    caching: true,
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

impl ModelSpec {
    pub(super) fn dynamic(id: &str, provider: &ProviderSpec) -> Self {
        let mut spec = Self::new(id);
        spec.context_window = Some(128_000);
        spec.max_output_tokens = Some(16_384);
        spec.capabilities = default_capabilities(provider.api_format);
        spec
    }
}

fn default_capabilities(api_format: ApiFormat) -> ProviderCapabilities {
    match api_format {
        ApiFormat::AnthropicMessages => FULL_THINKING,
        ApiFormat::OpenAiResponses => FULL_THINKING,

        ApiFormat::ChatGptResponses => FULL_THINKING,
        ApiFormat::GoogleGenerativeAi => FULL_CACHING,
        ApiFormat::OpenAiChatCompletions => FULL,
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

fn gpt55_model(
    id: &str,
    context_window: u64,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelSpec {
    let mut model = priced_model(
        id,
        context_window,
        FULL_THINKING,
        input_per_million,
        output_per_million,
    );
    model.max_output_tokens = Some(128_000);
    model.thinking_level_map = Some(ThinkingLevelMap {
        low: "low".to_string(),
        medium: "medium".to_string(),
        high: "high".to_string(),
        xhigh: "xhigh".to_string(),
    });
    model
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

        credential_kind: CredentialKind::ApiKey,
        auth: if env_keys.is_empty() {
            AuthRequirement::None
        } else {
            AuthRequirement::Required
        },
        env_keys: env_keys.iter().map(|key| (*key).to_string()).collect(),
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: default_model.to_string(),
        models,
    }
}

fn oauth_provider(
    id: &str,
    name: &str,
    base_url: &str,
    api_format: ApiFormat,
    default_model: &str,
    models: Vec<ModelSpec>,
) -> ProviderSpec {
    ProviderSpec {
        id: id.to_string(),
        name: name.to_string(),
        base_url: base_url.to_string(),
        api_format,

        credential_kind: CredentialKind::OAuth,
        auth: AuthRequirement::Required,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        default_model: default_model.to_string(),
        models,
    }
}

fn chatgpt_model(
    id: &str,
    name: &str,
    context_window: u64,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelSpec {
    let mut model = priced_model(
        id,
        context_window,
        FULL_THINKING,
        input_per_million,
        output_per_million,
    );
    model.name = Some(name.to_string());
    model.max_output_tokens = Some(128_000);
    model.thinking_level_map = Some(ThinkingLevelMap {
        low: "low".to_string(),
        medium: "medium".to_string(),
        high: "high".to_string(),
        xhigh: "xhigh".to_string(),
    });
    model
}

fn with_cache_hints(
    mut provider: ProviderSpec,
    cache_hints: ProviderCacheHintPolicy,
) -> ProviderSpec {
    provider.cache_hints = cache_hints;
    provider
}

#[expect(
    clippy::too_many_lines,
    reason = "The central provider catalog is easier to audit in one table."
)]
pub(super) fn builtin_provider_specs() -> Vec<ProviderSpec> {
    vec![
        with_cache_hints(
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
            ProviderCacheHintPolicy::anthropic_messages(),
        ),
        with_cache_hints(
            provider(
                "openai",
                "OpenAI",
                "https://api.openai.com/v1",
                &["OPENAI_API_KEY"],
                ApiFormat::OpenAiResponses,
                "gpt-5.4-2026-03-05",
                vec![
                    model("gpt-5.4-2026-03-05", 1_000_000, FULL_THINKING),
                    gpt55_model("gpt-5.5", 272_000, 5.0, 30.0),
                    gpt55_model("gpt-5.5-pro", 1_050_000, 30.0, 180.0),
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
            ProviderCacheHintPolicy::openai_responses(),
        ),
        with_cache_hints(
            oauth_provider(
                "chatgpt",
                "ChatGPT",
                "https://chatgpt.com/backend-api",
                ApiFormat::ChatGptResponses,
                "gpt-5.5",
                vec![
                    chatgpt_model("gpt-5.5", "GPT-5.5", 272_000, 5.0, 30.0),
                    chatgpt_model("gpt-5.4", "GPT-5.4", 272_000, 2.5, 15.0),
                    chatgpt_model("gpt-5.4-mini", "GPT-5.4 mini", 272_000, 0.75, 4.5),
                    chatgpt_model(
                        "gpt-5.3-chatgpt-spark",
                        "GPT-5.3 ChatGPT Spark",
                        128_000,
                        1.75,
                        14.0,
                    ),
                ],
            ),
            ProviderCacheHintPolicy::chatgpt_responses(),
        ),
        provider(
            "google",
            "Google",
            "https://generativelanguage.googleapis.com/v1beta",
            &["GOOGLE_API_KEY", "GEMINI_API_KEY"],
            ApiFormat::GoogleGenerativeAi,
            "gemini-3.1-pro-preview",
            vec![
                priced_model("gemini-3.1-pro-preview", 2_000_000, FULL_CACHING, 1.25, 5.0),
                priced_model("gemini-3.0-flash", 1_000_000, FULL_CACHING, 0.075, 0.30),
                priced_model("gemini-2.0-flash", 1_000_000, FULL_CACHING, 0.075, 0.30),
                priced_model("gemini-2.0-pro", 1_000_000, FULL_CACHING, 1.25, 5.0),
                priced_model("gemini-1.5-pro", 2_000_000, FULL_CACHING, 1.25, 5.0),
                priced_model("gemini-1.5-flash", 1_000_000, FULL_CACHING, 0.075, 0.30),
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
        with_cache_hints(
            provider(
                "openrouter",
                "OpenRouter",
                "https://openrouter.ai/api/v1",
                &["OPENROUTER_API_KEY"],
                ApiFormat::OpenAiChatCompletions,
                "openrouter/auto",
                Vec::new(),
            ),
            ProviderCacheHintPolicy::sticky_session(),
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
