use crate::ProviderCapabilities;

use super::{
    models_dev::provider_specs_from_json,
    profiles::fallback_provider_specs,
    spec::{ApiFormat, ModelModality, ModelSpec, ProviderSpec, ThinkingLevelMap},
};

const BUILTIN_MODELS_DEV_CATALOG: &str = include_str!("models_dev_snapshot.json");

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

impl ModelSpec {
    pub(super) fn dynamic(id: &str, provider: &ProviderSpec) -> Self {
        let mut spec = Self::new(id);
        spec.context_window = Some(128_000);
        spec.max_output_tokens = Some(16_384);
        spec.input_modalities = vec![ModelModality::Text, ModelModality::Image];
        spec.output_modalities = vec![ModelModality::Text];
        spec.capabilities = default_capabilities(provider.api_format);
        if spec.capabilities.thinking {
            spec.thinking_level_map = Some(ThinkingLevelMap::canonical());
        }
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

pub(super) fn builtin_provider_specs() -> Vec<ProviderSpec> {
    provider_specs_from_models_dev_json(BUILTIN_MODELS_DEV_CATALOG)
        .unwrap_or_else(|_| fallback_provider_specs())
}

pub(super) fn provider_specs_from_models_dev_json(
    input: &str,
) -> Result<Vec<ProviderSpec>, String> {
    provider_specs_from_json(input)
}
