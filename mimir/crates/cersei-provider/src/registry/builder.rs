use crate::{
    Provider,
    adapters::{
        anthropic::AnthropicMessages, google::GoogleGenerativeAi,
        openai_chat::OpenAiChatCompletions, chatgpt_responses::ChatGptResponses,
        openai_responses::OpenAiResponses,
    },
};
use cersei_types::Result;

use super::spec::{ApiFormat, ResolvedModel};

pub(super) fn build_provider(resolved: &ResolvedModel) -> Result<Box<dyn Provider>> {
    let auth = resolved.auth.adapter_auth();
    let headers = resolved.headers.clone();
    let provider: Box<dyn Provider> = match resolved.api_format {
        ApiFormat::AnthropicMessages => Box::new(
            AnthropicMessages::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .cache_hint_policy(resolved.provider.cache_hints)
                .model(resolved.api_model_id())
                .body_params(resolved.model.body_params.clone())
                .build()?,
        ),
        ApiFormat::OpenAiChatCompletions => Box::new(
            OpenAiChatCompletions::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .cache_hint_policy(resolved.provider.cache_hints)
                .model(resolved.api_model_id())
                .thinking_level_map(resolved.model.thinking_level_map.clone())
                .thinking_toggle(resolved.model.thinking_toggle)
                .body_params(resolved.model.body_params.clone())
                .build()?,
        ),
        ApiFormat::OpenAiResponses => Box::new(
            OpenAiResponses::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .cache_hint_policy(resolved.provider.cache_hints)
                .model(resolved.api_model_id())
                .thinking_level_map(resolved.model.thinking_level_map.clone())
                .body_params(resolved.model.body_params.clone())
                .build()?,
        ),

        ApiFormat::ChatGptResponses => Box::new(
            ChatGptResponses::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .account_id(resolved.auth.account_id().map(str::to_string))
                .headers(headers)
                .cache_hint_policy(resolved.provider.cache_hints)
                .model(resolved.api_model_id())
                .thinking_level_map(resolved.model.thinking_level_map.clone())
                .body_params(resolved.model.body_params.clone())
                .build()?,
        ),
        ApiFormat::GoogleGenerativeAi => Box::new(
            GoogleGenerativeAi::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .model(resolved.api_model_id())
                .thinking_level_map(resolved.model.thinking_level_map.clone())
                .thinking_toggle(resolved.model.thinking_toggle)
                .body_params(resolved.model.body_params.clone())
                .build()?,
        ),
    };
    Ok(provider)
}
