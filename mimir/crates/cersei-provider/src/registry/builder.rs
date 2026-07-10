use crate::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    adapters::{
        anthropic::AnthropicMessages, google::GoogleGenerativeAi,
        openai_chat::OpenAiChatCompletions, chatgpt_responses::ChatGptResponses,
        openai_responses::OpenAiResponses,
    },
};
use cersei_types::Result;

use super::spec::{ApiFormat, ResolvedModel};

pub(super) fn build_provider(resolved: &ResolvedModel) -> Result<Box<dyn Provider>> {
    let transport = build_transport(resolved)?;
    Ok(Box::new(ResolvedProvider {
        transport,
        resolved: resolved.clone(),
    }))
}

pub(super) fn build_transport(resolved: &ResolvedModel) -> Result<Box<dyn Provider>> {
    let auth = resolved.auth.adapter_auth();
    let headers = resolved.headers.clone();
    let provider: Box<dyn Provider> = match resolved.api_format {
        ApiFormat::AnthropicMessages => Box::new(
            AnthropicMessages::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .cache_hint_policy(resolved.cache_hints)
                .model(resolved.api_model_id())
                .body_params(resolved.model.body_params.clone())
                .build()?,
        ),
        ApiFormat::OpenAiChatCompletions => Box::new(
            OpenAiChatCompletions::builder()
                .base_url(&resolved.base_url)
                .auth(auth)
                .headers(headers)
                .cache_hint_policy(resolved.cache_hints)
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
                .cache_hint_policy(resolved.cache_hints)
                .model(resolved.api_model_id())
                .thinking(resolved.capabilities().thinking)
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
                .cache_hint_policy(resolved.cache_hints)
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

struct ResolvedProvider {
    transport: Box<dyn Provider>,
    resolved: ResolvedModel,
}

#[async_trait::async_trait]
impl Provider for ResolvedProvider {
    fn name(&self) -> &str {
        self.resolved.provider_id()
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.resolved.context_window().unwrap_or_default()
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        self.resolved.capabilities()
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.resolved.cache_hints
    }

    async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionStream> {
        self.rewrite_model(&mut request.model);
        self.transport.complete(request).await
    }

    async fn list_models(&self) -> Result<Vec<String>> {
        self.transport.list_models().await
    }
}

impl ResolvedProvider {
    fn rewrite_model(&self, model: &mut String) {
        if model.trim().is_empty() || model == self.resolved.model_id() {
            *model = self.resolved.api_model_id().to_string();
        }
    }
}
