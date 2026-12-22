use std::sync::OnceLock;

use super::spec::{ApiFormat, ResolvedModel};
use crate::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    anthropic::AnthropicMessages, chatgpt_responses::ChatGptResponses, gemini::GoogleGenerativeAi,
    openai::OpenAiChatCompletions, openai_responses::OpenAiResponses,
};

pub(super) fn build_provider(resolved: &ResolvedModel) -> ResolvedProvider {
    ResolvedProvider {
        transport: OnceLock::new(),
        resolved: resolved.clone(),
    }
}

pub(super) fn build_transport(resolved: &ResolvedModel) -> Box<dyn Provider> {
    let provider: Box<dyn Provider> = match resolved.api_format {
        ApiFormat::AnthropicMessages => Box::new(AnthropicMessages::from_resolved(resolved)),
        ApiFormat::OpenAiChatCompletions => {
            Box::new(OpenAiChatCompletions::from_resolved(resolved))
        }
        ApiFormat::OpenAiResponses => Box::new(OpenAiResponses::from_resolved(resolved)),
        ApiFormat::ChatGptResponses => Box::new(ChatGptResponses::from_resolved(resolved)),
        ApiFormat::GoogleGenerativeAi => Box::new(GoogleGenerativeAi::from_resolved(resolved)),
    };
    provider
}

pub(super) struct ResolvedProvider {
    transport: OnceLock<Box<dyn Provider>>,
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

    async fn complete(
        &self,
        mut request: CompletionRequest,
    ) -> mimir_types::Result<CompletionStream> {
        self.rewrite_model(&mut request.model);
        self.transport().complete(request).await
    }

    async fn list_models(&self) -> mimir_types::Result<Vec<crate::DiscoveredModel>> {
        self.transport().list_models().await
    }
}

impl ResolvedProvider {
    fn transport(&self) -> &dyn Provider {
        self.transport
            .get_or_init(|| build_transport(&self.resolved))
            .as_ref()
    }

    fn rewrite_model(&self, model: &mut String) {
        if model.trim().is_empty() || model == self.resolved.model_id() {
            *model = self.resolved.api_model_id().to_string();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{ModelSpec, ResolvedAuth};

    fn resolved_model() -> ResolvedModel {
        ResolvedModel {
            provider_id: "lazy-test".to_string(),
            model: ModelSpec {
                context_window: Some(128_000),
                ..ModelSpec::new("catalog-model")
            },
            api_format: ApiFormat::AnthropicMessages,
            base_url: "https://example.test/v1".to_string(),
            auth: ResolvedAuth::None,
            headers: Vec::new(),
            cache_hints: ProviderCacheHintPolicy::anthropic_messages(),
        }
    }

    #[tokio::test]
    async fn provider_transport_is_lazy_and_reused_after_first_actual_use() {
        let provider = build_provider(&resolved_model());

        assert!(provider.transport.get().is_none());
        assert_eq!(provider.name(), "lazy-test");
        assert_eq!(provider.context_window("ignored"), 128_000);
        assert_eq!(
            provider.cache_hint_policy(),
            ProviderCacheHintPolicy::anthropic_messages()
        );
        assert!(provider.transport.get().is_none());

        let first_result = provider.list_models().await;
        assert!(first_result.is_err());
        let first_transport = provider
            .transport
            .get()
            .expect("first transport operation should initialize the adapter")
            .as_ref();

        let second_result = provider.list_models().await;
        assert!(second_result.is_err());
        let second_transport = provider
            .transport
            .get()
            .expect("initialized adapter should remain available")
            .as_ref();
        assert!(std::ptr::eq(first_transport, second_transport));
    }
}
