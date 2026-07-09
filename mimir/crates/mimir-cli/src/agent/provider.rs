use cersei_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};

use crate::llm::connection::Connection;

pub(super) fn provider_for_session(
    connection: &Connection,
) -> cersei_types::Result<Box<dyn Provider>> {
    let provider = connection.build_provider()?;
    Ok(Box::new(MimirCatalogProvider {
        inner: provider,
        catalog_model_id: connection.model().to_string(),
        api_model_id: connection.resolved().api_model_id().to_string(),
        context_window: connection.configured_context_window_tokens(),
        capabilities: connection.resolved().capabilities(),
    }))
}

pub(super) struct MimirCatalogProvider {
    pub(super) inner: Box<dyn Provider>,
    pub(super) catalog_model_id: String,
    pub(super) api_model_id: String,
    pub(super) context_window: Option<u64>,
    pub(super) capabilities: ProviderCapabilities,
}

#[async_trait::async_trait]
impl Provider for MimirCatalogProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window.unwrap_or_default()
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        self.capabilities
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.inner.cache_hint_policy()
    }

    async fn complete(
        &self,
        mut request: CompletionRequest,
    ) -> cersei_types::Result<CompletionStream> {
        if request.model.trim().is_empty() || request.model == self.catalog_model_id {
            request.model.clone_from(&self.api_model_id);
        }
        self.inner.complete(request).await
    }

    async fn list_models(&self) -> cersei_types::Result<Vec<String>> {
        self.inner.list_models().await
    }

    async fn count_tokens(
        &self,
        messages: &[cersei_types::Message],
        model: &str,
    ) -> cersei_types::Result<u64> {
        let model = if model.trim().is_empty() || model == self.catalog_model_id {
            self.api_model_id.as_str()
        } else {
            model
        };
        self.inner.count_tokens(messages, model).await
    }
}
