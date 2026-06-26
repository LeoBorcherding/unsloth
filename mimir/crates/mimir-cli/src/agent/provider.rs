use cersei_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};

use crate::{llm::connection::Connection, session::SessionConfig};

pub(super) fn provider_for_session(
    connection: &Connection,
    session: &SessionConfig,
) -> cersei_types::Result<Box<dyn Provider>> {
    let provider = connection.build_provider()?;
    Ok(match session.model.context_window_tokens {
        Some(context_window) => Box::new(ContextWindowOverrideProvider {
            inner: provider,
            context_window,
        }),
        None => provider,
    })
}

pub(super) struct ContextWindowOverrideProvider {
    pub(super) inner: Box<dyn Provider>,
    pub(super) context_window: u64,
}

#[async_trait::async_trait]
impl Provider for ContextWindowOverrideProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, model: &str) -> ProviderCapabilities {
        self.inner.capabilities(model)
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.inner.cache_hint_policy()
    }

    async fn complete(&self, request: CompletionRequest) -> cersei_types::Result<CompletionStream> {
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
        self.inner.count_tokens(messages, model).await
    }
}
