use cersei_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
};

use crate::{llm::connection::Connection, session::SessionConfig};

pub(super) fn provider_for_session(
    connection: &Connection,
    session: &SessionConfig,
) -> cersei_types::Result<Box<dyn Provider>> {
    let provider = connection.build_provider()?;
    let context_window = if session.model.context_window_tokens_manual {
        session.model.context_window_tokens
    } else {
        connection.configured_context_window_tokens()
    };
    Ok(match context_window {
        Some(context_window) => Box::new(MimirContextWindowProvider {
            inner: provider,
            context_window,
        }),
        None => provider,
    })
}

pub(super) struct MimirContextWindowProvider {
    pub(super) inner: Box<dyn Provider>,
    pub(super) context_window: u64,
}

#[async_trait::async_trait]
impl Provider for MimirContextWindowProvider {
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
