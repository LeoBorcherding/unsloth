//! Shared runtime for all model-generated summaries.

use std::sync::Arc;

use cersei_provider::{CompletionRequest, CompletionResponse, Provider};
use cersei_types::Result;

/// Resolved provider, model, identity, and output bound for summary requests.
#[derive(Clone)]
pub(crate) struct SummaryRuntime {
    provider: Arc<dyn Provider>,
    provider_id: String,
    model: String,
    max_output_tokens: Option<u32>,
}

impl SummaryRuntime {
    pub(crate) fn new(
        provider: Arc<dyn Provider>,
        provider_id: String,
        model: String,
        max_output_tokens: Option<u32>,
    ) -> Self {
        Self {
            provider,
            provider_id,
            model,
            max_output_tokens: max_output_tokens.filter(|tokens| *tokens > 0),
        }
    }

    pub(crate) fn provider_id(&self) -> &str {
        &self.provider_id
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    /// Bounds a summary request by the model's known nonzero output capability.
    pub(crate) fn bounded_max_tokens(&self, target: u32) -> u32 {
        self.max_output_tokens.map_or(target, |cap| target.min(cap))
    }

    pub(crate) async fn complete(
        &self,
        mut request: CompletionRequest,
    ) -> Result<CompletionResponse> {
        request.model.clone_from(&self.model);
        request.max_tokens = self.bounded_max_tokens(request.max_tokens);
        crate::collect_completion(self.provider.as_ref(), request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionStream, ProviderCapabilities};

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            1
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> Result<CompletionStream> {
            unreachable!("token-bound tests do not call the provider")
        }
    }

    fn runtime(max_output_tokens: Option<u32>) -> SummaryRuntime {
        SummaryRuntime::new(
            Arc::new(NoopProvider),
            "summary".to_string(),
            "summary-model".to_string(),
            max_output_tokens,
        )
    }

    #[test]
    fn low_nonzero_cap_bounds_summary_target() {
        assert_eq!(runtime(Some(128)).bounded_max_tokens(512), 128);
    }

    #[test]
    fn unknown_or_zero_cap_preserves_summary_target() {
        assert_eq!(runtime(None).bounded_max_tokens(512), 512);
        assert_eq!(runtime(Some(0)).bounded_max_tokens(512), 512);
    }
}
