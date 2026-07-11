//! Shared runtime for all model-generated summaries.

use std::sync::Arc;

// Provider tokenizers are not exposed, so cap the conservative token-to-character estimate.
const SUMMARY_INPUT_HARD_CAP_CHARS: usize = 24_000;
const SUMMARY_REQUEST_OVERHEAD_TOKENS: u64 = 256;
const CONSERVATIVE_CHARS_PER_TOKEN: u64 = 2;

use cersei_provider::{CompletionRequest, CompletionResponse, Provider};
use cersei_types::Result;

/// Resolved provider, model, identity, and output bound for summary requests.
#[derive(Clone)]
pub(crate) struct SummaryRuntime {
    provider: Arc<dyn Provider>,
    _provider_id: String,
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
            _provider_id: provider_id,
            model,
            max_output_tokens: max_output_tokens.filter(|tokens| *tokens > 0),
        }
    }

    /// Returns a conservative response-input budget for the configured model.
    pub(crate) fn input_char_budget(&self, target_output_tokens: u32) -> usize {
        let output_tokens = u64::from(self.bounded_max_tokens(target_output_tokens));
        let input_tokens = self
            .provider
            .context_window(&self.model)
            .saturating_sub(output_tokens)
            .saturating_sub(SUMMARY_REQUEST_OVERHEAD_TOKENS);
        usize::try_from(input_tokens.saturating_mul(CONSERVATIVE_CHARS_PER_TOKEN))
            .unwrap_or(usize::MAX)
            .min(SUMMARY_INPUT_HARD_CAP_CHARS)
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
            4_096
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
    fn input_budget_uses_model_context_and_hard_cap() {
        assert_eq!(runtime(Some(512)).input_char_budget(512), 6_656);
        assert_eq!(runtime(Some(128)).input_char_budget(512), 7_424);
    }

    #[test]

    fn unknown_or_zero_cap_preserves_summary_target() {
        assert_eq!(runtime(None).bounded_max_tokens(512), 512);
        assert_eq!(runtime(Some(0)).bounded_max_tokens(512), 512);
    }
}
