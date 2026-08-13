//! Shared runtime for all model-generated summaries.

use std::sync::Arc;

// Provider tokenizers are not exposed, so cap the conservative token-to-character estimate.
const SUMMARY_INPUT_HARD_CAP_CHARS: usize = 24_000;
const SUMMARY_REQUEST_OVERHEAD_TOKENS: u64 = 256;
const CONSERVATIVE_CHARS_PER_TOKEN: u64 = 2;

use cersei_provider::{CompletionRequest, CompletionResponse, Provider, ProviderOptions};
use cersei_types::Result;

/// Resolved provider, model, identity, and output bound for summary requests.
#[derive(Clone)]
pub(crate) struct SummaryRuntime {
    provider: Arc<dyn Provider>,
    model: String,
    max_output_tokens: Option<u32>,
    options: ProviderOptions,
    cache_scope_id: String,
    session_id: String,
}

impl SummaryRuntime {
    pub(crate) fn new(
        provider: Arc<dyn Provider>,
        model: String,
        max_output_tokens: Option<u32>,
        options: ProviderOptions,
        cache_scope_id: String,
        session_id: String,
    ) -> Self {
        Self {
            provider,
            model,
            max_output_tokens: max_output_tokens.filter(|tokens| *tokens > 0),
            options,
            cache_scope_id,
            session_id,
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
        if let Some(effort) = self.options.reasoning_effort {
            request.options.reasoning_effort = Some(effort);
            request.options.thinking_budget = self.options.thinking_budget;
        }
        let stable_hash = crate::cache_affinity::shape_hash(
            request.instructions.stable.as_deref().unwrap_or_default(),
        );
        let tool_hash = crate::cache_affinity::shape_hash(
            &serde_json::to_string(&request.tools).unwrap_or_default(),
        );
        let policy = self.provider.cache_hint_policy();
        request.options.cache_affinity = crate::cache_affinity::for_request(
            crate::cache_affinity::CacheIdentity {
                scope_id: &self.cache_scope_id,
                session_id: &self.session_id,
                provider_id: self.provider.name(),
                model: &self.model,
                lane: "summary",
                stable_prompt_hash: &stable_hash,
                tool_schema_hash: &tool_hash,
            },
            policy,
        );
        request.options.prompt_cache_breakpoint = policy.prompt_cache_breakpoint;
        request.options.local_cache_prompt = policy.local_cache_prompt;
        crate::collect_completion(self.provider.as_ref(), request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{
        CompletionStream, OpenAiReasoningSummary, ProviderCapabilities, registry::ReasoningEffort,
    };
    use std::sync::Mutex;

    #[derive(Default)]
    struct TestProvider {
        request: Mutex<Option<CompletionRequest>>,
    }

    #[async_trait]
    impl Provider for TestProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4_096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        fn cache_hint_policy(&self) -> cersei_provider::ProviderCacheHintPolicy {
            cersei_provider::ProviderCacheHintPolicy::openai_api()
        }

        async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
            *self.request.lock().expect("request lock should not poison") = Some(request);
            let (_tx, rx) = tokio::sync::mpsc::channel(1);
            Ok(CompletionStream::new(rx))
        }
    }

    fn runtime(max_output_tokens: Option<u32>) -> SummaryRuntime {
        SummaryRuntime::new(
            Arc::new(TestProvider::default()),
            "summary-model".to_string(),
            max_output_tokens,
            ProviderOptions::default(),
            "cache-scope".to_string(),
            "session".to_string(),
        )
    }

    #[test]
    fn summary_runtime_budget_boundary_cases() {
        enum Observable {
            MaxTokens(&'static [(Option<u32>, u32)]),
            InputChars(&'static [(Option<u32>, usize)]),
        }
        struct Case {
            name: &'static str,
            observable: Observable,
        }

        for case in [
            Case {
                name: "low_nonzero_cap_bounds_summary_target",
                observable: Observable::MaxTokens(&[(Some(128), 128)]),
            },
            Case {
                name: "input_budget_uses_model_context_and_hard_cap",
                observable: Observable::InputChars(&[(Some(512), 6_656), (Some(128), 7_424)]),
            },
            Case {
                name: "unknown_or_zero_cap_preserves_summary_target",
                observable: Observable::MaxTokens(&[(None, 512), (Some(0), 512)]),
            },
        ] {
            match case.observable {
                Observable::MaxTokens(observations) => {
                    for &(cap, expected) in observations {
                        assert_eq!(
                            runtime(cap).bounded_max_tokens(512),
                            expected,
                            "case: {}; cap: {cap:?}",
                            case.name
                        );
                    }
                }
                Observable::InputChars(observations) => {
                    for &(cap, expected) in observations {
                        assert_eq!(
                            runtime(cap).input_char_budget(512),
                            expected,
                            "case: {}; cap: {cap:?}",
                            case.name
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn reasoning_override_preserves_unowned_request_options() {
        let provider = Arc::new(TestProvider::default());
        let options = ProviderOptions {
            thinking_budget: Some(4_096),
            reasoning_effort: Some(ReasoningEffort::Medium),
            ..ProviderOptions::default()
        };
        let runtime = SummaryRuntime::new(
            provider.clone(),
            "summary-model".to_string(),
            None,
            options,
            "cache-scope".to_string(),
            "session".to_string(),
        );
        let mut request = CompletionRequest::new("main-model");
        request.options.openai.reasoning_summary = Some(OpenAiReasoningSummary::Detailed);

        runtime
            .complete(request)
            .await
            .expect("summary request should complete");

        let request = provider
            .request
            .lock()
            .expect("request lock should not poison")
            .clone()
            .expect("provider should capture request");
        assert_eq!(request.model, "summary-model");
        assert_eq!(request.options.thinking_budget, Some(4_096));
        assert_eq!(
            request.options.reasoning_effort,
            Some(ReasoningEffort::Medium)
        );
        assert_eq!(
            request.options.openai.reasoning_summary,
            Some(OpenAiReasoningSummary::Detailed)
        );
        assert!(
            request
                .options
                .cache_affinity
                .prompt_cache_key
                .as_deref()
                .is_some_and(|key| key.starts_with("mimir-summary-"))
        );
        assert!(
            request
                .options
                .cache_affinity
                .provider_session_id
                .as_deref()
                .is_some_and(|key| key.starts_with("mimir-summary-"))
        );
        assert!(request.options.prompt_cache_breakpoint);
    }
}
