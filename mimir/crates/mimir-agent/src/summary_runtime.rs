//! Shared runtime for all model-generated summaries.

use std::{sync::Arc, time::Duration};

// Provider tokenizers are not exposed, so cap the conservative token-to-character estimate.
const SUMMARY_INPUT_HARD_CAP_CHARS: usize = 24_000;
const SUMMARY_REQUEST_OVERHEAD_TOKENS: u64 = 256;
const CONSERVATIVE_CHARS_PER_TOKEN: u64 = 2;

use mimir_provider::{
    CompletionRequest, CompletionResponse, Provider, ProviderOptions, StreamAccumulator,
};
use mimir_types::{MimirError, Result, StreamEvent, Usage};

/// Resolved provider, model, identity, and output bound for summary requests.
#[derive(Clone)]
pub(crate) struct SummaryRuntime {
    provider: Arc<dyn Provider>,
    model: String,
    max_output_tokens: Option<u32>,
    options: ProviderOptions,
    cache_scope_id: String,
    session_id: String,

    usage_recorder: Option<crate::UsageRecorder>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
pub(crate) enum TimedSummaryCompletion {
    Completed(CompletionResponse),
    Failed(crate::CompletionFailure),
    TimedOut(Option<Usage>),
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

            usage_recorder: None,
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

    pub(crate) fn provider_name(&self) -> &str {
        self.provider.name()
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    pub(crate) fn with_usage_recorder(mut self, recorder: crate::UsageRecorder) -> Self {
        self.usage_recorder = Some(recorder);
        self
    }

    pub(crate) async fn record_usage(
        &self,
        source: mimir_memory::UsageSource,
        usage: &mimir_types::Usage,
    ) -> Result<()> {
        let Some(recorder) = &self.usage_recorder else {
            return Ok(());
        };
        recorder
            .record(source, self.provider_name(), self.model(), usage)
            .await
    }

    pub(crate) async fn complete_recorded(
        &self,
        source: mimir_memory::UsageSource,
        request: CompletionRequest,
    ) -> Result<CompletionResponse> {
        let attempt = self.complete(request).await;
        let Some(recorder) = &self.usage_recorder else {
            return attempt.map_err(|failure| failure.error);
        };
        recorder
            .finalize(
                source,
                self.provider_name(),
                self.model(),
                attempt,
                |response| &response.usage,
            )
            .await
    }

    pub(crate) async fn complete(
        &self,
        request: CompletionRequest,
    ) -> std::result::Result<CompletionResponse, crate::CompletionFailure> {
        crate::collect_completion(self.provider.as_ref(), self.prepare_request(request)).await
    }

    pub(crate) async fn complete_with_timeout(
        &self,
        request: CompletionRequest,
        timeout: Duration,
    ) -> TimedSummaryCompletion {
        let deadline = tokio::time::Instant::now() + timeout;
        let request = self.prepare_request(request);
        let mut stream =
            match tokio::time::timeout_at(deadline, self.provider.complete(request)).await {
                Err(_) => return TimedSummaryCompletion::TimedOut(None),
                Ok(Err(error)) => {
                    return TimedSummaryCompletion::Failed(crate::CompletionFailure {
                        error,
                        usage: None,
                    });
                }
                Ok(Ok(stream)) => stream,
            };
        let mut accumulator = StreamAccumulator::new();
        let mut usage_observed = false;
        loop {
            let event = match tokio::time::timeout_at(deadline, stream.recv()).await {
                Err(_) => {
                    return TimedSummaryCompletion::TimedOut(
                        usage_observed.then(|| accumulator.usage().clone()),
                    );
                }
                Ok(None) => break,
                Ok(Some(event)) => event,
            };
            if matches!(event, StreamEvent::MessageDelta { usage: Some(_), .. }) {
                usage_observed = true;
            }
            if let StreamEvent::Error { failure } = &event {
                return TimedSummaryCompletion::Failed(crate::CompletionFailure {
                    error: MimirError::ProviderStream {
                        failure: failure.clone(),
                    },
                    usage: usage_observed.then(|| accumulator.usage().clone()),
                });
            }
            accumulator.process_event(event);
        }
        let failure_usage = usage_observed.then(|| accumulator.usage().clone());
        match accumulator.into_response() {
            Ok(response) => TimedSummaryCompletion::Completed(response),
            Err(error) => TimedSummaryCompletion::Failed(crate::CompletionFailure {
                error,
                usage: failure_usage,
            }),
        }
    }

    fn prepare_request(&self, mut request: CompletionRequest) -> CompletionRequest {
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
        request
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use mimir_provider::{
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

        fn cache_hint_policy(&self) -> mimir_provider::ProviderCacheHintPolicy {
            mimir_provider::ProviderCacheHintPolicy::openai_api()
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
    async fn completed_empty_response_records_zero_usage_fact() {
        let temp = tempfile::tempdir().expect("usage journal tempdir");
        let journal = Arc::new(mimir_memory::UsageJournal::new(
            temp.path().join("usage.jsonl"),
        ));
        let runtime = runtime(None).with_usage_recorder(crate::UsageRecorder::new(
            Some(Arc::clone(&journal)),
            "root-session".to_string(),
            "summary-session".to_string(),
        ));

        let response = runtime
            .complete_recorded(
                mimir_memory::UsageSource::BranchSummary,
                CompletionRequest::new("ignored-model"),
            )
            .await
            .expect("empty provider response should complete");

        assert_eq!(response.usage, mimir_types::Usage::default());
        assert!(response.message.display_text().is_empty());
        let records = journal.load().await.expect("usage journal should load");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, mimir_memory::UsageSource::BranchSummary);
        assert_eq!(records[0].provider, "noop");
        assert_eq!(records[0].model, "summary-model");
        assert_eq!(records[0].usage, mimir_types::Usage::default());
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
