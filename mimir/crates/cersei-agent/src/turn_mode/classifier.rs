use std::fmt;

use cersei_provider::{CompletionRequest, Provider};
use cersei_types::{CerseiError, Message, Result};
use tokio_util::sync::CancellationToken;

use crate::SessionMode;

use super::{
    heuristics::{self, HeuristicConfidence},
    prompts,
    types::{BuildSubmode, ModeClassification, TurnMode},
};

/// Runtime classifier dependency resolved by the embedding application.
pub enum TurnClassifierRuntime {
    Provider {
        provider: Box<dyn Provider>,
        provider_name: String,
        model: String,
    },
    Unavailable {
        provider_name: String,
        model: String,
        reason: String,
    },
}

impl fmt::Debug for TurnClassifierRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider {
                provider_name,
                model,
                ..
            } => formatter
                .debug_struct("TurnClassifierRuntime::Provider")
                .field("provider_name", provider_name)
                .field("model", model)
                .finish_non_exhaustive(),
            Self::Unavailable {
                provider_name,
                model,
                reason,
            } => formatter
                .debug_struct("TurnClassifierRuntime::Unavailable")
                .field("provider_name", provider_name)
                .field("model", model)
                .field("reason", reason)
                .finish(),
        }
    }
}

impl TurnClassifierRuntime {
    /// Creates a provider-backed classifier runtime.
    #[must_use]
    pub fn provider(
        provider: Box<dyn Provider>,
        provider_name: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self::Provider {
            provider,
            provider_name: provider_name.into(),
            model: model.into(),
        }
    }

    /// Creates a classifier runtime that records why provider setup failed.
    #[must_use]
    pub fn unavailable(
        provider_name: impl Into<String>,
        model: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self::Unavailable {
            provider_name: provider_name.into(),
            model: model.into(),
            reason: reason.into(),
        }
    }
}

/// Classifies one user run into a request-local mode.
///
/// Cancellation aborts the run. Provider, parsing, and setup failures fall back
/// to deterministic heuristics with a traceable reason.
///
/// # Errors
///
/// Returns [`CerseiError::Cancelled`] if the global or per-run cancellation
/// token is cancelled while provider classification is in progress.
pub async fn classify_turn(
    runtime: Option<&TurnClassifierRuntime>,
    session_mode: SessionMode,
    request: &str,
    global_cancel: &CancellationToken,
    run_cancel: &CancellationToken,
) -> Result<ModeClassification> {
    let heuristic = heuristics::classify(session_mode, request);
    if heuristic.confidence == HeuristicConfidence::Deterministic {
        return Ok(heuristic.classification);
    }

    let Some(runtime) = runtime else {
        return Ok(ModeClassification::fallback(
            heuristic.classification.mode,
            None,
            None,
            "classifier disabled",
        ));
    };

    match runtime {
        TurnClassifierRuntime::Unavailable {
            provider_name,
            model,
            reason,
        } => Ok(ModeClassification::fallback(
            heuristic.classification.mode,
            Some(provider_name.clone()),
            Some(model.clone()),
            reason.clone(),
        )),
        TurnClassifierRuntime::Provider {
            provider,
            provider_name,
            model,
        } => {
            classify_with_provider(ProviderClassification {
                provider: provider.as_ref(),
                provider_name,
                model,
                session_mode,
                request,
                fallback_mode: heuristic.classification.mode,
                global_cancel,
                run_cancel,
            })
            .await
        }
    }
}

struct ProviderClassification<'a> {
    provider: &'a dyn Provider,
    provider_name: &'a str,
    model: &'a str,
    session_mode: SessionMode,
    request: &'a str,
    fallback_mode: TurnMode,
    global_cancel: &'a CancellationToken,
    run_cancel: &'a CancellationToken,
}

async fn classify_with_provider(input: ProviderClassification<'_>) -> Result<ModeClassification> {
    let completion = classifier_request(input.model, input.session_mode, input.request);
    let response = tokio::select! {
        result = input.provider.complete_blocking(completion) => result,
        () = input.global_cancel.cancelled() => return Err(CerseiError::Cancelled),
        () = input.run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    };

    match response {
        Ok(response) => {
            let text = response.message.display_text();
            parse_classifier_output(&text).map_or_else(
                || {
                    Ok(ModeClassification::fallback(
                        input.fallback_mode,
                        Some(input.provider_name.to_string()),
                        Some(input.model.to_string()),
                        format!("classifier returned malformed output: {}", text.trim()),
                    ))
                },
                |mode| {
                    Ok(ModeClassification::classifier(
                        mode,
                        input.provider_name,
                        input.model,
                    ))
                },
            )
        }
        Err(error) => Ok(ModeClassification::fallback(
            input.fallback_mode,
            Some(input.provider_name.to_string()),
            Some(input.model.to_string()),
            error.to_string(),
        )),
    }
}

fn classifier_request(model: &str, session_mode: SessionMode, request: &str) -> CompletionRequest {
    let mut completion = CompletionRequest::new(model);
    completion.system = Some(prompts::CLASSIFIER_SYSTEM_PROMPT.to_string());
    completion.messages = vec![Message::user(prompts::classifier_user_prompt(
        request,
        session_mode,
    ))];
    completion.max_tokens = 16;
    completion.temperature = Some(0.0);
    completion
}

fn parse_classifier_output(output: &str) -> Option<TurnMode> {
    let token = output
        .trim()
        .trim_matches(|ch: char| ch == '"' || ch == '\'' || ch == '`')
        .split(|ch: char| ch.is_ascii_whitespace() || ch == ',' || ch == ':' || ch == '}')
        .find(|part| !part.is_empty())?
        .to_ascii_uppercase();

    match token.as_str() {
        "PLAN" => Some(TurnMode::Plan),
        "CHAT" => Some(TurnMode::Build(BuildSubmode::Chat)),
        "ANALYZE" | "ADVANCED_CHAT" => Some(TurnMode::Build(BuildSubmode::Analyze)),
        "FAST_CODE" => Some(TurnMode::Build(BuildSubmode::FastCode)),
        "CODE" => Some(TurnMode::Build(BuildSubmode::Code)),
        "RUN_VERIFY" => Some(TurnMode::Build(BuildSubmode::RunVerify)),
        "SETUP" => Some(TurnMode::Build(BuildSubmode::Setup)),
        "NICHE" => Some(TurnMode::Build(BuildSubmode::Niche)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use async_trait::async_trait;
    use cersei_provider::{CompletionResponse, CompletionStream, ProviderCapabilities};
    use cersei_types::{StopReason, Usage};

    #[test]
    fn parses_classifier_labels() {
        assert_eq!(
            parse_classifier_output("FAST_CODE"),
            Some(TurnMode::Build(BuildSubmode::FastCode))
        );
        assert_eq!(
            parse_classifier_output("\"ADVANCED_CHAT\""),
            Some(TurnMode::Build(BuildSubmode::Analyze))
        );
        assert_eq!(parse_classifier_output("unknown"), None);
    }

    #[tokio::test]
    async fn deterministic_heuristic_does_not_call_provider() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runtime = TurnClassifierRuntime::provider(
            Box::new(TestProvider {
                calls: Arc::clone(&calls),
                output: TestOutput::Text("ANALYZE"),
            }),
            "test",
            "classifier",
        );

        let result = classify_turn(
            Some(&runtime),
            SessionMode::Build,
            "looks good",
            &CancellationToken::new(),
            &CancellationToken::new(),
        )
        .await
        .expect("classification should succeed");

        assert_eq!(result.mode, TurnMode::Build(BuildSubmode::Code));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn malformed_classifier_output_falls_back_to_heuristics() {
        let runtime = TurnClassifierRuntime::provider(
            Box::new(TestProvider {
                calls: Arc::new(AtomicUsize::new(0)),
                output: TestOutput::Text("not a mode"),
            }),
            "test",
            "classifier",
        );

        let result = classify_turn(
            Some(&runtime),
            SessionMode::Build,
            "go ahead?",
            &CancellationToken::new(),
            &CancellationToken::new(),
        )
        .await
        .expect("fallback should succeed");

        assert_eq!(
            result.source,
            super::super::types::ClassificationSource::Fallback
        );
        assert_eq!(result.mode, TurnMode::Build(BuildSubmode::Code));
        assert!(
            result
                .fallback_reason
                .as_deref()
                .unwrap_or_default()
                .contains("malformed")
        );
    }

    #[tokio::test]
    async fn provider_failure_falls_back_to_heuristics() {
        let runtime = TurnClassifierRuntime::provider(
            Box::new(TestProvider {
                calls: Arc::new(AtomicUsize::new(0)),
                output: TestOutput::Error,
            }),
            "test",
            "classifier",
        );

        let result = classify_turn(
            Some(&runtime),
            SessionMode::Build,
            "go ahead?",
            &CancellationToken::new(),
            &CancellationToken::new(),
        )
        .await
        .expect("fallback should succeed");

        assert_eq!(
            result.source,
            super::super::types::ClassificationSource::Fallback
        );
        assert_eq!(result.provider.as_deref(), Some("test"));
        assert_eq!(result.model.as_deref(), Some("classifier"));
    }

    #[tokio::test]
    async fn classifier_cancellation_aborts_run() {
        let runtime = TurnClassifierRuntime::provider(
            Box::new(TestProvider {
                calls: Arc::new(AtomicUsize::new(0)),
                output: TestOutput::Pending,
            }),
            "test",
            "classifier",
        );
        let cancel = CancellationToken::new();
        cancel.cancel();

        let result = classify_turn(
            Some(&runtime),
            SessionMode::Build,
            "go ahead?",
            &cancel,
            &CancellationToken::new(),
        )
        .await;

        assert!(matches!(result, Err(CerseiError::Cancelled)));
    }

    struct TestProvider {
        calls: Arc<AtomicUsize>,
        output: TestOutput,
    }

    enum TestOutput {
        Text(&'static str),
        Error,
        Pending,
    }

    #[async_trait]
    impl Provider for TestProvider {
        fn name(&self) -> &'static str {
            "test"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> Result<CompletionStream> {
            Err(CerseiError::Provider(
                "streaming should not be used by classifier tests".to_string(),
            ))
        }

        async fn complete_blocking(&self, _: CompletionRequest) -> Result<CompletionResponse> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.output {
                TestOutput::Text(text) => Ok(CompletionResponse {
                    message: Message::assistant(text),
                    usage: Usage::default(),
                    stop_reason: StopReason::EndTurn,
                }),
                TestOutput::Error => Err(CerseiError::Provider("network failed".to_string())),
                TestOutput::Pending => std::future::pending().await,
            }
        }
    }
}
