//! Shared provider HTTP error helpers.

use cersei_types::{
    ProviderFailure, ProviderFailureKind, StreamEvent, classify_provider_http_failure,
    classify_provider_stream_failure, retry_after_from_headers,
};
use tokio::sync::mpsc;

/// Sends a classified provider stream error.
pub(crate) async fn send_stream_error(tx: &mpsc::Sender<StreamEvent>, failure: ProviderFailure) {
    let _ = tx.send(StreamEvent::Error { failure }).await;
}

/// Sends a retryable network error.
pub(crate) async fn send_network_error(
    tx: &mpsc::Sender<StreamEvent>,
    error: impl std::fmt::Display,
) {
    send_stream_error(
        tx,
        ProviderFailure::new(ProviderFailureKind::Transport, error.to_string(), None),
    )
    .await;
}

/// Converts a non-success HTTP response into a stream error.
pub(crate) async fn send_http_error(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
) {
    let status = response.status().as_u16();
    let retry_after = retry_after_from_headers(response.headers());
    let body = response.text().await.unwrap_or_default();
    send_stream_error(tx, classify(status, &body, retry_after)).await;
}

/// Classifies normal provider HTTP errors.
pub(crate) fn provider_response_failure(
    status: u16,
    body: &str,
    retry_after: Option<std::time::Duration>,
) -> ProviderFailure {
    classify_provider_http_failure(status, body, retry_after)
}

/// Classifies ChatGPT HTTP errors.
pub(crate) fn chatgpt_response_failure(
    status: u16,
    body: &str,
    retry_after: Option<std::time::Duration>,
) -> ProviderFailure {
    classify_provider_http_failure(status, body, retry_after)
}

/// Classifies provider-supplied stream error events.
pub(crate) fn stream_failure(message: impl Into<String>, retryable_hint: bool) -> ProviderFailure {
    classify_provider_stream_failure(message, retryable_hint, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatgpt_terminal_usage_limit_is_not_retryable() {
        assert!(!chatgpt_response_failure(429, "Monthly usage limit reached", None).is_retryable());
        assert!(!chatgpt_response_failure(429, "insufficient_quota", None).is_retryable());
    }

    #[test]
    fn chatgpt_transient_errors_are_retryable() {
        assert!(chatgpt_response_failure(429, "try again later", None).is_retryable());
        assert!(chatgpt_response_failure(503, "overloaded", None).is_retryable());
        assert!(chatgpt_response_failure(400, "upstream connect failed", None).is_retryable());
    }

    #[test]
    fn provider_context_overflow_is_not_retryable() {
        let failure = provider_response_failure(
            400,
            "This model's maximum context length is 128000 tokens",
            None,
        );
        assert_eq!(failure.kind, ProviderFailureKind::ContextOverflow);
        assert!(!failure.is_retryable());
    }
}
