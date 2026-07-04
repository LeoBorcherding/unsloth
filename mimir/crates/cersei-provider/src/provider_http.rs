//! Shared provider HTTP error helpers.

use std::time::Duration;

use cersei_types::{StreamEvent, is_retryable_provider_status, retry_after_from_headers};
use tokio::sync::mpsc;

/// Sends a provider stream error.
pub(crate) async fn send_stream_error(
    tx: &mpsc::Sender<StreamEvent>,
    message: impl Into<String>,
    retryable: bool,
    retry_after: Option<Duration>,
) {
    let _ = tx
        .send(StreamEvent::Error {
            message: message.into(),
            retryable,
            retry_after,
        })
        .await;
}

/// Sends a retryable network error.
pub(crate) async fn send_network_error(
    tx: &mpsc::Sender<StreamEvent>,
    error: impl std::fmt::Display,
) {
    send_stream_error(tx, error.to_string(), true, None).await;
}

/// Converts a non-success HTTP response into a stream error.
pub(crate) async fn send_http_error(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str) -> bool,
) {
    let status = response.status().as_u16();
    let retry_after = retry_after_from_headers(response.headers());
    let body = response.text().await.unwrap_or_default();
    let retryable = classify(status, &body);
    send_stream_error(tx, format!("HTTP {status}: {body}"), retryable, retry_after).await;
}

/// Classifies normal provider HTTP errors.
pub(crate) fn retryable_provider_response(status: u16, _body: &str) -> bool {
    is_retryable_provider_status(status)
}

/// Classifies ChatGPT HTTP errors.
pub(crate) fn retryable_chatgpt_response(status: u16, body: &str) -> bool {
    if status == 429 && is_terminal_usage_limit(body) {
        return false;
    }
    is_retryable_provider_status(status) || is_transient_error_text(body)
}

fn is_terminal_usage_limit(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    [
        "gousagelimiterror",
        "freeusagelimiterror",
        "monthly usage limit reached",
        "available balance",
        "insufficient_quota",
        "out of budget",
        "quota exceeded",
        "billing",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn is_transient_error_text(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    [
        "rate limit",
        "ratelimit",
        "overloaded",
        "service unavailable",
        "serviceunavailable",
        "upstream connect",
        "connection refused",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatgpt_terminal_usage_limit_is_not_retryable() {
        assert!(!retryable_chatgpt_response(
            429,
            "Monthly usage limit reached"
        ));
        assert!(!retryable_chatgpt_response(429, "insufficient_quota"));
    }

    #[test]
    fn chatgpt_transient_errors_are_retryable() {
        assert!(retryable_chatgpt_response(429, "try again later"));
        assert!(retryable_chatgpt_response(503, "overloaded"));
        assert!(retryable_chatgpt_response(400, "upstream connect failed"));
    }
}
