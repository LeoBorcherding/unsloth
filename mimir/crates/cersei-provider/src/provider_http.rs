//! Shared provider HTTP error helpers.

use cersei_types::{
    ProviderFailure, StreamEvent, classify_provider_http_failure, classify_provider_stream_failure,
    retry_after_from_headers,
};
use tokio::sync::mpsc;

use crate::STREAM_IDLE_TIMEOUT;

/// Executes a streaming request within the shared provider header deadline.
pub(crate) async fn execute_stream_request(
    client: &reqwest::Client,
    request: reqwest::Request,
    tx: &mpsc::Sender<StreamEvent>,
    provider_name: &str,
) -> Option<reqwest::Response> {
    execute_stream_request_with_timeout(client, request, tx, provider_name, STREAM_IDLE_TIMEOUT)
        .await
}

pub(crate) async fn execute_stream_request_with_timeout(
    client: &reqwest::Client,
    request: reqwest::Request,
    tx: &mpsc::Sender<StreamEvent>,
    provider_name: &str,
    idle_timeout: std::time::Duration,
) -> Option<reqwest::Response> {
    match tokio::time::timeout(idle_timeout, client.execute(request)).await {
        Ok(Ok(response)) => Some(response),
        Ok(Err(error)) => {
            send_network_error(tx, error).await;
            None
        }
        Err(_) => {
            send_stream_error(
                tx,
                stream_failure(
                    format!(
                        "{provider_name} request timed out after {}s waiting for response headers",
                        idle_timeout.as_secs_f64()
                    ),
                    true,
                ),
            )
            .await;
            None
        }
    }
}

/// Sends a classified provider stream error.
pub(crate) async fn send_stream_error(tx: &mpsc::Sender<StreamEvent>, failure: ProviderFailure) {
    let _ = tx.send(StreamEvent::Error { failure }).await;
}

/// Sends a retryable network error.
pub(crate) async fn send_network_error(
    tx: &mpsc::Sender<StreamEvent>,
    error: impl std::fmt::Display,
) {
    send_stream_error(tx, ProviderFailure::retryable(error.to_string(), None)).await;
}

/// Converts a non-success HTTP response into a stream error.
pub(crate) async fn send_http_error(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
) {
    send_http_error_with_timeout(tx, response, classify, STREAM_IDLE_TIMEOUT).await;
}

async fn send_http_error_with_timeout(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
    idle_timeout: std::time::Duration,
) {
    let status = response.status().as_u16();
    let retry_after = retry_after_from_headers(response.headers());
    let body = match tokio::time::timeout(idle_timeout, response.text()).await {
        Ok(body) => body.unwrap_or_default(),
        Err(_) => format!(
            "provider error response body timed out after {}s",
            idle_timeout.as_secs_f64()
        ),
    };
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

/// Classifies provider-supplied stream error events.
pub(crate) fn stream_failure(message: impl Into<String>, retryable_hint: bool) -> ProviderFailure {
    classify_provider_stream_failure(message, retryable_hint, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    #[test]
    fn terminal_usage_limit_is_not_retryable() {
        assert!(
            !provider_response_failure(429, "Monthly usage limit reached", None).is_retryable()
        );
        assert!(!provider_response_failure(429, "insufficient_quota", None).is_retryable());
    }

    #[test]
    fn transient_errors_are_retryable() {
        assert!(provider_response_failure(429, "try again later", None).is_retryable());
        assert!(provider_response_failure(503, "overloaded", None).is_retryable());
        assert!(provider_response_failure(400, "upstream connect failed", None).is_retryable());
    }

    #[test]
    fn provider_context_overflow_is_not_retryable() {
        let failure = provider_response_failure(
            400,
            "This model's maximum context length is 128000 tokens",
            None,
        );
        assert!(failure.is_context_overflow());
        assert!(!failure.is_retryable());
    }

    #[tokio::test]
    async fn response_header_timeout_is_retryable() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener should bind");
        let address = listener
            .local_addr()
            .expect("test listener should have an address");
        let server = tokio::spawn(async move {
            let (_socket, _) = listener.accept().await.expect("client should connect");
            std::future::pending::<()>().await;
        });
        let client = reqwest::Client::new();
        let request = client
            .get(format!("http://{address}"))
            .build()
            .expect("test request should build");
        let (tx, mut rx) = mpsc::channel(1);

        let response = execute_stream_request_with_timeout(
            &client,
            request,
            &tx,
            "Test provider",
            std::time::Duration::from_millis(20),
        )
        .await;

        assert!(response.is_none());
        let event = rx.recv().await.expect("timeout should emit an error event");
        assert!(matches!(
            event,
            StreamEvent::Error { failure }
                if failure.is_retryable()
                    && failure.message.contains("waiting for response headers")
        ));
        server.abort();
    }

    #[tokio::test]
    async fn error_response_body_timeout_is_reported() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener should bind");
        let address = listener
            .local_addr()
            .expect("test listener should have an address");
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("client should connect");
            socket
                .write_all(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 100\r\n\r\npartial",
                )
                .await
                .expect("test response headers should be written");
            std::future::pending::<()>().await;
        });
        let client = reqwest::Client::new();
        let response = client
            .get(format!("http://{address}"))
            .send()
            .await
            .expect("test response headers should arrive");
        let (tx, mut rx) = mpsc::channel(1);

        send_http_error_with_timeout(
            &tx,
            response,
            provider_response_failure,
            std::time::Duration::from_millis(20),
        )
        .await;

        let event = rx.recv().await.expect("timeout should emit an error event");
        assert!(matches!(
            event,
            StreamEvent::Error { failure }
                if failure.is_retryable()
                    && failure.message.contains("response body timed out")
        ));
        server.abort();
    }
}
