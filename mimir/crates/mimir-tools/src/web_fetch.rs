//! `fetch_url` tool: fetch and parse web page content.

use crate::tool_primitives::http as phttp;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolResult,
};

pub struct WebFetchTool;

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        crate::tool_names::WEB_FETCH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Web
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Fetched URL")
                .error("Fetch failed"),
        )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "The URL to fetch" },
                "max_chars": { "type": "integer", "description": "Max characters to return (default 50000)" }
            },
            "required": ["url"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Fetch readable text from a specific URL. Bound large pages with max_chars and never put credentials in URLs.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            url: String,
            max_chars: Option<usize>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let max_chars = input.max_chars.unwrap_or(50_000);

        match phttp::fetch_html(&input.url, max_chars, phttp::HttpOptions::default()).await {
            Ok(text) => {
                if text.len() >= max_chars {
                    ToolResult::success(format!(
                        "{}\n\n[Truncated: showing first {} chars]",
                        text, max_chars
                    ))
                } else {
                    ToolResult::success(text)
                }
            }
            Err(e) => ToolResult::error(format!("Fetch failed: {}", e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const TEST_TIMEOUT: Duration = Duration::from_secs(2);

    async fn serve_response(
        status: &'static str,
        body: String,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback listener should bind");
        let address = listener.local_addr().expect("listener address");
        let task = tokio::spawn(async move {
            let (mut socket, _) = tokio::time::timeout(TEST_TIMEOUT, listener.accept())
                .await
                .expect("request accept should not time out")
                .expect("request should arrive");
            let mut request = [0_u8; 1024];
            tokio::time::timeout(TEST_TIMEOUT, socket.read(&mut request))
                .await
                .expect("request read should not time out")
                .expect("request should be readable");
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            tokio::time::timeout(TEST_TIMEOUT, socket.write_all(response.as_bytes()))
                .await
                .expect("response write should not time out")
                .expect("response should be written");
        });
        (format!("http://{address}"), task)
    }

    async fn execute_bounded(tool: &WebFetchTool, input: Value, ctx: &ToolContext) -> ToolResult {
        tokio::time::timeout(TEST_TIMEOUT, tool.execute(input, ctx))
            .await
            .expect("web fetch should finish before the test timeout")
    }

    async fn join_bounded(server: tokio::task::JoinHandle<()>) {
        tokio::time::timeout(TEST_TIMEOUT, server)
            .await
            .expect("loopback server should finish before the test timeout")
            .expect("loopback server task should succeed");
    }

    #[tokio::test]
    async fn execution_enforces_input_default_truncation_and_fetch_errors() {
        let tool = WebFetchTool;
        let ctx = crate::test_support::tool_context(std::env::temp_dir());

        let missing_url = execute_bounded(&tool, serde_json::json!({}), &ctx).await;
        assert!(missing_url.is_error, "missing-required-field");
        assert_eq!(
            missing_url.content, "Invalid input: missing field `url`",
            "missing-required-field"
        );

        let (default_url, default_server) = serve_response("200 OK", "x".repeat(50_001)).await;
        let default_result =
            execute_bounded(&tool, serde_json::json!({"url": default_url}), &ctx).await;
        join_bounded(default_server).await;
        assert!(!default_result.is_error, "default-max-chars");
        assert_eq!(
            default_result.content,
            format!(
                "{}\n\n[Truncated: showing first 50000 chars]",
                "x".repeat(50_000)
            ),
            "default-max-chars"
        );

        let (bounded_url, bounded_server) =
            serve_response("200 OK", "abcdefghij".to_string()).await;
        let bounded_result = execute_bounded(
            &tool,
            serde_json::json!({"url": bounded_url, "max_chars": 5}),
            &ctx,
        )
        .await;
        join_bounded(bounded_server).await;
        assert_eq!(
            bounded_result.content, "abcde\n\n[Truncated: showing first 5 chars]",
            "explicit-max-chars-truncation"
        );

        let status_cases = [
            (
                "not-found-status",
                "404 Not Found",
                "missing page",
                "Fetch failed: HTTP request failed: HTTP status 404: missing page",
            ),
            (
                "server-error-status",
                "500 Internal Server Error",
                "server exploded",
                "Fetch failed: HTTP request failed: HTTP status 500: server exploded",
            ),
        ];
        for (label, status, body, expected_error) in status_cases {
            let (url, server) = serve_response(status, body.to_string()).await;
            let result = execute_bounded(&tool, serde_json::json!({"url": url}), &ctx).await;
            join_bounded(server).await;
            assert!(result.is_error, "{label}");
            assert_eq!(
                result.content, expected_error,
                "{label}: exact error mapping"
            );
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("closed-port listener should bind");
        let closed_url = format!(
            "http://{}",
            listener.local_addr().expect("listener address")
        );
        drop(listener);
        let fetch_error =
            execute_bounded(&tool, serde_json::json!({"url": closed_url}), &ctx).await;
        assert!(fetch_error.is_error, "fetch-error-mapping");
        assert!(
            fetch_error
                .content
                .starts_with("Fetch failed: HTTP request failed:"),
            "fetch-error-mapping: {}",
            fetch_error.content
        );
        assert_eq!(tool.permission_level(), PermissionLevel::ReadOnly);
    }
}
