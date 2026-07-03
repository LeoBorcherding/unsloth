//! ChatGPT Responses adapter.

use crate::openai_responses::{
    OpenAiResponsesStreamState, parse_byte_stream_with_idle_timeout, parse_json_stream_event,
};
use crate::registry::HeaderSpec;
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use futures::{SinkExt, StreamExt};

use crate::*;
use cersei_types::*;
use std::time::Duration;
use tokio::sync::mpsc;

use tokio_tungstenite::{
    connect_async_tls_with_config,
    tungstenite::{Message as WsMessage, http::Request as WsRequest},
};
use url::Url;

const CHATGPT_API_BASE: &str = "https://chatgpt.com/backend-api";
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(3);
const ORIGINATOR: &str = "mimir";

const CHATGPT_USER_AGENT: &str = "mimir";
// OpenAI-compatible prompt cache keys are capped at 64 Unicode scalar values.
const OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH: usize = 64;
const SSE_BETA_HEADER: &str = "responses=experimental";

const WEBSOCKET_BETA_HEADER: &str = "responses_websockets=2026-02-06";

/// ChatGPT OAuth-backed Responses provider.
pub struct ChatGptResponses {
    auth: Auth,
    account_id: Option<String>,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    client: reqwest::Client,
}

impl ChatGptResponses {
    /// Creates a builder.
    #[must_use]
    pub fn builder() -> ChatGptResponsesBuilder {
        ChatGptResponsesBuilder::default()
    }
}

#[async_trait::async_trait]
impl Provider for ChatGptResponses {
    fn name(&self) -> &str {
        "chatgpt"
    }

    fn context_window(&self, model: &str) -> u64 {
        match model {
            "gpt-5.3-chatgpt-spark" => 128_000,
            _ => 272_000,
        }
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: true,
            system_prompt: true,
            caching: self.cache_hints.enabled,
        }
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.cache_hints
    }

    async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };
        apply_cache_hint_policy(&mut request.options.cache_hints, self.cache_hints);
        let body = build_body(&request, &model);
        let url = resolve_chatgpt_url(&self.base_url);
        let auth_header = chatgpt_auth_header(&self.auth)?;
        let account_id = self.account_id.clone().ok_or_else(|| {
            CerseiError::Auth("ChatGPT OAuth credential is missing account ID".to_string())
        })?;

        let (tx, rx) = mpsc::channel(256);
        let session_id = request
            .options
            .cache_hints
            .provider_session_id
            .as_deref()
            .filter(|session_id| !session_id.trim().is_empty());

        let sse_req = build_sse_request(
            &self.client,
            &url,
            &auth_header,
            &account_id,
            &self.headers,
            session_id,
            &body,
        )?;
        let ws_url = resolve_chatgpt_websocket_url(&self.base_url)?;
        let ws_headers = websocket_headers(&auth_header, &account_id, &self.headers, session_id);
        spawn_with_websocket_fallback(self.client.clone(), ws_url, ws_headers, body, sse_req, tx);
        Ok(CompletionStream::new(rx))
    }
}

/// Builder for [`ChatGptResponses`].
#[derive(Default)]
pub struct ChatGptResponsesBuilder {
    auth: Option<Auth>,
    account_id: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    headers: Vec<HeaderSpec>,
    cache_hints: Option<ProviderCacheHintPolicy>,
}

impl ChatGptResponsesBuilder {
    /// Sets resolved auth.
    #[must_use]
    pub fn auth(mut self, auth: Auth) -> Self {
        self.auth = Some(auth);
        self
    }

    /// Sets provider-specific account metadata.
    #[must_use]
    pub fn account_id(mut self, account_id: Option<String>) -> Self {
        self.account_id = account_id;
        self
    }

    /// Sets the base URL.
    #[must_use]
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Sets the default model.
    #[must_use]
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets static request headers.
    #[must_use]
    pub fn headers(mut self, headers: Vec<HeaderSpec>) -> Self {
        self.headers = headers;
        self
    }

    /// Configures which automatic prompt-cache hints this adapter may send.
    #[must_use]
    pub fn cache_hint_policy(mut self, policy: ProviderCacheHintPolicy) -> Self {
        self.cache_hints = Some(policy);
        self
    }

    /// Builds the provider.
    ///
    /// # Errors
    /// Returns an auth error when no auth was supplied.
    pub fn build(self) -> Result<ChatGptResponses> {
        let auth = self.auth.ok_or_else(|| {
            CerseiError::Auth("No ChatGPT OAuth credentials provided".to_string())
        })?;
        Ok(ChatGptResponses {
            auth,
            account_id: self.account_id,
            base_url: self.base_url.unwrap_or_else(|| CHATGPT_API_BASE.to_string()),
            default_model: self.model.unwrap_or_else(|| "gpt-5.5".to_string()),
            headers: self.headers,
            cache_hints: self
                .cache_hints
                .unwrap_or_else(ProviderCacheHintPolicy::chatgpt_responses),
            client: reqwest::Client::new(),
        })
    }
}

fn build_body(request: &CompletionRequest, model: &str) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "instructions": request.system.as_deref().unwrap_or("You are a helpful assistant."),
        "input": input_items(request),
        "store": false,
        "stream": true,
        "include": ["reasoning.encrypted_content"],
        "text": { "verbosity": "low" },
        "tool_choice": "auto",
        "parallel_tool_calls": true,
    });
    if let Some(cache_family) = request
        .options
        .cache_hints
        .cache_family
        .as_deref()
        .filter(|family| !family.trim().is_empty())
    {
        body["prompt_cache_key"] = serde_json::json!(clamp_openai_prompt_cache_key(cache_family));
    }
    if let Some(effort) = reasoning_effort(request) {
        body["reasoning"] = serde_json::json!({
            "effort": effort,
            "summary": "auto",
        });
    }
    if !request.tools.is_empty() {
        body["tools"] = serde_json::Value::Array(
            request
                .tools
                .iter()
                .map(tool_definition)
                .collect::<Vec<_>>(),
        );
    }
    body
}

fn input_items(request: &CompletionRequest) -> Vec<serde_json::Value> {
    let mut input = Vec::new();
    for message in &request.messages {
        match message {
            Message::User(_) => {
                input.push(user_message_item(message));
            }
            Message::System(_) => {
                input.push(message_item("system", "input_text", &message.model_text()));
            }
            Message::Assistant(assistant) => input.extend(assistant_items(&assistant.content)),
            Message::ToolResult(tool_result) => {
                input.push(serde_json::json!({
                    "type": "function_call_output",
                    "call_id": tool_result.tool_call_id,
                    "output": tool_result.model_content_text(),
                }));
            }
        }
    }
    input
}

fn message_item(role: &str, content_type: &str, text: &str) -> serde_json::Value {
    serde_json::json!({
        "role": role,
        "content": [{
            "type": content_type,
            "text": text,
        }],
    })
}

fn user_message_item(message: &Message) -> serde_json::Value {
    let image_urls = match message.content() {
        Some(MessageContent::Blocks(blocks)) => blocks
            .iter()
            .filter_map(crate::multimodal::image_block_data_url)
            .collect(),
        _ => Vec::new(),
    };
    if image_urls.is_empty() {
        return message_item("user", "input_text", &message.model_text());
    }

    let mut content = Vec::new();
    let text = message.model_text();
    if !text.is_empty() {
        content.push(serde_json::json!({ "type": "input_text", "text": text }));
    }
    content.extend(image_urls.into_iter().map(|url| {
        serde_json::json!({
            "type": "input_image",
            "image_url": url,
        })
    }));
    serde_json::json!({
        "role": "user",
        "content": content,
    })
}

fn assistant_items(content: &MessageContent) -> Vec<serde_json::Value> {
    match content {
        MessageContent::Text(text) if text.is_empty() => Vec::new(),
        MessageContent::Text(text) => vec![message_item("assistant", "output_text", text)],
        MessageContent::Blocks(blocks) => blocks.iter().filter_map(assistant_block_item).collect(),
    }
}

fn assistant_block_item(block: &ContentBlock) -> Option<serde_json::Value> {
    match block {
        ContentBlock::Text { text } if text.is_empty() => None,
        ContentBlock::Text { text } => Some(message_item("assistant", "output_text", text)),
        ContentBlock::Thinking { signature, .. } => {
            serde_json::from_str::<serde_json::Value>(signature).ok()
        }
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            provider_data,
        } => Some(tool_call_item(id, name, arguments, provider_data)),
        ContentBlock::ModelContext { .. }
        | ContentBlock::DisplayText { .. }
        | ContentBlock::Image { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::Document { .. }
        | ContentBlock::Unknown { .. } => None,
    }
}

fn tool_call_item(
    id: &str,
    name: &str,
    arguments: &serde_json::Value,
    provider_data: &serde_json::Value,
) -> serde_json::Value {
    let mut item = serde_json::json!({
        "type": "function_call",
        "call_id": id,
        "name": ProviderToolNameMapper::to_provider_name(name),
        "arguments": tool_arguments_json(arguments),
    });
    if let Some(item_id) = openai_responses_item_id(provider_data) {
        item["id"] = serde_json::Value::String(item_id.to_string());
    }
    item
}

fn openai_responses_item_id(provider_data: &serde_json::Value) -> Option<&str> {
    provider_data
        .get("openaiResponses")
        .and_then(|data| data.get("itemId"))
        .and_then(serde_json::Value::as_str)
        .filter(|id| !id.is_empty())
}

fn tool_definition(tool: &ToolDefinition) -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "name": ProviderToolNameMapper::to_provider_name(&tool.name),
        "description": tool.description,
        "parameters": tool.input_schema,
    })
}

fn reasoning_effort(request: &CompletionRequest) -> Option<&'static str> {
    match request.options.thinking_budget? {
        0..=1_024 => Some("low"),
        1_025..=4_096 => Some("medium"),
        4_097..=8_192 => Some("high"),
        _ => Some("xhigh"),
    }
}

fn resolve_chatgpt_url(base_url: &str) -> String {
    let normalized = base_url.trim_end_matches('/');
    if normalized.ends_with("/codex/responses") {
        normalized.to_string()
    } else if normalized.ends_with("/codex") {
        format!("{normalized}/responses")
    } else {
        format!("{normalized}/codex/responses")
    }
}

fn resolve_chatgpt_websocket_url(base_url: &str) -> Result<String> {
    let mut url = Url::parse(&resolve_chatgpt_url(base_url))
        .map_err(|error| CerseiError::Provider(error.to_string()))?;
    match url.scheme() {
        "https" => url.set_scheme("wss").map_err(|()| {
            CerseiError::Provider("failed to build ChatGPT WebSocket URL".to_string())
        })?,
        "http" => url.set_scheme("ws").map_err(|()| {
            CerseiError::Provider("failed to build ChatGPT WebSocket URL".to_string())
        })?,
        _ => {}
    }
    Ok(url.to_string())
}

fn chatgpt_auth_header(auth: &Auth) -> Result<String> {
    match auth {
        Auth::Bearer(token) | Auth::ApiKey(token) if !token.trim().is_empty() => {
            Ok(format!("Bearer {token}"))
        }
        Auth::Bearer(_) | Auth::ApiKey(_) | Auth::None => Err(CerseiError::Auth(
            "No ChatGPT OAuth access token provided".to_string(),
        )),
    }
}

fn build_sse_request(
    client: &reqwest::Client,
    url: &str,
    auth_header: &str,
    account_id: &str,
    headers: &[HeaderSpec],
    session_id: Option<&str>,
    body: &serde_json::Value,
) -> Result<reqwest::Request> {
    let mut builder = client.post(url);
    for header in headers {
        if !is_chatgpt_owned_header(&header.name) {
            builder = builder.header(&header.name, &header.value);
        }
    }
    builder = builder
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .header("user-agent", CHATGPT_USER_AGENT)
        .header("authorization", auth_header)
        .header("chatgpt-account-id", account_id)
        .header("originator", ORIGINATOR)
        .header("openai-beta", SSE_BETA_HEADER);

    if let Some(session_id) = session_id {
        builder = builder
            .header("session-id", session_id)
            .header("x-client-request-id", session_id);
    }
    builder.json(body).build().map_err(CerseiError::Http)
}

fn websocket_headers(
    auth_header: &str,
    account_id: &str,
    headers: &[HeaderSpec],
    session_id: Option<&str>,
) -> Vec<(String, String)> {
    let mut values = headers
        .iter()
        .map(|header| (header.name.clone(), header.value.clone()))
        .collect::<Vec<_>>();
    set_header(&mut values, "authorization", auth_header);
    set_header(&mut values, "chatgpt-account-id", account_id);
    set_header(&mut values, "originator", ORIGINATOR);
    set_header(&mut values, "user-agent", CHATGPT_USER_AGENT);
    set_header(&mut values, "openai-beta", WEBSOCKET_BETA_HEADER);
    if let Some(session_id) = session_id {
        set_header(&mut values, "session-id", session_id);
        set_header(&mut values, "x-client-request-id", session_id);
    }
    values
}

fn spawn_with_websocket_fallback(
    client: reqwest::Client,
    ws_url: String,
    ws_headers: Vec<(String, String)>,
    body: serde_json::Value,
    sse_req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
) {
    tokio::spawn(async move {
        match run_websocket(ws_url, ws_headers, body, tx.clone()).await {
            Ok(()) => {}
            Err(failure) if should_fallback_to_sse(&failure) => {
                tracing::debug!(
                    error = %failure,
                    "ChatGPT WebSocket failed before stream start; falling back to SSE"
                );
                run_sse(client, sse_req, tx).await;
            }
            Err(failure) => {
                tracing::debug!(
                    error = %failure,
                    "ChatGPT WebSocket failed after stream start"
                );
                send_websocket_stream_error(&tx, &failure.to_string()).await;
            }
        }
    });
}

async fn run_websocket(
    url: String,
    headers: Vec<(String, String)>,
    body: serde_json::Value,
    tx: mpsc::Sender<StreamEvent>,
) -> std::result::Result<(), WebSocketFailure> {
    let request = websocket_request(&url, &headers)
        .map_err(|error| WebSocketFailure::before_start(error.to_string()))?;
    let (mut socket, _) = connect_async_tls_with_config(request, None, false, None)
        .await
        .map_err(|error| WebSocketFailure::before_start(error.to_string()))?;
    socket
        .send(WsMessage::Text(
            websocket_create_message(body).to_string().into(),
        ))
        .await
        .map_err(|error| WebSocketFailure::before_start(error.to_string()))?;

    let mut state = OpenAiResponsesStreamState::default();
    let mut emitted_event = false;

    loop {
        let message = tokio::time::timeout(STREAM_IDLE_TIMEOUT, socket.next())
            .await
            .map_err(|_| websocket_failure("ChatGPT WebSocket stream timed out", emitted_event))?;
        let Some(message) = message else {
            return Err(websocket_failure(
                "ChatGPT WebSocket closed before stream start",
                emitted_event,
            ));
        };

        let text = match message {
            Ok(WsMessage::Text(text)) => text.to_string(),
            Ok(WsMessage::Binary(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
            Ok(WsMessage::Close(_)) => {
                return Err(websocket_failure(
                    "ChatGPT WebSocket stream closed before completion",
                    emitted_event,
                ));
            }
            Ok(WsMessage::Ping(_) | WsMessage::Pong(_) | WsMessage::Frame(_)) => continue,
            Err(error) => {
                return Err(websocket_failure(error.to_string(), emitted_event));
            }
        };

        let json = serde_json::from_str::<serde_json::Value>(&text).map_err(|error| {
            websocket_failure(
                format!("Invalid ChatGPT WebSocket JSON: {error}"),
                emitted_event,
            )
        })?;
        let starts_stream = websocket_event_starts_stream(&json);
        if let Some(error) = chatgpt_websocket_event_error(&json) {
            if error.is_websocket_connection_limit() && !emitted_event && !starts_stream {
                return Err(WebSocketFailure::before_start(error.to_string()));
            }
            send_chatgpt_api_stream_error(&tx, &error).await;
            return Ok(());
        }
        emitted_event |= starts_stream;
        if parse_json_stream_event(&tx, &json, &mut state).await {
            return Ok(());
        }
    }
}

fn websocket_create_message(mut body: serde_json::Value) -> serde_json::Value {
    if let serde_json::Value::Object(ref mut object) = body {
        object.insert(
            "type".to_string(),
            serde_json::Value::String("response.create".to_string()),
        );
        body
    } else {
        serde_json::json!({
            "type": "response.create",
            "input": body,
        })
    }
}

async fn send_websocket_stream_error(tx: &mpsc::Sender<StreamEvent>, message: &str) {
    let _ = tx
        .send(StreamEvent::Error {
            message: message.to_string(),
            retryable: true,
            retry_after: None,
        })
        .await;
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChatGptApiStreamError {
    code: Option<String>,
    message: String,
}

impl ChatGptApiStreamError {
    fn new(code: Option<String>, message: String) -> Self {
        Self { code, message }
    }

    fn is_websocket_connection_limit(&self) -> bool {
        self.code.as_deref() == Some("websocket_connection_limit_reached")
    }
}

impl std::fmt::Display for ChatGptApiStreamError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(code) = &self.code {
            write!(
                formatter,
                "ChatGPT error ({code}): {message}",
                message = self.message
            )
        } else {
            write!(formatter, "ChatGPT error: {message}", message = self.message)
        }
    }
}

fn chatgpt_websocket_event_error(json: &serde_json::Value) -> Option<ChatGptApiStreamError> {
    match json["type"].as_str()? {
        "error" => {
            let code = json["code"]
                .as_str()
                .or_else(|| json["error"]["code"].as_str())
                .map(str::to_string);
            let message = json["message"]
                .as_str()
                .or_else(|| json["error"]["message"].as_str())
                .map(str::to_string)
                .or_else(|| code.clone())
                .unwrap_or_else(|| json.to_string());
            Some(ChatGptApiStreamError::new(code, message))
        }
        "response.failed" => {
            let response_error = &json["response"]["error"];
            let code = response_error["code"].as_str().map(str::to_string);
            let message = response_error["message"]
                .as_str()
                .map_or_else(|| "ChatGPT response failed".to_string(), str::to_string);
            Some(ChatGptApiStreamError::new(code, message))
        }
        _ => None,
    }
}

async fn send_chatgpt_api_stream_error(tx: &mpsc::Sender<StreamEvent>, error: &ChatGptApiStreamError) {
    let _ = tx
        .send(StreamEvent::Error {
            message: error.to_string(),
            retryable: false,
            retry_after: None,
        })
        .await;
}

#[derive(Debug)]
enum WebSocketFailure {
    BeforeStart(String),
    AfterStart(String),
}

impl WebSocketFailure {
    fn before_start(message: impl Into<String>) -> Self {
        Self::BeforeStart(message.into())
    }
}

impl std::fmt::Display for WebSocketFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeStart(message) | Self::AfterStart(message) => formatter.write_str(message),
        }
    }
}

fn websocket_failure(message: impl Into<String>, emitted_event: bool) -> WebSocketFailure {
    let message = message.into();
    if emitted_event {
        WebSocketFailure::AfterStart(message)
    } else {
        WebSocketFailure::BeforeStart(message)
    }
}

fn should_fallback_to_sse(failure: &WebSocketFailure) -> bool {
    matches!(failure, WebSocketFailure::BeforeStart(_))
}

fn websocket_event_starts_stream(json: &serde_json::Value) -> bool {
    json["type"]
        .as_str()
        .is_some_and(|event_type| event_type.starts_with("response."))
}
fn is_chatgpt_owned_header(name: &str) -> bool {
    [
        "accept",
        "authorization",
        "chatgpt-account-id",
        "content-type",
        "openai-beta",
        "originator",
        "session-id",
        "user-agent",
        "x-client-request-id",
    ]
    .iter()
    .any(|header| header.eq_ignore_ascii_case(name))
}

fn set_header(headers: &mut Vec<(String, String)>, name: &str, value: &str) {
    if let Some((_, existing)) = headers
        .iter_mut()
        .find(|(header_name, _)| header_name.eq_ignore_ascii_case(name))
    {
        *existing = value.to_string();
    } else {
        headers.push((name.to_string(), value.to_string()));
    }
}

fn clamp_openai_prompt_cache_key(key: &str) -> String {
    let mut chars = key.chars();
    let clamped = chars
        .by_ref()
        .take(OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH)
        .collect::<String>();
    if chars.next().is_none() {
        key.to_string()
    } else {
        clamped
    }
}

fn websocket_request(url: &str, headers: &[(String, String)]) -> Result<WsRequest<()>> {
    let mut builder = WsRequest::builder().method("GET").uri(url);
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder
        .body(())
        .map_err(|error| CerseiError::Provider(error.to_string()))
}

async fn run_sse(client: reqwest::Client, req: reqwest::Request, tx: mpsc::Sender<StreamEvent>) {
    match client.execute(req).await {
        Ok(response) => {
            if !response.status().is_success() {
                let status = response.status().as_u16();
                let retry_after = retry_after_from_headers(response.headers());
                let body = response.text().await.unwrap_or_default();
                let retryable = is_retryable_chatgpt_status(status, &body);
                let _ = tx
                    .send(StreamEvent::Error {
                        message: format!("HTTP {status}: {body}"),
                        retryable,
                        retry_after,
                    })
                    .await;
                return;
            }
            parse_byte_stream_with_idle_timeout(response.bytes_stream(), tx, STREAM_IDLE_TIMEOUT)
                .await;
        }
        Err(error) => {
            let _ = tx
                .send(StreamEvent::Error {
                    message: error.to_string(),
                    retryable: true,
                    retry_after: None,
                })
                .await;
        }
    }
}

fn is_retryable_chatgpt_status(status: u16, body: &str) -> bool {
    if status == 429 && is_terminal_usage_limit(body) {
        return false;
    }
    matches!(status, 429 | 500 | 502 | 503 | 504)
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

fn retry_after_from_headers(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    retry_after_ms(headers).or_else(|| retry_after_seconds(headers))
}

fn retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get("retry-after-ms")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
}

fn retry_after_seconds(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_chatgpt_endpoint_from_base_url() {
        assert_eq!(
            resolve_chatgpt_url("https://chatgpt.com/backend-api"),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            resolve_chatgpt_url("https://chatgpt.com/backend-api/codex"),
            "https://chatgpt.com/backend-api/codex/responses"
        );
    }
    #[test]
    fn builds_chatgpt_request_body_with_required_fields() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.system = Some("system prompt".to_string());
        request.messages.push(Message::User(UserMessage {
            content: MessageContent::Text("hello".to_string()),
        }));
        request.options.thinking_budget = Some(2_000);
        request.options.cache_hints.cache_family = Some("cache-key".to_string());

        request.temperature = Some(0.0);

        let body = build_body(&request, "gpt-5.5");

        assert_eq!(body["model"], "gpt-5.5");
        assert_eq!(body["instructions"], "system prompt");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["text"]["verbosity"], "low");
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["parallel_tool_calls"], true);
        assert_eq!(body["prompt_cache_key"], "cache-key");
        assert_eq!(body["reasoning"]["effort"], "medium");
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
        assert_eq!(body["input"][0]["role"], "user");

        assert!(body.get("max_output_tokens").is_none());

        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn chatgpt_user_image_blocks_are_sent_as_input_images() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user_blocks(vec![
            ContentBlock::DisplayText {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::ModelContext {
                text: "look [Image #1]".to_string(),
            },
            ContentBlock::Image {
                source: ImageSource {
                    source_type: "base64".to_string(),
                    media_type: Some("image/png".to_string()),
                    data: Some("abc123".to_string()),
                    url: None,
                },
            },
        ]));

        let body = build_body(&request, "gpt-5.5");

        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["input"][0]["content"][0]["text"], "look [Image #1]");
        assert_eq!(body["input"][0]["content"][1]["type"], "input_image");
        assert_eq!(
            body["input"][0]["content"][1]["image_url"],
            "data:image/png;base64,abc123"
        );
    }

    #[test]
    fn clamps_chatgpt_prompt_cache_key_to_openai_limit() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.cache_hints.cache_family = Some("a".repeat(80));

        let body = build_body(&request, "gpt-5.5");

        assert_eq!(
            body["prompt_cache_key"].as_str().unwrap().chars().count(),
            64
        );
    }

    #[test]
    fn sse_request_uses_required_chatgpt_headers_and_session_identity() {
        let client = reqwest::Client::new();
        let request = build_sse_request(
            &client,
            "https://chatgpt.com/backend-api/codex/responses",
            "Bearer token",
            "acct-1",
            &[HeaderSpec {
                name: "openai-beta".to_string(),
                value: "caller-value".to_string(),
            }],
            Some("session-1"),
            &serde_json::json!({ "model": "gpt-5.5" }),
        )
        .unwrap();
        let headers = request.headers();

        assert_eq!(headers["authorization"], "Bearer token");
        assert_eq!(headers["chatgpt-account-id"], "acct-1");
        assert_eq!(headers["originator"], ORIGINATOR);
        assert_eq!(headers["openai-beta"], SSE_BETA_HEADER);
        assert_eq!(headers["accept"], "text/event-stream");
        assert_eq!(headers["user-agent"], CHATGPT_USER_AGENT);
        assert_eq!(headers["session-id"], "session-1");
        assert_eq!(headers["x-client-request-id"], "session-1");
    }

    #[test]
    fn builds_flattened_websocket_create_frame() {
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [{ "role": "user" }],
            "stream": true,
        });

        let frame = websocket_create_message(body);

        assert_eq!(frame["type"], "response.create");
        assert_eq!(frame["model"], "gpt-5.5");
        assert_eq!(frame["input"][0]["role"], "user");
        assert!(frame.get("response").is_none());
    }

    #[test]
    fn builds_websocket_url_and_headers() {
        assert_eq!(
            resolve_chatgpt_websocket_url("https://chatgpt.com/backend-api").unwrap(),
            "wss://chatgpt.com/backend-api/codex/responses"
        );

        let request = websocket_request(
            "wss://chatgpt.com/backend-api/codex/responses",
            &websocket_headers("Bearer token", "acct-1", &[], Some("session-1")),
        )
        .unwrap();

        assert_eq!(request.headers()["authorization"], "Bearer token");
        assert_eq!(request.headers()["chatgpt-account-id"], "acct-1");
        assert_eq!(request.headers()["originator"], ORIGINATOR);
        assert_eq!(request.headers()["openai-beta"], WEBSOCKET_BETA_HEADER);

        assert_eq!(request.headers()["user-agent"], CHATGPT_USER_AGENT);
        assert_eq!(request.headers()["session-id"], "session-1");
        assert_eq!(request.headers()["x-client-request-id"], "session-1");
    }

    #[test]
    fn websocket_fallback_is_pre_start_only() {
        assert!(should_fallback_to_sse(&websocket_failure(
            "connect failed",
            false
        )));
        assert!(!should_fallback_to_sse(&websocket_failure(
            "stream failed",
            true
        )));
    }

    #[test]
    fn extracts_chatgpt_websocket_api_errors_before_shared_parser() {
        let connection_limit = chatgpt_websocket_event_error(&serde_json::json!({
            "type": "error",
            "error": {
                "code": "websocket_connection_limit_reached",
                "message": "too many WebSocket connections"
            }
        }))
        .expect("connection limit should be recognized");

        assert!(connection_limit.is_websocket_connection_limit());
        assert_eq!(
            connection_limit.to_string(),
            "ChatGPT error (websocket_connection_limit_reached): too many WebSocket connections"
        );

        let failed = chatgpt_websocket_event_error(&serde_json::json!({
            "type": "response.failed",
            "response": {
                "error": {
                    "code": "usage_limit_reached",
                    "message": "usage limit"
                }
            }
        }))
        .expect("response.failed should be recognized");

        assert_eq!(failed.code.as_deref(), Some("usage_limit_reached"));
        assert_eq!(failed.message, "usage limit");
    }

    #[test]
    fn parses_retry_after_headers() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "retry-after-ms",
            reqwest::header::HeaderValue::from_static("2500"),
        );
        assert_eq!(
            retry_after_from_headers(&headers),
            Some(Duration::from_millis(2500))
        );

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("3"),
        );
        assert_eq!(
            retry_after_from_headers(&headers),
            Some(Duration::from_secs(3))
        );
    }

    #[test]
    fn classifies_terminal_usage_limits_as_non_retryable() {
        assert!(!is_retryable_chatgpt_status(
            429,
            "Monthly usage limit reached"
        ));
        assert!(is_retryable_chatgpt_status(429, "try again later"));
        assert!(is_retryable_chatgpt_status(503, "overloaded"));
    }
}
