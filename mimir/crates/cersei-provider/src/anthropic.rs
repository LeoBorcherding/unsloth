//! AnthropicMessages provider: Claude API client with streaming SSE support.

use crate::body_params::apply_body_params;
use crate::registry::HeaderSpec;
use crate::sse::{SseByteStream, SseRead};
use crate::tool_names::ProviderToolNameMapper;
use crate::*;
use cersei_types::*;
use std::time::Duration;
use tokio::sync::mpsc;

const ANTHROPIC_API_BASE: &str = "https://api.anthropic.com";
const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const ANTHROPIC_BETA_HEADER: &str =
    "interleaved-thinking-2025-04-14,token-efficient-tools-2025-02-19";
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(3);

// ─── AnthropicMessages provider ──────────────────────────────────────────────────────

pub struct AnthropicMessages {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking_budget: Option<u32>,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl AnthropicMessages {
    pub fn new(auth: Auth) -> Self {
        let base_url = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| ANTHROPIC_API_BASE.to_string());
        Self {
            auth,
            base_url,
            default_model: String::new(),
            headers: Vec::new(),
            cache_hints: ProviderCacheHintPolicy::anthropic_messages(),
            thinking_budget: None,
            body_params: serde_json::Map::new(),
            client: reqwest::Client::new(),
        }
    }

    /// Create from `ANTHROPIC_API_KEY` environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("ANTHROPIC_API_KEY")
            .map_err(|_| CerseiError::Auth("ANTHROPIC_API_KEY not set".into()))?;
        Ok(Self::new(Auth::ApiKey(key)))
    }

    pub fn builder() -> AnthropicMessagesBuilder {
        AnthropicMessagesBuilder::default()
    }

    async fn auth_headers(&self) -> Result<Vec<(String, String)>> {
        match &self.auth {
            Auth::ApiKey(key) => Ok(vec![("x-api-key".into(), key.clone())]),
            Auth::Bearer(_) => Err(CerseiError::Auth(
                "AnthropicMessages bearer authentication is not supported; use an API key".into(),
            )),
            Auth::None => Ok(Vec::new()),
        }
    }
}

#[async_trait::async_trait]
impl Provider for AnthropicMessages {
    fn name(&self) -> &str {
        "anthropic"
    }

    fn context_window(&self, _model: &str) -> u64 {
        0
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

        let api_messages = anthropic_messages(&request.messages);

        // Build request body
        let mut body = serde_json::json!({
            "model": model,
            "max_tokens": request.max_tokens,
            "messages": api_messages,
            "stream": true,
        });

        if let Some(system) = system_with_request_context(&request) {
            body["system"] = anthropic_system_value(
                &system,
                request.options.cache_hints.system_cache_prefix.as_deref(),
            );
        }

        if !request.tools.is_empty() {
            let api_tools: Vec<serde_json::Value> = request
                .tools
                .iter()
                .map(|t| {
                    serde_json::json!({
                        "name": ProviderToolNameMapper::to_provider_name(&t.name),
                        "description": t.description,
                        "input_schema": t.input_schema,
                    })
                })
                .collect();
            body["tools"] = serde_json::Value::Array(api_tools);
        }

        if let Some(temp) = request.temperature {
            body["temperature"] = serde_json::json!(temp);
        }

        if !request.stop_sequences.is_empty() {
            body["stop_sequences"] = serde_json::json!(request.stop_sequences);
        }

        // Thinking config
        let thinking_budget = request.options.thinking_budget.or(self.thinking_budget);
        if let Some(budget) = thinking_budget {
            body["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": budget,
            });
        }
        apply_body_params(&mut body, &self.body_params, ANTHROPIC_RESERVED_BODY_PARAMS);

        // Build HTTP request
        let url = format!("{}/v1/messages", self.base_url);
        let mut req_builder = self
            .client
            .post(&url)
            .header("anthropic-version", ANTHROPIC_API_VERSION)
            .header("anthropic-beta", ANTHROPIC_BETA_HEADER)
            .header("content-type", "application/json");

        for (name, value) in self.auth_headers().await? {
            req_builder = req_builder.header(&name, &value);
        }
        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }

        let (tx, rx) = mpsc::channel(256);

        let request = req_builder.json(&body).build().map_err(CerseiError::Http)?;
        let client = self.client.clone();

        // Spawn SSE consumer
        tokio::spawn(async move {
            match client.execute(request).await {
                Ok(response) => {
                    if !response.status().is_success() {
                        crate::provider_http::send_http_error(
                            &tx,
                            response,
                            crate::provider_http::provider_response_failure,
                        )
                        .await;
                        return;
                    }

                    parse_response_with_idle_timeout(response, tx, STREAM_IDLE_TIMEOUT).await;
                }
                Err(error) => crate::provider_http::send_network_error(&tx, error).await,
            }
        });

        Ok(CompletionStream::new(rx))
    }
}

async fn parse_response_with_idle_timeout(
    response: reqwest::Response,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) {
    parse_byte_stream_with_idle_timeout(response.bytes_stream(), tx, idle_timeout).await;
}

async fn parse_byte_stream_with_idle_timeout<S, B, E>(
    stream: S,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut events = SseByteStream::new(stream, idle_timeout, "AnthropicMessages");

    loop {
        let event_str = match events.next_event(&tx).await {
            SseRead::Item(event) => event,
            SseRead::End | SseRead::Failed => return,
        };

        if let Some(event) = parse_sse_event(&event_str) {
            if tx.send(event).await.is_err() {
                return;
            }
            if let Some(usage_event) = parse_message_start_usage_event(&event_str)
                && tx.send(usage_event).await.is_err()
            {
                return;
            }
        }
    }
}

fn anthropic_system_value(system: &str, cache_prefix: Option<&str>) -> serde_json::Value {
    let Some(prefix) = cache_prefix.filter(|prefix| !prefix.trim().is_empty()) else {
        return serde_json::Value::String(system.to_string());
    };
    let Some(suffix) = system.strip_prefix(prefix) else {
        return serde_json::Value::String(system.to_string());
    };

    let mut blocks = vec![serde_json::json!({
        "type": "text",
        "text": prefix,
        "cache_control": { "type": "ephemeral" },
    })];
    if !suffix.is_empty() {
        blocks.push(serde_json::json!({
            "type": "text",
            "text": suffix,
        }));
    }
    serde_json::Value::Array(blocks)
}

fn system_with_request_context(request: &CompletionRequest) -> Option<String> {
    let system = request.system.as_deref().unwrap_or_default();
    let context = request.request_context_text();
    match (system.trim().is_empty(), context) {
        (true, None) => None,
        (false, None) => Some(system.to_string()),
        (true, Some(context)) => Some(context),
        (false, Some(context)) => Some(format!("{system}\n\n{context}")),
    }
}

fn anthropic_messages(messages: &[Message]) -> Vec<serde_json::Value> {
    let mut api_messages = Vec::new();
    let mut index = 0usize;
    while let Some(message) = messages.get(index) {
        if matches!(message, Message::ToolResult(_)) {
            let mut content = Vec::new();
            while let Some(Message::ToolResult(tool_result)) = messages.get(index) {
                content.push(anthropic_tool_result_block(tool_result));
                index = index.saturating_add(1);
            }
            api_messages.push(serde_json::json!({
                "role": "user",
                "content": content,
            }));
            continue;
        }
        if let Some(message) = anthropic_message(message) {
            api_messages.push(message);
        }
        index = index.saturating_add(1);
    }
    api_messages
}

fn anthropic_message(message: &Message) -> Option<serde_json::Value> {
    match message {
        Message::User(_) => Some(serde_json::json!({
            "role": "user",
            "content": anthropic_content(message.content()?),
        })),
        Message::Assistant(_) => Some(serde_json::json!({
            "role": "assistant",
            "content": anthropic_content(message.content()?),
        })),
        Message::System(_) => None,
        Message::ToolResult(_) => None,
    }
}

fn anthropic_tool_result_block(tool_result: &ToolResultMessage) -> serde_json::Value {
    serde_json::json!({
        "type": "tool_result",
        "tool_use_id": tool_result.tool_call_id,
        "content": anthropic_tool_result_content(tool_result),
        "is_error": tool_result.is_error,
    })
}

fn anthropic_tool_result_content(tool_result: &ToolResultMessage) -> serde_json::Value {
    if !tool_result.has_model_images() {
        return serde_json::json!(tool_result.model_content_text());
    }
    serde_json::Value::Array(
        tool_result
            .model_content_blocks()
            .iter()
            .filter_map(anthropic_content_block)
            .collect(),
    )
}

fn anthropic_content(content: &MessageContent) -> serde_json::Value {
    match content {
        MessageContent::Text(text) => serde_json::json!(text),
        MessageContent::Blocks(blocks) => serde_json::Value::Array(
            blocks
                .iter()
                .filter_map(anthropic_content_block)
                .collect::<Vec<_>>(),
        ),
    }
}

fn anthropic_content_block(block: &ContentBlock) -> Option<serde_json::Value> {
    match block {
        ContentBlock::Text { text } | ContentBlock::ModelContext { text } => {
            Some(serde_json::json!({
                "type": "text",
                "text": text,
            }))
        }
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } => Some(serde_json::json!({
            "type": "tool_use",
            "id": id,
            "name": ProviderToolNameMapper::to_provider_name(name),
            "input": arguments,
        })),
        ContentBlock::Thinking {
            thinking,
            signature,
            ..
        } => Some(serde_json::json!({
            "type": "thinking",
            "thinking": thinking,
            "signature": signature,
        })),
        ContentBlock::RedactedThinking { data } => Some(serde_json::json!({
            "type": "redacted_thinking",
            "data": data,
        })),
        ContentBlock::Image { source } => anthropic_image_source(source).map(|img_source| {
            serde_json::json!({
                "type": "image",
                "source": img_source,
            })
        }),
        ContentBlock::DisplayText { .. } => None,
        ContentBlock::Document {
            source,
            title,
            context,
            citations,
        } => {
            let mut value = serde_json::json!({
                "type": "document",
                "source": source,
            });
            if let Some(title) = title {
                value["title"] = serde_json::json!(title);
            }
            if let Some(context) = context {
                value["context"] = serde_json::json!(context);
            }
            if let Some(citations) = citations {
                value["citations"] = serde_json::json!(citations);
            }
            Some(value)
        }
        _ => None,
    }
}

/// Serializes image source for Anthropic API.
/// Returns None for malformed or unprepared image sources.
fn anthropic_image_source(source: &ImageSource) -> Option<serde_json::Value> {
    let media_type = crate::multimodal::image_source_media_type(source)?;
    let data = source.data.as_deref().filter(|d| !d.is_empty())?;

    Some(serde_json::json!({
        "type": "base64",
        "media_type": media_type,
        "data": data,
    }))
}

// ─── SSE parser ──────────────────────────────────────────────────────────────

fn parse_sse_event(raw: &str) -> Option<StreamEvent> {
    let mut event_type = String::new();
    let mut data = String::new();

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("event: ") {
            event_type = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("data: ") {
            data = rest.trim().to_string();
        }
    }

    let json: serde_json::Value = serde_json::from_str(&data).ok()?;

    match event_type.as_str() {
        "message_start" => {
            let msg = &json["message"];
            Some(StreamEvent::MessageStart {
                id: msg["id"].as_str().unwrap_or("").to_string(),
                model: msg["model"].as_str().unwrap_or("").to_string(),
            })
        }
        "content_block_start" => {
            let index = json["index"].as_u64().unwrap_or(0) as usize;
            let content_block = &json["content_block"];
            let block_type = content_block["type"].as_str().unwrap_or("text").to_string();
            let provider_data = match block_type.as_str() {
                "text" | "tool_use" | "thinking" => serde_json::Value::Null,
                _ => content_block.clone(),
            };
            Some(StreamEvent::ContentBlockStart {
                index,
                block_type,
                id: content_block["id"].as_str().map(String::from),
                name: content_block["name"]
                    .as_str()
                    .map(ProviderToolNameMapper::to_original_name),
                provider_data,
            })
        }
        "content_block_delta" => {
            let index = json["index"].as_u64().unwrap_or(0) as usize;
            let delta = &json["delta"];
            let delta_type = delta["type"].as_str().unwrap_or("");
            match delta_type {
                "text_delta" => Some(StreamEvent::TextDelta {
                    index,
                    text: delta["text"].as_str().unwrap_or("").to_string(),
                }),
                "input_json_delta" => Some(StreamEvent::InputJsonDelta {
                    index,
                    partial_json: delta["partial_json"].as_str().unwrap_or("").to_string(),
                }),
                "thinking_delta" => Some(StreamEvent::ThinkingDelta {
                    index,
                    thinking: delta["thinking"].as_str().unwrap_or("").to_string(),
                    kind: ThinkingKind::Hidden,
                }),
                "signature_delta" => Some(StreamEvent::ThinkingSignatureDelta {
                    index,
                    signature: delta["signature"].as_str().unwrap_or("").to_string(),
                }),
                _ => None,
            }
        }
        "content_block_stop" => {
            let index = json["index"].as_u64().unwrap_or(0) as usize;
            Some(StreamEvent::ContentBlockStop { index })
        }
        "message_delta" => {
            let stop_reason = json["delta"]["stop_reason"].as_str().and_then(|s| match s {
                "end_turn" => Some(StopReason::EndTurn),
                "max_tokens" => Some(StopReason::MaxTokens),
                "tool_use" => Some(StopReason::ToolUse),
                "stop_sequence" => Some(StopReason::StopSequence),
                _ => None,
            });
            let usage = json["usage"].as_object().map(|u| Usage {
                input_tokens: u
                    .get("input_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
                output_tokens: u
                    .get("output_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
                provider_usage: anthropic_provider_usage(u),
                ..Default::default()
            });
            Some(StreamEvent::MessageDelta { stop_reason, usage })
        }
        "message_stop" => Some(StreamEvent::MessageStop),
        "ping" => Some(StreamEvent::Ping),
        "error" => Some(StreamEvent::Error {
            failure: crate::provider_http::stream_failure(
                json["error"]["message"].as_str().unwrap_or("Unknown error"),
                false,
            ),
        }),
        _ => None,
    }
}

fn parse_message_start_usage_event(raw: &str) -> Option<StreamEvent> {
    let mut event_type = String::new();
    let mut data = String::new();

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("event: ") {
            event_type = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("data: ") {
            data = rest.trim().to_string();
        }
    }
    if event_type != "message_start" {
        return None;
    }

    let json: serde_json::Value = serde_json::from_str(&data).ok()?;
    let usage = json["message"]["usage"].as_object()?;
    Some(StreamEvent::MessageDelta {
        stop_reason: None,
        usage: Some(Usage {
            input_tokens: usage
                .get("input_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            output_tokens: usage
                .get("output_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            provider_usage: anthropic_provider_usage(usage),
            ..Default::default()
        }),
    })
}

fn anthropic_provider_usage(
    usage: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    let input_tokens = usage
        .get("input_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let mut cache_prompt_tokens = input_tokens;
    if let Some(read_tokens) = usage
        .get("cache_read_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
    {
        cache_prompt_tokens = cache_prompt_tokens.saturating_add(read_tokens);
        provider_usage.insert("cache_read_tokens".to_string(), read_tokens.into());
    }
    if let Some(write_tokens) = usage
        .get("cache_creation_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
    {
        cache_prompt_tokens = cache_prompt_tokens.saturating_add(write_tokens);
        provider_usage.insert("cache_write_tokens".to_string(), write_tokens.into());
    }
    if cache_prompt_tokens > 0 {
        provider_usage.insert(
            "cache_prompt_tokens".to_string(),
            cache_prompt_tokens.into(),
        );
    }
    provider_usage.insert(
        "anthropic".to_string(),
        serde_json::Value::Object(usage.clone()),
    );
    serde_json::Value::Object(provider_usage)
}

// ─── Builder ─────────────────────────────────────────────────────────────────

#[derive(Default)]
pub struct AnthropicMessagesBuilder {
    auth: Option<Auth>,
    base_url: Option<String>,
    model: Option<String>,
    headers: Vec<HeaderSpec>,
    cache_hints: Option<ProviderCacheHintPolicy>,
    thinking_budget: Option<u32>,
    body_params: serde_json::Map<String, serde_json::Value>,
}

impl AnthropicMessagesBuilder {
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.auth = Some(Auth::ApiKey(key.into()));
        self
    }

    pub fn auth(mut self, auth: Auth) -> Self {
        self.auth = Some(auth);
        self
    }

    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn headers(mut self, headers: Vec<HeaderSpec>) -> Self {
        self.headers = headers;
        self
    }

    pub fn cache_hint_policy(mut self, policy: ProviderCacheHintPolicy) -> Self {
        self.cache_hints = Some(policy);
        self
    }

    pub const fn thinking(mut self, budget_tokens: u32) -> Self {
        self.thinking_budget = Some(budget_tokens);
        self
    }

    pub fn body_params(mut self, params: serde_json::Map<String, serde_json::Value>) -> Self {
        self.body_params = params;
        self
    }

    pub fn build(self) -> Result<AnthropicMessages> {
        let auth = self.auth.ok_or_else(|| {
            CerseiError::Auth("No API key provided. Set ANTHROPIC_API_KEY or use .api_key()".into())
        })?;

        Ok(AnthropicMessages {
            auth,
            base_url: self
                .base_url
                .unwrap_or_else(|| ANTHROPIC_API_BASE.to_string()),
            default_model: self.model.unwrap_or_default(),
            headers: self.headers,
            cache_hints: self
                .cache_hints
                .unwrap_or_else(ProviderCacheHintPolicy::anthropic_messages),
            thinking_budget: self.thinking_budget,
            body_params: self.body_params,
            client: reqwest::Client::new(),
        })
    }
}

const ANTHROPIC_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "max_tokens",
    "messages",
    "stream",
    "system",
    "tools",
];

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[test]
    fn anthropic_content_preserves_multimodal_blocks() {
        let message = Message::user_blocks(vec![
            ContentBlock::Image {
                source: ImageSource {
                    source_type: "base64".to_string(),
                    media_type: Some("image/png".to_string()),
                    data: Some("abc123".to_string()),
                    url: None,

                    detail: Some(cersei_types::ImageDetail::High),
                },
            },
            ContentBlock::Document {
                source: DocumentSource {
                    source_type: "text".to_string(),
                    media_type: Some("text/plain".to_string()),
                    data: Some("hello".to_string()),
                    url: None,
                },
                title: Some("note.txt".to_string()),
                context: Some("test fixture".to_string()),
                citations: Some(CitationsConfig { enabled: true }),
            },
        ]);

        let value = anthropic_content(message.content().expect("user message has content"));

        assert_eq!(value[0]["type"], "image");
        assert_eq!(value[0]["source"]["media_type"], "image/png");
        assert_eq!(value[1]["type"], "document");
        assert_eq!(value[1]["source"]["media_type"], "text/plain");
        assert_eq!(value[1]["title"], "note.txt");
        assert_eq!(value[1]["citations"]["enabled"], true);
    }

    #[test]
    fn system_cache_control_marks_stable_prefix_only() {
        let system = "stable contract\n\n<dynamic_context>latest</dynamic_context>";

        let value = anthropic_system_value(system, Some("stable contract"));

        assert_eq!(value[0]["type"], "text");
        assert_eq!(value[0]["text"], "stable contract");
        assert_eq!(value[0]["cache_control"]["type"], "ephemeral");
        assert_eq!(value[1]["type"], "text");
        assert_eq!(
            value[1]["text"],
            "\n\n<dynamic_context>latest</dynamic_context>"
        );
    }

    #[test]
    fn anthropic_messages_coalesce_parallel_tool_results() {
        let messages = vec![
            Message::assistant_blocks(vec![
                ContentBlock::ToolCall {
                    id: "tool-1".to_string(),
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({"path": "a.rs"}),
                    provider_data: serde_json::Value::Null,
                },
                ContentBlock::ToolCall {
                    id: "tool-2".to_string(),
                    name: "search".to_string(),
                    arguments: serde_json::json!({"query": "needle"}),
                    provider_data: serde_json::Value::Null,
                },
            ]),
            Message::tool_result("tool-1", "read_file", "file output", false),
            Message::tool_result("tool-2", "search", "search output", false),
        ];

        let api_messages = anthropic_messages(&messages);

        assert_eq!(api_messages.len(), 2);
        assert_eq!(api_messages[0]["role"], "assistant");
        assert_eq!(api_messages[1]["role"], "user");
        let content = api_messages[1]["content"]
            .as_array()
            .expect("tool results should be content blocks");
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "tool_result");
        assert_eq!(content[0]["tool_use_id"], "tool-1");
        assert_eq!(content[1]["tool_use_id"], "tool-2");
    }

    #[test]
    fn redacted_thinking_start_preserves_provider_data() {
        let event = parse_sse_event(
            r#"event: content_block_start
data: {"index":0,"content_block":{"type":"redacted_thinking","data":"encrypted-payload"}}"#,
        )
        .expect("event parses");

        let StreamEvent::ContentBlockStart {
            block_type,
            provider_data,
            ..
        } = event
        else {
            panic!("expected content block start");
        };

        assert_eq!(block_type, "redacted_thinking");
        assert_eq!(provider_data["data"], "encrypted-payload");
    }

    #[tokio::test]
    async fn idle_stream_returns_retryable_error() {
        let stream = futures::stream::iter([Ok::<_, String>(
            b"event: message_start\n\
              data: {\"message\":{\"id\":\"msg-1\",\"model\":\"claude-test\"}}\n\n"
                .to_vec(),
        )])
        .chain(futures::stream::pending());
        let (tx, mut rx) = mpsc::channel(8);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_millis(20)).await;

        let mut saw_start = false;
        let mut saw_timeout = false;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::MessageStart { id, .. } if id == "msg-1" => saw_start = true,
                StreamEvent::Error { failure }
                    if failure.message.contains("timed out") && failure.is_retryable() =>
                {
                    saw_timeout = true;
                }
                _ => {}
            }
        }

        assert!(saw_start);
        assert!(saw_timeout);
    }

    #[tokio::test]
    async fn none_auth_omits_api_key_header() {
        let provider = AnthropicMessages::builder()
            .auth(Auth::None)
            .build()
            .expect("no-auth provider should build");

        assert!(provider.auth_headers().await.unwrap().is_empty());
    }

    #[test]
    fn tool_use_start_decodes_provider_safe_name() {
        let provider_name = ProviderToolNameMapper::to_provider_name("Search-Files.v2");
        let event = parse_sse_event(&format!(
            "event: content_block_start\ndata: {{\"index\":0,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"tool-1\",\"name\":\"{provider_name}\"}}}}"
        ))
        .expect("event parses");

        let StreamEvent::ContentBlockStart { name, .. } = event else {
            panic!("expected content block start");
        };
        assert_eq!(name.as_deref(), Some("Search-Files.v2"));
    }

    #[test]
    fn message_start_usage_extracts_anthropic_cache_tokens() {
        let event = parse_message_start_usage_event(
            r#"event: message_start
data: {"message":{"id":"msg-1","model":"claude","usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":7,"cache_creation_input_tokens":3}}}"#,
        )
        .expect("usage event should parse");

        let StreamEvent::MessageDelta {
            usage: Some(usage), ..
        } = event
        else {
            panic!("expected usage delta");
        };
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 1);
        assert_eq!(usage.cache_read_tokens(), 7);
        assert_eq!(usage.cache_write_tokens(), 3);
        assert_eq!(usage.provider_usage["cache_prompt_tokens"], 20);
        assert_eq!(
            usage.provider_usage["anthropic"]["cache_read_input_tokens"],
            7
        );
    }
}
