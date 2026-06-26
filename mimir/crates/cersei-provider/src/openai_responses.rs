//! OpenAI Responses API adapter.

use crate::openai::{supports_glm52_reasoning_effort, supports_reasoning_effort};
use crate::registry::{HeaderSpec, ThinkingLevelMap};
use crate::sse::{SseByteStream, SseRead};
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use crate::*;
use cersei_types::*;
use std::{collections::HashMap, time::Duration};
use tokio::sync::mpsc;

const OPENAI_API_BASE: &str = "https://api.openai.com/v1";
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(3);

/// OpenAI Responses API provider.
pub struct OpenAiResponses {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking_level_map: Option<ThinkingLevelMap>,
    client: reqwest::Client,
}

impl OpenAiResponses {
    /// Creates a Responses adapter using the official OpenAI base URL.
    #[must_use]
    pub fn new(auth: Auth) -> Self {
        Self {
            auth,
            base_url: OPENAI_API_BASE.to_string(),
            default_model: "gpt-5.4-2026-03-05".to_string(),
            headers: Vec::new(),
            cache_hints: ProviderCacheHintPolicy::openai_responses(),
            thinking_level_map: None,
            client: reqwest::Client::new(),
        }
    }

    /// Creates a provider from `OPENAI_API_KEY`.
    ///
    /// # Errors
    /// Returns an auth error when `OPENAI_API_KEY` is not set.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| CerseiError::Auth("OPENAI_API_KEY not set".into()))?;
        Ok(Self::new(Auth::Bearer(key)))
    }

    /// Creates a builder.
    #[must_use]
    pub fn builder() -> OpenAiResponsesBuilder {
        OpenAiResponsesBuilder::default()
    }
}

#[async_trait::async_trait]
impl Provider for OpenAiResponses {
    fn name(&self) -> &str {
        "openai"
    }

    fn context_window(&self, model: &str) -> u64 {
        match model {
            m if m.contains("gpt-5") => 1_000_000,
            m if m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4") => 200_000,
            m if m.contains("gpt-4o") => 128_000,
            _ => 128_000,
        }
    }

    fn capabilities(&self, model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: supports_reasoning_effort(model),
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
        let body = build_body(&request, &model, self.thinking_level_map.as_ref());
        let url = format!("{}/responses", self.base_url.trim_end_matches('/'));

        let (tx, rx) = mpsc::channel(256);
        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        if let Some(auth_header) = openai_auth_header(&self.auth) {
            req_builder = req_builder.header("authorization", auth_header);
        }
        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }
        let req = req_builder.json(&body).build().map_err(CerseiError::Http)?;

        spawn(self.client.clone(), req, tx);
        Ok(CompletionStream::new(rx))
    }
}

fn apply_cache_hint_policy(hints: &mut PromptCacheHints, policy: ProviderCacheHintPolicy) {
    if !policy.enabled {
        *hints = PromptCacheHints::default();
        return;
    }
    if !policy.prompt_cache_key {
        hints.cache_family = None;
    }
    if !policy.session_id {
        hints.provider_session_id = None;
    }
    if !policy.local_cache_prompt {
        hints.local_cache_prompt = None;
    }
}

/// Builder for [`OpenAiResponses`].
#[derive(Default)]
pub struct OpenAiResponsesBuilder {
    auth: Option<Auth>,
    base_url: Option<String>,
    model: Option<String>,
    headers: Vec<HeaderSpec>,
    cache_hints: Option<ProviderCacheHintPolicy>,
    thinking_level_map: Option<ThinkingLevelMap>,
}

impl OpenAiResponsesBuilder {
    /// Sets an API key.
    #[must_use]
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.auth = Some(Auth::Bearer(key.into()));
        self
    }

    /// Sets resolved auth.
    #[must_use]
    pub fn auth(mut self, auth: Auth) -> Self {
        self.auth = Some(auth);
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

    /// Sets the provider-specific thinking effort map.
    #[must_use]
    pub fn thinking_level_map(mut self, map: Option<ThinkingLevelMap>) -> Self {
        self.thinking_level_map = map;
        self
    }

    /// Builds the provider.
    ///
    /// # Errors
    /// Returns an auth error when no auth was supplied.
    pub fn build(self) -> Result<OpenAiResponses> {
        let auth = self.auth.ok_or_else(|| {
            CerseiError::Auth("No API key provided. Set OPENAI_API_KEY or use .api_key()".into())
        })?;
        Ok(OpenAiResponses {
            auth,
            base_url: self.base_url.unwrap_or_else(|| OPENAI_API_BASE.to_string()),
            default_model: self
                .model
                .unwrap_or_else(|| "gpt-5.4-2026-03-05".to_string()),
            headers: self.headers,
            cache_hints: self
                .cache_hints
                .unwrap_or_else(ProviderCacheHintPolicy::openai_responses),
            thinking_level_map: self.thinking_level_map,
            client: reqwest::Client::new(),
        })
    }
}

fn openai_auth_header(auth: &Auth) -> Option<String> {
    match auth {
        Auth::ApiKey(key) | Auth::Bearer(key) => Some(format!("Bearer {key}")),
        Auth::None => None,
    }
}

fn build_body(
    request: &CompletionRequest,
    model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> serde_json::Value {
    let mut input = Vec::new();

    if let Some(system) = &request.system {
        input.push(message_item("system", "input_text", system));
    }

    for message in &request.messages {
        match message {
            Message::User(_) => {
                input.push(message_item("user", "input_text", &message.model_text()));
            }
            Message::System(_) => {
                input.push(message_item("system", "input_text", &message.model_text()));
            }
            Message::Assistant(assistant) => {
                let text = message.model_text();
                if !text.is_empty() {
                    input.push(message_item("assistant", "output_text", &text));
                }
                input.extend(assistant_tool_calls(&assistant.content));
            }
            Message::ToolResult(tool_result) => {
                input.push(serde_json::json!({
                    "type": "function_call_output",
                    "call_id": tool_result.tool_call_id,
                    "output": tool_result.model_content_text(),
                }));
            }
        }
    }

    let mut body = serde_json::json!({
        "model": model,
        "input": input,
        "max_output_tokens": request.max_tokens,
        "stream": true,
        "store": false,
    });

    if let Some(temp) = request.temperature {
        body["temperature"] = serde_json::json!(temp);
    }

    if let Some(effort) = reasoning_effort(request, model, thinking_level_map) {
        body["reasoning"] = serde_json::json!({ "effort": effort });
    }

    if let Some(cache_family) = request
        .options
        .cache_hints
        .cache_family
        .as_deref()
        .filter(|family| !family.trim().is_empty())
    {
        body["prompt_cache_key"] = serde_json::json!(cache_family);
    }

    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                serde_json::json!({
                    "type": "function",
                    "name": ProviderToolNameMapper::to_provider_name(&tool.name),
                    "description": tool.description,
                    "parameters": tool.input_schema,
                })
            })
            .collect::<Vec<_>>();
        body["tools"] = serde_json::Value::Array(tools);
    }

    body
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

fn assistant_tool_calls(content: &MessageContent) -> Vec<serde_json::Value> {
    let MessageContent::Blocks(blocks) = content else {
        return Vec::new();
    };
    blocks
        .iter()
        .filter_map(|block| {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } = block
            {
                Some(serde_json::json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": ProviderToolNameMapper::to_provider_name(name),
                    "arguments": tool_arguments_json(arguments),
                }))
            } else {
                None
            }
        })
        .collect()
}

fn reasoning_effort(
    request: &CompletionRequest,
    model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> Option<String> {
    if !supports_reasoning_effort(model) {
        return None;
    }
    let budget = request.options.thinking_budget?;
    let raw = if thinking_level_map.is_some() {
        raw_reasoning_effort_for_budget(budget)
    } else if supports_glm52_reasoning_effort(model) {
        glm52_reasoning_effort_for_budget(budget)
    } else {
        openai_reasoning_effort_for_budget(budget)
    };
    Some(thinking_level_map.map_or_else(|| raw.to_string(), |map| map.map(raw)))
}

fn openai_reasoning_effort_for_budget(budget: u32) -> &'static str {
    match budget {
        0..=1_024 => "low",
        1_025..=4_096 => "medium",
        4_097..=8_192 => "high",
        _ => "high",
    }
}

fn glm52_reasoning_effort_for_budget(budget: u32) -> &'static str {
    match budget {
        0..=8_192 => "high",
        _ => "max",
    }
}

fn raw_reasoning_effort_for_budget(budget: u32) -> &'static str {
    match budget {
        0..=1_024 => "low",
        1_025..=4_096 => "medium",
        4_097..=8_192 => "high",
        _ => "xhigh",
    }
}

fn spawn(client: reqwest::Client, req: reqwest::Request, tx: mpsc::Sender<StreamEvent>) {
    tokio::spawn(async move {
        match client.execute(req).await {
            Ok(response) => {
                if !response.status().is_success() {
                    let status = response.status().as_u16();
                    let retry_after = retry_after_from_headers(response.headers());
                    let body = response.text().await.unwrap_or_default();
                    let _ = tx
                        .send(StreamEvent::Error {
                            message: format!("HTTP {status}: {body}"),
                            retryable: is_retryable_provider_status(status),
                            retry_after,
                        })
                        .await;
                    return;
                }
                parse_response_with_idle_timeout(response, tx, STREAM_IDLE_TIMEOUT).await;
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
    });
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
    let mut lines = SseByteStream::new(stream, idle_timeout, "OpenAI Responses");
    let mut state = ResponsesStreamState::default();

    loop {
        let data = match lines.next_data_line(&tx).await {
            SseRead::Item(data) => data,
            SseRead::End | SseRead::Failed => return,
        };

        if data == "[DONE]" {
            finish_stream(&tx, &state, StopReason::EndTurn).await;
            return;
        }
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data)
            && handle_event(&tx, &json, &mut state).await
        {
            return;
        }
    }
}

#[derive(Default)]
struct ResponsesStreamState {
    next_index: usize,
    text_index: Option<usize>,
    thinking_index: Option<usize>,
    tool_calls: HashMap<String, ResponsesToolCall>,
}

struct ResponsesToolCall {
    block_index: usize,
    id: String,
    name: String,
    args: String,
}

impl ResponsesStreamState {
    fn next_block_index(&mut self) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    fn tool_call_key(json: &serde_json::Value) -> String {
        non_empty_str(&json["item_id"])
            .or_else(|| non_empty_str(&json["id"]))
            .map(str::to_string)
            .or_else(|| {
                json["output_index"]
                    .as_u64()
                    .map(|index| format!("index:{index}"))
            })
            .unwrap_or_else(|| "index:0".to_string())
    }

    fn tool_call_mut(&mut self, key: String) -> &mut ResponsesToolCall {
        if !self.tool_calls.contains_key(&key) {
            let block_index = self.next_block_index();
            self.tool_calls.insert(
                key.clone(),
                ResponsesToolCall {
                    block_index,
                    id: String::new(),
                    name: String::new(),
                    args: String::new(),
                },
            );
        }
        self.tool_calls
            .get_mut(&key)
            .expect("tool call should exist after insertion")
    }
}

async fn handle_event(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    state: &mut ResponsesStreamState,
) -> bool {
    match json["type"].as_str().unwrap_or_default() {
        "response.created" => {
            let response = &json["response"];
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: response["id"].as_str().unwrap_or_default().to_string(),
                    model: response["model"].as_str().unwrap_or_default().to_string(),
                })
                .await;
            false
        }
        "response.output_text.delta" => {
            if let Some(delta) = non_empty_str(&json["delta"]) {
                send_text_delta(tx, state, delta).await;
            }
            false
        }
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
            if let Some(delta) = non_empty_str(&json["delta"]) {
                send_thinking_delta(tx, state, delta).await;
            }
            false
        }
        "response.output_item.added" | "response.output_item.done" => {
            merge_tool_call_item(state, json);
            false
        }
        "response.function_call_arguments.delta" => {
            let key = ResponsesStreamState::tool_call_key(json);
            if let Some(delta) = json["delta"].as_str() {
                state.tool_call_mut(key).args.push_str(delta);
            }
            false
        }
        "response.completed" => {
            send_usage(tx, &json["response"]).await;
            let stop = if state.tool_calls.is_empty() {
                StopReason::EndTurn
            } else {
                StopReason::ToolUse
            };
            finish_stream(tx, state, stop).await;
            true
        }
        "response.incomplete" => {
            send_usage(tx, &json["response"]).await;
            let stop = match json["response"]["incomplete_details"]["reason"].as_str() {
                Some("max_output_tokens") => StopReason::MaxTokens,
                _ => StopReason::EndTurn,
            };
            finish_stream(tx, state, stop).await;
            true
        }
        "response.failed" | "error" => {
            let message = json["response"]["error"]["message"]
                .as_str()
                .or_else(|| json["error"]["message"].as_str())
                .or_else(|| json["message"].as_str())
                .unwrap_or("OpenAI Responses stream failed")
                .to_string();
            let _ = tx
                .send(StreamEvent::Error {
                    message,
                    retryable: false,
                    retry_after: None,
                })
                .await;
            true
        }
        _ => false,
    }
}

async fn send_text_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut ResponsesStreamState,
    text: &str,
) {
    let index = if let Some(index) = state.text_index {
        index
    } else {
        let index = state.next_block_index();
        state.text_index = Some(index);
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "text".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        index
    };
    let _ = tx
        .send(StreamEvent::TextDelta {
            index,
            text: text.to_string(),
        })
        .await;
}

async fn send_thinking_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut ResponsesStreamState,
    thinking: &str,
) {
    let index = if let Some(index) = state.thinking_index {
        index
    } else {
        let index = state.next_block_index();
        state.thinking_index = Some(index);
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "thinking".into(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        index
    };
    let _ = tx
        .send(StreamEvent::ThinkingDelta {
            index,
            thinking: thinking.to_string(),
        })
        .await;
}

fn merge_tool_call_item(state: &mut ResponsesStreamState, json: &serde_json::Value) {
    let item = &json["item"];
    if item["type"].as_str() != Some("function_call") {
        return;
    }
    let key = ResponsesStreamState::tool_call_key(json);
    let call = state.tool_call_mut(key);
    if let Some(id) = non_empty_str(&item["call_id"]).or_else(|| non_empty_str(&item["id"])) {
        call.id = id.to_string();
    }
    if let Some(name) = non_empty_str(&item["name"]) {
        call.name = ProviderToolNameMapper::to_original_name(name);
    }
    if let Some(args) = item["arguments"].as_str().filter(|args| !args.is_empty()) {
        call.args = args.to_string();
    }
}

async fn send_usage(tx: &mpsc::Sender<StreamEvent>, response: &serde_json::Value) {
    let usage = &response["usage"];
    if !usage.is_object() {
        return;
    }
    let input_tokens = usage["input_tokens"].as_u64().unwrap_or(0);
    let output_tokens = usage["output_tokens"].as_u64().unwrap_or(0);
    let total_tokens = usage["total_tokens"]
        .as_u64()
        .unwrap_or(input_tokens + output_tokens);
    let reasoning_tokens = usage["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .unwrap_or(0);
    let provider_usage = responses_provider_usage(usage);
    let _ = tx
        .send(StreamEvent::MessageDelta {
            stop_reason: None,
            usage: Some(Usage {
                input_tokens,
                output_tokens,
                reasoning_tokens,
                total_tokens,
                provider_usage,
                ..Default::default()
            }),
        })
        .await;
}

fn responses_provider_usage(usage: &serde_json::Value) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    if let Some(prompt_tokens) = positive_usage_token(usage.get("input_tokens")) {
        provider_usage.insert("cache_prompt_tokens".to_string(), prompt_tokens.into());
    }
    let cache_tokens = response_cache_tokens(usage);
    if cache_tokens.read > 0 {
        provider_usage.insert("cache_read_tokens".to_string(), cache_tokens.read.into());
    }
    if cache_tokens.write > 0 {
        provider_usage.insert("cache_write_tokens".to_string(), cache_tokens.write.into());
    }
    provider_usage.insert("openai".to_string(), usage.clone());
    serde_json::Value::Object(provider_usage)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ResponseCacheTokens {
    read: u64,
    write: u64,
}

fn response_cache_tokens(usage: &serde_json::Value) -> ResponseCacheTokens {
    ResponseCacheTokens {
        read: response_nested_token(
            usage,
            RESPONSE_CACHE_DETAIL_KEYS,
            RESPONSE_CACHE_READ_FIELDS,
        )
        .or_else(|| response_top_level_token(usage, RESPONSE_CACHE_READ_TOP_LEVEL_FIELDS))
        .unwrap_or(0),
        write: response_nested_token(
            usage,
            RESPONSE_CACHE_DETAIL_KEYS,
            RESPONSE_CACHE_WRITE_FIELDS,
        )
        .or_else(|| response_top_level_token(usage, RESPONSE_CACHE_WRITE_TOP_LEVEL_FIELDS))
        .unwrap_or(0),
    }
}

const RESPONSE_CACHE_DETAIL_KEYS: &[&str] = &[
    "input_tokens_details",
    "prompt_tokens_details",
    "inputTokensDetails",
    "promptTokensDetails",
    "prompt_token_details",
    "promptTokenDetails",
];
const RESPONSE_CACHE_READ_FIELDS: &[&str] = &["cached_tokens", "cachedTokens"];
const RESPONSE_CACHE_WRITE_FIELDS: &[&str] = &["cache_write_tokens", "cacheWriteTokens"];
const RESPONSE_CACHE_READ_TOP_LEVEL_FIELDS: &[&str] = &[
    "prompt_cache_hit_tokens",
    "promptCacheHitTokens",
    "cached_tokens",
    "cachedTokens",
    "num_cached_tokens",
    "numCachedTokens",
];
const RESPONSE_CACHE_WRITE_TOP_LEVEL_FIELDS: &[&str] = &[
    "cache_write_tokens",
    "cacheWriteTokens",
    "prompt_cache_write_tokens",
    "promptCacheWriteTokens",
];

fn response_nested_token(
    usage: &serde_json::Value,
    detail_keys: &[&str],
    token_keys: &[&str],
) -> Option<u64> {
    detail_keys.iter().find_map(|details_key| {
        let details = usage.get(*details_key)?;
        token_keys
            .iter()
            .find_map(|token_key| positive_usage_token(details.get(*token_key)))
    })
}

fn response_top_level_token(usage: &serde_json::Value, token_keys: &[&str]) -> Option<u64> {
    token_keys
        .iter()
        .find_map(|token_key| positive_usage_token(usage.get(*token_key)))
}

fn positive_usage_token(value: Option<&serde_json::Value>) -> Option<u64> {
    value
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
}

async fn finish_stream(
    tx: &mpsc::Sender<StreamEvent>,
    state: &ResponsesStreamState,
    stop_reason: StopReason,
) {
    let mut tool_calls = state.tool_calls.values().collect::<Vec<_>>();
    tool_calls.sort_by_key(|call| call.block_index);
    for tool_call in tool_calls {
        let index = tool_call.block_index;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index,
                block_type: "tool_use".into(),
                id: Some(tool_call.id.clone()),
                name: Some(tool_call.name.clone()),
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index,
                partial_json: tool_call.args.clone(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
    }

    let mut open_blocks = [state.thinking_index, state.text_index]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    open_blocks.sort_unstable();
    for index in open_blocks {
        let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
    }

    let _ = tx
        .send(StreamEvent::MessageDelta {
            stop_reason: Some(stop_reason),
            usage: None,
        })
        .await;
    let _ = tx.send(StreamEvent::MessageStop).await;
}

fn non_empty_str(value: &serde_json::Value) -> Option<&str> {
    value.as_str().filter(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StreamAccumulator;

    async fn collect_response(mut rx: mpsc::Receiver<StreamEvent>) -> crate::CompletionResponse {
        let mut accumulator = StreamAccumulator::new();
        while let Some(event) = rx.recv().await {
            let is_stop = matches!(event, StreamEvent::MessageStop);
            accumulator.process_event(event);
            if is_stop {
                break;
            }
        }
        accumulator
            .into_response()
            .expect("stream should accumulate into a response")
    }

    #[test]
    fn builds_responses_request_body() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.system = Some("You are terse.".to_string());
        request.messages.push(Message::user("Hello"));
        request.max_tokens = 2048;
        request.temperature = Some(0.2);
        request.options.thinking_budget = Some(32_768);
        request.tools.push(ToolDefinition {
            name: "Search-Files.v2".to_string(),
            description: "Search files".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });

        let body = build_body(&request, "gpt-5.4", None);

        assert_eq!(body["model"], "gpt-5.4");
        assert_eq!(body["max_output_tokens"], 2048);
        assert_eq!(body["stream"], true);
        assert_eq!(body["store"], false);
        assert!((body["temperature"].as_f64().unwrap_or_default() - 0.2).abs() < 0.000_001);
        assert_eq!(body["reasoning"]["effort"], "high");
        assert_eq!(body["input"][0]["role"], "system");
        assert_eq!(body["input"][1]["content"][0]["text"], "Hello");
        assert_eq!(
            ProviderToolNameMapper::to_original_name(body["tools"][0]["name"].as_str().unwrap()),
            "Search-Files.v2"
        );
    }

    #[test]
    fn explicit_thinking_map_can_override_xhigh() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.thinking_budget = Some(32_768);
        let map = ThinkingLevelMap {
            low: "low".to_string(),
            medium: "medium".to_string(),
            high: "high".to_string(),
            xhigh: "xhigh".to_string(),
        };

        let body = build_body(&request, "gpt-5.4", Some(&map));

        assert_eq!(body["reasoning"]["effort"], "xhigh");
    }

    #[test]
    fn responses_request_includes_prompt_cache_key_hint() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.cache_hints.cache_family = Some("mimir:v1:abc123".to_string());

        let body = build_body(&request, "gpt-5.4", None);

        assert_eq!(body["prompt_cache_key"], "mimir:v1:abc123");
    }

    #[test]
    fn glm52_responses_reasoning_budget_uses_high_and_max_efforts() {
        let mut request = CompletionRequest::new("glm-5.2");
        request.options.thinking_budget = Some(8_192);

        let body = build_body(&request, "glm-5.2", None);
        assert_eq!(body["reasoning"]["effort"], "high");

        request.options.thinking_budget = Some(32_768);
        let body = build_body(&request, "glm-5.2", None);
        assert_eq!(body["reasoning"]["effort"], "max");
    }

    #[tokio::test]
    async fn parses_text_thinking_tool_usage_and_stop() {
        let provider_name = ProviderToolNameMapper::to_provider_name("lookup-weather.v2");
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp-1", "model": "gpt-5.4" }
            }),
            serde_json::json!({
                "type": "response.reasoning_text.delta",
                "delta": "Need a tool."
            }),
            serde_json::json!({
                "type": "response.output_text.delta",
                "delta": "Checking."
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": provider_name,
                    "arguments": ""
                }
            }),
            serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "delta": "{\"query\":\"weather\"}"
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": {
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 20,
                        "total_tokens": 30,
                        "input_tokens_details": {
                            "cached_tokens": 8,
                            "cache_write_tokens": 2
                        },
                        "output_tokens_details": { "reasoning_tokens": 4 }
                    }
                }
            }),
        ];
        let mut body = String::new();
        for event in events {
            body.push_str("data: ");
            body.push_str(&event.to_string());
            body.push('\n');
        }
        let stream = futures::stream::iter([Ok::<_, String>(body.into_bytes())]);
        let (tx, rx) = mpsc::channel(32);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, .. } if thinking == "Need a tool."
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text { text } if text == "Checking."
        ));
        assert!(matches!(
            &blocks[2],
            ContentBlock::ToolCall { id, name, arguments, .. }
                if id == "call-1" && name == "lookup-weather.v2" && arguments["query"] == "weather"
        ));
        assert_eq!(response.usage.input_tokens, 10);
        assert_eq!(response.usage.output_tokens, 20);
        assert_eq!(response.usage.reasoning_tokens, 4);
        assert_eq!(response.usage.provider_usage["cache_prompt_tokens"], 10);
        assert_eq!(response.usage.cache_read_tokens(), 8);
        assert_eq!(response.usage.cache_write_tokens(), 2);
        assert_eq!(response.stop_reason, StopReason::ToolUse);
    }

    #[test]
    fn responses_provider_usage_accepts_openai_compatible_cache_aliases() {
        let provider_usage = responses_provider_usage(&serde_json::json!({
            "input_tokens": 20,
            "output_tokens": 1,
            "promptCacheHitTokens": 5,
            "promptTokensDetails": {
                "cacheWriteTokens": 3
            }
        }));

        assert_eq!(provider_usage["cache_prompt_tokens"], 20);
        assert_eq!(provider_usage["cache_read_tokens"], 5);
        assert_eq!(provider_usage["cache_write_tokens"], 3);
        assert_eq!(provider_usage["openai"]["input_tokens"], 20);
    }

    #[tokio::test]
    async fn parses_provider_error() {
        let (tx, mut rx) = mpsc::channel(4);
        let mut state = ResponsesStreamState::default();

        let stop = handle_event(
            &tx,
            &serde_json::json!({
                "type": "response.failed",
                "response": { "error": { "message": "bad request" } }
            }),
            &mut state,
        )
        .await;

        assert!(stop);
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::Error { message, retryable: false, .. }) if message == "bad request"
        ));
    }
}
