//! OpenAI Responses API adapter.

use crate::body_params::apply_body_params;
use crate::registry::{HeaderSpec, ReasoningEffort, ThinkingLevelMap};
use crate::sse::{SseByteStream, SseRead};
use crate::tool_names::ProviderToolNameMapper;
use crate::*;
use cersei_types::*;
use std::{collections::HashMap, time::Duration};
use tokio::sync::mpsc;

const OPENAI_API_BASE: &str = "https://api.openai.com/v1";

// OpenAI Responses rejects smaller output budgets.
const OPENAI_RESPONSES_MIN_OUTPUT_TOKENS: u32 = 16;
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(3);

/// OpenAI Responses API provider.
pub struct OpenAiResponses {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl OpenAiResponses {
    /// Creates a Responses adapter using the official OpenAI base URL.
    #[must_use]
    pub fn new(auth: Auth) -> Self {
        Self {
            auth,
            base_url: OPENAI_API_BASE.to_string(),
            default_model: String::new(),
            headers: Vec::new(),
            cache_hints: ProviderCacheHintPolicy::openai_responses(),
            thinking: false,
            thinking_level_map: None,
            body_params: serde_json::Map::new(),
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

    fn context_window(&self, _model: &str) -> u64 {
        0
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: self.thinking,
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
        let body = build_body(
            &request,
            &model,
            self.thinking,
            self.thinking_level_map.as_ref(),
            &self.body_params,
        );
        let url = format!("{}/responses", self.base_url.trim_end_matches('/'));

        let (tx, rx) = mpsc::channel(256);
        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        if let Some(auth_header) = openai_auth_header(&self.auth) {
            req_builder = req_builder.header("authorization", auth_header);
        }
        req_builder = apply_responses_session_headers(req_builder, &request);

        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }
        let req = req_builder.json(&body).build().map_err(CerseiError::Http)?;

        spawn(self.client.clone(), req, tx, OpenAiResponsesParseOptions);
        Ok(CompletionStream::new(rx))
    }
}

fn apply_responses_session_headers(
    mut req_builder: reqwest::RequestBuilder,
    request: &CompletionRequest,
) -> reqwest::RequestBuilder {
    if let Some(session_id) = request
        .options
        .cache_hints
        .provider_session_id
        .as_deref()
        .filter(|session_id| !session_id.trim().is_empty())
    {
        req_builder = req_builder
            .header("session_id", session_id)
            .header("x-client-request-id", session_id);
    }
    req_builder
}

/// Builder for [`OpenAiResponses`].
#[derive(Default)]
pub struct OpenAiResponsesBuilder {
    auth: Option<Auth>,
    base_url: Option<String>,
    model: Option<String>,
    headers: Vec<HeaderSpec>,
    cache_hints: Option<ProviderCacheHintPolicy>,
    thinking: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    body_params: serde_json::Map<String, serde_json::Value>,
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

    /// Sets the resolved model thinking capability.
    #[must_use]
    pub fn thinking(mut self, thinking: bool) -> Self {
        self.thinking = thinking;
        self
    }

    /// Sets the provider-specific thinking effort map.
    #[must_use]
    pub fn thinking_level_map(mut self, map: Option<ThinkingLevelMap>) -> Self {
        self.thinking_level_map = map;
        self
    }

    /// Sets static request body parameters.
    #[must_use]
    pub fn body_params(mut self, params: serde_json::Map<String, serde_json::Value>) -> Self {
        self.body_params = params;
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
            default_model: self.model.unwrap_or_default(),
            headers: self.headers,
            cache_hints: self
                .cache_hints
                .unwrap_or_else(ProviderCacheHintPolicy::openai_responses),
            thinking: self.thinking,
            thinking_level_map: self.thinking_level_map,
            body_params: self.body_params,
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

pub(crate) fn build_body(
    request: &CompletionRequest,
    model: &str,
    thinking: bool,
    thinking_level_map: Option<&ThinkingLevelMap>,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let input = crate::openai_responses_request::input_items(
        request,
        model,
        crate::openai_responses_request::ResponsesConversion {
            include_system_prompt: true,
            developer_role: thinking,
        },
    );

    let mut body = serde_json::json!({
        "model": model,
        "input": input,
        "max_output_tokens": request.max_tokens.max(OPENAI_RESPONSES_MIN_OUTPUT_TOKENS),
        "stream": true,
        "store": false,
    });

    if let Some(temp) = request.temperature {
        body["temperature"] = serde_json::json!(temp);
    }

    if let Some(service_tier) = request.options.openai.service_tier {
        body["service_tier"] = serde_json::json!(service_tier.as_str());
    }

    if let Some(effort) = reasoning_effort(request, model, thinking_level_map) {
        body["reasoning"] = serde_json::json!({
            "effort": effort,
            "summary": request
                .options
                .openai
                .reasoning_summary
                .unwrap_or(OpenAiReasoningSummary::Auto)
                .as_str(),
        });
        body["include"] = serde_json::json!(["reasoning.encrypted_content"]);
    }

    let cache_family = request
        .options
        .cache_hints
        .cache_family
        .as_deref()
        .filter(|family| !family.trim().is_empty());

    if let Some(cache_family) = cache_family {
        body["prompt_cache_key"] = serde_json::json!(cache_family);
    }

    if !request.tools.is_empty() {
        body["tools"] = serde_json::Value::Array(
            crate::openai_responses_request::tool_definitions(&request.tools, Some(false)),
        );
    }

    apply_body_params(&mut body, body_params, RESPONSES_RESERVED_BODY_PARAMS);
    body
}

const RESPONSES_RESERVED_BODY_PARAMS: &[&str] = &[
    "model",
    "input",
    "max_output_tokens",
    "stream",
    "store",
    "tools",
];

fn reasoning_effort(
    request: &CompletionRequest,
    _model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
) -> Option<String> {
    let effort = request.options.reasoning_effort.or_else(|| {
        request
            .options
            .thinking_budget
            .map(ReasoningEffort::from_budget_tokens)
    })?;
    thinking_level_map?.map(effort)
}

fn spawn(
    client: reqwest::Client,
    req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
    options: OpenAiResponsesParseOptions,
) {
    tokio::spawn(async move {
        match client.execute(req).await {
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
                parse_response_with_idle_timeout(response, tx, STREAM_IDLE_TIMEOUT, options).await;
            }
            Err(error) => crate::provider_http::send_network_error(&tx, error).await,
        }
    });
}

async fn parse_response_with_idle_timeout(
    response: reqwest::Response,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
    options: OpenAiResponsesParseOptions,
) {
    parse_byte_stream_with_options(response.bytes_stream(), tx, idle_timeout, options).await;
}

pub(crate) async fn parse_json_stream_event(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
) -> bool {
    handle_event(tx, json, state).await
}

#[cfg(test)]
pub(crate) async fn parse_byte_stream_with_idle_timeout<S, B, E>(
    stream: S,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
) where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    parse_byte_stream_with_options(stream, tx, idle_timeout, OpenAiResponsesParseOptions).await;
}

pub(crate) async fn parse_byte_stream_with_options<S, B, E>(
    stream: S,
    tx: mpsc::Sender<StreamEvent>,
    idle_timeout: Duration,
    options: OpenAiResponsesParseOptions,
) where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut lines = SseByteStream::new(stream, idle_timeout, "OpenAI Responses");
    let mut state = OpenAiResponsesStreamState::with_parse_options(options);

    loop {
        let data = match lines.next_data_line(&tx).await {
            SseRead::Item(data) => data,
            SseRead::End => {
                send_missing_terminal_error(&tx).await;
                return;
            }
            SseRead::Failed => return,
        };

        if data == "[DONE]" {
            send_missing_terminal_error(&tx).await;
            return;
        }
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data)
            && handle_event(&tx, &json, &mut state).await
        {
            return;
        }
    }
}

async fn send_missing_terminal_error(tx: &mpsc::Sender<StreamEvent>) {
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(
            "OpenAI Responses stream ended before a terminal response event",
            true,
        ),
    )
    .await;
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OpenAiResponsesParseOptions;

#[derive(Default)]
pub(crate) struct OpenAiResponsesStreamState {
    next_index: usize,
    slots: HashMap<String, ResponsesOutputSlot>,
    aliases: HashMap<String, String>,
    order: Vec<String>,
    active_text_key: Option<String>,
    active_thinking_key: Option<String>,
    active_tool_key: Option<String>,
    pub(crate) response_id: Option<String>,
    pub(crate) completed_items: Vec<serde_json::Value>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResponsesSlotKind {
    Text,
    Thinking,
    ToolCall,
}

struct ResponsesOutputSlot {
    block_index: usize,
    kind: ResponsesSlotKind,
    started: bool,
    stopped: bool,
    id: String,
    name: String,
    item_id: String,

    phase: Option<OpenAiResponsesPhase>,
    text: String,
    thinking_kind: Option<ThinkingKind>,
    thinking_part_text: String,
    pending_thinking_separator: bool,
    args: String,
}

impl OpenAiResponsesStreamState {
    pub(crate) fn with_parse_options(_options: OpenAiResponsesParseOptions) -> Self {
        Self::default()
    }

    fn next_block_index(&mut self) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    fn slot_key(&self, keys: &[String]) -> Option<String> {
        keys.iter().find_map(|key| {
            self.aliases
                .get(key)
                .cloned()
                .or_else(|| self.slots.contains_key(key).then(|| key.clone()))
        })
    }

    fn ensure_slot(&mut self, kind: ResponsesSlotKind, keys: &[String]) -> String {
        if let Some(key) = self.slot_key(keys) {
            self.add_aliases(&key, keys);
            self.set_active_key(kind, &key);
            return key;
        }

        let key = keys
            .first()
            .cloned()
            .unwrap_or_else(|| fallback_slot_key(kind));
        let block_index = self.next_block_index();
        self.slots.insert(
            key.clone(),
            ResponsesOutputSlot {
                block_index,
                kind,
                started: false,
                stopped: false,
                id: String::new(),
                name: String::new(),
                item_id: String::new(),

                phase: None,
                text: String::new(),
                thinking_kind: None,
                thinking_part_text: String::new(),
                pending_thinking_separator: false,
                args: String::new(),
            },
        );
        self.order.push(key.clone());
        self.add_aliases(&key, keys);
        self.set_active_key(kind, &key);
        key
    }

    fn add_aliases(&mut self, key: &str, aliases: &[String]) {
        for alias in aliases {
            self.aliases.insert(alias.clone(), key.to_string());
        }
    }

    fn active_key(&self, kind: ResponsesSlotKind) -> Option<String> {
        match kind {
            ResponsesSlotKind::Text => self.active_text_key.clone(),
            ResponsesSlotKind::Thinking => self.active_thinking_key.clone(),
            ResponsesSlotKind::ToolCall => self.active_tool_key.clone(),
        }
    }

    fn set_active_key(&mut self, kind: ResponsesSlotKind, key: &str) {
        let active_key = Some(key.to_string());
        match kind {
            ResponsesSlotKind::Text => self.active_text_key = active_key,
            ResponsesSlotKind::Thinking => self.active_thinking_key = active_key,
            ResponsesSlotKind::ToolCall => self.active_tool_key = active_key,
        }
    }

    fn slot_mut(&mut self, key: &str) -> &mut ResponsesOutputSlot {
        self.slots
            .get_mut(key)
            .expect("response output slot should exist after insertion")
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Responses streaming is a flat SSE event contract; one match keeps the event mapping auditable."
)]
async fn handle_event(
    tx: &mpsc::Sender<StreamEvent>,
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
) -> bool {
    match json["type"].as_str().unwrap_or_default() {
        "response.created" => {
            let response = &json["response"];
            state.response_id = response["id"].as_str().map(str::to_string);
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: response["id"].as_str().unwrap_or_default().to_string(),
                    model: response["model"].as_str().unwrap_or_default().to_string(),
                })
                .await;
            false
        }
        "response.output_text.delta" | "response.refusal.delta" => {
            if let Some(delta) = non_empty_str(&json["delta"]) {
                send_text_delta(tx, state, json, delta).await;
            }
            false
        }
        "response.output_text.done" | "response.refusal.done" => {
            if let Some(text) = final_text_from_event(json) {
                send_text_done(tx, state, json, text).await;
            }
            false
        }
        "response.reasoning_text.delta" => {
            if let Some(delta) = non_empty_str(&json["delta"]) {
                send_thinking_delta(tx, state, json, delta, ThinkingKind::Hidden).await;
            }
            false
        }
        "response.reasoning_summary_text.delta" => {
            if let Some(delta) = non_empty_str(&json["delta"]) {
                send_thinking_delta(tx, state, json, delta, ThinkingKind::Summary).await;
            }
            false
        }
        "response.reasoning_text.done" => {
            if let Some(text) = final_text_from_event(json) {
                send_thinking_done(tx, state, json, text, ThinkingKind::Hidden).await;
            }
            false
        }
        "response.reasoning_summary_text.done" => {
            if let Some(text) = final_text_from_event(json) {
                send_summary_text_done(tx, state, json, text).await;
            }
            false
        }
        "response.reasoning_summary_part.added" => {
            let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
            let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
            start_slot(tx, state, &key).await;
            false
        }
        "response.reasoning_summary_part.done" => {
            send_summary_part_done(tx, state, json).await;
            false
        }
        "response.output_item.added" | "response.output_item.done" => {
            handle_output_item(tx, state, json).await;
            false
        }
        "response.function_call_arguments.delta" => {
            let keys = event_slot_keys(state, ResponsesSlotKind::ToolCall, json);
            let key = state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
            if let Some(delta) = json["delta"].as_str() {
                state.slot_mut(&key).args.push_str(delta);
            }
            false
        }
        "response.function_call_arguments.done" => {
            let keys = event_slot_keys(state, ResponsesSlotKind::ToolCall, json);
            let key = state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
            if let Some(arguments) = json["arguments"].as_str() {
                state.slot_mut(&key).args = arguments.to_string();
            }
            false
        }
        "response.completed" | "response.done" => {
            if let Some(id) = json["response"]["id"].as_str() {
                state.response_id = Some(id.to_string());
            }
            send_usage(tx, &json["response"]).await;
            let stop = if state
                .slots
                .values()
                .any(|slot| slot.kind == ResponsesSlotKind::ToolCall && !slot.name.is_empty())
            {
                StopReason::ToolUse
            } else {
                StopReason::EndTurn
            };
            finish_stream(tx, state, stop).await;
            true
        }
        "response.incomplete" => {
            if let Some(id) = json["response"]["id"].as_str() {
                state.response_id = Some(id.to_string());
            }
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
            crate::provider_http::send_stream_error(
                tx,
                crate::provider_http::stream_failure(message, false),
            )
            .await;
            true
        }
        _ => false,
    }
}

async fn send_text_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    text: &str,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Text, json);
    let key = state.ensure_slot(ResponsesSlotKind::Text, &keys);
    start_slot(tx, state, &key).await;
    let index = {
        let slot = state.slot_mut(&key);
        slot.text.push_str(text);
        slot.block_index
    };
    let _ = tx
        .send(StreamEvent::TextDelta {
            index,
            text: text.to_string(),
        })
        .await;
}

async fn send_text_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    text: &str,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Text, json);
    let key = state.ensure_slot(ResponsesSlotKind::Text, &keys);
    start_slot(tx, state, &key).await;
    send_final_text_delta(tx, state, &key, text).await;
}

async fn send_thinking_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    thinking: &str,
    kind: ThinkingKind,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    let Some(delta) = append_thinking_delta(state.slot_mut(&key), thinking, kind) else {
        return;
    };
    let index = state.slot_mut(&key).block_index;
    let _ = tx
        .send(StreamEvent::ThinkingDelta {
            index,
            thinking: delta,
            kind,
        })
        .await;
}

async fn send_thinking_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    thinking: &str,
    kind: ThinkingKind,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    send_final_thinking_delta(tx, state, &key, thinking, kind).await;
}

async fn send_summary_text_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    text: &str,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    send_summary_delta(tx, state, &key, finish_summary_text, text).await;
}

async fn send_summary_part_done(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);
    start_slot(tx, state, &key).await;
    if let Some(text) = non_empty_str(&json["part"]["text"]) {
        send_summary_delta(tx, state, &key, finish_summary_part, text).await;
    } else {
        mark_summary_part_finished(state.slot_mut(&key));
    }
}
async fn send_summary_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
    finish: fn(&mut ResponsesOutputSlot, &str) -> Option<String>,
    text: &str,
) {
    let Some(delta) = finish(state.slot_mut(key), text) else {
        return;
    };
    let index = state.slot_mut(key).block_index;
    let _ = tx
        .send(StreamEvent::ThinkingDelta {
            index,
            thinking: delta,
            kind: ThinkingKind::Summary,
        })
        .await;
}

async fn handle_output_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
) {
    let item = &json["item"];
    if json["type"].as_str() == Some("response.output_item.done")
        && item["type"].as_str() != Some("function_call_output")
    {
        state.completed_items.push(item.clone());
    }
    match item["type"].as_str() {
        Some("message") => handle_message_item(tx, state, json, item).await,
        Some("reasoning") => handle_reasoning_item(tx, state, json, item).await,
        Some("function_call") => handle_tool_call_item(tx, state, json, item).await,
        _ => {}
    }
}

async fn handle_message_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    item: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Text, json);
    let key = state.ensure_slot(ResponsesSlotKind::Text, &keys);

    merge_item_metadata(state.slot_mut(&key), item);
    start_slot(tx, state, &key).await;
    if json["type"].as_str() == Some("response.output_item.done") {
        let final_text = message_item_text(item);
        send_final_text_delta(tx, state, &key, &final_text).await;
        finish_slot(tx, state, &key).await;
    }
}

async fn handle_reasoning_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    item: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::Thinking, json);
    let key = state.ensure_slot(ResponsesSlotKind::Thinking, &keys);

    merge_item_metadata(state.slot_mut(&key), item);
    start_slot(tx, state, &key).await;
    if json["type"].as_str() == Some("response.output_item.done") {
        let (final_text, kind) = reasoning_item_text(item);
        send_final_thinking_delta(tx, state, &key, &final_text, kind).await;
        let index = state.slot_mut(&key).block_index;
        let _ = tx
            .send(StreamEvent::ThinkingSignatureDelta {
                index,
                signature: item.to_string(),
            })
            .await;
        finish_slot(tx, state, &key).await;
    }
}

async fn handle_tool_call_item(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    json: &serde_json::Value,
    item: &serde_json::Value,
) {
    let keys = event_slot_keys(state, ResponsesSlotKind::ToolCall, json);
    let key = state.ensure_slot(ResponsesSlotKind::ToolCall, &keys);
    {
        let call = state.slot_mut(&key);
        merge_tool_call_item(call, item);
    }
    if json["type"].as_str() == Some("response.output_item.done") {
        finish_slot(tx, state, &key).await;
    } else if state.slot_mut(&key).name.is_empty() {
        // Wait until the final item carries the function name.
    } else {
        start_slot(tx, state, &key).await;
    }
}

fn merge_item_metadata(slot: &mut ResponsesOutputSlot, item: &serde_json::Value) {
    if let Some(item_id) = non_empty_str(&item["id"]) {
        slot.item_id = item_id.to_string();
    }
    slot.phase = match item["phase"].as_str() {
        Some("commentary") => Some(OpenAiResponsesPhase::Commentary),
        Some("final_answer") => Some(OpenAiResponsesPhase::FinalAnswer),
        _ => slot.phase,
    };
}

fn merge_tool_call_item(call: &mut ResponsesOutputSlot, item: &serde_json::Value) {
    merge_item_metadata(call, item);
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

async fn start_slot(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
) {
    let Some(slot) = state.slots.get_mut(key) else {
        return;
    };
    if slot.started {
        return;
    }
    let provider_data = responses_provider_metadata(&slot.item_id, slot.phase);
    let (block_type, id, name) = match slot.kind {
        ResponsesSlotKind::Text => ("text", None, None),
        ResponsesSlotKind::Thinking => ("thinking", None, None),
        ResponsesSlotKind::ToolCall => ("tool_use", Some(slot.id.clone()), Some(slot.name.clone())),
    };
    slot.started = true;
    let _ = tx
        .send(StreamEvent::ContentBlockStart {
            index: slot.block_index,
            block_type: block_type.into(),
            id,
            name,
            provider_data,
        })
        .await;
}

async fn finish_slot(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
) {
    if state
        .slots
        .get(key)
        .is_some_and(|slot| slot.kind == ResponsesSlotKind::ToolCall && slot.name.is_empty())
    {
        return;
    }
    start_slot(tx, state, key).await;
    let Some(slot) = state.slots.get_mut(key) else {
        return;
    };
    if slot.stopped {
        return;
    }
    if slot.kind == ResponsesSlotKind::ToolCall && !slot.args.is_empty() {
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index: slot.block_index,
                partial_json: slot.args.clone(),
            })
            .await;
    }
    slot.stopped = true;
    let _ = tx
        .send(StreamEvent::ContentBlockStop {
            index: slot.block_index,
        })
        .await;
}

fn event_slot_keys(
    state: &OpenAiResponsesStreamState,
    kind: ResponsesSlotKind,
    json: &serde_json::Value,
) -> Vec<String> {
    let mut keys = explicit_event_slot_keys(json);
    if keys.is_empty() {
        keys.push(
            state
                .active_key(kind)
                .unwrap_or_else(|| fallback_slot_key(kind)),
        );
    }
    keys
}

fn explicit_event_slot_keys(json: &serde_json::Value) -> Vec<String> {
    let mut keys = Vec::new();
    if let Some(output_index) = json["output_index"].as_u64() {
        keys.push(format!("output:{output_index}"));
    }
    if let Some(item_id) = non_empty_str(&json["item_id"]) {
        keys.push(format!("item:{item_id}"));
    }
    if let Some(id) = non_empty_str(&json["id"]) {
        keys.push(format!("item:{id}"));
    }
    if let Some(id) = non_empty_str(&json["item"]["id"]) {
        keys.push(format!("item:{id}"));
    }
    keys
}

fn fallback_slot_key(kind: ResponsesSlotKind) -> String {
    match kind {
        ResponsesSlotKind::Text => "fallback:text".to_string(),
        ResponsesSlotKind::Thinking => "fallback:thinking".to_string(),
        ResponsesSlotKind::ToolCall => "fallback:tool".to_string(),
    }
}

fn final_text_delta(slot: &mut ResponsesOutputSlot, final_text: &str) -> Option<String> {
    if slot.stopped || final_text.is_empty() || slot.text == final_text {
        return None;
    }
    let delta = final_text
        .strip_prefix(&slot.text)
        .unwrap_or(final_text)
        .to_string();
    slot.text = final_text.to_string();
    (!delta.is_empty()).then_some(delta)
}

fn append_thinking_delta(
    slot: &mut ResponsesOutputSlot,
    thinking: &str,
    kind: ThinkingKind,
) -> Option<String> {
    if slot.stopped || thinking.is_empty() {
        return None;
    }
    match slot.thinking_kind {
        Some(ThinkingKind::Summary) if kind == ThinkingKind::Hidden => None,
        Some(ThinkingKind::Hidden) if kind == ThinkingKind::Summary => {
            slot.text = thinking.to_string();
            slot.thinking_kind = Some(kind);
            slot.thinking_part_text.clear();
            slot.thinking_part_text.push_str(thinking);
            slot.pending_thinking_separator = false;
            Some(thinking.to_string())
        }
        _ => {
            let delta = thinking_delta_with_pending_separator(slot, thinking, kind);
            slot.text.push_str(&delta);
            slot.thinking_kind.get_or_insert(kind);
            Some(delta)
        }
    }
}

fn thinking_delta_with_pending_separator(
    slot: &mut ResponsesOutputSlot,
    thinking: &str,
    kind: ThinkingKind,
) -> String {
    if kind != ThinkingKind::Summary {
        return thinking.to_string();
    }

    let mut delta = String::new();
    if slot.pending_thinking_separator && !slot.text.is_empty() {
        delta.push_str("\n\n");
    }
    delta.push_str(thinking);
    slot.pending_thinking_separator = false;
    slot.thinking_part_text.push_str(thinking);
    delta
}

fn finish_summary_text(slot: &mut ResponsesOutputSlot, text: &str) -> Option<String> {
    if slot.stopped {
        return None;
    }
    let delta = summary_part_text_delta(slot, text);
    slot.thinking_kind = Some(ThinkingKind::Summary);
    slot.thinking_part_text.clear();
    slot.thinking_part_text.push_str(text);
    slot.pending_thinking_separator = false;
    if !delta.is_empty() {
        slot.text.push_str(&delta);
    }
    (!delta.is_empty()).then_some(delta)
}

fn finish_summary_part(slot: &mut ResponsesOutputSlot, part_text: &str) -> Option<String> {
    if slot.stopped {
        return None;
    }
    let delta = summary_part_text_delta(slot, part_text);
    slot.thinking_kind = Some(ThinkingKind::Summary);
    slot.thinking_part_text.clear();
    slot.pending_thinking_separator = false;
    if !delta.is_empty() {
        slot.text.push_str(&delta);
    }
    mark_summary_part_finished(slot);
    (!delta.is_empty()).then_some(delta)
}

fn summary_part_text_delta(slot: &ResponsesOutputSlot, part_text: &str) -> String {
    let suffix = part_text
        .strip_prefix(&slot.thinking_part_text)
        .unwrap_or(part_text);
    let mut delta = String::new();
    if slot.pending_thinking_separator && !slot.text.is_empty() {
        delta.push_str("\n\n");
    }
    delta.push_str(suffix);
    delta
}

fn mark_summary_part_finished(slot: &mut ResponsesOutputSlot) {
    if slot.kind == ResponsesSlotKind::Thinking
        && slot.thinking_kind == Some(ThinkingKind::Summary)
        && !slot.text.is_empty()
    {
        slot.pending_thinking_separator = true;
    }
    slot.thinking_part_text.clear();
}

fn final_thinking_delta(
    slot: &mut ResponsesOutputSlot,
    final_text: &str,
    kind: ThinkingKind,
) -> Option<String> {
    if slot.stopped || final_text.is_empty() {
        return None;
    }
    match slot.thinking_kind {
        Some(ThinkingKind::Summary) if kind == ThinkingKind::Hidden => None,
        Some(ThinkingKind::Hidden) if kind == ThinkingKind::Summary => {
            slot.thinking_kind = Some(kind);
            slot.thinking_part_text.clear();
            slot.pending_thinking_separator = false;
            if slot.text == final_text {
                return None;
            }
            slot.text = final_text.to_string();
            Some(final_text.to_string())
        }
        _ => {
            if slot.text == final_text {
                slot.thinking_kind.get_or_insert(kind);
                slot.thinking_part_text.clear();
                slot.pending_thinking_separator = false;
                return None;
            }
            let delta = final_text
                .strip_prefix(&slot.text)
                .unwrap_or(final_text)
                .to_string();
            slot.text = final_text.to_string();
            slot.thinking_kind.get_or_insert(kind);
            slot.thinking_part_text.clear();
            slot.pending_thinking_separator = false;
            (!delta.is_empty()).then_some(delta)
        }
    }
}

async fn send_final_text_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
    final_text: &str,
) {
    if let Some(delta) = final_text_delta(state.slot_mut(key), final_text) {
        let index = state.slot_mut(key).block_index;
        let _ = tx.send(StreamEvent::TextDelta { index, text: delta }).await;
    }
}

async fn send_final_thinking_delta(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    key: &str,
    final_text: &str,
    kind: ThinkingKind,
) {
    if let Some(delta) = final_thinking_delta(state.slot_mut(key), final_text, kind) {
        let index = state.slot_mut(key).block_index;
        let _ = tx
            .send(StreamEvent::ThinkingDelta {
                index,
                thinking: delta,
                kind,
            })
            .await;
    }
}

fn final_text_from_event(json: &serde_json::Value) -> Option<&str> {
    non_empty_str(&json["text"]).or_else(|| non_empty_str(&json["refusal"]))
}

fn message_item_text(item: &serde_json::Value) -> String {
    item["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|content| {
            content["text"]
                .as_str()
                .or_else(|| content["refusal"].as_str())
        })
        .collect()
}

fn reasoning_item_text(item: &serde_json::Value) -> (String, ThinkingKind) {
    let summary = text_array_field(item, "summary");
    if summary.is_empty() {
        (text_array_field(item, "content"), ThinkingKind::Hidden)
    } else {
        (summary, ThinkingKind::Summary)
    }
}

fn text_array_field(item: &serde_json::Value, field: &str) -> String {
    item[field]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn responses_provider_metadata(
    item_id: &str,
    phase: Option<OpenAiResponsesPhase>,
) -> serde_json::Value {
    if item_id.is_empty() {
        return serde_json::Value::Null;
    }
    serde_json::to_value(ProviderMetadata::openai_responses(item_id, phase))
        .expect("provider metadata serialization should be infallible")
}

async fn send_usage(tx: &mpsc::Sender<StreamEvent>, response: &serde_json::Value) {
    let usage = &response["usage"];
    if !usage.is_object() {
        return;
    }
    let prompt_tokens = usage["input_tokens"].as_u64().unwrap_or(0);
    let cache_read_tokens = response_cache_read_tokens(usage);
    let input_tokens = prompt_tokens.saturating_sub(cache_read_tokens);
    let output_tokens = usage["output_tokens"].as_u64().unwrap_or(0);
    let total_tokens = usage["total_tokens"]
        .as_u64()
        .unwrap_or(prompt_tokens + output_tokens);
    let reasoning_tokens = usage["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .unwrap_or(0);
    let provider_usage = responses_provider_usage(usage, cache_read_tokens);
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

fn responses_provider_usage(
    usage: &serde_json::Value,
    cache_read_tokens: u64,
) -> serde_json::Value {
    let mut provider_usage = serde_json::Map::new();
    if let Some(prompt_tokens) = positive_usage_token(usage.get("input_tokens")) {
        provider_usage.insert("cache_prompt_tokens".to_string(), prompt_tokens.into());
    }
    if cache_read_tokens > 0 {
        provider_usage.insert("cache_read_tokens".to_string(), cache_read_tokens.into());
    }
    provider_usage.insert("openai".to_string(), usage.clone());
    serde_json::Value::Object(provider_usage)
}

fn response_cache_read_tokens(usage: &serde_json::Value) -> u64 {
    positive_usage_token(
        usage
            .get("input_tokens_details")
            .and_then(|details| details.get("cached_tokens")),
    )
    .unwrap_or(0)
}

fn positive_usage_token(value: Option<&serde_json::Value>) -> Option<u64> {
    value
        .and_then(serde_json::Value::as_u64)
        .filter(|tokens| *tokens > 0)
}

async fn finish_stream(
    tx: &mpsc::Sender<StreamEvent>,
    state: &mut OpenAiResponsesStreamState,
    stop_reason: StopReason,
) {
    let mut keys = state.order.clone();
    keys.sort_by_key(|key| {
        state
            .slots
            .get(key)
            .map_or(usize::MAX, |slot| slot.block_index)
    });
    for key in keys {
        finish_slot(tx, state, &key).await;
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
    use cersei_types::ImageSource;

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

    fn event_stream(
        events: Vec<serde_json::Value>,
    ) -> impl futures::Stream<Item = std::result::Result<Vec<u8>, String>> {
        let mut body = String::new();
        for event in events {
            body.push_str("data: ");
            body.push_str(&event.to_string());
            body.push('\n');
        }
        futures::stream::iter([Ok(body.into_bytes())])
    }

    #[test]
    fn builds_responses_request_body() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.system = Some("You are terse.".to_string());
        request.messages.push(Message::user("Hello"));
        request.max_tokens = 2048;
        request.temperature = Some(0.2);
        request.options.thinking_budget = Some(32_768);
        request.options.openai.reasoning_summary = Some(OpenAiReasoningSummary::Concise);
        request.options.openai.service_tier = Some(OpenAiServiceTier::Flex);
        request.tools.push(ToolDefinition {
            name: "Search-Files.v2".to_string(),
            description: "Search files".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        });
        let map = ThinkingLevelMap::canonical();

        let body = build_body(
            &request,
            "gpt-5.4",
            true,
            Some(&map),
            &serde_json::Map::new(),
        );

        assert_eq!(body["model"], "gpt-5.4");
        assert_eq!(body["max_output_tokens"], 2048);
        assert_eq!(body["stream"], true);
        assert_eq!(body["store"], false);
        assert!((body["temperature"].as_f64().unwrap_or_default() - 0.2).abs() < 0.000_001);
        assert_eq!(body["reasoning"]["effort"], "xhigh");
        assert_eq!(body["reasoning"]["summary"], "concise");
        assert_eq!(body["service_tier"], "flex");
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
        assert_eq!(body["input"][0]["role"], "developer");
        assert_eq!(body["input"][1]["content"][0]["text"], "Hello");
        assert_eq!(
            ProviderToolNameMapper::to_original_name(body["tools"][0]["name"].as_str().unwrap()),
            "Search-Files.v2"
        );

        assert_eq!(
            body["tools"][0].get("strict"),
            Some(&serde_json::Value::Bool(false))
        );
    }

    #[test]
    fn catalog_thinking_capability_selects_the_responses_instruction_role() {
        let mut request = CompletionRequest::new("catalog-thinking");
        request.system = Some("Follow the instructions.".to_string());

        let mut thinking_catalog_model = crate::registry::ModelSpec::new("catalog-thinking");
        thinking_catalog_model.capabilities.thinking = true;
        let non_thinking_catalog_model = crate::registry::ModelSpec::new("catalog-nonthinking");

        let thinking_model = build_body(
            &request,
            &thinking_catalog_model.id,
            thinking_catalog_model.capabilities.thinking,
            thinking_catalog_model.thinking_level_map.as_ref(),
            &serde_json::Map::new(),
        );
        let non_thinking_model = build_body(
            &request,
            &non_thinking_catalog_model.id,
            non_thinking_catalog_model.capabilities.thinking,
            Some(&ThinkingLevelMap::canonical()),
            &serde_json::Map::new(),
        );

        assert_eq!(thinking_model["input"][0]["role"], "developer");
        assert_eq!(non_thinking_model["input"][0]["role"], "system");
    }

    #[test]
    fn responses_user_image_blocks_are_sent_as_input_images() {
        let mut request = CompletionRequest::new("gpt-4o");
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

                    detail: Some(cersei_types::ImageDetail::High),
                },
            },
        ]));

        let body = build_body(&request, "gpt-4o", false, None, &serde_json::Map::new());

        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["input"][0]["content"][0]["text"], "look [Image #1]");
        assert_eq!(body["input"][0]["content"][1]["type"], "input_image");
        assert_eq!(
            body["input"][0]["content"][1]["image_url"],
            "data:image/png;base64,abc123"
        );

        assert_eq!(body["input"][0]["content"][1]["detail"], "high");
    }

    #[test]
    fn explicit_thinking_map_can_override_xhigh() {
        let mut request = CompletionRequest::new("openrouter/openai/gpt-5.4");
        request.options.thinking_budget = Some(32_768);
        let map = ThinkingLevelMap::canonical();

        let body = build_body(
            &request,
            "openrouter/openai/gpt-5.4",
            true,
            Some(&map),
            &serde_json::Map::new(),
        );

        assert_eq!(body["reasoning"]["effort"], "xhigh");
    }

    #[test]
    fn responses_body_params_are_sent_without_overriding_core_fields() {
        let request = CompletionRequest::new("gpt-5.4");
        let mut params = serde_json::Map::new();
        params.insert("model".to_string(), serde_json::json!("wrong-model"));
        params.insert("service_tier".to_string(), serde_json::json!("flex"));
        params.insert(
            "metadata".to_string(),
            serde_json::json!({ "mode": "fast" }),
        );

        let body = build_body(&request, "gpt-5.4", false, None, &params);

        assert_eq!(body["model"], "gpt-5.4");
        assert_eq!(body["service_tier"], "flex");
        assert_eq!(body["metadata"]["mode"], "fast");
    }

    #[test]
    fn responses_request_includes_prompt_cache_key_hint() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.cache_hints.cache_family = Some("mimir:v1:abc123".to_string());

        let body = build_body(&request, "gpt-5.4", false, None, &serde_json::Map::new());

        assert_eq!(body["prompt_cache_key"], "mimir:v1:abc123");
    }

    #[test]
    fn responses_request_keeps_cache_identity_separate_from_session_affinity() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.cache_hints.cache_family = Some("mimir:v1:abc123".to_string());
        request.options.cache_hints.provider_session_id = Some("mimir-session".to_string());

        let body = build_body(&request, "gpt-5.4", false, None, &serde_json::Map::new());

        assert_eq!(body["prompt_cache_key"], "mimir:v1:abc123");
    }

    #[test]
    fn responses_session_only_cache_hints_do_not_emit_prompt_cache_key() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.cache_hints.provider_session_id = Some("mimir-session".to_string());

        let body = build_body(&request, "gpt-5.4", false, None, &serde_json::Map::new());

        assert!(body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn responses_request_includes_session_affinity_headers() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.options.cache_hints.provider_session_id = Some("mimir-session".to_string());

        let req = apply_responses_session_headers(
            reqwest::Client::new().post("https://api.openai.com/v1/responses"),
            &request,
        )
        .build()
        .expect("request should build");

        assert_eq!(req.headers()["session_id"], "mimir-session");
        assert_eq!(req.headers()["x-client-request-id"], "mimir-session");
    }

    #[test]
    fn responses_request_appends_request_local_context_to_input_tail() {
        let mut request = CompletionRequest::new("gpt-5.4");
        request.messages.push(Message::user("hello"));
        request.request_context = Some("<runtime_awareness>now</runtime_awareness>".to_string());

        let body = build_body(&request, "gpt-5.4", false, None, &serde_json::Map::new());

        assert_eq!(body["input"][0]["role"], "user");
        assert_eq!(body["input"][1]["role"], "system");
        assert!(
            body["input"][1]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("<runtime_awareness>now</runtime_awareness>")
        );
    }

    #[test]
    fn assistant_replay_preserves_responses_items_in_block_order() {
        let reasoning_item = serde_json::json!({
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{ "type": "summary_text", "text": "Need another lookup." }],
            "encrypted_content": "encrypted"
        });
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::assistant_blocks(vec![
            ContentBlock::ToolCall {
                id: "call-1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({ "file_path": "a.rs" }),
                provider_data: serde_json::Value::Null,
                provider_metadata: ProviderMetadata::openai_responses("fc_1", None),
            },
            ContentBlock::Thinking {
                thinking: "Need another lookup.".to_string(),
                signature: reasoning_item.to_string(),
                kind: ThinkingKind::Summary,

                provider_metadata: ProviderMetadata::openai_responses("rs_1", None),
            },
            ContentBlock::ToolCall {
                id: "call-2".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({ "file_path": "b.rs" }),
                provider_data: serde_json::Value::Null,
                provider_metadata: ProviderMetadata::openai_responses("fc_2", None),
            },
        ]));

        let body = build_body(&request, "gpt-5.5", false, None, &serde_json::Map::new());
        let input = body["input"].as_array().expect("input should be an array");

        assert_eq!(input[0]["type"], "function_call");
        assert_eq!(input[0]["call_id"], "call-1");
        assert_eq!(input[0]["id"], "fc_1");
        assert_eq!(input[1]["type"], "reasoning");
        assert_eq!(input[1]["id"], "rs_1");
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[2]["call_id"], "call-2");
        assert_eq!(input[2]["id"], "fc_2");
    }

    #[test]
    fn standard_responses_clamps_small_output_budget_to_sixteen() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.max_tokens = 1;

        let body = build_body(&request, "gpt-5.5", false, None, &serde_json::Map::new());

        assert_eq!(body["max_output_tokens"], 16);
    }

    #[test]
    fn cross_model_replay_omits_paired_function_call_item_id() {
        let message = Message::assistant_with_metadata(
            MessageContent::Blocks(vec![ContentBlock::ToolCall {
                id: "call_1".to_string(),
                name: "read_file".to_string(),
                arguments: serde_json::json!({"path": "a.rs"}),
                provider_data: serde_json::Value::Null,
                provider_metadata: ProviderMetadata::openai_responses("fc_1", None),
            }]),
            MessageMetadata {
                model: Some("gpt-5.4".to_string()),
                ..MessageMetadata::default()
            },
        );
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(message);

        let body = build_body(&request, "gpt-5.5", false, None, &serde_json::Map::new());

        assert_eq!(body["input"][0]["call_id"], "call_1");
        assert!(body["input"][0].get("id").is_none());
    }

    #[test]
    fn glm52_responses_reasoning_budget_uses_high_and_max_efforts() {
        let mut request = CompletionRequest::new("glm-5.2");
        request.options.thinking_budget = Some(8_192);
        let map = ThinkingLevelMap::from_effort_values(["high", "max"]);

        let body = build_body(
            &request,
            "glm-5.2",
            true,
            Some(&map),
            &serde_json::Map::new(),
        );
        assert_eq!(body["reasoning"]["effort"], "high");

        request.options.thinking_budget = Some(32_768);
        let body = build_body(
            &request,
            "glm-5.2",
            true,
            Some(&map),
            &serde_json::Map::new(),
        );
        assert_eq!(body["reasoning"]["effort"], "max");
    }

    #[tokio::test]
    async fn text_item_id_and_phase_survive_stream_accumulation() {
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp_1", "model": "gpt-5.5" }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "phase": "final_answer",
                    "content": []
                }
            }),
            serde_json::json!({
                "type": "response.output_text.delta",
                "output_index": 0,
                "delta": "Done."
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "phase": "final_answer",
                    "content": [{ "type": "output_text", "text": "Done." }]
                }
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": { "usage": {} }
            }),
        ];
        let (tx, rx) = mpsc::channel(16);

        parse_byte_stream_with_idle_timeout(event_stream(events), tx, Duration::from_secs(1)).await;
        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain blocks");
        };
        let ContentBlock::Text {
            provider_metadata, ..
        } = &blocks[0]
        else {
            panic!("response should contain text");
        };
        let metadata = provider_metadata
            .openai_responses
            .as_ref()
            .expect("Responses metadata should be retained");
        assert_eq!(metadata.item_id, "msg_1");
        assert_eq!(metadata.phase, Some(OpenAiResponsesPhase::FinalAnswer));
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
                            "cached_tokens": 8
                        },
                        "output_tokens_details": { "reasoning_tokens": 4 }
                    }
                }
            }),
        ];
        let stream = event_stream(events);
        let (tx, rx) = mpsc::channel(32);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking { thinking, kind, .. }
                if thinking == "Need a tool." && *kind == ThinkingKind::Hidden
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Text { text, .. } if text == "Checking."
        ));
        assert!(matches!(
            &blocks[2],
            ContentBlock::ToolCall { id, name, arguments, .. }
                if id == "call-1" && name == "lookup-weather.v2" && arguments["query"] == "weather"
        ));
        assert_eq!(response.usage.input_tokens, 2);
        assert_eq!(response.usage.output_tokens, 20);
        assert_eq!(response.usage.reasoning_tokens, 4);
        assert_eq!(response.usage.provider_usage["cache_prompt_tokens"], 10);
        assert_eq!(response.usage.cache_read_tokens(), 8);
        assert_eq!(response.usage.cache_write_tokens(), 0);
        assert_eq!(response.stop_reason, StopReason::ToolUse);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "This regression test keeps the Responses stream event order visible."
    )]
    #[tokio::test]
    async fn reasoning_between_tool_calls_preserves_group_break_order() {
        let provider_name = ProviderToolNameMapper::to_provider_name("read_file");
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp-1", "model": "gpt-5.5" }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call-1",
                    "name": provider_name,
                    "arguments": ""
                }
            }),
            serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "item_id": "fc_1",
                "delta": "{\"file_path\":\"a.rs\"}"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call-1",
                    "name": provider_name,
                    "arguments": "{\"file_path\":\"a.rs\"}"
                }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": []
                }
            }),
            serde_json::json!({
                "type": "response.reasoning_text.delta",
                "output_index": 1,
                "delta": "raw hidden chain"
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 1,
                "delta": "Need the second file."
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [
                        { "type": "summary_text", "text": "Need the second file." }
                    ],
                    "encrypted_content": "encrypted"
                }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": "fc_2",
                    "call_id": "call-2",
                    "name": provider_name,
                    "arguments": "{\"file_path\":\"b.rs\"}"
                }
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": "fc_2",
                    "call_id": "call-2",
                    "name": provider_name,
                    "arguments": "{\"file_path\":\"b.rs\"}"
                }
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": { "usage": { "input_tokens": 1, "output_tokens": 1 } }
            }),
        ];
        let stream = event_stream(events);
        let (tx, rx) = mpsc::channel(64);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };
        assert!(matches!(
            &blocks[0],
            ContentBlock::ToolCall {
                id,
                provider_metadata,
                ..
            } if id == "call-1"
                && provider_metadata
                    .openai_responses
                    .as_ref()
                    .is_some_and(|metadata| metadata.item_id == "fc_1")
        ));
        assert!(matches!(
            &blocks[1],
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
                ..
            }
                if thinking == "Need the second file."
                    && signature.contains("\"encrypted_content\":\"encrypted\"")
                    && *kind == ThinkingKind::Summary
        ));
        assert!(matches!(
            &blocks[2],
            ContentBlock::ToolCall {
                id,
                provider_metadata,
                ..
            } if id == "call-2"
                && provider_metadata
                    .openai_responses
                    .as_ref()
                    .is_some_and(|metadata| metadata.item_id == "fc_2")
        ));
    }

    #[tokio::test]
    async fn reasoning_summary_deltas_without_indexes_use_active_reasoning_item() {
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp-1", "model": "gpt-5.5" }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": []
                }
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.delta",
                "delta": "Thinking: Inspecting"
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.delta",
                "delta": " CLI modules"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [
                        {
                            "type": "summary_text",
                            "text": "Thinking: Inspecting CLI modules"
                        }
                    ],
                    "encrypted_content": "encrypted"
                }
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": { "usage": { "input_tokens": 1, "output_tokens": 1 } }
            }),
        ];
        let stream = event_stream(events);
        let (tx, rx) = mpsc::channel(64);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };
        assert_eq!(blocks.len(), 1);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
                ..
            } if thinking == "Thinking: Inspecting CLI modules"
                && signature.contains("\"encrypted_content\":\"encrypted\"")
                && *kind == ThinkingKind::Summary
        ));
    }

    #[tokio::test]
    async fn reasoning_summary_part_done_streams_separator_without_final_duplicate() {
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp-1", "model": "gpt-5.5" }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": []
                }
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "delta": "Thinking: Looking"
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.done",
                "output_index": 0,
                "text": "Thinking: Looking for memory file"
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_part.done",
                "output_index": 0,
                "part": {
                    "type": "summary_text",
                    "text": "Thinking: Looking for memory file"
                }
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_part.added",
                "output_index": 0,
                "part": { "type": "summary_text", "text": "" }
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "delta": "I need to avoid writing to a file."
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_text.done",
                "output_index": 0,
                "text": "I need to avoid writing to a file."
            }),
            serde_json::json!({
                "type": "response.reasoning_summary_part.done",
                "output_index": 0,
                "part": {
                    "type": "summary_text",
                    "text": "I need to avoid writing to a file."
                }
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [
                        {
                            "type": "summary_text",
                            "text": "Thinking: Looking for memory file"
                        },
                        {
                            "type": "summary_text",
                            "text": "I need to avoid writing to a file."
                        }
                    ],
                    "encrypted_content": "encrypted"
                }
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": { "usage": { "input_tokens": 1, "output_tokens": 1 } }
            }),
        ];
        let stream = event_stream(events);
        let (tx, rx) = mpsc::channel(64);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };
        assert_eq!(blocks.len(), 1);
        assert!(matches!(
            &blocks[0],
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
                ..
            } if thinking == "Thinking: Looking for memory file\n\nI need to avoid writing to a file."
                && signature.contains("\"encrypted_content\":\"encrypted\"")
                && *kind == ThinkingKind::Summary
        ));
    }

    #[tokio::test]
    async fn tool_call_waits_for_final_item_name() {
        let provider_name = ProviderToolNameMapper::to_provider_name("read_file");
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp-1", "model": "gpt-5.5" }
            }),
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call-1",
                    "arguments": ""
                }
            }),
            serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "item_id": "fc_1",
                "delta": "{\"file_path\":\"a.rs\"}"
            }),
            serde_json::json!({
                "type": "response.function_call_arguments.done",
                "output_index": 0,
                "item_id": "fc_1",
                "arguments": "{\"file_path\":\"a.rs\"}"
            }),
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call-1",
                    "name": provider_name,
                    "arguments": "{\"file_path\":\"a.rs\"}"
                }
            }),
            serde_json::json!({
                "type": "response.completed",
                "response": { "usage": { "input_tokens": 1, "output_tokens": 1 } }
            }),
        ];
        let stream = event_stream(events);
        let (tx, rx) = mpsc::channel(64);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        let response = collect_response(rx).await;
        let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
            panic!("response should contain content blocks");
        };
        assert_eq!(response.stop_reason, StopReason::ToolUse);
        assert!(matches!(
            &blocks[0],
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                provider_metadata,
                ..
            } if id == "call-1"
                && name == "read_file"
                && arguments["file_path"] == "a.rs"
                && provider_metadata
                    .openai_responses
                    .as_ref()
                    .is_some_and(|metadata| metadata.item_id == "fc_1")
        ));
    }

    #[test]
    fn responses_provider_usage_uses_documented_cached_tokens() {
        let usage = serde_json::json!({
            "input_tokens": 20,
            "output_tokens": 1,
            "input_tokens_details": {
                "cached_tokens": 5
            }
        });
        let provider_usage = responses_provider_usage(&usage, response_cache_read_tokens(&usage));

        assert_eq!(provider_usage["cache_prompt_tokens"], 20);
        assert_eq!(provider_usage["cache_read_tokens"], 5);
        assert!(provider_usage.get("cache_write_tokens").is_none());
        assert_eq!(provider_usage["openai"]["input_tokens"], 20);
    }

    #[tokio::test]
    async fn parses_provider_error() {
        let (tx, mut rx) = mpsc::channel(4);
        let mut state = OpenAiResponsesStreamState::default();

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
            Some(StreamEvent::Error { failure })
                if failure.message == "bad request" && !failure.is_retryable()
        ));
    }

    #[tokio::test]
    async fn response_done_finishes_like_completed() {
        let events = vec![
            serde_json::json!({
                "type": "response.created",
                "response": { "id": "resp_1", "model": "gpt-5.5" }
            }),
            serde_json::json!({
                "type": "response.done",
                "response": { "usage": { "input_tokens": 1, "output_tokens": 2 } }
            }),
        ];
        let stream = event_stream(events);
        let (tx, mut rx) = mpsc::channel(8);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::MessageStart { .. })
        ));
        assert!(
            matches!(rx.recv().await, Some(StreamEvent::MessageDelta { usage: Some(usage), .. }) if usage.input_tokens == 1 && usage.output_tokens == 2)
        );
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::EndTurn),
                ..
            })
        ));
        assert!(matches!(rx.recv().await, Some(StreamEvent::MessageStop)));
    }

    #[tokio::test]
    async fn stream_end_without_terminal_event_is_error() {
        let stream = event_stream(vec![serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp_1", "model": "gpt-5.5" }
        })]);
        let (tx, mut rx) = mpsc::channel(8);

        parse_byte_stream_with_idle_timeout(stream, tx, Duration::from_secs(1)).await;

        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::MessageStart { .. })
        ));
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::Error { failure })
                if failure.message == "OpenAI Responses stream ended before a terminal response event"
                    && failure.is_retryable()
        ));
    }
}
