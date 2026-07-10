//! ChatGPT Responses adapter.

use crate::body_params::apply_body_params;
use crate::openai_responses::{
    OpenAiResponsesParseOptions, OpenAiResponsesStreamState, parse_byte_stream_with_options,
    parse_json_stream_event,
};
use crate::registry::{HeaderSpec, ReasoningEffort, ThinkingLevelMap};
use crate::tool_args::tool_arguments_json;
use crate::tool_names::ProviderToolNameMapper;
use futures::{SinkExt, StreamExt};

use crate::*;
use cersei_types::*;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{Mutex, mpsc};

use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async_tls_with_config,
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
// Use a low zstd level to reduce upload size on the SSE endpoint.
const REQUEST_COMPRESSION_ZSTD_LEVEL: i32 = 3;

// Limit WebSocket connection time before falling back to SSE.
const WEBSOCKET_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
// Keep reusable ChatGPT WebSockets short-lived so stale session sockets do not linger.
const SESSION_WEBSOCKET_CACHE_TTL: Duration = Duration::from_mins(5);
// Limit connection age before forcing a fresh WebSocket.
const SESSION_WEBSOCKET_MAX_AGE: Duration = Duration::from_mins(55);

const WEBSOCKET_BETA_HEADER: &str = "responses_websockets=2026-02-06";

#[derive(Debug, Clone)]
struct ChatGptWebSocketContinuation {
    request_body: serde_json::Value,
    response_id: String,
    response_items: Vec<serde_json::Value>,
}

type ChatGptWebSocket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

struct ChatGptWebSocketSession {
    socket: ChatGptWebSocket,
    continuation: Option<ChatGptWebSocketContinuation>,
    created_at: Instant,
    last_used: Instant,
}

impl ChatGptWebSocketSession {
    fn is_expired(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.last_used) > SESSION_WEBSOCKET_CACHE_TTL
            || now.saturating_duration_since(self.created_at) > SESSION_WEBSOCKET_MAX_AGE
    }
}

struct ChatGptWebSocketRun {
    client: reqwest::Client,
    ws_url: String,
    ws_headers: Vec<(String, String)>,
    websocket_body: serde_json::Value,
    full_body: serde_json::Value,
    use_cached_context: bool,
    session_key: Option<String>,
    active_session_key: Option<String>,
    session_created_at: Instant,
    existing_session: Option<ChatGptWebSocketSession>,
    sessions: Arc<Mutex<HashMap<String, ChatGptWebSocketSession>>>,
    active_sessions: Arc<Mutex<HashSet<String>>>,
    failed_sessions: Arc<Mutex<HashSet<String>>>,
    parse_options: OpenAiResponsesParseOptions,
    sse_req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
}

struct ChatGptWebSocketOutcome {
    response_id: Option<String>,
    response_items: Vec<serde_json::Value>,
    socket: ChatGptWebSocket,
}

/// ChatGPT OAuth-backed Responses provider.
pub struct ChatGptResponses {
    auth: Auth,
    account_id: Option<String>,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    thinking_level_map: Option<ThinkingLevelMap>,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
    websocket_sessions: Arc<Mutex<HashMap<String, ChatGptWebSocketSession>>>,
    active_websocket_sessions: Arc<Mutex<HashSet<String>>>,
    failed_websocket_sessions: Arc<Mutex<HashSet<String>>>,
}

impl ChatGptResponses {
    /// Creates a builder.
    #[must_use]
    pub fn builder() -> ChatGptResponsesBuilder {
        ChatGptResponsesBuilder::default()
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "ChatGPT transport setup is kept together to avoid hiding fallback ordering"
)]
#[async_trait::async_trait]
impl Provider for ChatGptResponses {
    fn name(&self) -> &str {
        "chatgpt"
    }

    fn context_window(&self, _model: &str) -> u64 {
        0
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: self.thinking_level_map.is_some(),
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
            self.thinking_level_map.as_ref(),
            &self.body_params,
        );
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

        let transport = request
            .options
            .openai
            .oauth_transport
            .unwrap_or(OpenAiOauthTransport::Auto);

        let session_key = session_id.map(str::to_string);
        let request_id = chatgpt_websocket_request_id(session_id);
        let use_cached_context = matches!(
            transport,
            OpenAiOauthTransport::Auto | OpenAiOauthTransport::WebSocketCached
        );

        let sse_req = build_sse_request(
            &self.client,
            &url,
            &auth_header,
            &account_id,
            &self.headers,
            session_id,
            &body,
        )?;
        let parse_options = OpenAiResponsesParseOptions;
        let ws_url = resolve_chatgpt_websocket_url(&self.base_url)?;
        let ws_headers = websocket_headers(&auth_header, &account_id, &self.headers, &request_id);

        let mut use_websocket = transport != OpenAiOauthTransport::Sse;
        if let Some(key) = &session_key
            && self.failed_websocket_sessions.lock().await.contains(key)
        {
            use_websocket = false;
        }
        let active_session_key = if let Some(key) = &session_key
            && use_websocket
        {
            let mut active_sessions = self.active_websocket_sessions.lock().await;
            if active_sessions.insert(key.clone()) {
                Some(key.clone())
            } else {
                use_websocket = false;
                None
            }
        } else {
            None
        };
        let mut existing_session = if use_websocket {
            if let Some(key) = &session_key {
                let now = Instant::now();
                let mut sessions = self.websocket_sessions.lock().await;
                prune_expired_websocket_sessions(&mut sessions, now);
                sessions
                    .remove(key)
                    .filter(|session| !session.is_expired(now))
            } else {
                None
            }
        } else {
            None
        };
        let session_created_at = existing_session
            .as_ref()
            .map_or_else(Instant::now, |session| session.created_at);
        let websocket_body = if use_websocket {
            websocket_body_for_session(&body, existing_session.as_mut(), use_cached_context)
        } else {
            body.clone()
        };

        if use_websocket {
            spawn_with_websocket_fallback(ChatGptWebSocketRun {
                client: self.client.clone(),
                ws_url,
                ws_headers,
                websocket_body,
                full_body: body,
                use_cached_context,
                session_key,
                active_session_key,
                session_created_at,
                existing_session,
                sessions: Arc::clone(&self.websocket_sessions),
                active_sessions: Arc::clone(&self.active_websocket_sessions),
                failed_sessions: Arc::clone(&self.failed_websocket_sessions),
                parse_options,
                sse_req,
                tx,
            });
        } else {
            tokio::spawn(run_sse(self.client.clone(), sse_req, tx, parse_options));
        }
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
    thinking_level_map: Option<ThinkingLevelMap>,
    body_params: serde_json::Map<String, serde_json::Value>,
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

    /// Sets provider reasoning effort labels.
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
    pub fn build(self) -> Result<ChatGptResponses> {
        let auth = self.auth.ok_or_else(|| {
            CerseiError::Auth("No ChatGPT OAuth credentials provided".to_string())
        })?;
        Ok(ChatGptResponses {
            auth,
            account_id: self.account_id,
            base_url: self.base_url.unwrap_or_else(|| CHATGPT_API_BASE.to_string()),
            default_model: self.model.unwrap_or_default(),
            headers: self.headers,
            cache_hints: self
                .cache_hints
                .unwrap_or_else(ProviderCacheHintPolicy::chatgpt_responses),
            thinking_level_map: self.thinking_level_map,
            body_params: self.body_params,
            client: reqwest::Client::new(),
            websocket_sessions: Arc::new(Mutex::new(HashMap::new())),

            active_websocket_sessions: Arc::new(Mutex::new(HashSet::new())),
            failed_websocket_sessions: Arc::new(Mutex::new(HashSet::new())),
        })
    }
}

fn build_body(
    request: &CompletionRequest,
    model: &str,
    thinking_level_map: Option<&ThinkingLevelMap>,
    body_params: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "instructions": request.system.as_deref().unwrap_or("You are a helpful assistant."),
        "input": input_items(request),
        "store": false,
        "stream": true,
        "include": ["reasoning.encrypted_content"],
        "text": {
            "verbosity": request
                .options
                .openai
                .text_verbosity
                .unwrap_or(OpenAiTextVerbosity::Low)
                .as_str()
        },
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

    if let Some(service_tier) = request.options.openai.service_tier {
        body["service_tier"] = serde_json::json!(service_tier.as_str());
    }
    if let Some(effort) = reasoning_effort(request, thinking_level_map) {
        body["reasoning"] = serde_json::json!({
            "effort": effort,
            "summary": request
                .options
                .openai
                .reasoning_summary
                .unwrap_or(OpenAiReasoningSummary::Auto)
                .as_str(),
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
    apply_body_params(&mut body, body_params, CHATGPT_RESPONSES_RESERVED_BODY_PARAMS);
    body
}

const CHATGPT_RESPONSES_RESERVED_BODY_PARAMS: &[&str] =
    &["model", "instructions", "input", "store", "stream", "tools"];

fn input_items(request: &CompletionRequest) -> Vec<serde_json::Value> {
    let mut input = Vec::new();
    for message in &request.messages {
        match message {
            Message::User(_) => {
                input.push(crate::multimodal::responses_user_message_item(message));
            }
            Message::System(_) => {
                input.push(message_item("system", "input_text", &message.model_text()));
            }
            Message::Assistant(assistant) => input.extend(assistant_items(&assistant.content)),
            Message::ToolResult(tool_result) => {
                input.push(serde_json::json!({
                    "type": "function_call_output",
                    "call_id": tool_result.tool_call_id,
                    "output": crate::multimodal::responses_tool_result_output(tool_result),
                }));
            }
        }
    }
    if let Some(context) = request.request_context_text() {
        input.push(message_item("system", "input_text", &context));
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
        "strict": serde_json::Value::Null,
    })
}

fn reasoning_effort(
    request: &CompletionRequest,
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

    let body_bytes = serde_json::to_vec(body).map_err(CerseiError::Json)?;
    let body_bytes =
        match zstd::stream::encode_all(body_bytes.as_slice(), REQUEST_COMPRESSION_ZSTD_LEVEL) {
            Ok(compressed) => {
                builder = builder.header("content-encoding", "zstd");
                compressed
            }
            Err(error) => {
                tracing::debug!(
                    error = %error,
                    "ChatGPT SSE request zstd compression failed; sending plain JSON"
                );
                body_bytes
            }
        };
    builder.body(body_bytes).build().map_err(CerseiError::Http)
}

fn websocket_body_for_session(
    body: &serde_json::Value,
    session: Option<&mut ChatGptWebSocketSession>,
    use_cached_context: bool,
) -> serde_json::Value {
    if !use_cached_context {
        return body.clone();
    }
    let Some(session) = session else {
        return body.clone();
    };
    if let Some(cached_body) = session
        .continuation
        .as_ref()
        .and_then(|continuation| cached_websocket_body(body, continuation))
    {
        cached_body
    } else {
        session.continuation = None;
        body.clone()
    }
}

fn cached_websocket_body(
    body: &serde_json::Value,
    continuation: &ChatGptWebSocketContinuation,
) -> Option<serde_json::Value> {
    let reusable_body = reusable_websocket_body(body);
    let reusable_continuation_body = reusable_websocket_body(&continuation.request_body);
    if request_body_without_input(&reusable_body)
        != request_body_without_input(&reusable_continuation_body)
    {
        return None;
    }

    let current_input = reusable_body.get("input")?.as_array()?;
    let previous_input = reusable_continuation_body
        .get("input")
        .and_then(serde_json::Value::as_array)?;
    let baseline = previous_input
        .iter()
        .chain(continuation.response_items.iter())
        .collect::<Vec<_>>();
    if current_input.len() < baseline.len() {
        return None;
    }
    if !current_input
        .iter()
        .zip(baseline)
        .all(|(current, expected)| current == expected)
    {
        return None;
    }

    let mut cached = body.clone();
    let object = cached.as_object_mut()?;
    object.insert(
        "previous_response_id".to_string(),
        serde_json::Value::String(continuation.response_id.clone()),
    );
    object.insert(
        "input".to_string(),
        serde_json::Value::Array(cached_websocket_input_delta(
            body,
            current_input,
            previous_input.len() + continuation.response_items.len(),
        )),
    );
    Some(cached)
}

fn cached_websocket_input_delta(
    body: &serde_json::Value,
    reusable_input: &[serde_json::Value],
    reusable_prefix_len: usize,
) -> Vec<serde_json::Value> {
    let mut delta = reusable_input[reusable_prefix_len..].to_vec();
    delta.extend(request_context_items(body));
    delta
}

fn reusable_websocket_body(body: &serde_json::Value) -> serde_json::Value {
    let mut body = body.clone();
    if let Some(input) = body
        .get_mut("input")
        .and_then(serde_json::Value::as_array_mut)
    {
        input.retain(|item| !is_request_context_item(item));
    }
    body
}

fn request_context_items(body: &serde_json::Value) -> Vec<serde_json::Value> {
    body.get("input")
        .and_then(serde_json::Value::as_array)
        .map(|input| {
            input
                .iter()
                .filter(|item| is_request_context_item(item))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn is_request_context_item(item: &serde_json::Value) -> bool {
    item.get("role").and_then(serde_json::Value::as_str) == Some("system")
        && item
            .get("content")
            .and_then(serde_json::Value::as_array)
            .and_then(|content| content.first())
            .and_then(|part| part.get("text"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|text| text.starts_with(REQUEST_LOCAL_CONTEXT_PREFIX))
}

fn request_body_without_input(body: &serde_json::Value) -> serde_json::Value {
    let mut copy = body.clone();
    if let Some(object) = copy.as_object_mut() {
        object.remove("input");
        object.remove("previous_response_id");
    }
    copy
}
fn prune_expired_websocket_sessions(
    sessions: &mut HashMap<String, ChatGptWebSocketSession>,
    now: Instant,
) {
    sessions.retain(|_, session| !session.is_expired(now));
}

fn websocket_headers(
    auth_header: &str,
    account_id: &str,
    headers: &[HeaderSpec],
    request_id: &str,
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
    set_header(&mut values, "session-id", request_id);
    set_header(&mut values, "x-client-request-id", request_id);
    values
}

fn chatgpt_websocket_request_id(session_id: Option<&str>) -> String {
    session_id.map_or_else(|| format!("mimir-{}", uuid::Uuid::new_v4()), str::to_string)
}

fn spawn_with_websocket_fallback(run: ChatGptWebSocketRun) {
    let ChatGptWebSocketRun {
        client,
        ws_url,
        ws_headers,
        websocket_body,
        full_body,
        use_cached_context,
        session_key,
        mut active_session_key,
        session_created_at,
        existing_session,
        sessions,
        active_sessions,
        failed_sessions,
        parse_options,
        sse_req,
        tx,
    } = run;
    tokio::spawn(async move {
        match run_websocket(
            ws_url,
            ws_headers,
            websocket_body,
            existing_session,
            parse_options,
            tx.clone(),
        )
        .await
        {
            Ok(outcome) => {
                if let Some(key) = session_key {
                    let continuation = use_cached_context
                        .then(|| {
                            outcome
                                .response_id
                                .map(|response_id| ChatGptWebSocketContinuation {
                                    request_body: reusable_websocket_body(&full_body),
                                    response_id,
                                    response_items: outcome.response_items,
                                })
                        })
                        .flatten();
                    let now = Instant::now();
                    sessions.lock().await.insert(
                        key,
                        ChatGptWebSocketSession {
                            socket: outcome.socket,
                            continuation,
                            created_at: session_created_at,
                            last_used: now,
                        },
                    );
                }
            }
            Err(failure) if should_fallback_to_sse(&failure) => {
                tracing::debug!(
                    error = %failure,
                    "ChatGPT WebSocket failed before stream start; falling back to SSE"
                );

                mark_websocket_session_failed(&failed_sessions, session_key.as_ref()).await;
                if let Some(key) = active_session_key.take() {
                    active_sessions.lock().await.remove(&key);
                }
                run_sse(client, sse_req, tx, parse_options).await;
            }
            Err(WebSocketFailure::Api(error)) => {
                if let Some(key) = &session_key {
                    sessions.lock().await.remove(key);
                }
                tracing::debug!(
                    error = %error,
                    "ChatGPT WebSocket API error"
                );
                send_chatgpt_api_stream_error(&tx, &error).await;
            }
            Err(failure) => {
                if let Some(key) = &session_key {
                    sessions.lock().await.remove(key);
                }

                mark_websocket_session_failed(&failed_sessions, session_key.as_ref()).await;

                tracing::debug!(
                    error = %failure,
                    "ChatGPT WebSocket failed after stream start"
                );
                send_websocket_stream_error(&tx, &failure.to_string()).await;
            }
        }
        if let Some(key) = active_session_key {
            active_sessions.lock().await.remove(&key);
        }
    });
}
async fn mark_websocket_session_failed(
    failed_sessions: &Arc<Mutex<HashSet<String>>>,
    session_key: Option<&String>,
) {
    if let Some(key) = session_key {
        failed_sessions.lock().await.insert(key.clone());
    }
}

async fn run_websocket(
    url: String,
    headers: Vec<(String, String)>,
    body: serde_json::Value,
    existing_session: Option<ChatGptWebSocketSession>,
    parse_options: OpenAiResponsesParseOptions,
    tx: mpsc::Sender<StreamEvent>,
) -> std::result::Result<ChatGptWebSocketOutcome, WebSocketFailure> {
    let mut socket = if let Some(session) = existing_session {
        session.socket
    } else {
        connect_chatgpt_websocket(&url, &headers).await?
    };
    socket
        .send(WsMessage::Text(
            websocket_create_message(body).to_string().into(),
        ))
        .await
        .map_err(|error| WebSocketFailure::before_start(error.to_string()))?;

    let mut state = OpenAiResponsesStreamState::with_parse_options(parse_options);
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
            return Err(WebSocketFailure::Api(error));
        }
        emitted_event |= starts_stream;
        if parse_json_stream_event(&tx, &json, &mut state).await {
            return Ok(ChatGptWebSocketOutcome {
                response_id: state.response_id.clone(),
                response_items: state.completed_items.clone(),
                socket,
            });
        }
    }
}

async fn connect_chatgpt_websocket(
    url: &str,
    headers: &[(String, String)],
) -> std::result::Result<ChatGptWebSocket, WebSocketFailure> {
    let request = websocket_request(url, headers)
        .map_err(|error| WebSocketFailure::before_start(error.to_string()))?;
    let connect = connect_async_tls_with_config(request, None, false, None);
    match tokio::time::timeout(WEBSOCKET_CONNECT_TIMEOUT, connect).await {
        Ok(Ok((socket, _))) => Ok(socket),
        Ok(Err(error)) => Err(WebSocketFailure::before_start(error.to_string())),
        Err(_) => Err(WebSocketFailure::before_start(format!(
            "ChatGPT WebSocket connect timed out after {:.1}s",
            WEBSOCKET_CONNECT_TIMEOUT.as_secs_f64()
        ))),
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
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(message, true),
    )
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
    crate::provider_http::send_stream_error(
        tx,
        crate::provider_http::stream_failure(error.to_string(), false),
    )
    .await;
}

#[derive(Debug)]
enum WebSocketFailure {
    BeforeStart(String),
    AfterStart(String),
    Api(ChatGptApiStreamError),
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
            Self::Api(error) => write!(formatter, "{error}"),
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

async fn run_sse(
    client: reqwest::Client,
    req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
    parse_options: OpenAiResponsesParseOptions,
) {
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
            parse_byte_stream_with_options(
                response.bytes_stream(),
                tx,
                STREAM_IDLE_TIMEOUT,
                parse_options,
            )
            .await;
        }
        Err(error) => crate::provider_http::send_network_error(&tx, error).await,
    }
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
        request.options.openai.reasoning_summary = Some(OpenAiReasoningSummary::Detailed);
        request.options.openai.text_verbosity = Some(OpenAiTextVerbosity::High);
        request.options.openai.service_tier = Some(OpenAiServiceTier::Priority);
        request.tools.push(ToolDefinition {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            input_schema: serde_json::json!({ "type": "object" }),
        });

        request.temperature = Some(0.0);
        let map = ThinkingLevelMap::provider_default();

        let body = build_body(&request, "gpt-5.5", Some(&map), &serde_json::Map::new());

        assert_eq!(body["model"], "gpt-5.5");
        assert_eq!(body["instructions"], "system prompt");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["text"]["verbosity"], "high");
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["parallel_tool_calls"], true);
        assert_eq!(body["prompt_cache_key"], "cache-key");
        assert_eq!(body["reasoning"]["effort"], "low");
        assert_eq!(body["reasoning"]["summary"], "detailed");
        assert_eq!(body["service_tier"], "priority");
        assert_eq!(body["tools"][0]["strict"], serde_json::Value::Null);
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
        assert_eq!(body["input"][0]["role"], "user");

        assert!(body.get("max_output_tokens").is_none());

        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn gpt_5_6_chatgpt_supports_native_max_reasoning() {
        let mut request = CompletionRequest::new("gpt-5.6-terra");
        request.options.reasoning_effort = Some(ReasoningEffort::Max);
        let map = ThinkingLevelMap::from_effort_values(["low", "medium", "high", "xhigh", "max"]);

        let body = build_body(
            &request,
            "gpt-5.6-terra",
            Some(&map),
            &serde_json::Map::new(),
        );

        assert_eq!(body["reasoning"]["effort"], "max");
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

                    detail: Some(cersei_types::ImageDetail::High),
                },
            },
        ]));

        let body = build_body(&request, "gpt-5.5", None, &serde_json::Map::new());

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
    fn chatgpt_body_params_are_sent_without_overriding_core_fields() {
        let request = CompletionRequest::new("gpt-5.5");
        let mut params = serde_json::Map::new();
        params.insert("model".to_string(), serde_json::json!("wrong-model"));
        params.insert("service_tier".to_string(), serde_json::json!("priority"));
        params.insert(
            "metadata".to_string(),
            serde_json::json!({ "mode": "fast" }),
        );

        let body = build_body(&request, "gpt-5.5", None, &params);

        assert_eq!(body["model"], "gpt-5.5");
        assert_eq!(body["service_tier"], "priority");
        assert_eq!(body["metadata"]["mode"], "fast");
    }

    #[test]
    fn clamps_chatgpt_prompt_cache_key_to_openai_limit() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.options.cache_hints.cache_family = Some("a".repeat(80));

        let body = build_body(&request, "gpt-5.5", None, &serde_json::Map::new());

        assert_eq!(
            body["prompt_cache_key"].as_str().unwrap().chars().count(),
            64
        );
    }

    #[test]
    fn cached_websocket_body_uses_previous_response_id_and_input_delta() {
        let last_request_body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [{"role": "user", "content": "one"}],
            "store": false
        });
        let last_response_item = serde_json::json!({
            "type": "message",
            "id": "msg-1",
            "content": [{"type": "output_text", "text": "two"}]
        });
        let continuation = ChatGptWebSocketContinuation {
            request_body: last_request_body.clone(),
            response_id: "resp-1".to_string(),
            response_items: vec![last_response_item.clone()],
        };
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [
                {"role": "user", "content": "one"},
                last_response_item,
                {"role": "user", "content": "three"}
            ],
            "store": false
        });

        let cached = cached_websocket_body(&body, &continuation).expect("body should extend cache");

        assert_eq!(cached["previous_response_id"], "resp-1");
        assert_eq!(cached["input"].as_array().unwrap().len(), 1);
        assert_eq!(cached["input"][0]["content"], "three");
    }

    #[test]
    fn cached_websocket_body_ignores_old_request_context_but_sends_current_context() {
        let previous_user = message_item("user", "input_text", "one");
        let previous_context = message_item(
            "system",
            "input_text",
            &format!("{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only):\nold"),
        );
        let last_response_item = serde_json::json!({
            "type": "message",
            "id": "msg-1",
            "content": [{"type": "output_text", "text": "two"}]
        });
        let continuation = ChatGptWebSocketContinuation {
            request_body: serde_json::json!({
                "model": "gpt-5.5",
                "input": [previous_user.clone(), previous_context],
                "store": false
            }),
            response_id: "resp-1".to_string(),
            response_items: vec![last_response_item.clone()],
        };
        let current_user = message_item("user", "input_text", "three");
        let current_context = message_item(
            "system",
            "input_text",
            &format!("{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only):\nnew"),
        );
        let body = serde_json::json!({
            "model": "gpt-5.5",
            "input": [
                previous_user,
                last_response_item,
                current_user,
                current_context
            ],
            "store": false
        });

        let cached = cached_websocket_body(&body, &continuation)
            .expect("request context is not replay history");

        assert_eq!(cached["previous_response_id"], "resp-1");
        assert_eq!(cached["input"].as_array().unwrap().len(), 2);
        assert_eq!(cached["input"][0]["content"][0]["text"], "three");
        assert!(
            cached["input"][1]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("\nnew")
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
        assert_eq!(headers["content-encoding"], "zstd");
        let compressed = request
            .body()
            .and_then(reqwest::Body::as_bytes)
            .expect("zstd request body should be buffered");
        let decoded = zstd::stream::decode_all(compressed).expect("body should decompress");
        let json: serde_json::Value =
            serde_json::from_slice(&decoded).expect("body should be JSON");
        assert_eq!(json["model"], "gpt-5.5");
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
            &websocket_headers("Bearer token", "acct-1", &[], "session-1"),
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
        assert!(
            !crate::provider_http::provider_response_failure(
                429,
                "Monthly usage limit reached",
                None,
            )
            .is_retryable()
        );
        assert!(
            crate::provider_http::provider_response_failure(429, "try again later", None)
                .is_retryable()
        );
        assert!(
            crate::provider_http::provider_response_failure(503, "overloaded", None).is_retryable()
        );
    }
}
