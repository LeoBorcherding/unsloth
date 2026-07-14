//! ChatGPT Responses adapter.

use crate::body_params::apply_body_params;
use crate::openai_responses::{
    OpenAiResponsesParseOptions, OpenAiResponsesStreamState, parse_byte_stream_with_options,
    parse_json_stream_event,
};
#[cfg(test)]
use crate::openai_responses_request::message_item;
use crate::registry::{HeaderSpec, ReasoningEffort, ThinkingLevelMap};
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
// The ChatGPT backend gates model availability on the official client identity.
// Using a product-specific identity makes listed models such as GPT-5.6 Luna return 404.
const ORIGINATOR: &str = "codex_cli_rs";
const CHATGPT_USER_AGENT: &str = "codex_cli_rs";
// OpenAI-compatible prompt cache keys are capped at 64 Unicode scalar values.
const OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH: usize = 64;
const SSE_BETA_HEADER: &str = "responses=experimental";
// Use a low zstd level to reduce upload size on the SSE endpoint.
const REQUEST_COMPRESSION_ZSTD_LEVEL: i32 = 3;
// Limit the wait for response headers separately from generation.
const CHATGPT_RESPONSE_HEADER_TIMEOUT: Duration = Duration::from_secs(10);

// Limit WebSocket connection time before falling back to SSE.
const WEBSOCKET_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
// Retry one fresh socket quickly, then prefer HTTPS over prolonged WebSocket recovery.
const WEBSOCKET_MAX_ATTEMPTS: u32 = 2;
const WEBSOCKET_RETRY_DELAY: Duration = Duration::from_millis(200);
// Keep a session on HTTPS briefly after WebSocket recovery fails, then probe a fresh socket.
const WEBSOCKET_SUPPRESSION_TTL: Duration = Duration::from_mins(5);
// A healthy ChatGPT stream normally produces reasoning, text, or a tool call promptly.
// Do not let protocol acknowledgements or keepalives mask a wedged request.
const CHATGPT_FIRST_OUTPUT_TIMEOUT: Duration = Duration::from_secs(30);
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

#[derive(Default)]
struct ChatGptWebSocketPool {
    sessions: HashMap<String, ChatGptWebSocketSession>,
    active: HashSet<String>,
    suppressed_until: HashMap<String, Instant>,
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
    websocket_pool: Arc<Mutex<ChatGptWebSocketPool>>,
    parse_options: OpenAiResponsesParseOptions,
    sse_req: reqwest::Request,
    tx: mpsc::Sender<StreamEvent>,
}

struct ChatGptWebSocketOutcome {
    response_id: Option<String>,
    response_items: Vec<serde_json::Value>,
    socket: ChatGptWebSocket,
}

impl ChatGptWebSocketPool {
    fn prune(&mut self, now: Instant) {
        self.sessions.retain(|_, session| !session.is_expired(now));
        self.suppressed_until
            .retain(|_, suppressed_until| *suppressed_until > now);
    }

    fn store_completed(
        &mut self,
        session_key: &str,
        outcome: ChatGptWebSocketOutcome,
        full_body: &serde_json::Value,
        use_cached_context: bool,
        created_at: Instant,
    ) {
        let continuation = use_cached_context
            .then(|| {
                outcome
                    .response_id
                    .map(|response_id| ChatGptWebSocketContinuation {
                        request_body: reusable_websocket_body(full_body),
                        response_id,
                        response_items: outcome.response_items,
                    })
            })
            .flatten();
        self.suppressed_until.remove(session_key);
        self.sessions.insert(
            session_key.to_string(),
            ChatGptWebSocketSession {
                socket: outcome.socket,
                continuation,
                created_at,
                last_used: Instant::now(),
            },
        );
    }

    fn suppress(&mut self, session_key: &str) {
        self.sessions.remove(session_key);
        self.suppressed_until.insert(
            session_key.to_string(),
            Instant::now() + WEBSOCKET_SUPPRESSION_TTL,
        );
    }

    fn release(&mut self, session_key: &str, discard_session: bool) {
        if discard_session {
            self.sessions.remove(session_key);
        }
        self.active.remove(session_key);
    }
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
    websocket_pool: Arc<Mutex<ChatGptWebSocketPool>>,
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
        let mut existing_session = None;
        let active_session_key = if let Some(key) = &session_key
            && use_websocket
        {
            let now = Instant::now();
            let mut pool = self.websocket_pool.lock().await;
            pool.prune(now);
            if pool.active.contains(key) || pool.suppressed_until.contains_key(key) {
                use_websocket = false;
                None
            } else {
                existing_session = pool.sessions.remove(key);
                pool.active.insert(key.clone());
                Some(key.clone())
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

        let client = self.client.clone();
        let websocket_pool = Arc::clone(&self.websocket_pool);
        Ok(CompletionStream::spawned(
            rx,
            move |transport_cancel| async move {
                if use_websocket {
                    Box::pin(run_with_websocket_fallback(
                        ChatGptWebSocketRun {
                            client,
                            ws_url,
                            ws_headers,
                            websocket_body,
                            full_body: body,
                            use_cached_context,
                            session_key,
                            active_session_key,
                            session_created_at,
                            existing_session,
                            websocket_pool,
                            parse_options,
                            sse_req,
                            tx,
                        },
                        transport_cancel,
                    ))
                    .await;
                } else {
                    tokio::select! {
                        () = transport_cancel.cancelled() => {}
                        () = run_sse(client, sse_req, tx, parse_options) => {}
                    }
                }
            },
        ))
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
            websocket_pool: Arc::new(Mutex::new(ChatGptWebSocketPool::default())),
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
        "input": input_items(request, model),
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
            crate::openai_responses_request::tool_definitions(&request.tools, None),
        );
    }
    apply_body_params(&mut body, body_params, CHATGPT_RESPONSES_RESERVED_BODY_PARAMS);
    body
}

const CHATGPT_RESPONSES_RESERVED_BODY_PARAMS: &[&str] =
    &["model", "instructions", "input", "store", "stream", "tools"];

fn input_items(request: &CompletionRequest, model: &str) -> Vec<serde_json::Value> {
    crate::openai_responses_request::input_items(
        request,
        model,
        crate::openai_responses_request::ResponsesConversion {
            include_system_prompt: false,
            developer_role: true,
        },
    )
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

async fn run_with_websocket_fallback(
    run: ChatGptWebSocketRun,
    cancel: tokio_util::sync::CancellationToken,
) {
    let ChatGptWebSocketRun {
        client,
        ws_url,
        ws_headers,
        websocket_body,
        full_body,
        use_cached_context,
        session_key,
        mut active_session_key,
        mut session_created_at,
        mut existing_session,
        websocket_pool,
        parse_options,
        sse_req,
        tx,
    } = run;
    let operation = async {
        let mut attempt = 1;
        let mut attempt_body = websocket_body;
        loop {
            let result = run_websocket(
                ws_url.clone(),
                ws_headers.clone(),
                attempt_body,
                existing_session.take(),
                parse_options,
                tx.clone(),
            )
            .await;

            match result {
                Ok(outcome) => {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.store_completed(
                            key,
                            outcome,
                            &full_body,
                            use_cached_context,
                            session_created_at,
                        );
                    }
                    return;
                }
                Err(WebSocketFailure::Api(error)) => {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.sessions.remove(key);
                    }
                    send_chatgpt_api_stream_error(&tx, &error).await;
                    return;
                }
                Err(failure) if failure.committed_output() => {
                    if let Some(key) = &session_key {
                        websocket_pool.lock().await.suppress(key);
                    }
                    send_websocket_stream_error(&tx, &failure.to_string()).await;
                    return;
                }
                Err(failure)
                    if attempt < WEBSOCKET_MAX_ATTEMPTS && !failure.fallback_immediately() =>
                {
                    tracing::warn!(
                        attempt,
                        max_attempts = WEBSOCKET_MAX_ATTEMPTS,
                        error = %failure,
                        "ChatGPT WebSocket stalled; reconnecting"
                    );
                }
                Err(failure) => {
                    tracing::warn!(
                        attempt,
                        error = %failure,
                        "ChatGPT WebSocket unavailable; falling back to HTTPS"
                    );
                    if let Some(key) = &session_key {
                        let mut pool = websocket_pool.lock().await;
                        pool.suppress(key);
                        if let Some(active_key) = active_session_key.take() {
                            pool.active.remove(&active_key);
                        }
                    }
                    run_sse(client, sse_req, tx, parse_options).await;
                    return;
                }
            }

            attempt += 1;
            attempt_body = full_body.clone();
            session_created_at = Instant::now();
            tokio::time::sleep(WEBSOCKET_RETRY_DELAY).await;
        }
    };
    let cancelled = tokio::select! {
        () = cancel.cancelled() => true,
        () = operation => false,
    };
    if let Some(key) = active_session_key {
        websocket_pool.lock().await.release(&key, cancelled);
    }
}

struct BufferedStreamEvents {
    tx: mpsc::Sender<StreamEvent>,
    pending: Vec<StreamEvent>,
    semantic_output: bool,
}

impl BufferedStreamEvents {
    fn new(tx: mpsc::Sender<StreamEvent>) -> Self {
        Self {
            tx,
            pending: Vec::new(),
            semantic_output: false,
        }
    }

    fn semantic_output(&self) -> bool {
        self.semantic_output
    }

    async fn send(
        &mut self,
        event: StreamEvent,
    ) -> std::result::Result<(), mpsc::error::SendError<StreamEvent>> {
        if self.semantic_output || matches!(&event, StreamEvent::Error { .. }) {
            return self.tx.send(event).await;
        }
        if !event.commits_output() {
            self.pending.push(event);
            return Ok(());
        }

        self.semantic_output = true;
        for pending in self.pending.drain(..) {
            self.tx.send(pending).await?;
        }
        self.tx.send(event).await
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
    tokio::time::timeout(
        WEBSOCKET_CONNECT_TIMEOUT,
        socket.send(WsMessage::Text(
            websocket_create_message(body).to_string().into(),
        )),
    )
    .await
    .map_err(|_| WebSocketFailure::before_output("ChatGPT WebSocket request send timed out"))?
    .map_err(|error| WebSocketFailure::before_output(error.to_string()))?;

    let mut state = OpenAiResponsesStreamState::with_parse_options(parse_options);
    let mut events = BufferedStreamEvents::new(tx);
    let first_output_deadline = tokio::time::Instant::now() + CHATGPT_FIRST_OUTPUT_TIMEOUT;

    loop {
        let timeout = if events.semantic_output() {
            STREAM_IDLE_TIMEOUT
        } else {
            first_output_deadline.saturating_duration_since(tokio::time::Instant::now())
        };
        let message = tokio::time::timeout(timeout, socket.next())
            .await
            .map_err(|_| {
                websocket_failure(
                    if events.semantic_output() {
                        "ChatGPT WebSocket stream timed out"
                    } else {
                        "ChatGPT WebSocket produced no model output before its deadline"
                    },
                    events.semantic_output(),
                )
            })?;
        let Some(message) = message else {
            return Err(websocket_failure(
                "ChatGPT WebSocket closed before completion",
                events.semantic_output(),
            ));
        };

        let text = match message {
            Ok(WsMessage::Text(text)) => text.to_string(),
            Ok(WsMessage::Binary(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
            Ok(WsMessage::Close(_)) => {
                return Err(websocket_failure(
                    "ChatGPT WebSocket closed before completion",
                    events.semantic_output(),
                ));
            }
            Ok(WsMessage::Ping(payload)) => {
                socket
                    .send(WsMessage::Pong(payload))
                    .await
                    .map_err(|error| {
                        websocket_failure(error.to_string(), events.semantic_output())
                    })?;
                continue;
            }
            Ok(WsMessage::Pong(_) | WsMessage::Frame(_)) => continue,
            Err(error) => {
                return Err(websocket_failure(
                    error.to_string(),
                    events.semantic_output(),
                ));
            }
        };

        let json = serde_json::from_str::<serde_json::Value>(&text).map_err(|error| {
            websocket_failure(
                format!("Invalid ChatGPT WebSocket JSON: {error}"),
                events.semantic_output(),
            )
        })?;
        if let Some(error) = chatgpt_websocket_event_error(&json) {
            if error.is_websocket_connection_limit() && !events.semantic_output() {
                return Err(WebSocketFailure::before_output(error.to_string()));
            }
            return Err(WebSocketFailure::Api(error));
        }
        let finished = parse_websocket_event(&json, &mut state, &mut events).await?;
        if finished {
            return Ok(ChatGptWebSocketOutcome {
                response_id: state.response_id.clone(),
                response_items: state.completed_items.clone(),
                socket,
            });
        }
    }
}

async fn parse_websocket_event(
    json: &serde_json::Value,
    state: &mut OpenAiResponsesStreamState,
    events: &mut BufferedStreamEvents,
) -> std::result::Result<bool, WebSocketFailure> {
    let (parse_tx, mut parse_rx) = mpsc::channel(16);
    let mut parser = Box::pin(parse_json_stream_event(&parse_tx, json, state));
    let finished = loop {
        tokio::select! {
            finished = &mut parser => break finished,
            Some(event) = parse_rx.recv() => {
                let committed_output = events.semantic_output();
                events.send(event).await.map_err(|_| {
                    websocket_failure("ChatGPT WebSocket consumer closed", committed_output)
                })?;
            }
        }
    };
    drop(parser);
    while let Ok(event) = parse_rx.try_recv() {
        let committed_output = events.semantic_output();
        events
            .send(event)
            .await
            .map_err(|_| websocket_failure("ChatGPT WebSocket consumer closed", committed_output))?;
    }
    Ok(finished)
}

async fn connect_chatgpt_websocket(
    url: &str,
    headers: &[(String, String)],
) -> std::result::Result<ChatGptWebSocket, WebSocketFailure> {
    let request = websocket_request(url, headers)
        .map_err(|error| WebSocketFailure::before_output(error.to_string()))?;
    let connect = connect_async_tls_with_config(request, None, false, None);
    match tokio::time::timeout(WEBSOCKET_CONNECT_TIMEOUT, connect).await {
        Ok(Ok((socket, _))) => Ok(socket),
        Ok(Err(error)) => {
            if matches!(
                &error,
                tokio_tungstenite::tungstenite::Error::Http(response)
                    if response.status().as_u16() == 426
            ) {
                Err(WebSocketFailure::Fallback(error.to_string()))
            } else {
                Err(WebSocketFailure::before_output(error.to_string()))
            }
        }
        Err(_) => Err(WebSocketFailure::before_output(format!(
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
    BeforeOutput(String),
    AfterOutput(String),
    Fallback(String),
    Api(ChatGptApiStreamError),
}

impl WebSocketFailure {
    fn before_output(message: impl Into<String>) -> Self {
        Self::BeforeOutput(message.into())
    }

    fn committed_output(&self) -> bool {
        matches!(self, Self::AfterOutput(_))
    }

    fn fallback_immediately(&self) -> bool {
        matches!(self, Self::Fallback(_))
    }
}

impl std::fmt::Display for WebSocketFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeOutput(message) | Self::AfterOutput(message) | Self::Fallback(message) => {
                formatter.write_str(message)
            }
            Self::Api(error) => write!(formatter, "{error}"),
        }
    }
}

fn websocket_failure(message: impl Into<String>, committed_output: bool) -> WebSocketFailure {
    let message = message.into();
    if committed_output {
        WebSocketFailure::AfterOutput(message)
    } else {
        WebSocketFailure::BeforeOutput(message)
    }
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
    let Some(response) = crate::provider_http::execute_stream_request_with_timeout(
        &client,
        req,
        &tx,
        "ChatGPT SSE",
        CHATGPT_RESPONSE_HEADER_TIMEOUT,
    )
    .await
    else {
        return;
    };
    if !response.status().is_success() {
        crate::provider_http::send_http_error(
            &tx,
            response,
            crate::provider_http::provider_response_failure,
        )
        .await;
        return;
    }
    parse_chatgpt_sse(response, tx, parse_options).await;
}

async fn parse_chatgpt_sse(
    response: reqwest::Response,
    tx: mpsc::Sender<StreamEvent>,
    parse_options: OpenAiResponsesParseOptions,
) {
    let (parse_tx, mut parse_rx) = mpsc::channel(32);
    let mut parser = Box::pin(parse_byte_stream_with_options(
        response.bytes_stream(),
        parse_tx,
        STREAM_IDLE_TIMEOUT,
        parse_options,
    ));
    let error_tx = tx.clone();
    let mut events = BufferedStreamEvents::new(tx);
    let first_output_deadline = tokio::time::Instant::now() + CHATGPT_FIRST_OUTPUT_TIMEOUT;

    loop {
        let timeout = if events.semantic_output() {
            STREAM_IDLE_TIMEOUT
        } else {
            first_output_deadline.saturating_duration_since(tokio::time::Instant::now())
        };
        let received = tokio::select! {
            () = &mut parser => {
                while let Ok(event) = parse_rx.try_recv() {
                    if events.send(event).await.is_err() {
                        return;
                    }
                }
                return;
            }
            received = tokio::time::timeout(timeout, parse_rx.recv()) => received,
        };
        match received {
            Ok(Some(event)) => {
                if events.send(event).await.is_err() {
                    return;
                }
            }
            Ok(None) => return,
            Err(_) => {
                let message = if events.semantic_output() {
                    "ChatGPT SSE stream timed out".to_string()
                } else {
                    format!(
                        "ChatGPT SSE produced no model output for {:.0}s",
                        CHATGPT_FIRST_OUTPUT_TIMEOUT.as_secs_f64()
                    )
                };
                crate::provider_http::send_stream_error(
                    &error_tx,
                    crate::provider_http::stream_failure(message, true),
                )
                .await;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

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

            details: serde_json::Value::Null,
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
        assert!(body["tools"][0].get("strict").is_none());
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
        assert_eq!(body["input"][0]["role"], "user");

        assert!(body.get("max_output_tokens").is_none());

        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn standard_and_chatgpt_share_history_conversion() {
        let mut request = CompletionRequest::new("gpt-5.5");
        request.messages.push(Message::user("hello"));
        request.messages.push(Message::assistant("hi"));
        request
            .messages
            .push(Message::tool_result("call_1", "read_file", "done", false));

        let standard = crate::openai_responses::build_body(
            &request,
            "gpt-5.5",
            false,
            None,
            &serde_json::Map::new(),
        );
        let chatgpt = build_body(&request, "gpt-5.5", None, &serde_json::Map::new());

        assert_eq!(standard["input"], chatgpt["input"]);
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
        assert_eq!(headers["originator"], "codex_cli_rs");
        assert_eq!(headers["openai-beta"], SSE_BETA_HEADER);
        assert_eq!(headers["accept"], "text/event-stream");
        assert_eq!(headers["user-agent"], "codex_cli_rs");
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
        assert_eq!(request.headers()["originator"], "codex_cli_rs");
        assert_eq!(request.headers()["openai-beta"], WEBSOCKET_BETA_HEADER);

        assert_eq!(request.headers()["user-agent"], "codex_cli_rs");
        assert_eq!(request.headers()["session-id"], "session-1");
        assert_eq!(request.headers()["x-client-request-id"], "session-1");
    }

    #[test]
    fn websocket_failure_preserves_semantic_output_boundary() {
        assert!(!websocket_failure("connect failed", false).committed_output());
        assert!(websocket_failure("stream failed", true).committed_output());
    }

    #[tokio::test]
    async fn websocket_events_remain_replayable_until_semantic_output() {
        let (tx, mut rx) = mpsc::channel(4);
        let mut events = BufferedStreamEvents::new(tx);

        events
            .send(StreamEvent::MessageStart {
                id: "response-1".to_string(),
                model: "gpt-test".to_string(),
            })
            .await
            .expect("buffering should succeed");
        assert!(
            rx.try_recv().is_err(),
            "protocol start must remain buffered"
        );

        events
            .send(StreamEvent::Error {
                failure: crate::provider_http::stream_failure("transport failed", true),
            })
            .await
            .expect("stream errors should pass through");
        assert!(matches!(rx.recv().await, Some(StreamEvent::Error { .. })));

        events
            .send(StreamEvent::TextDelta {
                index: 0,
                text: "ready".to_string(),
            })
            .await
            .expect("committing output should flush buffered events");

        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::MessageStart { .. })
        ));
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::TextDelta { text, .. }) if text == "ready"
        ));
        assert!(events.semantic_output());
    }

    #[test]
    fn websocket_suppression_expires() {
        let mut pool = ChatGptWebSocketPool::default();
        pool.suppress("session-1");
        assert!(pool.suppressed_until.contains_key("session-1"));

        pool.prune(Instant::now() + WEBSOCKET_SUPPRESSION_TTL + Duration::from_millis(1));

        assert!(!pool.suppressed_until.contains_key("session-1"));
    }

    #[tokio::test]
    async fn websocket_parser_drains_large_terminal_event_without_deadlock() {
        let (tx, mut rx) = mpsc::channel(256);
        let mut events = BufferedStreamEvents::new(tx);
        let mut state = OpenAiResponsesStreamState::with_parse_options(OpenAiResponsesParseOptions);

        for index in 0..10 {
            let event = serde_json::json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item": {
                    "type": "function_call",
                    "id": format!("fc-{index}"),
                    "call_id": format!("call-{index}"),
                    "name": "read_file",
                    "arguments": "{}"
                }
            });
            assert!(
                !parse_websocket_event(&event, &mut state, &mut events)
                    .await
                    .expect("tool event should parse")
            );
        }

        let finished = tokio::time::timeout(
            Duration::from_secs(1),
            parse_websocket_event(
                &serde_json::json!({
                    "type": "response.completed",
                    "response": { "id": "response-1", "usage": {} }
                }),
                &mut state,
                &mut events,
            ),
        )
        .await
        .expect("terminal parsing should not block on its internal channel")
        .expect("terminal event should parse");

        assert!(finished);
        drop(events);
        let mut event_count = 0;
        while rx.try_recv().is_ok() {
            event_count += 1;
        }
        assert!(
            event_count > 16,
            "test must exceed the parser channel capacity"
        );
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

    #[tokio::test]
    async fn dropping_stream_releases_websocket_session_without_disabling_cache() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener should bind");
        let address = listener
            .local_addr()
            .expect("test listener should have an address");

        let provider = ChatGptResponses::builder()
            .auth(Auth::Bearer("test-token".to_string()))
            .account_id(Some("test-account".to_string()))
            .base_url(format!("http://{address}"))
            .build()
            .expect("test provider should build");
        let session_key = "drop-active-session".to_string();
        let mut request = CompletionRequest::new("gpt-test");
        request.options.cache_hints.provider_session_id = Some(session_key.clone());
        request.options.openai.oauth_transport = Some(OpenAiOauthTransport::WebSocketCached);

        let stream = provider
            .complete(request)
            .await
            .expect("test completion should start");
        assert!(
            provider
                .websocket_pool
                .lock()
                .await
                .active
                .contains(&session_key)
        );

        drop(stream);
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if !provider
                    .websocket_pool
                    .lock()
                    .await
                    .active
                    .contains(&session_key)
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled WebSocket session should be released promptly");

        drop(listener);
    }
}
