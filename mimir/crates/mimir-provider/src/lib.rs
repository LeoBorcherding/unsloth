//! `mimir-provider`: Provider trait and built-in LLM providers.
//!
//! Providers abstract over different LLM backends (Anthropic, `OpenAI`, local models).
//! Each provider implements streaming completion, token counting, and capability discovery.
#![allow(
    clippy::doc_markdown,
    clippy::wildcard_imports,
    reason = "existing provider docs and imports are not yet pedantic-clean"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::format_push_string,
    clippy::match_same_arms,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::struct_excessive_bools,
    clippy::unnecessary_literal_bound,
    reason = "mimir-provider has existing public API and parser code not yet pedantic-clean"
)]

mod anthropic;
mod body_params;
pub mod catalog;
mod gemini;
mod openai;

mod multimodal;

mod chatgpt_responses;
mod openai_responses;

mod openai_responses_request;
mod provider_http;
pub mod registry;
mod sse;
mod stream;
mod tool_args;
mod tool_names;

use async_trait::async_trait;
use mimir_types::*;
use std::{future::Future, time::Duration};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Maximum provider silence before a streaming transport is abandoned.
///
/// Five minutes matches the provider clients Mimir interoperates with while
/// remaining shorter than the harness's last-resort progress watchdog.
pub(crate) const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(5);

pub use stream::StreamAccumulator;

// ─── Provider trait ──────────────────────────────────────────────────────────

#[async_trait]
pub trait Provider: Send + Sync {
    /// Human-readable provider name (e.g., "anthropic", "openai").
    fn name(&self) -> &str;

    /// Context window size for the given model.
    fn context_window(&self, model: &str) -> u64;

    /// Capabilities supported by the given model.
    fn capabilities(&self, model: &str) -> ProviderCapabilities;

    /// Provider policy for automatic prompt-cache request hints.
    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        ProviderCacheHintPolicy::disabled()
    }

    /// Send a streaming completion request.
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream>;

    /// Send a completion with host-only invocation authority. Native transports
    /// ignore this metadata; catalog-backed providers preserve it.
    async fn complete_with_context(
        &self,
        request: CompletionRequest,
        _context: catalog::InvocationContext,
    ) -> Result<CompletionStream> {
        self.complete(request).await
    }

    /// List models exposed by the provider, when supported.
    async fn list_models(&self) -> Result<Vec<String>> {
        Err(MimirError::Provider(format!(
            "{} does not support model listing",
            self.name()
        )))
    }
}

// Blanket impl: Box<dyn Provider> is itself a Provider.
#[async_trait]
impl Provider for Box<dyn Provider> {
    fn name(&self) -> &str {
        (**self).name()
    }
    fn context_window(&self, model: &str) -> u64 {
        (**self).context_window(model)
    }
    fn capabilities(&self, model: &str) -> ProviderCapabilities {
        (**self).capabilities(model)
    }
    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        (**self).cache_hint_policy()
    }
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        (**self).complete(request).await
    }
    async fn complete_with_context(
        &self,
        request: CompletionRequest,
        context: catalog::InvocationContext,
    ) -> Result<CompletionStream> {
        (**self).complete_with_context(request, context).await
    }
    async fn list_models(&self) -> Result<Vec<String>> {
        (**self).list_models().await
    }
}

// ─── Authentication ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum Auth {
    /// API key sent as `x-api-key` header (Anthropic Console) or `Authorization: Bearer` (OpenAI).
    ApiKey(String),
    /// Bearer token sent as `Authorization: Bearer <token>`.
    Bearer(String),
    /// No authentication headers are sent.
    None,
}

// ─── Completion request/response ─────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub instructions: CompletionInstructions,
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub stop_sequences: Vec<String>,
    /// Provider-specific typed options.
    pub options: ProviderOptions,
}

/// Model instructions split at the provider-cache boundary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompletionInstructions {
    /// Stable agent contract, identical across requests that should share a cache prefix.
    pub stable: Option<String>,
    /// Request-local developer context that must never become replayed conversation history.
    pub request_local: Option<String>,
}

/// Prefix for request-local model context that is intentionally not history.
pub const REQUEST_LOCAL_CONTEXT_PREFIX: &str = "Request-local runtime context";

impl CompletionRequest {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            messages: Vec::new(),
            instructions: CompletionInstructions::default(),
            tools: Vec::new(),
            max_tokens: 16384,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ProviderOptions::default(),
        }
    }

    /// Renders request-local context for provider request bodies.
    #[must_use]
    pub fn request_local_instructions(&self) -> Option<String> {
        let context = self.instructions.request_local.as_deref()?.trim();
        if context.is_empty() {
            return None;
        }
        Some(format!(
            "{REQUEST_LOCAL_CONTEXT_PREFIX} (current request only; supersedes earlier runtime context):\n{context}"
        ))
    }
}

/// Provider-specific request options.
#[derive(Debug, Clone, Default)]
pub struct ProviderOptions {
    /// Identity shared by all provider requests in one user-initiated agent run.
    pub provider_turn_id: Option<String>,
    /// Token budget for provider reasoning or thinking features.
    pub thinking_budget: Option<u32>,
    /// Canonical effort label for provider reasoning features.
    pub reasoning_effort: Option<registry::ReasoningEffort>,
    /// Stable provider routing identity for this logical model session.
    pub cache_affinity: CacheAffinity,
    /// Enables explicit stable-prefix breakpoints on compatible OpenAI endpoints.
    pub prompt_cache_breakpoint: bool,
    /// Enables llama.cpp-compatible local prompt caching when supported.
    pub local_cache_prompt: bool,
    /// Whether the model may invoke one of the supplied tools for this request.
    pub tool_choice: ToolChoice,
    /// OpenAI-family request options shared by Chat, Responses, and ChatGPT adapters.
    pub openai: OpenAiProviderOptions,
}

/// Model tool-call policy, kept separate from the stable tool schema.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    /// At least one of the supplied tools must be invoked.
    Required,
}

/// OpenAI-family request options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenAiProviderOptions {
    /// Reasoning summary verbosity for Responses-compatible APIs.
    pub reasoning_summary: Option<OpenAiReasoningSummary>,
    /// Text verbosity for ChatGPT Responses and compatible APIs.
    pub text_verbosity: Option<OpenAiTextVerbosity>,
    /// OpenAI service tier for latency/cost routing.
    pub service_tier: Option<OpenAiServiceTier>,
    /// ChatGPT transport preference.
    pub oauth_transport: Option<OpenAiOauthTransport>,
}

/// Reasoning summary verbosity for OpenAI-family Responses APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiReasoningSummary {
    Auto,
    Concise,
    Detailed,
    Off,
    On,
}

impl OpenAiReasoningSummary {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

/// Text verbosity for OpenAI-family APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiTextVerbosity {
    Low,
    Medium,
    High,
}

impl OpenAiTextVerbosity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// OpenAI service tier selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiServiceTier {
    Auto,
    Default,
    Flex,
    Priority,
}

impl OpenAiServiceTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Priority => "priority",
        }
    }
}

/// ChatGPT Responses transport preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiOauthTransport {
    Auto,
    WebSocket,
    WebSocketCached,
    Sse,
}

/// Stable routing identity shared by requests from one logical model session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheAffinity {
    /// OpenAI-compatible prompt-cache routing key.
    pub prompt_cache_key: Option<String>,
    /// Provider session ID used for sticky transport/session routing.
    pub provider_session_id: Option<String>,
}

/// Provider policy controlling which automatic cache hints are safe to send.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProviderCacheHintPolicy {
    pub enabled: bool,
    pub prompt_cache_key: bool,
    pub session_id: bool,
    pub system_cache_control: bool,
    pub local_cache_prompt: bool,
    pub prompt_cache_breakpoint: bool,
}

impl ProviderCacheHintPolicy {
    /// Disables all automatic cache hints.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    /// Enables OpenAI Responses prompt-cache hints.
    #[must_use]
    pub const fn openai_responses() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: true,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    /// Enables official OpenAI Responses caching, including stable breakpoints.
    #[must_use]
    pub const fn openai_api() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: true,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: true,
        }
    }

    /// Enables Anthropic block-level cache control for Mimir's stable system prefix.
    #[must_use]
    pub const fn anthropic_messages() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: true,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }
    /// Enables ChatGPT Responses prompt-cache and sticky session hints.
    #[must_use]
    pub const fn chatgpt_responses() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: true,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    /// Enables OpenAI-compatible sticky routing via `session_id`.
    #[must_use]
    pub const fn sticky_session() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: false,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: false,
            prompt_cache_breakpoint: false,
        }
    }

    /// Enables llama.cpp-compatible local prompt caching.
    #[must_use]
    pub const fn local_prompt_cache() -> Self {
        Self {
            enabled: true,
            prompt_cache_key: false,
            session_id: false,
            system_cache_control: false,
            local_cache_prompt: true,
            prompt_cache_breakpoint: false,
        }
    }
}

pub(crate) fn apply_cache_hint_policy(
    affinity: &mut CacheAffinity,
    local_cache_prompt: &mut bool,
    prompt_cache_breakpoint: &mut bool,
    policy: ProviderCacheHintPolicy,
) {
    if !policy.enabled {
        *affinity = CacheAffinity::default();
        *local_cache_prompt = false;
        *prompt_cache_breakpoint = false;
        return;
    }
    if !policy.prompt_cache_key {
        affinity.prompt_cache_key = None;
    }
    if !policy.session_id {
        affinity.provider_session_id = None;
    }
    if !policy.local_cache_prompt {
        *local_cache_prompt = false;
    }
    if !policy.prompt_cache_breakpoint {
        *prompt_cache_breakpoint = false;
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub message: Message,
    pub usage: Usage,
    pub stop_reason: StopReason,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProviderCapabilities {
    pub streaming: bool,
    pub tool_use: bool,
    pub vision: bool,
    pub thinking: bool,
    pub system_prompt: bool,
    pub caching: bool,
}

// ─── Completion stream ───────────────────────────────────────────────────────

/// A streaming response from a provider. Wraps a channel of StreamEvents.
pub struct CompletionStream {
    rx: mpsc::Receiver<StreamEvent>,
    cancel: Option<CancellationToken>,
}

impl CompletionStream {
    pub fn new(rx: mpsc::Receiver<StreamEvent>) -> Self {
        Self { rx, cancel: None }
    }

    pub(crate) fn spawned<F, Fut>(rx: mpsc::Receiver<StreamEvent>, transport: F) -> Self
    where
        F: FnOnce(CancellationToken) -> Fut,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let cancel = CancellationToken::new();
        tokio::spawn(transport(cancel.clone()));
        Self {
            rx,
            cancel: Some(cancel),
        }
    }

    /// Consume the stream and collect into a complete response.
    pub async fn collect(mut self) -> Result<CompletionResponse> {
        let mut acc = StreamAccumulator::new();
        while let Some(event) = self.recv().await {
            if let StreamEvent::Error { failure } = &event {
                return Err(MimirError::ProviderStream {
                    failure: failure.clone(),
                });
            }
            acc.process_event(event);
        }
        acc.into_response()
    }

    /// Receives the next provider event.
    pub async fn recv(&mut self) -> Option<StreamEvent> {
        self.rx.recv().await
    }

    /// Attempts to receive the next provider event without waiting.
    pub fn try_recv(&mut self) -> std::result::Result<StreamEvent, mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}

impl Drop for CompletionStream {
    fn drop(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.cancel();
        }
    }
}

#[cfg(test)]
mod completion_stream_tests {
    use super::*;
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn collect_preserves_stream_error_retryability() {
        let (tx, rx) = mpsc::channel(1);
        tx.send(StreamEvent::Error {
            failure: mimir_types::classify_provider_stream_failure("stream stalled", true, None),
        })
        .await
        .expect("test stream receiver should be open");
        drop(tx);

        let error = CompletionStream::new(rx)
            .collect()
            .await
            .expect_err("stream error should fail collection");

        assert!(matches!(
            error,
            MimirError::ProviderStream { failure }
                if failure.message == "stream stalled" && failure.is_retryable()
        ));
    }

    #[tokio::test]
    async fn drop_cancels_owned_transport() {
        struct DropSignal(Option<oneshot::Sender<()>>);

        impl Drop for DropSignal {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let (_tx, rx) = mpsc::channel(1);
        let (started_tx, started_rx) = oneshot::channel();
        let (dropped_tx, dropped_rx) = oneshot::channel();
        let stream = CompletionStream::spawned(rx, |transport_cancel| async move {
            let _drop_signal = DropSignal(Some(dropped_tx));
            let _ = started_tx.send(());
            transport_cancel.cancelled().await;
        });

        started_rx
            .await
            .expect("owned transport should start before stream drop");
        drop(stream);

        tokio::time::timeout(Duration::from_secs(1), dropped_rx)
            .await
            .expect("owned transport should be cancelled promptly")
            .expect("drop signal should remain connected");
    }
}
