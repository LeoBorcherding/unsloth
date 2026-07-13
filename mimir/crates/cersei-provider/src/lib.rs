//! `cersei-provider`: Provider trait and built-in LLM providers.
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
    clippy::manual_let_else,
    clippy::match_same_arms,
    clippy::match_wildcard_for_single_variants,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::unnecessary_literal_bound,
    clippy::unused_async,
    reason = "cersei-provider has existing public API and parser code not yet pedantic-clean"
)]

mod anthropic;
mod body_params;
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
use cersei_types::*;
use std::{future::Future, time::Duration};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Maximum provider silence before a streaming transport is abandoned.
///
/// Five minutes matches the provider clients Mimir interoperates with while
/// remaining shorter than the harness's last-resort progress watchdog.
pub(crate) const STREAM_IDLE_TIMEOUT: Duration = Duration::from_mins(5);

/// Protocol-specific provider adapters.
pub mod adapters {
    /// Anthropic Messages adapter.
    pub mod anthropic {
        #[doc(inline)]
        pub use crate::anthropic::{AnthropicMessages, AnthropicMessagesBuilder};
    }

    /// Google Generative AI adapter.
    pub mod google {
        #[doc(inline)]
        pub use crate::gemini::{GoogleGenerativeAi, GoogleGenerativeAiBuilder};
    }

    /// OpenAI Chat Completions adapter.
    pub mod openai_chat {
        #[doc(inline)]
        pub use crate::openai::{OpenAiChatCompletions, OpenAiChatCompletionsBuilder};
    }

    /// OpenAI Responses adapter.
    pub mod openai_responses {
        #[doc(inline)]
        pub use crate::openai_responses::{OpenAiResponses, OpenAiResponsesBuilder};
    }

    /// ChatGPT Responses adapter.
    pub mod chatgpt_responses {
        #[doc(inline)]
        pub use crate::chatgpt_responses::{
            ChatGptResponses, ChatGptResponsesBuilder,
        };
    }
}

// Re-exports
pub use adapters::anthropic::AnthropicMessages;
pub use adapters::google::GoogleGenerativeAi;
pub use adapters::openai_chat::OpenAiChatCompletions;
pub use adapters::openai_responses::OpenAiResponses;

pub use adapters::chatgpt_responses::ChatGptResponses;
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

    /// List models exposed by the provider, when supported.
    async fn list_models(&self) -> Result<Vec<String>> {
        Err(CerseiError::Provider(format!(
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
    pub system: Option<String>,
    /// Request-local model context that must not become replayed conversation history.
    pub request_context: Option<String>,
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub stop_sequences: Vec<String>,
    /// Provider-specific typed options.
    pub options: ProviderOptions,
}

/// Prefix for request-local model context that is intentionally not history.
pub const REQUEST_LOCAL_CONTEXT_PREFIX: &str = "Request-local runtime context";

impl CompletionRequest {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            messages: Vec::new(),
            system: None,
            request_context: None,
            tools: Vec::new(),
            max_tokens: 16384,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ProviderOptions::default(),
        }
    }

    /// Renders request-local context for provider request bodies.
    #[must_use]
    pub fn request_context_text(&self) -> Option<String> {
        let context = self.request_context.as_deref()?.trim();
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
    /// Token budget for provider reasoning or thinking features.
    pub thinking_budget: Option<u32>,
    /// Canonical effort label for provider reasoning features.
    pub reasoning_effort: Option<registry::ReasoningEffort>,
    /// Safe prompt-cache hints computed by Mimir for this request.
    pub cache_hints: PromptCacheHints,
    /// OpenAI-family request options shared by Chat, Responses, and ChatGPT adapters.
    pub openai: OpenAiProviderOptions,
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

/// Automatic prompt-cache hints for provider adapters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptCacheHints {
    /// Stable cache family for the selected model, mode, prompt prefix, tools, and environment.
    pub cache_family: Option<String>,
    /// Provider session ID for sticky routing, independent of prompt cache identity.
    pub provider_session_id: Option<String>,
    /// Stable system prompt prefix that providers may mark as a cache breakpoint.
    pub system_cache_prefix: Option<String>,
    /// Enables llama.cpp-compatible local prompt caching when a provider profile opts in.
    pub local_cache_prompt: Option<bool>,
}

impl PromptCacheHints {
    /// Returns true when no request hints should be emitted.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cache_family.is_none()
            && self.provider_session_id.is_none()
            && self.system_cache_prefix.is_none()
            && self.local_cache_prompt.is_none()
    }
}

/// Provider policy controlling which automatic cache hints are safe to send.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProviderCacheHintPolicy {
    pub enabled: bool,
    pub prompt_cache_key: bool,
    pub session_id: bool,
    pub system_cache_control: bool,
    pub local_cache_prompt: bool,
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
        }
    }
}

pub(crate) fn apply_cache_hint_policy(
    hints: &mut PromptCacheHints,
    policy: ProviderCacheHintPolicy,
) {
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
    if !policy.system_cache_control {
        hints.system_cache_prefix = None;
    }
    if !policy.local_cache_prompt {
        hints.local_cache_prompt = None;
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
                return Err(CerseiError::ProviderStream {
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
            failure: cersei_types::classify_provider_stream_failure("stream stalled", true, None),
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
            CerseiError::ProviderStream { failure }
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
