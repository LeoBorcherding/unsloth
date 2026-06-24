//! cersei-provider: Provider trait and built-in LLM providers.
//!
//! Providers abstract over different LLM backends (Anthropic, OpenAI, local models).
//! Each provider implements streaming completion, token counting, and capability discovery.
#![expect(
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::format_push_string,
    clippy::manual_let_else,
    clippy::match_same_arms,
    clippy::match_wildcard_for_single_variants,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::redundant_closure_for_method_calls,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::unnecessary_literal_bound,
    clippy::unused_async,
    clippy::wildcard_imports,
    reason = "cersei-provider has existing public API and parser code not yet pedantic-clean"
)]

mod anthropic;
mod gemini;
mod openai;
mod openai_responses;
pub mod registry;
mod stream;
mod tool_args;
mod tool_names;

use async_trait::async_trait;
use cersei_types::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tokio::sync::mpsc;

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
}

// Re-exports
pub use adapters::anthropic::AnthropicMessages;
pub use adapters::google::GoogleGenerativeAi;
pub use adapters::openai_chat::OpenAiChatCompletions;
pub use adapters::openai_responses::OpenAiResponses;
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

    /// Send a streaming completion request.
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream>;

    /// Send a blocking (non-streaming) completion request.
    async fn complete_blocking(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        self.complete(request).await?.collect().await
    }

    /// List models exposed by the provider, when supported.
    async fn list_models(&self) -> Result<Vec<String>> {
        Err(CerseiError::Provider(format!(
            "{} does not support model listing",
            self.name()
        )))
    }

    /// Count tokens for a message list. Returns an estimate if exact counting is unavailable.
    async fn count_tokens(&self, messages: &[Message], _model: &str) -> Result<u64> {
        // Default: rough estimate based on character count
        let chars: usize = messages.iter().map(|m| m.model_text().len()).sum();
        Ok((chars as u64) / 4) // ~4 chars per token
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
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        (**self).complete(request).await
    }
    async fn complete_blocking(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        (**self).complete_blocking(request).await
    }
    async fn list_models(&self) -> Result<Vec<String>> {
        (**self).list_models().await
    }
    async fn count_tokens(&self, messages: &[Message], model: &str) -> Result<u64> {
        (**self).count_tokens(messages, model).await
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
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub stop_sequences: Vec<String>,
    /// Provider-specific options (thinking budget, top_p, etc.)
    pub options: ProviderOptions,
}

impl CompletionRequest {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            messages: Vec::new(),
            system: None,
            tools: Vec::new(),
            max_tokens: 16384,
            temperature: None,
            stop_sequences: Vec::new(),
            options: ProviderOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProviderOptions {
    entries: HashMap<String, serde_json::Value>,
}

impl ProviderOptions {
    pub fn set(&mut self, key: impl Into<String>, value: impl Serialize) {
        if let Ok(v) = serde_json::to_value(value) {
            self.entries.insert(key.into(), v);
        }
    }

    pub fn get<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Option<T> {
        self.entries
            .get(key)
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }

    pub fn has(&self, key: &str) -> bool {
        self.entries.contains_key(key)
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
}

impl CompletionStream {
    pub fn new(rx: mpsc::Receiver<StreamEvent>) -> Self {
        Self { rx }
    }

    /// Consume the stream and collect into a complete response.
    pub async fn collect(mut self) -> Result<CompletionResponse> {
        let mut acc = StreamAccumulator::new();
        while let Some(event) = self.rx.recv().await {
            if let StreamEvent::Error {
                message,
                retryable,
                retry_after,
            } = &event
            {
                return Err(CerseiError::ProviderStream {
                    message: message.clone(),
                    retryable: *retryable,
                    retry_after: *retry_after,
                });
            }
            acc.process_event(event);
        }
        acc.into_response()
    }

    /// Access the underlying receiver for real-time event processing.
    pub fn into_receiver(self) -> mpsc::Receiver<StreamEvent> {
        self.rx
    }
}

#[cfg(test)]
mod completion_stream_tests {
    use super::*;

    #[tokio::test]
    async fn collect_preserves_stream_error_retryability() {
        let (tx, rx) = mpsc::channel(1);
        tx.send(StreamEvent::Error {
            message: "stream stalled".to_string(),
            retryable: true,
            retry_after: None,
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
            CerseiError::ProviderStream {
                message,
                retryable: true,
                retry_after: None,
            } if message == "stream stalled"
        ));
    }
}
