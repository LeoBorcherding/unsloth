//! `ScriptedProvider` — a fake `Provider` for testing the agent.
//!
//! The provider drives the agent through a pre-written script of
//! [`ScriptedTurn`]s. Each turn is one of:
//!
//! - a `Text` turn — assistant emits some text, finishes with a
//!   `StopReason` you pick;
//! - a `ToolUse` turn — assistant emits a single tool call with arbitrary
//!   JSON arguments, finishes with `StopReason::ToolUse` (overridable);
//! - a `submit_plan` turn — assistant emits a `submit_plan` tool call with
//!   the plan you pass in, finishes with `StopReason::ToolUse` (overridable).
//!
//! Every `CompletionRequest` the provider sees is recorded. Tests can
//! inspect the recorded requests to assert on tool visibility, system
//! prompt, message history, and per-request state.
//!
//! When the script runs out, the provider falls back to emitting a single
//! `Text "stop"` turn with `StopReason::EndTurn`. This keeps the agent
//! from hanging if a test runs longer than it expected.
//!
//! # Example
//!
//! ```no_run
//! use cersei_test_support::provider::{ScriptedProvider, ScriptedTurn};
//!
//! # async fn run() {
//! let provider = ScriptedProvider::new("scripted", vec![
//!     ScriptedTurn::update_status("Plan it out").finish(),
//!     ScriptedTurn::submit_plan_json(serde_json::json!({
//!         "name": "demo-plan",
//!         "proposal": [{ "name": "Requirements", "content": "..." }],
//!         "delivery_plan": [
//!             { "name": "Step 1", "description": "..." },
//!             { "name": "Step 2", "description": "..." }
//!         ],
//!     })).finish(),
//! ]);
//! assert!(provider.requests().is_empty());
//! # }
//! ```

use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::Value;
use tokio::sync::mpsc;

use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_types::{Result, StopReason, StreamEvent, ToolDefinition, Usage};

/// A snapshot of a `CompletionRequest` recorded by the scripted provider.
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    /// The 0-based index of this request in the sequence seen by the
    /// provider. `0` is the very first request after the agent starts.
    pub index: usize,
    /// A deep-clone of the request itself.
    pub request: CompletionRequest,
}

impl RecordedRequest {
    /// Returns the system prompt associated with this request, if any.
    #[must_use]
    pub fn system(&self) -> Option<&str> {
        self.request.system.as_deref()
    }

    /// Returns the names of the tools the agent advertised for this
    /// request.
    #[must_use]
    pub fn tool_names(&self) -> Vec<&str> {
        self.request
            .tools
            .iter()
            .map(ToolDefinition::name_str)
            .collect()
    }

    /// Returns the messages in the request, in order.
    #[must_use]
    pub fn messages(&self) -> &[cersei_types::Message] {
        &self.request.messages
    }
}

trait ToolDefinitionExt {
    fn name_str(&self) -> &str;
}
impl ToolDefinitionExt for ToolDefinition {
    fn name_str(&self) -> &str {
        &self.name
    }
}

/// The stop reason emitted by a `ScriptedTurn`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScriptedTurnStop {
    /// End of assistant turn (no tool use).
    #[default]
    EndTurn,
    /// Max tokens reached.
    MaxTokens,
    /// A tool call was emitted.
    ToolUse,
    /// A custom stop sequence was hit.
    StopSequence,
    /// Content filter tripped.
    ContentFilter,
}

impl ScriptedTurnStop {
    /// Convert to the `StopReason` enum that providers see.
    #[must_use]
    pub fn to_stop_reason(self) -> StopReason {
        match self {
            Self::EndTurn => StopReason::EndTurn,
            Self::MaxTokens => StopReason::MaxTokens,
            Self::ToolUse => StopReason::ToolUse,
            Self::StopSequence => StopReason::StopSequence,
            Self::ContentFilter => StopReason::ContentFilter,
        }
    }
}

/// The kind of content a turn emits.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptedTurnKind {
    /// A plain text assistant turn.
    Text { content: String },
    /// A single tool call. The `name` must match a tool the agent
    /// registered, or the test will see a `tool_use` event with no
    /// matching tool.
    ToolUse { name: String, input: Value },
}

#[derive(Debug, Clone)]
struct ScriptedTurnInner {
    kind: ScriptedTurnKind,
    stop: ScriptedTurnStop,
}

/// A single scripted turn for [`ScriptedProvider`].
///
/// Use the constructor helpers (`text`, `tool_use`, `submit_plan`,
/// `update_status`, `submit_plan_json`) — direct construction is mostly for
/// DSL extension.
#[derive(Debug, Clone)]
pub struct ScriptedTurn(ScriptedTurnInner);

impl ScriptedTurn {
    /// Build a turn that emits `content` as a `Text` block and finishes
    /// with `stop`.
    #[must_use]
    pub fn text(content: impl Into<String>) -> ScriptedTurnBuilder {
        ScriptedTurnBuilder {
            inner: ScriptedTurnInner {
                kind: ScriptedTurnKind::Text {
                    content: content.into(),
                },
                stop: ScriptedTurnStop::default(),
            },
        }
    }

    /// Build a turn that emits a tool call to `name` with `input` and
    /// finishes with `stop`.
    #[must_use]
    pub fn tool_use(name: impl Into<String>, input: Value) -> ScriptedTurnBuilder {
        ScriptedTurnBuilder {
            inner: ScriptedTurnInner {
                kind: ScriptedTurnKind::ToolUse {
                    name: name.into(),
                    input,
                },
                stop: ScriptedTurnStop::ToolUse,
            },
        }
    }

    /// Build a turn that emits an `update_status` tool call.
    #[must_use]
    pub fn update_status(content: impl Into<String>) -> ScriptedTurnBuilder {
        let content = content.into();
        Self::tool_use(
            cersei_tools::tool_names::UPDATE_STATUS,
            serde_json::json!({ "items": [{ "step": content, "status": "in_progress" }] }),
        )
    }

    /// Build a turn that emits a `submit_plan` tool call with a
    /// pre-serialized `PlanProposal` JSON value. The shape of `plan`
    /// must match `submit_plan`'s input schema.
    #[must_use]
    pub fn submit_plan_json(plan: Value) -> ScriptedTurnBuilder {
        Self::tool_use(cersei_tools::tool_names::SUBMIT_PLAN, plan)
    }

    /// Build a turn that emits a `submit_plan` tool call from a typed
    /// `PlanProposal`.
    #[must_use]
    pub fn submit_plan(proposal: cersei_types::PlanProposal) -> ScriptedTurnBuilder {
        Self::submit_plan_json(serde_json::json!({
            "name": proposal.name,
            "proposal": proposal
                .tabs
                .into_iter()
                .map(|tab| serde_json::json!({
                    "name": tab.title,
                    "content": tab.body,
                }))
                .collect::<Vec<_>>(),
            "delivery_plan": proposal
                .delivery_steps
                .into_iter()
                .map(|stage| serde_json::json!({
                    "name": stage.title,
                    "description": stage.body,
                }))
                .collect::<Vec<_>>(),
        }))
    }

    /// Build a turn that emits a `read_file` tool call.
    #[must_use]
    pub fn read(path: impl Into<String>) -> ScriptedTurnBuilder {
        Self::tool_use(
            cersei_tools::tool_names::READ,
            serde_json::json!({ "file_path": path.into() }),
        )
    }

    /// Build a turn that emits a `create_file` tool call. Tests that exercise
    /// plan-mode denial of `create_file` typically pair this with a
    /// `ScriptedProvider::expect_denial(...)` assertion.
    #[must_use]
    pub fn write(path: impl Into<String>, content: impl Into<String>) -> ScriptedTurnBuilder {
        Self::tool_use(
            cersei_tools::tool_names::WRITE,
            serde_json::json!({ "file_path": path.into(), "content": content.into() }),
        )
    }

    /// Build a turn that emits a `bash` tool call.
    #[must_use]
    pub fn bash(command: impl Into<String>) -> ScriptedTurnBuilder {
        Self::tool_use(
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": command.into() }),
        )
    }

    /// Build a turn that emits a custom tool call to any `name` with
    /// any `input` JSON.
    #[must_use]
    pub fn custom_tool(name: impl Into<String>, input: Value) -> ScriptedTurnBuilder {
        Self::tool_use(name, input)
    }

    /// The kind of content this turn emits.
    #[must_use]
    pub fn kind(&self) -> &ScriptedTurnKind {
        &self.0.kind
    }

    /// The stop reason for this turn.
    #[must_use]
    pub fn stop(&self) -> ScriptedTurnStop {
        self.0.stop
    }
}

/// A builder for `ScriptedTurn` that lets you override the stop reason.
#[derive(Debug, Clone)]
pub struct ScriptedTurnBuilder {
    inner: ScriptedTurnInner,
}

impl ScriptedTurnBuilder {
    /// Override the stop reason.
    #[must_use]
    pub fn stop(mut self, stop: ScriptedTurnStop) -> Self {
        self.inner.stop = stop;
        self
    }

    /// Finish the builder and return a `ScriptedTurn`.
    #[must_use]
    pub fn finish(self) -> ScriptedTurn {
        ScriptedTurn(self.inner)
    }
}

impl From<ScriptedTurnBuilder> for ScriptedTurn {
    fn from(b: ScriptedTurnBuilder) -> Self {
        b.finish()
    }
}

/// A fake `Provider` that drives the agent through a pre-written script.
///
/// The provider records every `CompletionRequest` it sees so tests can
/// assert on tool visibility, system prompt, and message history. When
/// the script is exhausted the provider emits a single `Text "stop"`
/// turn with `StopReason::EndTurn` so the agent does not hang.
#[derive(Debug)]
pub struct ScriptedProvider {
    name: &'static str,
    model: String,
    context_window: u64,
    script: Mutex<Vec<ScriptedTurn>>,
    recorded: Mutex<Vec<RecordedRequest>>,
    fallback_used: Mutex<bool>,
}

impl ScriptedProvider {
    /// Create a new scripted provider.
    #[must_use]
    pub fn new(name: impl Into<&'static str>, script: Vec<ScriptedTurn>) -> Self {
        Self {
            name: name.into(),
            model: "scripted-model".to_string(),
            context_window: 8192,
            script: Mutex::new(script),
            recorded: Mutex::new(Vec::new()),
            fallback_used: Mutex::new(false),
        }
    }

    /// Create a new scripted provider with a custom model name.
    #[must_use]
    pub fn new_with_model(
        name: impl Into<&'static str>,
        model: impl Into<String>,
        script: Vec<ScriptedTurn>,
    ) -> Self {
        Self {
            name: name.into(),
            model: model.into(),
            context_window: 8192,
            script: Mutex::new(script),
            recorded: Mutex::new(Vec::new()),
            fallback_used: Mutex::new(false),
        }
    }

    /// Returns a deep-cloned snapshot of every request seen so far.
    pub fn requests(&self) -> Vec<RecordedRequest> {
        self.recorded.lock().clone()
    }

    /// Returns the number of requests the provider has served.
    pub fn request_count(&self) -> usize {
        self.recorded.lock().len()
    }

    /// Returns the messages from the most recent request, or an empty
    /// slice if the provider has not been called yet.
    #[must_use]
    pub fn last_messages(&self) -> Vec<cersei_types::Message> {
        self.recorded
            .lock()
            .last()
            .map(|r| r.request.messages.clone())
            .unwrap_or_default()
    }

    /// Returns the system prompt from the most recent request, if any.
    #[must_use]
    pub fn last_system(&self) -> Option<String> {
        self.recorded
            .lock()
            .last()
            .and_then(|r| r.request.system.clone())
    }

    /// Returns `true` if the provider has fallen back to its default
    /// "stop" turn — a useful signal that the test script was too
    /// short and the agent had to keep prompting.
    pub fn did_fallback(&self) -> bool {
        *self.fallback_used.lock()
    }

    /// Push a new turn onto the script at runtime. Useful for tests
    /// that need to drive additional turns after inspecting state.
    pub fn push(&self, turn: ScriptedTurn) {
        self.script.lock().push(turn);
    }
}

#[async_trait]
impl Provider for ScriptedProvider {
    fn name(&self) -> &'static str {
        self.name
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        let mut recorded = self.recorded.lock();
        let index = recorded.len();
        recorded.push(RecordedRequest {
            index,
            request: request.clone(),
        });
        drop(recorded);

        let turn = {
            let mut script = self.script.lock();
            if script.is_empty() {
                None
            } else {
                Some(script.remove(0))
            }
        };

        let Some(ScriptedTurn(ScriptedTurnInner { kind, stop })) = turn else {
            *self.fallback_used.lock() = true;
            return Ok(text_stream(&self.model, "stop", ScriptedTurnStop::EndTurn));
        };

        Ok(match kind {
            ScriptedTurnKind::Text { content } => text_stream(&self.model, &content, stop),
            ScriptedTurnKind::ToolUse { name, input } => {
                tool_use_stream(&self.model, &name, &input, stop)
            }
        })
    }
}

fn text_stream(model: &str, content: &str, stop: ScriptedTurnStop) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let model = model.to_string();
    let content = content.to_string();
    let stop = stop.to_stop_reason();
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: format!("msg-{}", uuid_like()),
                model,
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: content,
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop),
                usage: Some(small_usage()),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn tool_use_stream(
    model: &str,
    tool_name: &str,
    input: &Value,
    stop: ScriptedTurnStop,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let model = model.to_string();
    let tool_name = tool_name.to_string();
    let arguments = input.to_string();
    let stop = stop.to_stop_reason();
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: format!("msg-{}", uuid_like()),
                model,
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".to_string(),
                id: Some(format!("tool-call-{}", uuid_like())),
                name: Some(tool_name),
                provider_data: Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: arguments,
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop),
                usage: Some(small_usage()),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn small_usage() -> Usage {
    Usage {
        input_tokens: 10,
        output_tokens: 5,
        ..Default::default()
    }
}

/// A tiny stand-in for `Uuid::new_v4()` to avoid pulling in another
/// dependency. We only need the IDs to be unique within a single test.
fn uuid_like() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{n:016x}")
}

/// Helper for tests that want to assert "no further requests" without
/// hardcoding request counts.
pub async fn wait_for_idle(provider: Arc<ScriptedProvider>, max_extra_requests: usize) {
    let baseline = provider.request_count();
    for _ in 0..100 {
        if provider.request_count() <= baseline + max_extra_requests {
            return;
        }
        // Yield to the runtime so the agent can finish its current turn.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// Convenience: drain a `CompletionStream` into a `Vec<StreamEvent>`.
pub async fn collect_stream(stream: CompletionStream) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    let mut rx = stream.into_receiver();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}
