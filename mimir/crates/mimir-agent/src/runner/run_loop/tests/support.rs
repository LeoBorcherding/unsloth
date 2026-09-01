use std::{
    collections::VecDeque,
    future::pending,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use mimir_hooks::{Hook, HookContext, HookEvent, HookOutcome};
use mimir_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCapabilities, StreamAccumulator,
};
use mimir_types::{
    MimirError, Message, MessageContent, MessageMetadata, PlanDeliveryStage, PlanProposal,
    PlanTab, ProviderFailure, Role, StreamEvent, ThinkingKind, Usage,
    classify_provider_stream_failure,
};

use crate::events::{ContextEvent, PlanEvent, ToolEvent, TurnEvent, UsageEvent};

use super::super::context_events;
use super::*;

const TEST_CONTEXT_WINDOW: u64 = 128_000;
const STREAM_EVENT_TIMEOUT: Duration = Duration::from_secs(1);

fn selected_mode(
    mode: crate::turn_mode::TurnMode,
    origin: crate::turn_mode::ModeSelectionOrigin,
) -> crate::turn_mode::SelectedMode {
    crate::turn_mode::SelectedMode::new(mode, origin)
}

fn active_code_selection() -> crate::turn_mode::SelectedMode {
    selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
        crate::turn_mode::ModeSelectionOrigin::Default,
    )
}


pub(super) fn capture_observations(
    agent: &Agent,
    owner: &str,
) -> (
    Arc<Mutex<Vec<SessionEvent>>>,
    crate::ObservationRegistration,
) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let registration = agent.observation_broker().observe(
        crate::ObservationOwner::native(owner),
        move |observation| {
            let sink = Arc::clone(&sink);
            async move {
                sink.lock().unwrap().push(observation.event);
                Ok(())
            }
        },
    );
    (events, registration)
}

fn completed_subagent() -> crate::PromptCommandSubagentCompletion {
    crate::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace the relevant callers",
        crate::SubagentRunStatus::Completed,
        "Found the call graph",
    )
}

async fn persist_test_mode(
    memory: &mimir_memory::JsonlSessionStore,
    session_id: &str,
    selection: crate::turn_mode::SelectedMode,
) {
    memory
        .append_entries(
            session_id,
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::SelectedMode(selection)],
        )
        .await
        .expect("selection should persist");
}

fn test_run_lifecycle(
    run_id: &str,
    status: mimir_memory::RunLifecycleStatus,
) -> mimir_memory::SessionRunLifecycle {
    mimir_memory::SessionRunLifecycle {
        run_id: run_id.to_string(),
        status,
        prompt_command_id: "prompt-test".to_string(),
        budget_source: crate::ExecutionBudgetSource::InteractiveUnbounded,
        budget_limit_ms: None,
        started_at: "2026-07-10T00:00:00.000Z".to_string(),
        deadline_at: None,
        terminal_cause: match status {
            mimir_memory::RunLifecycleStatus::Interrupted => {
                Some(crate::ExecutionTerminalCause::ParentCancelled)
            }
            mimir_memory::RunLifecycleStatus::Cancelled => {
                Some(crate::ExecutionTerminalCause::UserCancelled)
            }
            mimir_memory::RunLifecycleStatus::Deadline => {
                Some(crate::ExecutionTerminalCause::Deadline)
            }
            mimir_memory::RunLifecycleStatus::Errored => {
                Some(crate::ExecutionTerminalCause::Error)
            }
            mimir_memory::RunLifecycleStatus::Completed => {
                Some(crate::ExecutionTerminalCause::Completed)
            }
            mimir_memory::RunLifecycleStatus::Started => None,
        },
        finished_at: (status != mimir_memory::RunLifecycleStatus::Started)
            .then(|| "2026-07-10T00:00:01.000Z".to_string()),
        consumed_ms: u64::from(status != mimir_memory::RunLifecycleStatus::Started) * 1_000,
        model_calls: u32::from(status != mimir_memory::RunLifecycleStatus::Started),
        tool_calls: 0,
        auxiliary_usage: Default::default(),
    }
}
async fn next_stream_event(stream: &mut crate::AgentStream, context: &str) -> SessionEvent {
    tokio::time::timeout(STREAM_EVENT_TIMEOUT, stream.next())
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {context}"))
        .unwrap_or_else(|| panic!("stream ended before {context}"))
}

async fn wait_for_stream_event(
    stream: &mut crate::AgentStream,
    context: &str,
    mut matches_event: impl FnMut(&SessionEvent) -> bool,
) -> SessionEvent {
    loop {
        let event = next_stream_event(stream, context).await;
        if matches_event(&event) {
            return event;
        }
        if matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(_) | RunEvent::Error(_))
        ) {
            panic!("stream completed before {context}: {event:?}");
        }
    }
}

async fn wait_for_stream_completion(stream: &mut crate::AgentStream, context: &str) -> AgentOutput {
    loop {
        match next_stream_event(stream, context).await {
            SessionEvent::Run(RunEvent::Complete(output)) => return *output,
            SessionEvent::Run(RunEvent::Error(message)) => {
                panic!("stream errored before {context}: {message}");
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct CapturingProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    stop_reasons: Arc<Mutex<VecDeque<StopReason>>>,
    context_window: u64,
    input_tokens: u64,
}

#[derive(Clone, Default)]
struct PendingProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct UsageThenPendingProvider {
    calls: Arc<AtomicUsize>,
    open_streams: Arc<Mutex<Vec<mpsc::Sender<StreamEvent>>>>,
}

#[derive(Clone, Default)]
struct PartialPendingProvider {
    calls: Arc<AtomicUsize>,
}


#[derive(Clone, Default)]
struct ThinkingPendingProvider;

#[derive(Clone, Default)]
struct OpenPendingStreamProvider {
    calls: Arc<AtomicUsize>,
    open_streams: Arc<Mutex<Vec<mpsc::Sender<StreamEvent>>>>,
}

#[derive(Clone, Default)]
struct SilentThenSuccessProvider {
    calls: Arc<AtomicUsize>,
    open_streams: Arc<Mutex<Vec<mpsc::Sender<StreamEvent>>>>,
}

#[derive(Clone, Default)]
struct BurstStreamProvider;

#[derive(Clone, Default)]
struct ControlledToolThenPendingProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct DeadlineTextProvider;


#[derive(Clone, Default)]
struct ControlledToolThenCaptureProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct ControlledTool {
    release: Arc<tokio::sync::Notify>,
}

#[derive(Clone, Default)]
struct RetryableStreamErrorProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct AlwaysRetryableStreamErrorProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

#[derive(Clone, Default)]
struct ProgressThenRetryableStreamErrorProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}
#[derive(Clone)]
struct ContextOverflowCheckpointProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
    always_overflow: bool,
    stream_overflow_after_output: Option<bool>,
}

impl ContextOverflowCheckpointProvider {
    fn new(always_overflow: bool) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            calls: Arc::new(AtomicUsize::new(0)),
            always_overflow,
            stream_overflow_after_output: None,
        }
    }

    fn streaming(semantic_output: bool) -> Self {
        Self {
            stream_overflow_after_output: Some(semantic_output),
            ..Self::new(false)
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

#[derive(Debug, Clone)]
struct LifecycleHookRecord {
    event: HookEvent,
    turn: u32,
    message_count: usize,
    model: Option<String>,
    stop_reason: Option<StopReason>,
    request_local_guidance: Vec<String>,
}

#[derive(Clone)]
struct LifecycleRecordingHook {
    events: Vec<HookEvent>,
    records: Arc<Mutex<Vec<LifecycleHookRecord>>>,
    outcome: HookOutcome,
}

struct UnavailableReadTool;

struct CatalogValueTool(&'static str);
struct FastTool;
struct SlowTool {
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    side_effects: Arc<AtomicUsize>,
    dropped: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

struct ToolFutureDropSignal(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for ToolFutureDropSignal {
    fn drop(&mut self) {
        if let Some(signal) = self.0.take() {
            let _ = signal.send(());
        }
    }
}

#[derive(Clone, Default)]
struct SlowToolOnceProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct FastToolThenPendingProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct FastToolThenEndProvider {
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct TwoFastToolsThenEndProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct CreateThenEndProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

#[derive(Clone, Default)]
struct CleanEofProvider;

#[derive(Clone)]
struct StaticTextProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    text: Arc<str>,
}

#[derive(Clone)]
struct StaticToolCallProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    tool_name: Arc<str>,
    arguments: serde_json::Value,
}


#[derive(Clone)]
struct CatalogStreamingProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

impl CatalogStreamingProvider {
    fn new() -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            calls: Arc::new(AtomicUsize::new(0)),
            started: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

impl CapturingProvider {
    fn new(stop_reasons: impl IntoIterator<Item = StopReason>) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            stop_reasons: Arc::new(Mutex::new(stop_reasons.into_iter().collect())),
            context_window: TEST_CONTEXT_WINDOW,
            input_tokens: 10,
        }
    }

    fn with_context_window(
        stop_reasons: impl IntoIterator<Item = StopReason>,
        context_window: u64,
    ) -> Self {
        Self {
            context_window,
            ..Self::new(stop_reasons)
        }
    }

    fn with_input_tokens(
        stop_reasons: impl IntoIterator<Item = StopReason>,
        input_tokens: u64,
    ) -> Self {
        Self {
            input_tokens,
            ..Self::new(stop_reasons)
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

impl PendingProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl UsageThenPendingProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl OpenPendingStreamProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl SilentThenSuccessProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl FastToolThenPendingProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl FastToolThenEndProvider {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl TwoFastToolsThenEndProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().expect("request capture mutex").clone()
    }
}

impl StaticTextProvider {
    fn new(text: impl Into<Arc<str>>) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            text: text.into(),
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

impl StaticToolCallProvider {
    fn new(tool_name: impl Into<Arc<str>>, arguments: serde_json::Value) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            tool_name: tool_name.into(),
            arguments,
        }
    }
}


impl RetryableStreamErrorProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

impl AlwaysRetryableStreamErrorProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

impl ProgressThenRetryableStreamErrorProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
    }
}

#[async_trait]
impl mimir_tools::Tool for UnavailableReadTool {
    fn name(&self) -> &'static str {
        "UnavailableRead"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::FileRead
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    fn is_available(&self) -> bool {
        false
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success("unused")
    }
}

#[async_trait]
impl mimir_tools::Tool for FastTool {
    fn name(&self) -> &'static str {
        "FastTool"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success("fast tool complete")
    }
}


#[async_trait]
impl mimir_tools::Tool for CatalogValueTool {
    fn name(&self) -> &'static str {
        "CatalogTool"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success(self.0)
    }
}

#[async_trait]
impl mimir_tools::Tool for SlowTool {
    fn name(&self) -> &'static str {
        "SlowTool"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        let _drop_signal = ToolFutureDropSignal(
            self.dropped
                .lock()
                .expect("slow tool drop signal mutex should not poison")
                .take(),
        );
        self.started.notify_one();
        self.release.notified().await;
        self.side_effects.fetch_add(1, Ordering::SeqCst);
        mimir_tools::ToolResult::success("late slow tool result")
    }
}

#[async_trait]
impl mimir_tools::Tool for ControlledTool {
    fn name(&self) -> &'static str {
        "ControlledTool"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.release.notified().await;
        mimir_tools::ToolResult::success("controlled tool complete")
    }
}

#[async_trait]
impl Hook for LifecycleRecordingHook {
    fn events(&self) -> &[HookEvent] {
        &self.events
    }

    async fn on_event(&self, ctx: &HookContext) -> HookOutcome {
        let model = ctx.model.as_ref();
        self.records
            .lock()
            .expect("lifecycle hook records mutex should not be poisoned")
            .push(LifecycleHookRecord {
                event: ctx.event,
                turn: ctx.turn,
                message_count: ctx.message_count,
                model: model.and_then(|metadata| metadata.model.clone()),
                stop_reason: model.and_then(|metadata| metadata.stop_reason.clone()),
                request_local_guidance: model
                    .map(|metadata| metadata.request_local_guidance.clone())
                    .unwrap_or_default(),
            });
        self.outcome.clone()
    }
}

#[async_trait]
impl Provider for CapturingProvider {
    fn name(&self) -> &'static str {
        "capture"
    }

    fn context_window(&self, _: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let stop_reason = self
            .stop_reasons
            .lock()
            .expect("stop reason mutex should not be poisoned")
            .pop_front()
            .unwrap_or(StopReason::EndTurn);
        Ok(streaming_text_response_with_input(
            stop_reason,
            self.input_tokens,
        ))
    }
}

#[async_trait]
impl Provider for OpenPendingStreamProvider {
    fn name(&self) -> &'static str {
        "open-pending-stream"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(16);
        self.open_streams
            .lock()
            .expect("stream capture mutex should not be poisoned")
            .push(tx);
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for CleanEofProvider {
    fn name(&self) -> &'static str {
        "clean-eof"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let (_tx, rx) = mpsc::channel(1);
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for SilentThenSuccessProvider {
    fn name(&self) -> &'static str {
        "silent-then-success"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            let (tx, rx) = mpsc::channel(16);
            self.open_streams
                .lock()
                .expect("stream capture mutex should not be poisoned")
                .push(tx);
            Ok(CompletionStream::new(rx))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

#[async_trait]
impl Provider for BurstStreamProvider {
    fn name(&self) -> &'static str {
        "burst-stream"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            for _ in 0..600 {
                let _ = tx
                    .send(StreamEvent::TextDelta {
                        index: 0,
                        text: "x".to_string(),
                    })
                    .await;
            }
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: None,
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for ControlledToolThenPendingProvider {
    fn name(&self) -> &'static str {
        "controlled-tool-then-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "ControlledTool",
                serde_json::json!({}),
            ))
        } else {
            pending().await
        }
    }
}

#[async_trait]
impl Provider for DeadlineTextProvider {
    fn name(&self) -> &'static str {
        "deadline-text"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let (tx, rx) = mpsc::channel(8);
        tokio::spawn(async move {
            for event in [
                StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                StreamEvent::TextDelta {
                    index: 0,
                    text: "complete prose before boundary check".to_string(),
                },
                StreamEvent::ContentBlockStop { index: 0 },
            ] {
                tx.send(event).await.expect("deadline fixture event sends");
            }
            tokio::time::sleep(Duration::from_secs(101)).await;
        });
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for ControlledToolThenCaptureProvider {
    fn name(&self) -> &'static str {
        "controlled-tool-then-capture"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "ControlledTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_content_response(
                "followed guidance",
                StopReason::EndTurn,
            ))
        }
    }
}

#[async_trait]
impl Provider for PendingProvider {
    fn name(&self) -> &'static str {
        "pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        pending().await
    }
}

#[async_trait]
impl Provider for UsageThenPendingProvider {
    fn name(&self) -> &'static str {
        "usage-then-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(4);
        tx.send(StreamEvent::MessageStart {
            id: "classifier-message".to_string(),
            model: "router-model".to_string(),
        })
        .await
        .expect("classifier stream should remain open");
        tx.send(StreamEvent::MessageDelta {
            stop_reason: None,
            usage: Some(Usage {
                input_tokens: 17,
                output_tokens: 3,
                total_tokens: 20,
                ..Usage::default()
            }),
        })
        .await
        .expect("classifier stream should remain open");
        self.open_streams
            .lock()
            .expect("open classifier stream mutex should not be poisoned")
            .push(tx);
        Ok(CompletionStream::new(rx))
    }
}

#[async_trait]
impl Provider for PartialPendingProvider {
    fn name(&self) -> &'static str {
        "partial-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(streaming_partial_then_pending_response("partial answer"))
    }
}

#[async_trait]
impl Provider for ThinkingPendingProvider {
    fn name(&self) -> &'static str {
        "thinking-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        Ok(streaming_thinking_then_pending_response())
    }
}



#[async_trait]
impl Provider for SlowToolOnceProvider {
    fn name(&self) -> &'static str {
        "slow-tool-once"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "SlowTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

#[async_trait]
impl Provider for FastToolThenPendingProvider {
    fn name(&self) -> &'static str {
        "fast-tool-then-pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "FastTool",
                serde_json::json!({}),
            ))
        } else {
            pending().await
        }
    }
}

#[async_trait]
impl Provider for FastToolThenEndProvider {
    fn name(&self) -> &'static str {
        "fast-tool-then-end"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                "FastTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

#[async_trait]
impl Provider for TwoFastToolsThenEndProvider {
    fn name(&self) -> &'static str {
        "two-fast-tools-then-end"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index < 2 {
            Ok(streaming_tool_call_response(
                "FastTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

impl CreateThenEndProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl Provider for CreateThenEndProvider {
    fn name(&self) -> &'static str {
        "create-then-end"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests.lock().unwrap().push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_tool_call_response(
                mimir_tools::tool_names::CREATE,
                serde_json::json!({"path": "forbidden.txt", "content": "must not exist"}),
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

#[async_trait]
impl Provider for StaticTextProvider {
    fn name(&self) -> &'static str {
        "static-text"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    fn cache_hint_policy(&self) -> mimir_provider::ProviderCacheHintPolicy {
        mimir_provider::ProviderCacheHintPolicy::openai_responses()
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        Ok(streaming_text_content_response(
            &self.text,
            StopReason::EndTurn,
        ))
    }
}

#[async_trait]
impl Provider for StaticToolCallProvider {
    fn name(&self) -> &'static str {
        "static-tool-call"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        Ok(streaming_tool_call_response(
            &self.tool_name,
            self.arguments.clone(),
        ))
    }
}


#[async_trait]
impl Provider for CatalogStreamingProvider {
    fn name(&self) -> &'static str {
        "catalog-streaming"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            Ok(gated_streaming_tool_call_response(
                "CatalogTool",
                serde_json::json!({}),
                Arc::clone(&self.started),
                Arc::clone(&self.release),
            ))
        } else {
            Ok(streaming_text_content_response(
                "catalog generation complete",
                StopReason::EndTurn,
            ))
        }
    }
}


#[async_trait]
impl Provider for RetryableStreamErrorProvider {
    fn name(&self) -> &'static str {
        "retryable-stream-error"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_start_then_error_response(
                "HTTP 520: {\"error\":{\"message\":\"Provider returned error\"}}",
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

#[async_trait]
impl Provider for AlwaysRetryableStreamErrorProvider {
    fn name(&self) -> &'static str {
        "always-retryable-stream-error"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        Ok(streaming_error_response_with_retry_after(
            "HTTP 503: transient provider outage",
            Duration::ZERO,
        ))
    }
}

#[async_trait]
impl Provider for ProgressThenRetryableStreamErrorProvider {
    fn name(&self) -> &'static str {
        "progress-then-retryable-stream-error"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0 {
            Ok(streaming_text_then_error_response(
                "OpenAI-compatible stream timed out after 180s without provider data",
                true,
            ))
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}
#[async_trait]
impl Provider for ContextOverflowCheckpointProvider {
    fn name(&self) -> &'static str {
        "context-overflow-checkpoint"
    }

    fn context_window(&self, _: &str) -> u64 {
        1_000_000
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .push(request);
        let call_index = self.calls.fetch_add(1, Ordering::SeqCst);
        if call_index == 0
            && let Some(semantic_output) = self.stream_overflow_after_output
        {
            return Ok(if semantic_output {
                streaming_text_then_error_response("maximum context length exceeded", false)
            } else {
                streaming_usage_then_error_response("maximum context length exceeded")
            });
        }
        if call_index == 0 || self.always_overflow {
            Err(MimirError::ProviderStatus {
                status: 400,
                message: "maximum context length exceeded".to_string(),
            })
        } else {
            Ok(streaming_text_response(StopReason::EndTurn))
        }
    }
}

fn streaming_text_response(stop_reason: StopReason) -> CompletionStream {
    streaming_text_response_with_input(stop_reason, 10)
}

fn streaming_text_response_with_input(
    stop_reason: StopReason,
    input_tokens: u64,
) -> CompletionStream {
    streaming_text_content_response_with_input("answer", stop_reason, input_tokens)
}

fn streaming_text_content_response(text: &str, stop_reason: StopReason) -> CompletionStream {
    streaming_text_content_response_with_input(text, stop_reason, 10)
}

fn streaming_text_content_response_with_input(
    text: &str,
    stop_reason: StopReason,
    input_tokens: u64,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let text = text.to_string();
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx.send(StreamEvent::TextDelta { index: 0, text }).await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop_reason),
                usage: Some(Usage {
                    input_tokens,
                    output_tokens: 5,
                    ..Default::default()
                }),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn streaming_start_then_error_response(message: &'static str) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::Error {
                failure: classify_provider_stream_failure(message, true, None),
            })
            .await;
    });
    CompletionStream::new(rx)
}

fn streaming_usage_then_error_response(message: &'static str) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: None,
                usage: Some(Usage {
                    input_tokens: 3,
                    total_tokens: 3,
                    ..Usage::default()
                }),
            })
            .await;
        let _ = tx
            .send(StreamEvent::Error {
                failure: classify_provider_stream_failure(message, true, None),
            })
            .await;
    });
    CompletionStream::new(rx)
}

fn streaming_error_response_with_retry_after(
    message: &'static str,
    retry_after: Duration,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::Error {
                failure: classify_provider_stream_failure(message, true, Some(retry_after)),
            })
            .await;
    });
    CompletionStream::new(rx)
}

fn streaming_text_then_error_response(message: &'static str, retryable: bool) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: "partial".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: None,
                usage: Some(Usage {
                    input_tokens: 30,
                    output_tokens: 7,
                    cache_read_tokens: 20,
                    total_tokens: 37,
                    ..Usage::default()
                }),
            })
            .await;

        let _ = tx
            .send(StreamEvent::Error {
                failure: classify_provider_stream_failure(message, retryable, None),
            })
            .await;
    });
    CompletionStream::new(rx)
}

fn streaming_partial_then_pending_response(text: &'static str) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: text.to_string(),
            })
            .await;
        pending::<()>().await;
    });
    CompletionStream::new(rx)
}

fn streaming_thinking_then_pending_response() -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "thinking".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::ThinkingDelta {
                index: 0,
                thinking: "partial reasoning".to_string(),
                kind: ThinkingKind::Hidden,
            })
            .await;
        pending::<()>().await;
    });
    CompletionStream::new(rx)
}



fn streaming_tool_call_response(tool_name: &str, arguments: serde_json::Value) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let tool_name = tool_name.to_string();
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "capture".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".to_string(),
                id: Some("tool-call-1".to_string()),
                name: Some(tool_name),
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: arguments.to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                }),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}


fn gated_streaming_tool_call_response(
    tool_name: &str,
    arguments: serde_json::Value,
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    let tool_name = tool_name.to_string();
    tokio::spawn(async move {
        tx.send(StreamEvent::MessageStart {
            id: "message-1".to_string(),
            model: "capture".to_string(),
        })
        .await
        .expect("catalog stream should remain open");
        started.notify_one();
        release.notified().await;
        for event in [
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".to_string(),
                id: Some("catalog-tool-call".to_string()),
                name: Some(tool_name),
                provider_data: serde_json::Value::Null,
            },
            StreamEvent::InputJsonDelta {
                index: 0,
                partial_json: arguments.to_string(),
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                }),
            },
            StreamEvent::MessageStop,
        ] {
            tx.send(event)
                .await
                .expect("catalog stream should remain open");
        }
    });
    CompletionStream::new(rx)
}

fn review_ready_submit_input() -> serde_json::Value {
    serde_json::json!({
        "name": "formatter-plan",
        "proposal": [
            {
                "name": "Requirements",
                "content": "Add a configurable output formatter while preserving the current default behavior."
            },
            {
                "name": "Technical Design",
                "content": "Update `crates/example/src/format.rs`, the FormatOptions dispatch, and the output rendering path."
            },
            {
                "name": "Testing",
                "content": "Add unit coverage for option selection, formatted output, and default behavior."
            }
        ],
        "delivery_plan": [
            {
                "name": "Option selection",
                "description": "Introduce formatter selection and keep the current formatter as the default."
            },
            {
                "name": "Formatter execution",
                "description": "Apply the selected formatter and normalize the output."
            },
            {
                "name": "Verification",
                "description": "Run focused formatter tests and cargo check."
            }
        ]
    })
}

fn expected_plan_proposal() -> PlanProposal {
    PlanProposal {
        name: "formatter-plan".to_string(),
        tabs: vec![
            PlanTab {
                title: "Requirements".to_string(),
                body: "Add a configurable output formatter while preserving the current default behavior.".to_string(),
            },
            PlanTab {
                title: "Technical Design".to_string(),
                body: "Update `crates/example/src/format.rs`, the FormatOptions dispatch, and the output rendering path.".to_string(),
            },
            PlanTab {
                title: "Testing".to_string(),
                body: "Add unit coverage for option selection, formatted output, and default behavior.".to_string(),
            },
        ],
        delivery_steps: vec![
            PlanDeliveryStage {
                title: "Option selection".to_string(),
                body: "Introduce formatter selection and keep the current formatter as the default.".to_string(),
            },
            PlanDeliveryStage {
                title: "Formatter execution".to_string(),
                body: "Apply the selected formatter and normalize the output.".to_string(),
            },
            PlanDeliveryStage {
                title: "Verification".to_string(),
                body: "Run focused formatter tests and cargo check.".to_string(),
            },
        ],
    }
}

async fn collect_stream_events(agent: Arc<Agent>, input: &str) -> Vec<SessionEvent> {
    collect_stream_events_input(agent, RunInput::new(input)).await
}

async fn collect_stream_events_input(agent: Arc<Agent>, input: RunInput) -> Vec<SessionEvent> {
    let mut stream = agent.run_stream(input);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let done = matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(_) | RunEvent::Error(_))
        );
        events.push(event);
        if done {
            break;
        }
    }
    events
}


// Shared request/checkpoint/cancellation fixtures used across behavioral modules.
fn empty_completion_request() -> CompletionRequest {
    CompletionRequest::new("capture")
}

fn checkpoint_tool_call(id: &str, name: &str) -> Message {
    Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        arguments: serde_json::Value::Null,
        provider_data: serde_json::Value::Null,
        provider_metadata: mimir_types::ProviderMetadata::default(),
    }])
}

fn active_checkpoint_history() -> Vec<Message> {
    vec![
        Message::user("preserve this active task exactly"),
        checkpoint_tool_call("call-1", "read_file"),
        Message::tool_result("call-1", "read_file", "old output ".repeat(20_000), false),
        checkpoint_tool_call("call-2", "shell"),
        Message::tool_result("call-2", "shell", "recent output ".repeat(20_000), false),
    ]
}

async fn persist_active_checkpoint_history(
    memory: &mimir_memory::JsonlSessionStore,
    session_id: &str,
    messages: &[Message],
) {
    let mut entries = vec![mimir_memory::SessionAppendItem::Message(
        messages[0].clone(),
    )];
    entries.push(mimir_memory::SessionAppendItem::RunLifecycle(
        test_run_lifecycle("active-run", mimir_memory::RunLifecycleStatus::Started),
    ));
    entries.extend(
        messages[1..]
            .iter()
            .cloned()
            .map(mimir_memory::SessionAppendItem::Message),
    );
    memory
        .append_entries(
            session_id,
            mimir_memory::SessionAppendParent::Active,
            &entries,
        )
        .await
        .expect("active checkpoint history should persist");
}

fn assert_completed_automatic_checkpoint_events(events: &[SessionEvent]) {
    assert!(matches!(
        events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == mimir_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Running
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == mimir_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Applied
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Projection {
                usage,
                ..
            }) if usage.used_prompt_tokens > 0
        )
    }));
}

async fn run_stream_context_overflow(
    semantic_output: bool,
    session_id: &str,
) -> (
    Result<CompletionResponse>,
    ContextOverflowCheckpointProvider,
    mimir_memory::JsonlSessionStore,
) {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = ContextOverflowCheckpointProvider::streaming(semantic_output);
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, session_id, &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory.clone())
        .session_id(session_id)
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let result = stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut GuidanceQueue::new(),
        &mut ToolExecutionState::new(&agent, run_cancel.clone()),
        &active_code_selection(),
        &ExecutionController::new(None),
        &graceful_cancel,
    )
    .await;
    (result, provider, memory)
}

async fn compaction_count(memory: &mimir_memory::JsonlSessionStore, session_id: &str) -> usize {
    memory
        .load_transcript(session_id)
        .await
        .expect("transcript should load")
        .entries
        .iter()
        .filter(|entry| entry.compaction().is_some())
        .count()
}

fn assert_cancelled_assistant(message: &Message, expected_text: &str) {
    let Message::Assistant(assistant) = message else {
        panic!("expected assistant message, got {:?}", message.role());
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(message.display_text(), expected_text);
}
