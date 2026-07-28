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
use cersei_hooks::{Hook, HookContext, HookEvent, HookOutcome};
use cersei_provider::{
    CompletionRequest, CompletionStream, Provider, ProviderCapabilities, StreamAccumulator,
};
use cersei_types::{
    CerseiError, Message, MessageContent, MessageMetadata, PlanDeliveryStage, PlanProposal,
    PlanTab, ProviderFailure, Role, StreamEvent, ThinkingKind, classify_provider_stream_failure,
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
    memory: &cersei_memory::JsonlSessionStore,
    session_id: &str,
    selection: crate::turn_mode::SelectedMode,
) {
    memory
        .append_entries(
            session_id,
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::SelectedMode(selection)],
        )
        .await
        .expect("selection should persist");
}

fn test_run_lifecycle(
    run_id: &str,
    status: cersei_memory::RunLifecycleStatus,
) -> cersei_memory::SessionRunLifecycle {
    cersei_memory::SessionRunLifecycle {
        run_id: run_id.to_string(),
        status,
        prompt_command_id: "prompt-test".to_string(),
        budget_source: crate::ExecutionBudgetSource::InteractiveUnbounded,
        budget_limit_ms: None,
        started_at: "2026-07-10T00:00:00.000Z".to_string(),
        deadline_at: None,
        terminal_cause: match status {
            cersei_memory::RunLifecycleStatus::Interrupted => {
                Some(crate::ExecutionTerminalCause::ParentCancelled)
            }
            cersei_memory::RunLifecycleStatus::Cancelled => {
                Some(crate::ExecutionTerminalCause::UserCancelled)
            }
            cersei_memory::RunLifecycleStatus::Deadline => {
                Some(crate::ExecutionTerminalCause::Deadline)
            }
            cersei_memory::RunLifecycleStatus::Errored => {
                Some(crate::ExecutionTerminalCause::Error)
            }
            cersei_memory::RunLifecycleStatus::Completed => {
                Some(crate::ExecutionTerminalCause::Completed)
            }
            cersei_memory::RunLifecycleStatus::Started => None,
        },
        final_phase: (status != cersei_memory::RunLifecycleStatus::Started)
            .then_some(crate::ExecutionPhase::Unbounded),

        finished_at: (status != cersei_memory::RunLifecycleStatus::Started)
            .then(|| "2026-07-10T00:00:01.000Z".to_string()),
        consumed_ms: u64::from(status != cersei_memory::RunLifecycleStatus::Started) * 1_000,
        model_calls: u32::from(status != cersei_memory::RunLifecycleStatus::Started),
        tool_calls: 0,
    }
}
#[tokio::test]
async fn dangling_started_run_is_reconciled_as_interrupted_without_wall_clock_math() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "interrupted-run",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::RunLifecycle(
                test_run_lifecycle("old-run", cersei_memory::RunLifecycleStatus::Started),
            )],
        )
        .await
        .expect("started run should append");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory.clone())
        .session_id("interrupted-run")
        .model("model")
        .build()
        .expect("agent should build");

    reconcile_interrupted_run(&agent)
        .await
        .expect("reconciliation should succeed");
    let projection = memory
        .project_session("interrupted-run", cersei_memory::SessionLeafTarget::Default)
        .await
        .expect("reconciled run should project");
    let lifecycle = projection
        .run_lifecycle
        .as_ref()
        .expect("run should remain projected");
    assert_eq!(
        lifecycle.status,
        cersei_memory::RunLifecycleStatus::Interrupted
    );

    assert_eq!(
        lifecycle.terminal_cause,
        Some(crate::ExecutionTerminalCause::ParentCancelled)
    );
    assert_eq!(
        lifecycle.final_phase,
        Some(crate::ExecutionPhase::Unbounded)
    );
    assert_eq!(lifecycle.consumed_ms, 0);
    assert_eq!(lifecycle.model_calls, 0);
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

#[test]
fn prompt_command_terminal_status_matches_run_result() {
    let output = AgentOutput {
        message: Message::assistant("done"),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 1,
        tool_calls: Vec::new(),
        execution: crate::ExecutionController::new(None)
            .finish(crate::ExecutionTerminalCause::Completed),
    };
    assert_eq!(
        prompt_command_terminal_status(&Ok(output.clone())),
        PromptCommandStatus::Completed
    );

    let mut cancelled = output;
    cancelled.stop_reason = StopReason::Cancelled;
    assert_eq!(
        prompt_command_terminal_status(&Ok(cancelled)),
        PromptCommandStatus::Cancelled
    );
    assert_eq!(
        prompt_command_terminal_status(&Err(CerseiError::Cancelled)),
        PromptCommandStatus::Cancelled
    );
    assert_eq!(
        prompt_command_terminal_status(&Err(CerseiError::Tool("failed".to_string()))),
        PromptCommandStatus::Errored
    );
}

#[test]
fn status_reminder_cadence_is_one_shot_until_a_successful_update() {
    let mut cadence = StatusReminderCadence::default();

    cadence.record_tool_batch(false, true);
    assert!(!cadence.should_attach(StatusSnapshotKind::Absent));
    cadence.record_tool_batch(false, true);
    assert!(cadence.should_attach(StatusSnapshotKind::Absent));

    cadence.reminded = true;
    cadence.record_tool_batch(false, true);
    assert!(!cadence.should_attach(StatusSnapshotKind::Absent));

    cadence.record_tool_batch(true, false);
    assert!(!cadence.reminded);
    assert!(!cadence.should_attach(StatusSnapshotKind::Absent));
}

#[test]
fn status_reminder_uses_the_longer_active_snapshot_cadence() {
    let mut cadence = StatusReminderCadence::default();

    for _ in 0..3 {
        cadence.record_tool_batch(false, true);
    }
    assert!(!cadence.should_attach(StatusSnapshotKind::Active));
    cadence.record_tool_batch(false, true);
    assert!(cadence.should_attach(StatusSnapshotKind::Active));
    assert!(!cadence.should_attach(StatusSnapshotKind::Terminal));
}

#[test]
fn status_reminder_excludes_control_only_tools_from_substantive_work() {
    for name in [
        cersei_tools::tool_names::UPDATE_STATUS,
        cersei_tools::tool_names::ASK_USER,
        cersei_tools::tool_names::SUBMIT,
        cersei_tools::tool_names::INTERMEDIATE_ANSWER,
    ] {
        assert!(!is_substantive_tool_name(name), "{name}");
    }
    assert!(is_substantive_tool_name(cersei_tools::tool_names::SHELL));
}

#[test]
fn terminal_status_boundary_preserves_snapshot_until_routing() {
    use cersei_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};

    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let terminal = StatusSnapshot {
        analysis: None,
        items: vec![StatusItem {
            step: "Done".to_string(),
            active_form: "Finishing work".to_string(),
            status: StatusItemStatus::Completed,
            blocked_by: vec![],
        }],
        next_step: None,
    };

    agent
        .runtime
        .tool_runtime
        .set_status_update(terminal.clone());
    assert!(!terminal_status_boundary_for_run(
        &agent,
        &RunInput::new("")
    ));
    assert!(!terminal_status_boundary_for_run(
        &agent,
        &RunInput::new("Draft a plan").with_task_intent(TaskIntent::PlanDraft),
    ));
    assert!(terminal_status_boundary_for_run(
        &agent,
        &RunInput::new("Start the next task")
    ));
    assert_eq!(
        agent.runtime.tool_runtime.get_status_update(),
        Some(terminal)
    );
}

#[tokio::test]
async fn non_empty_build_run_clears_terminal_status_restored_from_cold_history() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "cold-terminal-status",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("finish old work")),
                cersei_memory::SessionAppendItem::Message(checkpoint_tool_call(
                    "status-old",
                    cersei_tools::tool_names::UPDATE_STATUS,
                )),
                cersei_memory::SessionAppendItem::Message(Message::tool_result_with_details(
                    "status-old",
                    cersei_tools::tool_names::UPDATE_STATUS,
                    cersei_types::ToolResultContent::Text("Status updated".to_string()),
                    false,
                    serde_json::json!({
                        "tool": cersei_tools::tool_names::UPDATE_STATUS,
                        "items": [{"step": "Old work", "active_form": "Finishing old work", "status": "completed", "blocked_by": []}],
                        "completed": 1,
                        "total": 1
                    }),
                )),
            ],
        )
        .await
        .expect("terminal status history should append");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory.clone())
        .session_id("cold-terminal-status")
        .model("model")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("start the next task"))
        .await
        .expect("new build run should complete");

    assert!(agent.runtime.tool_runtime.get_status_update().is_none());

    let restored_history = memory
        .load("cold-terminal-status")
        .await
        .expect("updated history should load");
    let restored_agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("restored agent should build");
    restored_agent.restore_status_state(&restored_history);
    assert!(
        restored_agent
            .runtime
            .tool_runtime
            .get_status_update()
            .is_none()
    );
}

#[tokio::test(start_paused = true)]
async fn finalization_transitions_remove_status_reminder_guidance() {
    let mut request_kind = ModelRequestKind::Ordinary;
    let mut guidance = vec![RequestGuidance::StatusReminder];
    let mut names = guidance_trace_names(&guidance);

    enter_finalization(&mut request_kind, &mut guidance, &mut names, None);
    assert_eq!(guidance, vec![RequestGuidance::Finalization]);
    assert_eq!(names, vec!["finalization"]);

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(95)).await;
    assert!(execution.snapshot().work_cutoff_reached);
    request_kind = ModelRequestKind::Ordinary;
    guidance = vec![RequestGuidance::StatusReminder];
    names = guidance_trace_names(&guidance);

    promote_to_finalization(&execution, &mut request_kind, &mut guidance, &mut names);
    assert_eq!(guidance, vec![RequestGuidance::Finalization]);
    assert_eq!(names, vec!["finalization"]);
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
struct PartialPendingProvider {
    calls: Arc<AtomicUsize>,
}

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
struct AdvanceThenFinalizeProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
    calls: Arc<AtomicUsize>,
}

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
    advance_before_overflow: bool,
    stream_overflow_after_output: Option<bool>,
}

impl ContextOverflowCheckpointProvider {
    fn new(always_overflow: bool) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            calls: Arc::new(AtomicUsize::new(0)),
            always_overflow,
            advance_before_overflow: false,
            stream_overflow_after_output: None,
        }
    }

    fn crossing_cutoff() -> Self {
        Self {
            advance_before_overflow: true,
            ..Self::new(false)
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
struct FastTool;
struct SlowTool;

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

#[derive(Clone, Default)]
struct FailingProvider {
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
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

impl AdvanceThenFinalizeProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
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

impl FailingProvider {
    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests
            .lock()
            .expect("request capture mutex should not be poisoned")
            .clone()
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
impl cersei_tools::Tool for UnavailableReadTool {
    fn name(&self) -> &'static str {
        "UnavailableRead"
    }

    fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
        cersei_tools::ToolDisplayKind::FileRead
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    fn permission_level(&self) -> cersei_tools::PermissionLevel {
        cersei_tools::PermissionLevel::ReadOnly
    }

    fn is_available(&self) -> bool {
        false
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &cersei_tools::ToolContext,
    ) -> cersei_tools::ToolResult {
        cersei_tools::ToolResult::success("unused")
    }
}

#[async_trait]
impl cersei_tools::Tool for FastTool {
    fn name(&self) -> &'static str {
        "FastTool"
    }

    fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
        cersei_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &cersei_tools::ToolContext,
    ) -> cersei_tools::ToolResult {
        cersei_tools::ToolResult::success("fast tool complete")
    }
}

#[async_trait]
impl cersei_tools::Tool for SlowTool {
    fn name(&self) -> &'static str {
        "SlowTool"
    }

    fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
        cersei_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &cersei_tools::ToolContext,
    ) -> cersei_tools::ToolResult {
        pending().await
    }
}

#[async_trait]
impl cersei_tools::Tool for ControlledTool {
    fn name(&self) -> &'static str {
        "ControlledTool"
    }

    fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
        cersei_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &cersei_tools::ToolContext,
    ) -> cersei_tools::ToolResult {
        self.release.notified().await;
        cersei_tools::ToolResult::success("controlled tool complete")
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

impl Provider for AdvanceThenFinalizeProvider {
    fn name(&self) -> &'static str {
        "advance-then-finalize"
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
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            tokio::time::advance(Duration::from_secs(91)).await;
            Ok(streaming_tool_call_response(
                "FastTool",
                serde_json::json!({}),
            ))
        } else {
            Ok(streaming_text_content_response(
                "finalized result",
                StopReason::EndTurn,
            ))
        }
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
                cersei_tools::tool_names::CREATE,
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
impl Provider for FailingProvider {
    fn name(&self) -> &'static str {
        "failing"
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
        Err(CerseiError::Provider("router unavailable".to_string()))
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
        if call_index == 0 && self.advance_before_overflow {
            tokio::time::advance(Duration::from_secs(91)).await;
        }
        if call_index == 0
            && let Some(semantic_output) = self.stream_overflow_after_output
        {
            return Ok(if semantic_output {
                streaming_text_then_error_response("maximum context length exceeded", false)
            } else {
                streaming_start_then_error_response("maximum context length exceeded")
            });
        }
        if call_index == 0 || self.always_overflow {
            Err(CerseiError::ProviderStatus {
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

#[tokio::test]
async fn run_emits_sparse_execution_lifecycle_in_order() {
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;
    let execution_events = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Run(RunEvent::ExecutionStarted(snapshot)) => {
                Some(("started", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionPhaseChanged(snapshot)) => {
                Some(("phase", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                Some(("finished", summary.final_phase))
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        execution_events,
        [
            ("started", crate::ExecutionPhase::Unbounded),
            ("finished", crate::ExecutionPhase::Unbounded),
        ]
    );
    let finished = events
        .iter()
        .position(|event| matches!(event, SessionEvent::Run(RunEvent::ExecutionFinished(_))))
        .expect("execution finish event should be emitted");
    let complete = events
        .iter()
        .position(|event| matches!(event, SessionEvent::Run(RunEvent::Complete(_))))
        .expect("run completion event should be emitted");
    assert!(finished < complete);
}

#[tokio::test]
async fn typed_file_change_advances_phase_event_and_next_request_context() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let provider = CreateThenEndProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(cersei_tools::file_create::CreateFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build"),
    );
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let events = collect_stream_events_input(
        agent,
        RunInput::new("create the file").with_execution_window(window),
    )
    .await;
    let execution_events = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Run(RunEvent::ExecutionStarted(snapshot)) => {
                Some(("started", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionPhaseChanged(snapshot)) => {
                Some(("phase", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                Some(("finished", summary.final_phase))
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        execution_events,
        [
            ("started", crate::ExecutionPhase::Explore),
            ("phase", crate::ExecutionPhase::Implement),
            ("finished", crate::ExecutionPhase::Implement),
        ]
    );
    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .request_context
            .as_deref()
            .is_some_and(|context| {
                context.contains("phase implement")
                    && context.contains("focus on the requested result using established evidence")
            })
    );
}

#[tokio::test]
async fn checkpoint_sync_precedes_new_user_message_and_run_start_persistence() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "checkpoint-order",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user(format!(
                    "{}MANUAL_RAW_USER_TAIL",
                    "old task ".repeat(2_000)
                ))),
                cersei_memory::SessionAppendItem::Message(Message::assistant_with_metadata(
                    MessageContent::Text(format!(
                        "{}MANUAL_RAW_ASSISTANT_TAIL",
                        "old outcome ".repeat(1_000)
                    )),
                    MessageMetadata {
                        usage: Some(Usage {
                            input_tokens: 30,
                            output_tokens: 12,
                            ..Usage::default()
                        }),
                        ..MessageMetadata::default()
                    },
                )),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "old-run",
                    cersei_memory::RunLifecycleStatus::Completed,
                )),
            ],
        )
        .await
        .expect("completed history should append");
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("checkpoint-order")
            .model("model")
            .build()
            .expect("agent should build"),
    );
    agent
        .compress_history(&CancellationToken::new())
        .await
        .expect("history compression should succeed");
    assert_eq!(agent.usage().input_tokens, 30);
    assert_eq!(agent.usage().output_tokens, 12);

    let events = collect_stream_events(Arc::clone(&agent), "new task").await;
    assert!(matches!(
        events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));
    assert_eq!(agent.usage().input_tokens, 40);
    assert_eq!(agent.usage().output_tokens, 17);
    let transcript = memory
        .load_transcript("checkpoint-order")
        .await
        .expect("transcript should load");
    let checkpoint_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("checkpoint should persist");
    let user_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry.message().is_some_and(|message| {
                message.role() == Role::User && message.display_text().contains("new task")
            })
        })
        .expect("new user message should persist");
    let run_start_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .run_lifecycle()
                .is_some_and(|run| run.status == cersei_memory::RunLifecycleStatus::Started)
        })
        .expect("run start should persist");
    assert!(checkpoint_index < user_index);
    assert!(user_index < run_start_index);

    let requests = provider.requests();
    let request = requests.last().expect("agent request should be captured");
    let model_context = request
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(model_context.contains("History processor:"));
    assert!(model_context.contains("new task"));
    assert!(!model_context.contains("MANUAL_RAW_USER_TAIL"));
    assert!(!model_context.contains("MANUAL_RAW_ASSISTANT_TAIL"));
}

#[tokio::test]
async fn completed_history_stays_uncompressed_for_every_input_kind_below_pressure() {
    let completion = cersei_types::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        cersei_types::SubagentRunStatus::Completed,
        "Found the call graph",
    );
    let inputs = [
        ("fresh", RunInput::new("next prompt")),
        ("ask", RunInput::ask_mode("what changed?")),
        (
            "continue",
            RunInput::continue_task("tighten the current fix"),
        ),
        (
            "realtime",
            RunInput::new("steer the current fix").realtime_follow_up(),
        ),
        (
            "subagent",
            RunInput::subagent_completion_follow_up([completion]),
        ),
    ];

    for (kind, input) in inputs {
        let memory = cersei_memory::JsonlSessionStore::temporary();
        let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
        let agent = Arc::new(
            Agent::builder()
                .provider(provider)
                .memory(memory.clone())
                .session_id(kind)
                .model("model")
                .build()
                .expect("agent should build"),
        );

        let first = collect_stream_events(Arc::clone(&agent), "initial task").await;
        assert!(matches!(
            first.last(),
            Some(SessionEvent::Run(RunEvent::Complete(_)))
        ));
        let next = collect_stream_events_input(agent, input).await;
        assert!(
            next.iter().all(|event| {
                !matches!(
                    event,
                    SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                        if checkpoint.trigger == cersei_memory::SessionCompactionTrigger::Automatic
                            && checkpoint.phase == crate::HistoryCheckpointPhase::Applied
                )
            }),
            "input kind {kind} unexpectedly applied a checkpoint: {next:?}"
        );

        let transcript = memory
            .load_transcript(kind)
            .await
            .expect("transcript should load");
        assert_eq!(
            transcript
                .entries
                .iter()
                .filter_map(cersei_memory::SessionEntry::compaction)
                .count(),
            0,
            "input kind {kind}"
        );
    }
}

#[tokio::test]
async fn prepared_checkpoint_uses_cas_when_the_session_changes() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_input_tokens(
                [StopReason::EndTurn, StopReason::EndTurn],
                116_000,
            ))
            .memory(memory.clone())
            .session_id("automatic-cas")
            .model("model")
            .build()
            .expect("agent should build"),
    );

    collect_stream_events(Arc::clone(&agent), "initial task").await;
    memory
        .append_entries(
            "automatic-cas",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::Message(
                Message::assistant("external session update"),
            )],
        )
        .await
        .expect("external update should persist");

    let next = collect_stream_events(agent, "next prompt").await;
    assert!(next.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == cersei_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Skipped
        )
    }));
    assert_eq!(
        memory
            .load_transcript("automatic-cas")
            .await
            .expect("transcript should load")
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::compaction)
            .count(),
        0
    );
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
                if checkpoint.trigger == cersei_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Running
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == cersei_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Applied
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Projection {
                input_token_estimate,
                ..
            }) if *input_token_estimate > 0
        )
    }));
}

#[tokio::test]
async fn completed_run_preparation_changes_the_next_provider_request() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider =
        CapturingProvider::with_input_tokens([StopReason::EndTurn, StopReason::EndTurn], 116_000);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("automatic-request-projection")
            .model("model")
            .build()
            .expect("agent should build"),
    );

    let raw_task = format!("{}AUTO_RAW_TAIL", "raw history ".repeat(4_000));
    let first_events = collect_stream_events(Arc::clone(&agent), &raw_task).await;

    let first_request_context = provider
        .requests()
        .first()
        .expect("first request should be captured")
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(first_request_context.contains("AUTO_RAW_TAIL"));
    assert!(matches!(
        first_events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));

    // Preparation starts after completed-run persistence and is synchronized by the next run.
    let second_events = collect_stream_events(Arc::clone(&agent), "automatic next task").await;
    assert_completed_automatic_checkpoint_events(&second_events);

    let requests = provider.requests();
    let request = requests.last().expect("next request should be captured");
    let model_context = request
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(model_context.contains("History processor:"));

    assert!(model_context.contains("## PREVIOUS TASKS"));
    assert!(model_context.contains("\"request\":"));
    assert!(model_context.contains("automatic next task"));
    assert!(!model_context.contains("AUTO_RAW_TAIL"));
    assert!(request.messages.iter().any(|message| {
        message.role() == Role::Assistant && message.display_text() == "answer"
    }));

    assert!(!model_context.contains("Prompt command"));
    assert!(!model_context.contains("fingerprint="));

    let projection = memory
        .project_session(
            "automatic-request-projection",
            cersei_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("automatic projection should load");
    assert!(projection.projected_entries.iter().any(|entry| {
        matches!(entry, cersei_memory::ProjectedSessionEntry::Compaction(compaction)
            if compaction.compaction.trigger
                == cersei_memory::SessionCompactionTrigger::Automatic)
    }));

    let transcript = memory
        .load_transcript("automatic-request-projection")
        .await
        .expect("full transcript should load");
    let visible_context = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::message)
        .map(Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(visible_context.contains("AUTO_RAW_TAIL"));
    assert!(visible_context.contains("automatic next task"));
    assert_eq!(agent.usage().input_tokens, 232_000);
    assert_eq!(agent.usage().output_tokens, 10);
}
#[tokio::test]
async fn cold_reopen_applies_one_incremental_checkpoint_before_incoming_user_turn() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "cold-checkpoint",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user(
                    "completed task ".repeat(20_000),
                )),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    cersei_memory::RunLifecycleStatus::Started,
                )),
                cersei_memory::SessionAppendItem::Message(Message::assistant("completed facts")),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    cersei_memory::RunLifecycleStatus::Completed,
                )),
            ],
        )
        .await
        .expect("completed history should persist");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_context_window(
                [StopReason::EndTurn],
                10_000,
            ))
            .memory(memory.clone())
            .session_id("cold-checkpoint")
            .model("model")
            .build()
            .expect("reopened agent should build"),
    );

    let events = collect_stream_events(agent, "incoming task").await;
    assert!(matches!(
        events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));
    let transcript = memory
        .load_transcript("cold-checkpoint")
        .await
        .expect("reopened transcript should load");
    let compactions = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .collect::<Vec<_>>();
    assert_eq!(compactions.len(), 1);
    assert_eq!(
        compactions[0].trigger,
        cersei_memory::SessionCompactionTrigger::Automatic
    );
    assert_eq!(compactions[0].messages.len(), 2);
    let checkpoint_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("automatic checkpoint should persist");
    let incoming_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .message()
                .is_some_and(|message| message.display_text() == "incoming task")
        })
        .expect("incoming task should persist");
    assert!(checkpoint_index < incoming_index);
}

#[tokio::test]
async fn prospective_user_message_can_cross_the_checkpoint_threshold() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "prospective-checkpoint",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user(
                    "completed task ".repeat(1_000),
                )),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    cersei_memory::RunLifecycleStatus::Started,
                )),
                cersei_memory::SessionAppendItem::Message(Message::assistant("completed facts")),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    cersei_memory::RunLifecycleStatus::Completed,
                )),
            ],
        )
        .await
        .expect("completed history should persist");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_context_window(
                [StopReason::EndTurn],
                10_000,
            ))
            .memory(memory.clone())
            .session_id("prospective-checkpoint")
            .model("model")
            .build()
            .expect("reopened agent should build"),
    );

    let events = collect_stream_events(agent, &"incoming task ".repeat(20_000)).await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == cersei_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Applied
        )
    }));
    let transcript = memory
        .load_transcript("prospective-checkpoint")
        .await
        .expect("transcript should load");
    let checkpoint_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("prospective pressure should checkpoint");
    let incoming_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry.message().is_some_and(|message| {
                message
                    .display_text()
                    .starts_with("incoming task incoming task")
            })
        })
        .expect("incoming task should persist");
    assert!(checkpoint_index < incoming_index);
}

#[tokio::test]
async fn cold_reopen_never_processes_an_unfinished_latest_run() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "unfinished-reopen",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("completed task")),
                cersei_memory::SessionAppendItem::Message(Message::assistant("completed facts")),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    cersei_memory::RunLifecycleStatus::Completed,
                )),
                cersei_memory::SessionAppendItem::Message(Message::user("unfinished task")),
                cersei_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "unfinished-run",
                    cersei_memory::RunLifecycleStatus::Started,
                )),
                cersei_memory::SessionAppendItem::Message(Message::assistant("partial work")),
            ],
        )
        .await
        .expect("unfinished history should persist");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("unfinished-reopen")
            .model("model")
            .build()
            .expect("reopened agent should build"),
    );

    collect_stream_events(agent, "incoming task").await;

    let transcript = memory
        .load_transcript("unfinished-reopen")
        .await
        .expect("reopened transcript should load");
    assert!(
        transcript
            .entries
            .iter()
            .all(|entry| entry.compaction().is_none())
    );
}

#[tokio::test]
async fn two_automatic_processing_cycles_keep_older_and_later_task_facts() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_input_tokens(
                [
                    StopReason::EndTurn,
                    StopReason::EndTurn,
                    StopReason::EndTurn,
                ],
                116_000,
            ))
            .memory(memory.clone())
            .session_id("two-automatic-cycles")
            .model("model")
            .build()
            .expect("agent should build"),
    );

    collect_stream_events(Arc::clone(&agent), "older actionable task").await;
    collect_stream_events(Arc::clone(&agent), "later actionable task").await;
    collect_stream_events(agent, "third task").await;

    let transcript = memory
        .load_transcript("two-automatic-cycles")
        .await
        .expect("transcript should load");
    let summaries = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::compaction)
        .map(|compaction| compaction.messages[0].model_text())
        .collect::<Vec<_>>();

    assert_eq!(summaries.len(), 2);
    assert!(summaries[1].contains("older actionable task"));
    assert!(summaries[1].contains("later actionable task"));
}

#[test]
fn hidden_subagent_completion_does_not_gain_visible_fallback_text() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let completion = crate::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        crate::SubagentRunStatus::Completed,
        "Found the call graph",
    );

    let input = effective_input_for_run(
        &agent,
        RunInput::subagent_completion_follow_up([completion]),
    );

    assert!(input.visible_text().is_empty());
    assert_eq!(input.subagent_completions().len(), 1);
    assert_eq!(
        effective_input_for_run(&agent, RunInput::continue_task("")).visible_text(),
        CONTINUE_TASK_FALLBACK
    );
}

#[tokio::test]
async fn hidden_subagent_completion_persists_without_a_visible_user_turn() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("completion-persistence")
            .build()
            .expect("agent should build"),
    );
    let completion = crate::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        crate::SubagentRunStatus::Completed,
        "Found the call graph",
    );

    let events =
        collect_stream_events_input(agent, RunInput::subagent_completion_follow_up([completion]))
            .await;
    assert!(
        matches!(
            events.last(),
            Some(SessionEvent::Run(RunEvent::Complete(_)))
        ),
        "{events:?}"
    );

    let messages = memory
        .load("completion-persistence")
        .await
        .expect("persisted completion history should load");
    let user = messages
        .iter()
        .find(|message| message.role() == Role::User)
        .expect("completion context should persist as a user-role model message");

    assert!(user.display_text().is_empty());
    assert!(user.model_text().contains("<subagent_completion>"));
    assert!(user.model_text().contains("agent-42"));
    assert!(!user.model_text().contains("[SUBAGENT_COMPLETION]"));
}

#[tokio::test]
async fn usage_events_do_not_invent_model_cost() {
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .model("claude-sonnet-4-6")
            .session_id("cost-session")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;
    let Some((turn_cost, cumulative_cost, input_tokens, output_tokens, reasoning_tokens)) =
        events.iter().find_map(|event| {
            if let SessionEvent::Usage(UsageEvent::Cumulative {
                turn_cost,
                cumulative_cost,
                input_tokens,
                output_tokens,
                reasoning_tokens,
                ..
            }) = event
            {
                Some((
                    *turn_cost,
                    *cumulative_cost,
                    *input_tokens,
                    *output_tokens,
                    *reasoning_tokens,
                ))
            } else {
                None
            }
        })
    else {
        panic!("cumulative usage event should be emitted");
    };

    assert_eq!(input_tokens, 10);
    assert_eq!(output_tokens, 5);
    assert_eq!(reasoning_tokens, 0);
    assert!(turn_cost.abs() < f64::EPSILON);
    assert!(cumulative_cost.abs() < f64::EPSILON);
}

fn empty_completion_request() -> CompletionRequest {
    CompletionRequest::new("capture")
}

#[tokio::test]
async fn accepted_plan_intent_is_request_local_system_text() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .system_prompt("base")
        .build()
        .expect("agent should build");

    run_agent(
        &agent,
        RunInput::accepted_plan_artifact(
            "# Plan\nShip the typed plan protocol",
            crate::AcceptedPlanContext::CurrentSession,
            cersei_types::PlanArtifactIdentity::new("typed-plan", "typed-plan", "typed plan"),
        ),
    )
    .await
    .expect("agent should complete");

    let requests = captured.requests();
    let system = requests[0]
        .system
        .as_deref()
        .expect("accepted plan intent should be system text");
    assert!(system.contains("base"));
    assert!(system.contains("The user accepted the saved plan"));
    assert!(system.contains("[CURRENT_SESSION_PLAN]\n# Plan\nShip the typed plan protocol"));
    assert!(system.contains("Active mode: [CODE]"));
    assert!(!system.contains("Selected-mode set"));
    assert!(agent.messages().iter().all(|message| {
        !message
            .display_text()
            .contains("# Plan\nShip the typed plan protocol")
    }));
}

#[tokio::test]
async fn mode_selection_only_session_history_restore_remembers_mode_selection() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    memory
        .append_entries(
            "selection-only-session",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::SelectedMode(selection)],
        )
        .await
        .expect("selection should persist");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("selection-only-session")
        .build()
        .expect("agent should build");

    super::super::history::load_session_history_silent(&agent)
        .await
        .expect("history should load");

    assert_eq!(agent.selected_mode(), Some(selection));
    assert_eq!(agent.mode(), SessionMode::Build);
}

#[tokio::test]
async fn default_build_selection_overrides_incompatible_persisted_plan_selection() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "persisted-plan-session",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::SelectedMode(
                selected_mode(
                    crate::turn_mode::TurnMode::Plan,
                    crate::turn_mode::ModeSelectionOrigin::Persisted,
                ),
            )],
        )
        .await
        .expect("selection should persist");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("persisted-plan-session")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("continue in build mode"))
        .await
        .expect("agent should complete");

    assert_eq!(agent.mode(), SessionMode::Build);
    assert_eq!(agent.selected_mode(), Some(active_code_selection()));
}

#[tokio::test]
async fn normal_prompt_routes_after_loading_persisted_mode_selection() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Chat),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    memory
        .append_entries(
            "persisted-chat-session",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::SelectedMode(selection)],
        )
        .await
        .expect("selection should persist");
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router_provider,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .memory(memory)
            .session_id("persisted-chat-session")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "continue").await;

    assert_eq!(captured_router.requests().len(), 1);
    let router_context = captured_router.requests()[0].messages[0].display_text();
    assert!(router_context.contains("Current mode: [CHAT]"));
    assert_eq!(captured.requests().len(), 1);
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) if summary.model_calls == 2
        )
    }));

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if *selected == selected_mode(
                    crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                    crate::turn_mode::ModeSelectionOrigin::Router,
                )
        )
    }));
}

#[tokio::test]
async fn hidden_subagent_completion_reuses_enabled_brainstorm_without_side_effects() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    persist_test_mode(&memory, "completion-reuse", selection).await;
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .memory(memory.clone())
            .session_id("completion-reuse")
            .brainstorm_mode_enabled(true)
            .build()
            .expect("agent should build"),
    );
    let classifier_calls_before = captured_router.requests().len();

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::subagent_completion_follow_up([completed_subagent()]),
    )
    .await;

    assert_eq!(captured_router.requests().len(), classifier_calls_before);
    assert_eq!(captured.requests().len(), 1);
    assert!(
        captured.requests()[0]
            .system
            .as_deref()
            .is_some_and(|system| system.contains("Active mode: [BRAINSTORM]"))
    );
    assert_eq!(agent.selected_mode(), Some(selection));
    assert!(
        events
            .iter()
            .all(|event| { !matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { .. })) })
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) if summary.model_calls == 1
        )
    }));

    let transcript = memory
        .load_transcript("completion-reuse")
        .await
        .expect("transcript should load");
    assert_eq!(
        transcript
            .entries
            .iter()
            .filter(|entry| entry.selected_mode().is_some())
            .count(),
        1
    );
}

#[tokio::test]
async fn visible_continue_still_reroutes_an_active_mode() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .brainstorm_mode_enabled(true)
            .build()
            .expect("agent should build"),
    );
    agent.remember_selected_mode(selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    ));

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::continue_task("Apply the completed subagent findings"),
    )
    .await;

    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(
        captured.requests()[0]
            .system
            .as_deref()
            .is_some_and(|system| system.contains("Active mode: [CODE]"))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if selected.mode()
                    == crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code)
        )
    }));
}

#[tokio::test]
async fn hidden_subagent_completion_reroutes_when_brainstorm_is_disabled() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );
    agent.remember_selected_mode(selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    ));

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::subagent_completion_follow_up([completed_subagent()]),
    )
    .await;

    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if selected.mode()
                    == crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code)
        )
    }));
}

#[tokio::test]
async fn hidden_subagent_completion_falls_back_from_incompatible_active_mode() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    persist_test_mode(
        &memory,
        "incompatible-completion",
        selected_mode(
            crate::turn_mode::TurnMode::Plan,
            crate::turn_mode::ModeSelectionOrigin::Persisted,
        ),
    )
    .await;
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory)
            .session_id("incompatible-completion")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::subagent_completion_follow_up([completed_subagent()]),
    )
    .await;

    assert_eq!(captured.requests().len(), 1);
    assert!(
        captured.requests()[0]
            .system
            .as_deref()
            .is_some_and(|system| system.contains("Active mode: [CODE]"))
    );
    assert_eq!(agent.selected_mode(), Some(active_code_selection()));
    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. }) if *selected == active_code_selection())
    }));
}

#[tokio::test(start_paused = true)]
async fn mode_router_obeys_work_cutoff_and_counts_admitted_call() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = PendingProvider::default();
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let events = collect_stream_events_input(
        agent,
        RunInput::new("route within deadline").with_execution_window(window),
    )
    .await;

    assert_eq!(captured_router.calls(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) if summary.model_calls == 2
        )
    }));
}

#[test]
fn auto_routed_build_prompt_intents_are_not_request_local_locks() {
    for input in [
        RunInput::new("fresh"),
        RunInput::ask_mode("explain it"),
        RunInput::continue_task("fix it"),
        RunInput::new("new constraint").realtime_follow_up(),
    ] {
        assert!(request_local_mode_selection(&input, SessionMode::Build).is_none());
    }

    let brainstorm = RunInput::new("brainstorm explicitly").with_task_intent(TaskIntent::Mode {
        mode: crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
    });
    let (selection, origin) = request_local_mode_selection(&brainstorm, SessionMode::Build)
        .expect("explicit Brainstorm should remain explicit");
    assert_eq!(
        selection.single_mode(),
        Some(crate::turn_mode::TurnMode::Build(
            crate::turn_mode::BuildSubmode::Brainstorm
        ))
    );
    assert_eq!(origin, crate::turn_mode::ModeSelectionOrigin::Requested);

    let plan = RunInput::new("draft a plan").with_task_intent(TaskIntent::PlanDraft);
    let (selection, origin) = request_local_mode_selection(&plan, SessionMode::Build)
        .expect("explicit Plan should remain explicit");
    assert_eq!(
        selection.single_mode(),
        Some(crate::turn_mode::TurnMode::Plan)
    );
    assert_eq!(origin, crate::turn_mode::ModeSelectionOrigin::Requested);
}

#[tokio::test]
async fn failed_test_fix_continuation_reroutes_to_code_with_edit_tools() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .checkpoint(
            "failed-test-continuation",
            &[Message::user("run the tests")],
            &[],
        )
        .await
        .expect("history should checkpoint");
    let persisted = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::RunVerify),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    memory
        .append_entries(
            "failed-test-continuation",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::SelectedMode(persisted)],
        )
        .await
        .expect("selection should persist");
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router_provider,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .memory(memory)
            .session_id("failed-test-continuation")
            .build()
            .expect("agent should build"),
    );
    agent.runtime.tool_runtime.record_runtime_observation(
        cersei_tools::RuntimeObservation::new(
            cersei_tools::RuntimeObservationKind::Shell,
            "shell",
            "shell exited 101: cargo test -p cersei-agent",
        )
        .with_error(true),
    );

    let events =
        collect_stream_events_input(Arc::clone(&agent), RunInput::continue_task("fix it")).await;

    let router_requests = captured_router.requests();
    assert_eq!(router_requests.len(), 1);
    let routing_context = router_requests[0].messages[0].display_text();
    assert!(routing_context.contains("Request kind: continue"));
    assert!(routing_context.contains("Current mode: [RUN_VERIFY]"));
    assert!(routing_context.contains("Latest command outcome: failed"));
    assert!(routing_context.contains("cargo test -p cersei-agent"));
    assert!(
        captured.requests()[0]
            .tools
            .iter()
            .any(|tool| tool.name == cersei_tools::tool_names::EDIT_FILE)
    );
    let selected = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
        crate::turn_mode::ModeSelectionOrigin::Router,
    );
    assert_eq!(agent.selected_mode(), Some(selected));
    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { selected: event_selection, .. }) if *event_selection == selected)
    }));
}

#[tokio::test]
async fn realtime_follow_up_is_routed_from_the_latest_request() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router_provider,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );

    collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::new("apply this constraint").realtime_follow_up(),
    )
    .await;

    assert_eq!(captured_router.requests().len(), 1);
    assert!(
        captured_router.requests()[0].messages[0]
            .display_text()
            .contains("Request kind: realtime_follow_up")
    );
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
}

#[tokio::test]
async fn explanation_only_ask_follow_up_can_route_to_investigate() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [INVESTIGATE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router_provider,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );
    agent.runtime.tool_runtime.record_runtime_observation(
        cersei_tools::RuntimeObservation::new(
            cersei_tools::RuntimeObservationKind::Shell,
            "shell",
            "shell exited 101: cargo test",
        )
        .with_error(true),
    );

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::ask_mode("explain why the test failed"),
    )
    .await;

    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Investigate),
        crate::turn_mode::ModeSelectionOrigin::Router,
    );
    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert_eq!(agent.selected_mode(), Some(selection));
    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. }) if *selected == selection)
    }));
}

#[tokio::test]
async fn end_turn_after_tool_use_does_not_force_depth_retry() {
    let provider = CapturingProvider::new([StopReason::ToolUse, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("what is auto dream feature for?"))
        .await
        .expect("agent should complete");

    assert_eq!(captured.requests().len(), 2);
    assert_eq!(output.turns, 2);
    assert_eq!(output.stop_reason, StopReason::EndTurn);
}

#[tokio::test]
async fn status_reminder_joins_the_existing_request_after_two_substantive_batches() {
    let provider = TwoFastToolsThenEndProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(FastTool)
        .tool(cersei_tools::status_update::StatusUpdateTool)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("complete a multi-step task"))
        .await
        .expect("agent should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 3, "the reminder must not create a request");
    assert_eq!(output.turns, 3);
    let reminders = requests
        .iter()
        .filter(|request| {
            request.system.as_deref().is_some_and(|system| {
                system.contains("Never replace an otherwise-ready final response")
            })
        })
        .count();
    assert_eq!(reminders, 1);
    assert!(requests[2].system.as_deref().is_some_and(|system| {
        system.contains("Never replace an otherwise-ready final response")
    }));
}

#[tokio::test]
async fn fake_provider_leaked_minimax_control_protocol_is_terminal_error() {
    let raw_protocol =
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"shell\">\n]<]minimax[>[</tool_call>";
    let agent = Agent::builder()
        .provider(StaticTextProvider::new(raw_protocol))
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("inspect the workspace"))
        .await
        .expect("malformed provider output should end the run cleanly");

    assert_eq!(output.stop_reason, StopReason::Error);
    assert!(
        output
            .message
            .display_text()
            .contains("malformed MiniMax tool-call protocol")
    );
    assert!(!output.message.display_text().contains(raw_protocol));
}

#[tokio::test]
async fn default_build_selection_is_reused_for_tool_loop_and_compatible_followup() {
    let provider = FastToolThenEndProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .tool(FastTool)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("go ahead?"))
        .await
        .expect("agent should complete");

    assert_eq!(provider.calls(), 2);
    assert_eq!(output.tool_calls.len(), 1);
    assert_eq!(
        agent
            .selected_mode()
            .expect("selection should be remembered"),
        active_code_selection()
    );

    let followup = run_agent(&agent, RunInput::new("continue"))
        .await
        .expect("agent should complete");

    assert_eq!(provider.calls(), 3);
    assert!(followup.tool_calls.is_empty());
}

#[tokio::test]
async fn routed_run_verify_keeps_write_tools_visible_and_invocable() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let provider = CreateThenEndProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .mode_router(
            StaticTextProvider::new("MODE: [RUN_VERIFY]"),
            "router-model",
            cersei_provider::ProviderOptions::default(),
        )
        .tool(cersei_tools::file_create::CreateFileTool)
        .tool(cersei_tools::anchor_edit::EditFileTool)
        .working_dir(temp.path())
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::code_task("run the tests"))
        .await
        .expect("agent should complete");
    let requests = captured.requests();
    let first_tool_names = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();

    assert!(first_tool_names.contains(&cersei_tools::tool_names::CREATE));
    assert!(first_tool_names.contains(&cersei_tools::tool_names::EDIT_FILE));
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::RunVerify),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
    assert_eq!(output.tool_calls.len(), 1);
    assert!(
        !output.tool_calls[0].is_error,
        "{}",
        output.tool_calls[0].result
    );
    assert!(temp.path().join("forbidden.txt").exists());
}

#[tokio::test]
async fn routed_code_candidates_keep_write_tools_visible() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .mode_router(
            StaticTextProvider::new("MODE: [CODE]"),
            "router-model",
            cersei_provider::ProviderOptions::default(),
        )
        .tool(cersei_tools::file_create::CreateFileTool)
        .tool(cersei_tools::anchor_edit::EditFileTool)
        .build()
        .expect("agent should build");
    let input = RunInput::code_task("implement the change");

    run_agent(&agent, input)
        .await
        .expect("agent should complete");
    let requests = captured.requests();
    let first_tool_names = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();

    assert!(first_tool_names.contains(&cersei_tools::tool_names::CREATE));
    assert!(first_tool_names.contains(&cersei_tools::tool_names::EDIT_FILE));
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
}

#[tokio::test]
async fn router_selects_code_task_tools_for_fresh_build_request() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(cersei_tools::status_update::StatusUpdateTool)
            .mode_router(
                router_provider,
                "router-model",
                cersei_provider::ProviderOptions {
                    thinking_budget: Some(1_234),
                    reasoning_effort: Some(cersei_provider::registry::ReasoningEffort::Medium),
                    ..cersei_provider::ProviderOptions::default()
                },
            )
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "implement the feature").await;
    let requests = captured.requests();
    let router_requests = captured_router.requests();

    assert_eq!(router_requests.len(), 1);
    assert_eq!(requests.len(), 1);
    assert_eq!(router_requests[0].options.thinking_budget, Some(1_234));
    assert_eq!(
        router_requests[0].options.reasoning_effort,
        Some(cersei_provider::registry::ReasoningEffort::Medium)
    );
    let router_user_message = router_requests[0].messages[0].display_text();
    assert!(router_user_message.contains("## CURRENT USER REQUEST\nimplement the feature"));
    assert!(router_user_message.contains("Current mode: none"));
    assert!(!router_user_message.contains("## RECENT TASK TRANSCRIPT"));
    let first_tools = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();
    assert!(first_tools.contains(&cersei_tools::tool_names::UPDATE_STATUS));
    assert!(
        requests[0]
            .system
            .as_deref()
            .is_some_and(|system| { system.contains("Active mode: [CODE]") })
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if *selected == selected_mode(
                    crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                    crate::turn_mode::ModeSelectionOrigin::Router,
                )
        )
    }));
}

#[tokio::test]
async fn router_failure_records_default_mode_origin() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = FailingProvider::default();
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                router_provider,
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "implement the feature").await;

    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(crate::events::RunEvent::Status(status))
                if status.contains("Mode router failed; using default mode selection")
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if *selected == active_code_selection()
        )
    }));
}

#[tokio::test]
async fn max_tokens_continuation_is_request_local_system_text() {
    let provider = CapturingProvider::new([StopReason::MaxTokens, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("write a long answer"))
        .await
        .expect("agent should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .system
            .as_deref()
            .is_some_and(|system| system.contains("Continue from exactly where you stopped."))
    );
    assert!(agent.messages().iter().all(|message| {
        !message
            .display_text()
            .contains("Continue from exactly where you stopped.")
    }));
}

#[tokio::test]
async fn matching_acceptance_pack_is_injected_only_into_request_guidance() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .system_prompt("project instructions remain authoritative")
        .build()
        .expect("agent should build");

    run_agent(
        &agent,
        RunInput::code_task("Fix the responsive React checkout page and inspect it in a browser"),
    )
    .await
    .expect("agent should complete");

    let request = &captured.requests()[0];
    let system = request.system.as_deref().expect("system prompt");
    assert!(system.contains("<request_local_guidance>"));
    assert!(system.contains("[frontend_visual_verification]"));
    assert!(
        system.contains("Explicit user requirements and project instructions have higher priority")
    );
    assert!(
        !request
            .options
            .cache_hints
            .system_cache_prefix
            .as_deref()
            .unwrap_or_default()
            .contains("[frontend_visual_verification]")
    );
    assert!(agent.messages().iter().all(|message| {
        !message
            .display_text()
            .contains("[frontend_visual_verification]")
    }));
}

#[tokio::test]
async fn role_prompt_is_separate_from_project_guidelines() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .system_prompt("project instructions")
        .role_prompt("specialist instructions")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("agent should complete");

    let requests = captured.requests();
    let system = requests[0]
        .system
        .as_deref()
        .expect("system prompt should be present");

    let role = system
        .find("### YOUR ROLE\nspecialist instructions")
        .expect("role block should render");
    let guidelines = system
        .find("### USER GUIDELINES")
        .expect("project guidelines should render");
    assert!(role < guidelines);
    assert!(system[guidelines..].contains("project instructions"));
    assert!(!system[guidelines..].contains("specialist instructions"));
}

#[tokio::test]
async fn model_request_events_include_context_snapshot_and_token_estimate() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Snapshot(snapshot))
                if snapshot.token_estimate > 0
                    && snapshot.system_prompt_tokens > 0
                    && snapshot.conversation_history_tokens > 0
                    && snapshot.system_prompt_tokens
                        + snapshot.tool_definitions_tokens
                        + snapshot.conversation_history_tokens
                        + snapshot.tool_results_tokens
                        + snapshot.attachments_tokens
                        == snapshot.token_estimate
                    && snapshot.input_token_estimate > 0
                    && snapshot.input_token_estimate + snapshot.output_token_estimate
                        == snapshot.token_estimate
                    && snapshot.message_count > 0
                    && snapshot.context_window > 0
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                token_estimate,
                system_prompt_tokens,
                conversation_history_tokens,
                message_count,
                ..
            }) if *token_estimate > 0
                && *system_prompt_tokens > 0
                && *conversation_history_tokens > 0
                && *message_count > 0
        )
    }));
}

#[tokio::test]
async fn lifecycle_hooks_observe_model_turn_order_and_metadata() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let hook = LifecycleRecordingHook {
        events: vec![
            HookEvent::TurnStart,
            HookEvent::BeforeModelRequest,
            HookEvent::AfterModelResponse,
            HookEvent::TurnComplete,
        ],
        records: Arc::clone(&records),
        outcome: HookOutcome::no_op(),
    };
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .model("hook-model")
        .hook(hook)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("agent should complete");

    let records = records
        .lock()
        .expect("lifecycle hook records mutex should not be poisoned")
        .clone();
    let events = records
        .iter()
        .map(|record| record.event)
        .collect::<Vec<_>>();

    assert_eq!(
        events,
        vec![
            HookEvent::TurnStart,
            HookEvent::BeforeModelRequest,
            HookEvent::AfterModelResponse,
            HookEvent::TurnComplete,
        ]
    );
    assert!(records.iter().all(|record| record.turn == 1));
    assert!(records.iter().all(|record| record.message_count > 0));
    assert_eq!(records[1].model.as_deref(), Some("hook-model"));
    assert!(records[1].request_local_guidance.is_empty());
    assert_eq!(records[2].stop_reason, Some(StopReason::EndTurn));
    assert_eq!(records[3].stop_reason, Some(StopReason::EndTurn));
}

#[tokio::test]
async fn observe_only_lifecycle_hooks_do_not_short_circuit_on_action() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let blocking_hook = LifecycleRecordingHook {
        events: vec![HookEvent::TurnStart],
        records: Arc::clone(&records),
        outcome: HookOutcome::deny("ignored"),
    };
    let observing_hook = LifecycleRecordingHook {
        events: vec![HookEvent::TurnStart],
        records: Arc::clone(&records),
        outcome: HookOutcome::no_op(),
    };
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .hook(blocking_hook)
        .hook(observing_hook)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("agent should complete");

    let records = records
        .lock()
        .expect("lifecycle hook records mutex should not be poisoned");

    assert_eq!(records.len(), 2);
    assert!(
        records
            .iter()
            .all(|record| record.event == HookEvent::TurnStart)
    );
}

#[tokio::test]
async fn simple_chat_smoke_records_context_breakdown_without_tool_activity() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hi").await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(output)) if output.text() == "answer"
        )
    }));
    assert!(!events.iter().any(|event| matches!(
        event,
        SessionEvent::Tool(_) | SessionEvent::Run(RunEvent::Status(_))
    )));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                ..
            }) if *token_estimate
                == *system_prompt_tokens
                    + *tool_definitions_tokens
                    + *conversation_history_tokens
                    + *tool_results_tokens
                    + *attachments_tokens
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Snapshot(snapshot))
                if snapshot.token_estimate
                    == snapshot.system_prompt_tokens
                        + snapshot.tool_definitions_tokens
                        + snapshot.conversation_history_tokens
                        + snapshot.tool_results_tokens
                        + snapshot.attachments_tokens
        )
    }));
}

fn checkpoint_tool_call(id: &str, name: &str) -> Message {
    Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        arguments: serde_json::Value::Null,
        provider_data: serde_json::Value::Null,
        provider_metadata: cersei_types::ProviderMetadata::default(),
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
    memory: &cersei_memory::JsonlSessionStore,
    session_id: &str,
    messages: &[Message],
) {
    let mut entries = vec![cersei_memory::SessionAppendItem::Message(
        messages[0].clone(),
    )];
    entries.push(cersei_memory::SessionAppendItem::RunLifecycle(
        test_run_lifecycle("active-run", cersei_memory::RunLifecycleStatus::Started),
    ));
    entries.extend(
        messages[1..]
            .iter()
            .cloned()
            .map(cersei_memory::SessionAppendItem::Message),
    );
    memory
        .append_entries(
            session_id,
            cersei_memory::SessionAppendParent::Active,
            &entries,
        )
        .await
        .expect("active checkpoint history should persist");
}

#[test]
fn request_pressure_uses_input_only_at_the_ninety_percent_threshold() {
    let mut request = CompletionRequest::new("model");
    request.max_tokens = 128_000;
    request.messages = vec![
        Message::user("estimated prefix"),
        Message::assistant_with_metadata(
            MessageContent::Text("prior answer".to_string()),
            MessageMetadata {
                usage: Some(Usage {
                    input_tokens: 200_000,
                    ..Usage::default()
                }),
                ..MessageMetadata::default()
            },
        ),
        Message::tool_result("call", "shell", "trailing output ".repeat(100), false),
    ];
    let bundle = request::CompletionRequestBundle {
        message_count: request.messages.len(),
        model: "model".to_string(),
        request,
    };
    let analysis = crate::runner::context_events::request_context_analysis(&bundle.request);
    let accounted = request_input_tokens(&bundle, &analysis);

    assert!(accounted > 200_000);
    assert!(accounted > analysis.total_tokens);
    let sixty_percent_window = accounted.saturating_mul(5).div_ceil(3);
    assert!(!request_needs_checkpoint(
        &bundle,
        &analysis,
        sixty_percent_window
    ));

    let ninety_percent_window = accounted.saturating_mul(10) / 9;
    assert!(request_needs_checkpoint(
        &bundle,
        &analysis,
        ninety_percent_window
    ));
}

#[tokio::test(start_paused = true)]
async fn provider_cutoff_preempts_late_overflow_and_rebuilds_finalization() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = ContextOverflowCheckpointProvider::crossing_cutoff();
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "overflow-checkpoint", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory.clone())
        .session_id("overflow-checkpoint")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    let (response, request_kind) = stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &execution,
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect("checkpoint rebuild should recover provider overflow");

    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(request_kind, ModelRequestKind::Finalization);
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].tools.is_empty());
    assert_eq!(requests[1].max_tokens, FINALIZATION_MAX_TOKENS);
    assert!(
        requests[1]
            .system
            .as_deref()
            .is_some_and(|system| { system.contains("Finalize now in one concise response") })
    );
    assert_eq!(
        requests[1].messages.len(),
        requests[0].messages.len(),
        "the work cutoff must preempt a provider failure that would arrive in reserve"
    );
    assert_eq!(
        memory
            .load_transcript("overflow-checkpoint")
            .await
            .expect("transcript should load")
            .entries
            .iter()
            .filter(|entry| entry.compaction().is_some())
            .count(),
        0
    );
}

#[tokio::test(start_paused = true)]
async fn active_checkpoint_stops_at_work_cutoff() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let summary = PendingProvider::default();
    let projection_details = serde_json::json!({
        "tool_output_projection": {
            "display_availability": "canonical_message",
            "raw_artifact": null,
            "reductions": [],
            "retention": {
                "shell": null,
                "source_reads": [],
                "file_changes": [],
                "retrieval": null,
                "failure": {
                    "is_error": false,
                    "retry_policy": "retryable",
                    "critical_lines": []
                }
            }
        }
    });
    let messages = vec![
        Message::user("checkpoint before reserve"),
        checkpoint_tool_call("slow-summary", "custom_tool"),
        Message::tool_result_with_details(
            "slow-summary",
            "custom_tool",
            cersei_types::ToolResultContent::Text("large result ".repeat(10_000)),
            false,
            projection_details,
        ),
        checkpoint_tool_call("recent", "shell"),
        Message::tool_result("recent", "shell", "recent", false),
    ];
    persist_active_checkpoint_history(&memory, "checkpoint-timeout", &messages).await;
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .shared_summary_provider(
            Arc::new(summary.clone()),
            "summary",
            "summary-model",
            Some(512),
            cersei_provider::ProviderOptions::default(),
        )
        .memory(memory)
        .session_id("checkpoint-timeout")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let (event_tx, mut event_rx) = mpsc::channel(16);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));

    let outcome = process_active_checkpoint(
        &agent,
        &event_tx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        "timeout test",
    )
    .await
    .expect("work-cutoff timeout should be contained")
    .expect("checkpoint should return an outcome");

    assert!(matches!(
        outcome,
        crate::HistoryCompressionOutcome::TimeUnavailable
    ));
    assert_eq!(execution.snapshot().elapsed_ms, 9_000);
    assert_eq!(summary.calls.load(Ordering::SeqCst), 1);
    let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
            if checkpoint.phase == crate::HistoryCheckpointPhase::Skipped
                && checkpoint.duration_ms == Some(9_000)
                && checkpoint.execution.as_ref().is_some_and(|snapshot| snapshot.work_cutoff_reached)
    )));
}

#[tokio::test]
async fn active_checkpoint_preserves_live_status_when_projection_omits_its_tool_round() {
    use cersei_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};

    let memory = cersei_memory::JsonlSessionStore::temporary();
    let snapshot = StatusSnapshot {
        analysis: Some("Cadence implementation is active".to_string()),
        items: vec![StatusItem {
            step: "Implement cadence".to_string(),
            active_form: "Implementing cadence".to_string(),
            status: StatusItemStatus::InProgress,
            blocked_by: vec![],
        }],
        next_step: Some("Run focused tests".to_string()),
    };
    let messages = vec![
        Message::user("preserve the live work status"),
        checkpoint_tool_call("status-old", cersei_tools::tool_names::UPDATE_STATUS),
        Message::tool_result_with_details(
            "status-old",
            cersei_tools::tool_names::UPDATE_STATUS,
            cersei_types::ToolResultContent::Text("Status updated".to_string()),
            false,
            serde_json::json!({
                "tool": cersei_tools::tool_names::UPDATE_STATUS,
                "analysis": snapshot.analysis,
                "items": snapshot.items,
                "next_step": snapshot.next_step,
                "completed": 0,
                "total": 1
            }),
        ),
        checkpoint_tool_call("read-old", "read_file"),
        Message::tool_result("read-old", "read_file", "old output ".repeat(20_000), false),
        checkpoint_tool_call("shell-recent", "shell"),
        Message::tool_result(
            "shell-recent",
            "shell",
            "recent output ".repeat(20_000),
            false,
        ),
    ];
    persist_active_checkpoint_history(&memory, "status-active-checkpoint", &messages).await;
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("status-active-checkpoint")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    agent
        .runtime
        .tool_runtime
        .set_status_update(snapshot.clone());
    let (event_tx, _event_rx) = mpsc::channel(16);

    let outcome = process_active_checkpoint(
        &agent,
        &event_tx,
        &CancellationToken::new(),
        &CancellationToken::new(),
        &ExecutionController::new(None),
        "status preservation test",
    )
    .await
    .expect("active checkpoint should succeed")
    .expect("active checkpoint should return an outcome");
    let crate::HistoryCompressionOutcome::Applied { projection, .. } = outcome else {
        panic!("active checkpoint should apply");
    };

    assert!(
        cersei_tools::status_update::latest_status_from_messages(&projection.model_messages)
            .is_none(),
        "the old status tool round should be removed from the projection"
    );
    assert_eq!(
        agent.runtime.tool_runtime.get_status_update(),
        Some(snapshot)
    );
}

#[tokio::test]
async fn active_checkpoint_distinguishes_graceful_and_hard_cancellation() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(cersei_memory::JsonlSessionStore::temporary())
        .model("model")
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();

    let graceful = process_active_checkpoint(
        &agent,
        &event_tx,
        &run_cancel,
        &graceful_cancel,
        &ExecutionController::new(None),
        "test graceful cancellation",
    )
    .await
    .expect("graceful cancellation should not be an error");
    assert!(graceful.is_none());

    let hard_cancel = CancellationToken::new();
    let no_graceful_cancel = CancellationToken::new();
    hard_cancel.cancel();
    let hard = process_active_checkpoint(
        &agent,
        &event_tx,
        &hard_cancel,
        &no_graceful_cancel,
        &ExecutionController::new(None),
        "test hard cancellation",
    )
    .await;
    assert!(matches!(hard, Err(CerseiError::Cancelled)));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the test validates two checkpoints and their shared persisted history"
)]

async fn assembled_pressure_and_later_pressure_apply_repeated_active_checkpoints() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 120_000);
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "repeated-active", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory.clone())
        .session_id("repeated-active")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &ExecutionController::new(None),
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect("assembled pressure should apply the first checkpoint");
    assert_eq!(provider.requests().len(), 1);

    let later_rounds = vec![
        checkpoint_tool_call("call-3", "read_file"),
        Message::tool_result("call-3", "read_file", "later old ".repeat(20_000), false),
        checkpoint_tool_call("call-4", "shell"),
        Message::tool_result("call-4", "shell", "later recent ".repeat(20_000), false),
    ];
    memory
        .append_entries(
            "repeated-active",
            cersei_memory::SessionAppendParent::Active,
            &later_rounds
                .into_iter()
                .map(cersei_memory::SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await
        .expect("later tool rounds should persist");

    agent
        .runtime
        .tool_runtime
        .record_runtime_observation(cersei_tools::RuntimeObservation::new(
            cersei_tools::RuntimeObservationKind::Tool,
            "shell",
            "represented before checkpoint",
        ));
    assert_eq!(agent.runtime.tool_runtime.runtime_observations(8).len(), 1);
    let outcome = agent
        .runtime
        .history_compression
        .process_active_run(
            &agent,
            crate::history_compression::ActiveCheckpointContext {
                event_tx: &event_tx,
                run_cancel: &run_cancel,
                graceful_cancel: &graceful_cancel,
                execution: &ExecutionController::new(None),
                cause: "later assembled request pressure",
            },
        )
        .await
        .expect("later active checkpoint should process");
    assert!(matches!(
        outcome,
        crate::HistoryCompressionOutcome::Applied { .. }
    ));

    assert!(
        agent
            .runtime
            .tool_runtime
            .runtime_observations(8)
            .is_empty(),
        "successful projection reload must clear represented transient observations"
    );

    let transcript = memory
        .load_transcript("repeated-active")
        .await
        .expect("transcript should load");
    assert_eq!(
        transcript
            .entries
            .iter()
            .filter(|entry| entry.compaction().is_some())
            .count(),
        2
    );
    let projection = memory
        .project_session("repeated-active", cersei_memory::SessionLeafTarget::Default)
        .await
        .expect("projection should load");
    assert!(projection.model_messages.iter().any(|message| {
        message
            .model_text()
            .contains("preserve this active task exactly")
    }));
}

#[tokio::test]
async fn repeated_provider_overflow_does_not_retry_checkpoint_twice() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = ContextOverflowCheckpointProvider::new(true);
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "repeated-overflow", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory)
        .session_id("repeated-overflow")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    let error = stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &ExecutionController::new(None),
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect_err("the second provider overflow should be terminal");

    assert!(error.is_context_limit());
    assert_eq!(provider.requests().len(), 2);
}

#[tokio::test]
async fn stream_context_overflow_before_output_checkpoints_and_retries_once() {
    let (result, provider, memory) = run_stream_context_overflow(false, "stream-overflow").await;
    let response = result.expect("overflow before output should recover");

    assert_eq!(response.0.stop_reason, StopReason::EndTurn);
    assert_eq!(provider.requests().len(), 2);
    assert_eq!(compaction_count(&memory, "stream-overflow").await, 1);
}

#[tokio::test]
async fn stream_context_overflow_after_output_is_not_replayed() {
    let (result, provider, memory) =
        run_stream_context_overflow(true, "stream-overflow-after-output").await;
    let error = result.expect_err("overflow after semantic output must be terminal");

    assert!(error.is_context_limit());
    assert_eq!(provider.requests().len(), 1);
    assert_eq!(
        compaction_count(&memory, "stream-overflow-after-output").await,
        0
    );
}

async fn run_stream_context_overflow(
    semantic_output: bool,
    session_id: &str,
) -> (
    Result<(CompletionResponse, ModelRequestKind)>,
    ContextOverflowCheckpointProvider,
    cersei_memory::JsonlSessionStore,
) {
    let memory = cersei_memory::JsonlSessionStore::temporary();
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
    let (event_tx, _event_rx) = mpsc::channel(64);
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
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await;
    (result, provider, memory)
}

async fn compaction_count(memory: &cersei_memory::JsonlSessionStore, session_id: &str) -> usize {
    memory
        .load_transcript(session_id)
        .await
        .expect("transcript should load")
        .entries
        .iter()
        .filter(|entry| entry.compaction().is_some())
        .count()
}

#[test]
fn provider_errors_use_provider_failure_terminal_cause() {
    let errors = [
        CerseiError::Auth("missing credential".to_string()),
        CerseiError::ProviderStatus {
            status: 500,
            message: "failed".to_string(),
        },
        CerseiError::ProviderStream {
            failure: ProviderFailure::retryable("stalled", None),
        },
        CerseiError::RateLimit { retry_after: None },
        CerseiError::ContextOverflow {
            used: 10,
            limit: 5,
            breakdown: cersei_types::ContextTokenBreakdown::default(),
        },
    ];

    assert!(errors.iter().all(|error| {
        terminal_cause_for_error(error) == cersei_types::ExecutionTerminalCause::ProviderFailure
    }));
}

#[tokio::test]
async fn request_output_budget_is_clamped_to_remaining_context() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 272_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .max_tokens(128_000)
        .with_messages(vec![cersei_types::Message::user("x".repeat(600_000))])
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());
    let selection = active_code_selection();

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &selection,
        &ExecutionController::new(None),
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect("remaining context should be used with a smaller output budget");

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    assert!(request.max_tokens > 0);
    assert!(request.max_tokens < 128_000);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "test fixture keeps request-frame messages inline"
)]
async fn request_frame_preserves_old_tool_results_before_model_call() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 80_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .with_messages(vec![
            cersei_types::Message::user("inspect summary_runtime.rs"),
            cersei_types::Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                id: "old_read".to_string(),
                name: cersei_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({
                    "paths": ["src/summary_runtime.rs"],
                    "start_line": 1
                }),
                provider_data: serde_json::Value::Null,

                provider_metadata: cersei_types::ProviderMetadata::default(),
            }]),
            cersei_types::Message::tool_result(
                "old_read",
                cersei_tools::tool_names::READ_FILE,
                "old source lines ".repeat(2_500),
                false,
            ),
            cersei_types::Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                id: "middle_shell".to_string(),
                name: cersei_tools::tool_names::SHELL.to_string(),
                arguments: serde_json::json!({
                    "command": "echo middle"
                }),
                provider_data: serde_json::Value::Null,

                provider_metadata: cersei_types::ProviderMetadata::default(),
            }]),
            cersei_types::Message::tool_result(
                "middle_shell",
                cersei_tools::tool_names::SHELL,
                "middle output",
                false,
            ),
            cersei_types::Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                id: "latest_read".to_string(),
                name: cersei_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({
                    "paths": ["src/summary_runtime.rs"],
                    "start_line": 225
                }),
                provider_data: serde_json::Value::Null,

                provider_metadata: cersei_types::ProviderMetadata::default(),
            }]),
            cersei_types::Message::tool_result(
                "latest_read",
                cersei_tools::tool_names::READ_FILE,
                "latest source lines ".repeat(100),
                false,
            ),
        ])
        .build()
        .expect("agent should build");
    let (event_tx, mut event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());
    let selection = active_code_selection();

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &selection,
        &ExecutionController::new(None),
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect("model turn should complete");

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    let old_result = request
        .messages
        .iter()
        .filter_map(cersei_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "old_read")
        .expect("old tool result should be present");
    let latest_result = request
        .messages
        .iter()
        .filter_map(cersei_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "latest_read")
        .expect("latest tool result should be present");

    assert!(old_result.model_content_text().contains("old source lines"));
    assert!(
        latest_result
            .model_content_text()
            .contains("latest source lines")
    );
    assert!(
        !std::iter::from_fn(|| event_rx.try_recv().ok())
            .any(|event| { matches!(event, SessionEvent::Tool(ToolEvent::ResultCompacted(_))) })
    );
}

#[tokio::test]
async fn execution_state_uses_repaired_request_frame() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 80_000);
    let captured = provider.clone();
    let orphan_details = cersei_tools::ToolResult::success("orphan output").details();
    let agent = Agent::builder()
        .provider(provider)
        .with_messages(vec![
            cersei_types::Message::user("continue"),
            cersei_types::Message::tool_result_with_details(
                "orphan-call",
                "orphan_probe_tool",
                cersei_types::ToolResultContent::Text("orphan output".to_string()),
                false,
                orphan_details,
            ),
        ])
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());
    let selection = active_code_selection();

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &selection,
        &ExecutionController::new(None),
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect("model turn should complete");

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    let system = request
        .system
        .as_deref()
        .expect("system prompt should render");

    assert!(!system.contains("orphan_probe_tool"));
    assert!(
        request
            .messages
            .iter()
            .filter_map(cersei_types::Message::as_tool_result)
            .all(|result| result.tool_call_id != "orphan-call")
    );
}

#[tokio::test]
async fn request_frame_preserves_persisted_history_content() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 80_000);
    let captured = provider.clone();
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let old_source = "old source lines ".repeat(2_500);
    let latest_source = "latest source lines ".repeat(100);
    let persisted = vec![
        cersei_types::Message::user("inspect summary_runtime.rs"),
        cersei_types::Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
            id: "old_read".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({
                "paths": ["src/summary_runtime.rs"],
                "start_line": 1
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: cersei_types::ProviderMetadata::default(),
        }]),
        cersei_types::Message::tool_result(
            "old_read",
            cersei_tools::tool_names::READ_FILE,
            old_source.clone(),
            false,
        ),
        cersei_types::Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
            id: "middle_shell".to_string(),
            name: cersei_tools::tool_names::SHELL.to_string(),
            arguments: serde_json::json!({
                "command": "echo middle"
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: cersei_types::ProviderMetadata::default(),
        }]),
        cersei_types::Message::tool_result(
            "middle_shell",
            cersei_tools::tool_names::SHELL,
            "middle output",
            false,
        ),
        cersei_types::Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
            id: "latest_read".to_string(),
            name: cersei_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({
                "paths": ["src/summary_runtime.rs"],
                "start_line": 225
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: cersei_types::ProviderMetadata::default(),
        }]),
        cersei_types::Message::tool_result(
            "latest_read",
            cersei_tools::tool_names::READ_FILE,
            latest_source,
            false,
        ),
    ];
    memory
        .checkpoint("session-a", &persisted, &[])
        .await
        .expect("initial history should checkpoint");

    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("session-a")
            .build()
            .expect("agent should build"),
    );

    collect_stream_events(agent, "continue")
        .await
        .into_iter()
        .for_each(drop);

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    let old_request_result = request
        .messages
        .iter()
        .filter_map(cersei_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "old_read")
        .expect("old request tool result should be present");
    assert!(
        old_request_result
            .model_content_text()
            .contains(&old_source)
    );

    let stored = memory
        .load("session-a")
        .await
        .expect("history should load after run");
    let old_stored_result = stored
        .iter()
        .filter_map(cersei_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "old_read")
        .expect("old stored tool result should be present");
    assert_eq!(old_stored_result.model_content_text(), old_source);
}

#[tokio::test(start_paused = true)]
async fn retryable_stream_error_before_model_progress_retries_model_turn() {
    let provider = RetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let handler_retries = Arc::new(Mutex::new(Vec::new()));
    let recorded_retries = Arc::clone(&handler_retries);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .on_event(move |event| {
                if let SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) = event {
                    recorded_retries.lock().unwrap().push(retry.clone());
                }
            })
            .build()
            .expect("agent should build"),
    );

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let events =
        collect_stream_events_input(agent, RunInput::new("hello").with_execution_window(window))
            .await;

    assert_eq!(captured.requests().len(), 2);

    let requests = captured.requests();
    let first_state = requests[0].request_context.as_deref().unwrap_or_default();
    let retry_state = requests[1].request_context.as_deref().unwrap_or_default();
    assert!(first_state.contains("0s elapsed"));
    assert_eq!(first_state, retry_state);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry))
                if retry.attempt == 1 && retry.max_attempts == 1 && !retry.removed_from_active_context
        )
    }));
    let retries = handler_retries.lock().unwrap();
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0].attempt, 1);
    assert_eq!(retries[0].max_attempts, 1);
    assert!(!retries[0].removed_from_active_context);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(output))
                if output.stop_reason == StopReason::EndTurn
        )
    }));
    assert!(
        !events
            .iter()
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::Error(_))) })
    );
}

#[tokio::test]
async fn stream_cancel_during_retry_wait_persists_empty_cancelled_assistant() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = RetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("stream-cancel-retry-wait")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel during retry"));

    wait_for_stream_event(&mut stream, "model retry status", |event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry))
                if retry.attempt == 1 && retry.removed_from_active_context
        )
    })
    .await;
    stream.cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert_eq!(captured.requests().len(), 1);
    let stored = memory
        .load("stream-cancel-retry-wait")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "cancel during retry");
    assert_cancelled_assistant(&stored[1], "");
}

#[tokio::test]
async fn silent_stream_error_is_retried_once_then_persisted() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = AlwaysRetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let retries = Arc::new(Mutex::new(Vec::new()));
    let recorded_retries = Arc::clone(&retries);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("retry-budget-exhausted")
            .on_event(move |event| {
                if let SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) = event {
                    recorded_retries.lock().unwrap().push(retry.clone());
                }
            })
            .build()
            .expect("agent should build"),
    );

    let error = run_agent(&agent, RunInput::new("retry until exhausted"))
        .await
        .expect_err("retry budget should eventually surface provider failure");

    assert!(matches!(error, CerseiError::ProviderStream { .. }));
    assert_eq!(captured.requests().len(), 2);
    {
        let retries = retries.lock().unwrap();
        assert_eq!(retries.len(), 1);
        assert!(
            retries
                .iter()
                .all(|retry| retry.max_attempts == 1 && retry.removed_from_active_context)
        );
    }

    let stored = memory
        .load("retry-budget-exhausted")
        .await
        .expect("history should load after exhausted retry");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "retry until exhausted");
    let Message::Assistant(assistant) = &stored[1] else {
        panic!("expected final failed assistant message");
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Error));
    assert!(
        stored[1]
            .display_text()
            .contains("transient provider outage")
    );
}

#[tokio::test]
async fn retryable_stream_error_after_model_progress_is_not_retried() {
    let provider = ProgressThenRetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;

    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Stream(crate::events::StreamEvent::TextDelta { text, .. }) if text == "partial"
        )
    }));
    assert!(
        events
            .iter()
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::Error(_))) })
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Run(RunEvent::ModelRetryScheduled(_)))),
        "an emitted partial response must never be replayed"
    );
}

#[tokio::test]
async fn plan_mode_instructions_are_request_local_system_text() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .system_prompt("base instructions")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("default-mode run should complete");
    agent.set_mode(crate::SessionMode::Plan);
    run_agent(&agent, RunInput::new("plan this"))
        .await
        .expect("plan-mode run should complete");

    let requests = captured.requests();
    assert!(requests.len() >= 2);
    assert!(
        !requests[0]
            .system
            .as_deref()
            .is_some_and(|system| system.contains("Planning only"))
    );
    let plan_request = requests.last().expect("plan request should be captured");
    assert!(plan_request.system.as_deref().is_some_and(
        |system| system.contains("## Mode Contract")
            && system.contains("You are operating in [PLAN] mode.")
            && system.contains("## EVIDENCE-LED INVESTIGATION")
            && system.contains("Call `submit` with `name`, `proposal`, and `delivery_plan`")
            && system.contains("There are no mandatory question rounds")
            && !system.contains("submit_plan")
    ));
    assert!(
        agent
            .messages()
            .iter()
            .all(|message| { !message.display_text().contains("## Mode Contract") })
    );
}

#[tokio::test]
async fn plan_mode_request_exposes_planning_read_and_execute_tools() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(cersei_tools::file_read::ReadFileTool)
        .tool(cersei_tools::glob_tool::GlobTool)
        .tool(cersei_tools::grep_tool::GrepTool)
        .tool(cersei_tools::file_create::CreateFileTool)
        .tool(cersei_tools::anchor_edit::EditFileTool)
        .tool(cersei_tools::shell::ShellTool)
        .tool(cersei_tools::status_update::StatusUpdateTool)
        .tool(cersei_tools::submit::SubmitTool)
        .tool(cersei_tools::intermediate_answer::IntermediateAnswerTool)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("default work"))
        .await
        .expect("default-mode run should complete");
    agent.set_mode(crate::SessionMode::Plan);
    run_agent(&agent, RunInput::new("plan this"))
        .await
        .expect("plan-mode run should complete");

    let requests = captured.requests();
    assert!(requests.len() >= 2);

    let default_tools: Vec<_> = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert!(default_tools.contains(&cersei_tools::tool_names::READ_FILE));
    assert!(default_tools.contains(&cersei_tools::tool_names::GLOB));
    assert!(default_tools.contains(&cersei_tools::tool_names::GREP));
    assert!(default_tools.contains(&cersei_tools::tool_names::CREATE));
    assert!(default_tools.contains(&cersei_tools::tool_names::EDIT_FILE));
    assert!(default_tools.contains(&cersei_tools::tool_names::SHELL));
    assert!(default_tools.contains(&cersei_tools::tool_names::UPDATE_STATUS));
    assert!(!default_tools.contains(&cersei_tools::tool_names::SUBMIT));
    assert!(!default_tools.contains(&cersei_tools::tool_names::INTERMEDIATE_ANSWER));

    let plan_tools: Vec<_> = requests[1]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert!(plan_tools.contains(&cersei_tools::tool_names::READ_FILE));
    assert!(plan_tools.contains(&cersei_tools::tool_names::GLOB));
    assert!(plan_tools.contains(&cersei_tools::tool_names::GREP));
    assert!(!plan_tools.contains(&cersei_tools::tool_names::UPDATE_STATUS));
    assert!(plan_tools.contains(&cersei_tools::tool_names::SUBMIT));
    assert!(plan_tools.contains(&cersei_tools::tool_names::INTERMEDIATE_ANSWER));
    assert!(plan_tools.contains(&cersei_tools::tool_names::SHELL));

    let plan_shell = requests[1]
        .tools
        .iter()
        .find(|tool| tool.name == cersei_tools::tool_names::SHELL)
        .expect("plan mode should expose shell");
    assert!(plan_shell.description.contains("brave-by-default"));
    assert!(
        plan_shell
            .description
            .contains("no built-in command allowlist")
    );
    assert!(
        plan_shell
            .description
            .contains("terminal status as authoritative")
    );
    assert!(!plan_tools.contains(&cersei_tools::tool_names::CREATE));
    assert!(!plan_tools.contains(&cersei_tools::tool_names::EDIT_FILE));

    let plan_read = requests[1]
        .tools
        .iter()
        .find(|tool| tool.name == cersei_tools::tool_names::READ_FILE)
        .expect("plan mode should expose read_file");
    assert!(plan_read.description.contains("regular text file"));
    assert!(
        plan_read
            .description
            .contains("directory paths are invalid")
    );
    assert!(
        plan_read.input_schema["properties"]["paths"]["description"]
            .as_str()
            .is_some_and(|description| description.contains("Directory paths are not valid"))
    );
}

#[tokio::test]
async fn default_main_agent_can_exceed_ten_turns() {
    let provider = CapturingProvider::new(
        std::iter::repeat_n(StopReason::ToolUse, 11).chain([StopReason::EndTurn]),
    );
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("keep using tools"))
        .await
        .expect("run should complete");

    assert_eq!(captured.requests().len(), 12);
    assert_eq!(output.turns, 12);
}

#[tokio::test(start_paused = true)]
async fn hard_deadline_preserves_complete_prose_and_reports_deadline() {
    let agent = Agent::builder()
        .provider(DeadlineTextProvider)
        .build()
        .expect("agent should build");
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let output = run_agent(
        &agent,
        RunInput::new("answer before the deadline").with_execution_window(window),
    )
    .await
    .expect("deadline is a completed runner outcome");

    assert_eq!(output.stop_reason, StopReason::Deadline);
    assert_eq!(
        output.execution.terminal_cause,
        crate::ExecutionTerminalCause::Deadline
    );
    assert_eq!(
        output.message.display_text(),
        "complete prose before boundary check"
    );
    assert_eq!(
        output
            .message
            .metadata()
            .and_then(|metadata| metadata.stop_reason),
        Some(StopReason::Deadline)
    );
}

#[tokio::test(start_paused = true)]
async fn graceful_cancellation_precedes_post_response_deadline() {
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(101)).await;
    let response = request::cancelled_response("model");

    assert!(!should_mark_response_deadline(
        &response,
        &execution.snapshot()
    ));
}

#[tokio::test(start_paused = true)]
async fn reserve_issues_one_tool_restricted_clamped_finalization_turn() {
    let provider = AdvanceThenFinalizeProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(FastTool)
        .max_tokens(8_192)
        .build()
        .expect("agent should build");
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let output = run_agent(
        &agent,
        RunInput::new("complete the task").with_execution_window(window),
    )
    .await
    .expect("finalization should complete");

    assert!(
        output.tool_calls.is_empty(),
        "the ordinary tool request must not execute after reserve begins"
    );

    let requests = captured.requests();
    assert_eq!(requests.len(), 2, "only one finalization turn is allowed");
    assert!(!requests[0].tools.is_empty());
    assert!(requests[1].tools.is_empty());
    assert!(
        !requests[1].messages.iter().any(|message| message
            .as_tool_result()
            .is_some_and(|result| { result.tool_name == "FastTool" })),
        "provider setup that crosses the cutoff must not admit its late tool call"
    );
    assert_eq!(requests[1].max_tokens, FINALIZATION_MAX_TOKENS);
    assert!(
        requests[1]
            .system
            .as_deref()
            .is_some_and(|system| { system.contains("Finalize now in one concise response") })
    );
    assert!(
        requests[1]
            .request_context
            .as_deref()
            .is_some_and(|context| {
                context.contains("phase reserve") && context.contains("9s remaining")
            })
    );
    assert_eq!(output.turns, 1);
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert_eq!(output.message.display_text(), "finalized result");
}

#[tokio::test]
async fn plan_mode_prose_only_end_turn_does_not_retry_or_rewrite_history() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = StaticTextProvider::new("I am still drafting the plan.");
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .memory(memory.clone())
        .session_id("plan-retry-session")
        .build()
        .expect("agent should build");
    agent.set_mode(crate::SessionMode::Plan);

    run_agent(&agent, RunInput::new("plan configurable formatting"))
        .await
        .expect("plan-mode run should complete");

    assert_eq!(captured.requests().len(), 1);
    let stored = memory
        .load("plan-retry-session")
        .await
        .expect("history should load after run");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "plan configurable formatting");
    assert_eq!(stored[1].display_text(), "I am still drafting the plan.");
}

#[tokio::test]
async fn submit_tool_result_emits_plan_submitted() {
    let provider = StaticToolCallProvider::new(
        cersei_tools::tool_names::SUBMIT,
        review_ready_submit_input(),
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit::SubmitTool)
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Plan(PlanEvent::Submitted { id, session_id, plan })
                if id == "tool-call-1" && session_id == "plan-session" && plan == &expected_plan_proposal()
        )
    }));
}

#[tokio::test]
async fn existing_plan_file_marks_follow_up_submit_as_plan_updated() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .checkpoint(
            "plan-session",
            &[
                Message::user("plan formatting"),
                Message::tool_result_with_details(
                    "first-submit",
                    cersei_tools::tool_names::SUBMIT,
                    cersei_types::ToolResultContent::Text("Plan submitted".to_string()),
                    false,
                    serde_json::json!({
                        "tool": cersei_tools::tool_names::SUBMIT,
                        "plan": expected_plan_proposal(),
                    }),
                ),
            ],
            &[],
        )
        .await
        .expect("seed history should checkpoint");
    let provider = StaticToolCallProvider::new(
        cersei_tools::tool_names::SUBMIT,
        review_ready_submit_input(),
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit::SubmitTool)
            .memory(memory)
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let events = collect_stream_events(Arc::clone(&agent), "revise plan").await;

    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Plan(PlanEvent::Updated { plan, .. }) if plan == &expected_plan_proposal())
    }));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Plan(PlanEvent::Submitted { .. })))
    );
}

#[tokio::test]
async fn second_submit_tool_result_emits_plan_updated() {
    let provider = StaticToolCallProvider::new(
        cersei_tools::tool_names::SUBMIT,
        review_ready_submit_input(),
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit::SubmitTool)
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let first_events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;
    assert!(first_events.iter().any(|event| {
        matches!(event, SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) if plan == &expected_plan_proposal())
    }));

    let second_events = collect_stream_events(Arc::clone(&agent), "revise plan").await;

    assert!(second_events.iter().any(|event| {
        matches!(event, SessionEvent::Plan(PlanEvent::Updated { plan, .. }) if plan == &expected_plan_proposal())
    }));
    assert!(
        !second_events
            .iter()
            .any(|event| matches!(event, SessionEvent::Plan(PlanEvent::Submitted { .. })))
    );
}

#[tokio::test]
async fn cancellation_during_slow_tool_returns_promptly() {
    let cancel_token = tokio_util::sync::CancellationToken::new();
    let agent = Agent::builder()
        .provider(SlowToolOnceProvider::default())
        .tool(SlowTool)
        .cancel_token(cancel_token.clone())
        .build()
        .expect("agent should build");

    let run = tokio::spawn(async move { run_agent(&agent, RunInput::new("use slow tool")).await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    cancel_token.cancel();

    let joined = tokio::time::timeout(Duration::from_secs(1), run)
        .await
        .expect("run should return after cancellation")
        .expect("runner task should not panic");

    assert!(matches!(joined, Err(CerseiError::Cancelled)));
}

#[tokio::test]
async fn cancellation_after_accepted_plan_start_preserves_user_turn() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    let running_agent = Arc::clone(&agent);
    let run = tokio::spawn(async move {
        run_agent(
            &running_agent,
            RunInput::accepted_plan_artifact(
                "# Requirements\nImplement it",
                crate::AcceptedPlanContext::CurrentSession,
                cersei_types::PlanArtifactIdentity::new(
                    "accepted-plan",
                    "accepted-plan",
                    "accepted plan",
                ),
            ),
        )
        .await
    });

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    agent.cancel();
    let joined = tokio::time::timeout(Duration::from_millis(200), run)
        .await
        .expect("active cancel should unblock run")
        .expect("runner task should not panic");
    assert!(matches!(joined, Err(CerseiError::Cancelled)));

    let stored = memory
        .load("plan-session")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].role(), Role::User);
    assert_eq!(
        stored[0].display_text(),
        RunInput::ACCEPTED_PLAN_VISIBLE_TEXT
    );
}

#[tokio::test]
async fn cancellation_after_tool_result_preserves_completed_tool_history() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = FastToolThenPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool(FastTool)
            .memory(memory.clone())
            .session_id("tool-session")
            .build()
            .expect("agent should build"),
    );
    let running_agent = Arc::clone(&agent);
    let run =
        tokio::spawn(
            async move { run_agent(&running_agent, RunInput::new("use the fast tool")).await },
        );

    for _ in 0..50 {
        if provider.calls() > 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    agent.cancel();
    let joined = tokio::time::timeout(Duration::from_millis(200), run)
        .await
        .expect("active cancel should unblock run")
        .expect("runner task should not panic");
    assert!(matches!(joined, Err(CerseiError::Cancelled)));

    let stored = memory
        .load("tool-session")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored[0].display_text(), "use the fast tool");
    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "FastTool" && result.model_content_text() == "fast tool complete"
        })
    }));
}

fn assert_cancelled_assistant(message: &Message, expected_text: &str) {
    let Message::Assistant(assistant) = message else {
        panic!("expected assistant message, got {:?}", message.role());
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(message.display_text(), expected_text);
}

#[tokio::test]
async fn stream_cancel_during_mode_router_persists_empty_cancelled_assistant() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let router_provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .mode_router(
                router_provider.clone(),
                "router-model",
                cersei_provider::ProviderOptions::default(),
            )
            .memory(memory.clone())
            .session_id("stream-cancel-router")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel while routing"));

    for _ in 0..20 {
        if router_provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(router_provider.calls(), 1);
    stream.cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    let stored = memory
        .load("stream-cancel-router")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "cancel while routing");
    assert_cancelled_assistant(&stored[1], "");
}

#[tokio::test]
async fn stream_cancel_before_first_token_persists_empty_cancelled_assistant() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("stream-cancel-empty")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel before token"));

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    stream.cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    let stored = memory
        .load("stream-cancel-empty")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "cancel before token");
    assert_cancelled_assistant(&stored[1], "");
}

#[tokio::test]
async fn stream_cancel_after_stream_open_preserves_requested_model_metadata() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = OpenPendingStreamProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .model("test-model")
            .memory(memory.clone())
            .session_id("stream-cancel-open-pending")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel after stream opens"));

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(provider.calls(), 1);
    stream.cancel();

    wait_for_stream_completion(&mut stream, "cancelled completion").await;
    let stored = memory
        .load("stream-cancel-open-pending")
        .await
        .expect("history should load after cancel");
    let Message::Assistant(assistant) = &stored[1] else {
        panic!("expected assistant cancel marker");
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(assistant.model.as_deref(), Some("test-model"));
}

#[tokio::test]
async fn stream_cancel_mid_text_persists_partial_cancelled_assistant() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = PartialPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("stream-cancel-partial")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("cancel mid text"));

    wait_for_stream_event(&mut stream, "text delta", |event| {
        matches!(
            event,
            SessionEvent::Stream(crate::events::StreamEvent::TextDelta { .. })
        )
    })
    .await;
    stream.cancel();

    let output = wait_for_stream_completion(&mut stream, "cancelled completion").await;

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert_eq!(output.text(), "partial answer");
    let stored = memory
        .load("stream-cancel-partial")
        .await
        .expect("history should load after cancel");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "cancel mid text");
    assert_cancelled_assistant(&stored[1], "partial answer");
}

#[tokio::test]
async fn stream_cancel_during_tool_persists_cancelled_tool_result_and_marker() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let tool = ControlledTool::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(ControlledToolThenPendingProvider::default())
            .tool(tool)
            .memory(memory.clone())
            .session_id("stream-cancel-tool-before-next-turn")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("use the controlled tool"));

    wait_for_stream_event(&mut stream, "tool start", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Started { .. }))
    })
    .await;
    stream.cancel();

    wait_for_stream_completion(&mut stream, "cancelled completion").await;
    let stored = memory
        .load("stream-cancel-tool-before-next-turn")
        .await
        .expect("history should load after cancel");

    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "ControlledTool"
                && result.is_error
                && result.display_content_text() == "Tool execution cancelled"
        })
    }));
    assert_cancelled_assistant(
        stored.last().expect("cancel marker should be persisted"),
        "",
    );
}

#[tokio::test]
async fn stream_steering_waits_for_tool_boundary_without_cancelling_work() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let tool = ControlledTool::default();
    let provider = ControlledToolThenCaptureProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool(tool.clone())
            .memory(memory.clone())
            .session_id("stream-steering-boundary")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("use the controlled tool"));

    wait_for_stream_event(&mut stream, "tool start", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Started { .. }))
    })
    .await;
    assert!(stream.steer("focus the final answer on boundary safety"));
    tool.release.notify_one();

    let output = wait_for_stream_completion(&mut stream, "steered completion").await;
    assert_eq!(output.text(), "followed guidance");
    assert_eq!(output.turns, 2);

    let requests = provider
        .requests
        .lock()
        .expect("request capture mutex should not be poisoned")
        .clone();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].messages.iter().any(|message| {
        message.role() == Role::User
            && message
                .display_text()
                .contains("focus the final answer on boundary safety")
    }));

    assert!(requests[1].messages.iter().any(|message| {
        message.role() == Role::User && message.model_text().contains("<real_time_follow_up>")
    }));

    let stored = memory
        .load("stream-steering-boundary")
        .await
        .expect("history should load after steering");
    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "ControlledTool"
                && !result.is_error
                && result.display_content_text() == "controlled tool complete"
        })
    }));
    assert!(!stored.iter().any(|message| {
        matches!(
            message,
            Message::Assistant(assistant)
                if assistant.stop_reason == Some(StopReason::Cancelled)
        )
    }));
}

#[tokio::test]
async fn cancelled_marker_after_assistant_appends_distinct_turn() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    {
        let mut messages = agent.conversation.messages.lock();
        messages.push(Message::user("continue after max tokens"));
        messages.push(Message::assistant_with_metadata(
            MessageContent::Text("partial answer".to_string()),
            MessageMetadata {
                stop_reason: Some(StopReason::MaxTokens),
                ..Default::default()
            },
        ));
    }
    let (event_tx, _event_rx) = mpsc::channel(8);

    record_cancelled_turn_if_needed(&agent, &event_tx, 2)
        .await
        .expect("cancelled marker should persist");

    let messages = agent.conversation.messages.lock();
    assert_eq!(messages.len(), 3);
    let Message::Assistant(previous) = &messages[1] else {
        panic!("expected prior assistant turn");
    };
    assert_eq!(previous.stop_reason, Some(StopReason::MaxTokens));
    assert_eq!(messages[1].display_text(), "partial answer");

    let Message::Assistant(cancelled) = &messages[2] else {
        panic!("expected distinct cancelled assistant turn");
    };
    assert_eq!(cancelled.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(messages[2].display_text(), "");
}

#[tokio::test]
async fn cancelled_stream_response_after_assistant_appends_distinct_turn() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    {
        let mut messages = agent.conversation.messages.lock();
        messages.push(Message::user("continue after max tokens"));
        messages.push(Message::assistant_with_metadata(
            MessageContent::Text("partial answer".to_string()),
            MessageMetadata {
                stop_reason: Some(StopReason::MaxTokens),
                ..Default::default()
            },
        ));
    }
    let (event_tx, _event_rx) = mpsc::channel(8);
    let response = request::cancelled_response("test-model");

    record_model_turn(&agent, &event_tx, 2, &response, SessionMode::Build)
        .await
        .expect("cancelled response should record");

    let messages = agent.conversation.messages.lock();
    assert_eq!(messages.len(), 3);
    let Message::Assistant(previous) = &messages[1] else {
        panic!("expected prior assistant turn");
    };
    assert_eq!(previous.stop_reason, Some(StopReason::MaxTokens));
    assert_eq!(messages[1].display_text(), "partial answer");

    let Message::Assistant(cancelled) = &messages[2] else {
        panic!("expected distinct cancelled assistant turn");
    };
    assert_eq!(cancelled.stop_reason, Some(StopReason::Cancelled));
    assert_eq!(messages[2].display_text(), "");
}

#[tokio::test]
async fn stream_cancel_after_tool_result_preserves_tool_history() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = FastToolThenPendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(FastTool)
            .memory(memory.clone())
            .session_id("stream-cancel-tool")
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("use the fast tool"));

    wait_for_stream_event(&mut stream, "tool finish", |event| {
        matches!(event, SessionEvent::Tool(ToolEvent::Finished(_)))
    })
    .await;
    stream.cancel();

    wait_for_stream_completion(&mut stream, "cancelled completion").await;
    let stored = memory
        .load("stream-cancel-tool")
        .await
        .expect("history should load after cancel");

    assert!(stored.iter().any(|message| {
        message.as_tool_result().is_some_and(|result| {
            result.tool_name == "FastTool" && result.model_content_text() == "fast tool complete"
        })
    }));
    assert_cancelled_assistant(
        stored.last().expect("cancel marker should be persisted"),
        "",
    );
}

#[tokio::test]
async fn unavailable_tools_are_hidden_from_model_requests() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(cersei_tools::file_read::ReadFileTool)
        .tool(UnavailableReadTool)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("fix the bug"))
        .await
        .expect("run should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 1);
    let tools: Vec<_> = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert!(tools.contains(&cersei_tools::tool_names::READ_FILE));
    assert!(!tools.contains(&"UnavailableRead"));
}

#[tokio::test]
async fn idle_agent_cancel_does_not_cancel_future_run() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    agent.cancel();
    let output = run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("idle cancel must not poison the next run");

    assert_eq!(output.text(), "answer");
}

#[tokio::test]
async fn concurrent_runs_return_already_running() {
    let provider = PendingProvider::default();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .build()
            .expect("agent should build"),
    );
    let running_agent = Arc::clone(&agent);
    let first_run =
        tokio::spawn(async move { run_agent(&running_agent, RunInput::new("first")).await });

    for _ in 0..20 {
        if provider.calls() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let second_run = run_agent(&agent, RunInput::new("second"))
        .await
        .expect_err("second run should fail while the first run is active");
    assert!(matches!(second_run, CerseiError::AlreadyRunning));

    agent.cancel();
    let first_result = tokio::time::timeout(Duration::from_millis(200), first_run)
        .await
        .expect("active cancel should unblock first run")
        .expect("first run task should not panic");
    assert!(matches!(first_result, Err(CerseiError::Cancelled)));
}

#[test]
fn hard_cancel_takes_priority_over_graceful_cancel() {
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();
    run_cancel.cancel();

    assert_eq!(
        cancel::poll_cancellation(&mut control_rx, &run_cancel, &graceful_cancel),
        Some(cancel::CancellationKind::Hard)
    );
}

#[tokio::test(start_paused = true)]
async fn provider_setup_stall_stops_at_work_cutoff() {
    let agent = Agent::builder()
        .provider(PendingProvider::default())
        .build()
        .expect("agent should build");
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let result = request::open_stream(
        &agent,
        empty_completion_request(),
        &mut control_rx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        execution.provider_grant(false),
    )
    .await;

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Boundary {
            boundary: crate::execution::ExecutionBoundary::WorkCutoff,
            response: None,
        })
    ));

    assert_eq!(execution.snapshot().model_calls, 1);
}

#[tokio::test(start_paused = true)]
async fn unbounded_provider_setup_stall_is_terminal() {
    let agent = Agent::builder()
        .provider(PendingProvider::default())
        .build()
        .expect("agent should build");
    let execution = ExecutionController::new(None);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let started = tokio::time::Instant::now();

    let result = request::open_stream(
        &agent,
        empty_completion_request(),
        &mut control_rx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        None,
    )
    .await;

    let Err(request::ModelAttemptError::Failed {
        error,
        semantic_output,
    }) = result
    else {
        panic!("provider setup should stop after the progress timeout");
    };
    assert!(!semantic_output);
    assert!(
        error
            .to_string()
            .contains("provider setup made no progress")
    );
    assert_eq!(started.elapsed(), request::MODEL_PROGRESS_TIMEOUT);
    assert_eq!(execution.snapshot().model_calls, 1);
}

#[tokio::test(start_paused = true)]
async fn silent_model_stream_is_retried_once_then_terminates() {
    let provider = OpenPendingStreamProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .build()
        .expect("agent should build");
    let started = tokio::time::Instant::now();

    let error = run_agent(&agent, RunInput::new("wait for a silent model"))
        .await
        .expect_err("silent model stream should terminate");

    assert!(
        error
            .to_string()
            .contains("response stream made no progress")
    );
    assert_eq!(
        started.elapsed(),
        request::MODEL_PROGRESS_TIMEOUT
            .saturating_mul(2)
            .saturating_add(Duration::from_secs(2))
    );
    assert_eq!(provider.calls(), 2, "silence gets exactly one retry");
}

#[tokio::test(start_paused = true)]
async fn silent_model_stream_retry_can_recover() {
    let provider = SilentThenSuccessProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .build()
        .expect("agent should build");
    let started = tokio::time::Instant::now();

    let output = run_agent(&agent, RunInput::new("retry a silent model"))
        .await
        .expect("one silent attempt should be retried");

    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert_eq!(output.text(), "answer");
    assert_eq!(provider.calls(), 2);
    assert_eq!(
        started.elapsed(),
        request::MODEL_PROGRESS_TIMEOUT.saturating_add(Duration::from_secs(2))
    );
}

#[tokio::test(start_paused = true)]
async fn provider_pings_do_not_extend_model_progress_timeout() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, mut event_rx) = mpsc::channel(4);
    let (stream_tx, stream_rx) = mpsc::channel(4);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let ping_task = tokio::spawn(async move {
        for _ in 0..2 {
            tokio::time::sleep(Duration::from_mins(1)).await;
            stream_tx
                .send(StreamEvent::Ping)
                .await
                .expect("stream remains open before timeout");
        }
        pending::<()>().await;
    });

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 7,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await;

    ping_task.abort();
    let Err(request::ModelAttemptError::Failed {
        error,
        semantic_output,
    }) = result
    else {
        panic!("provider pings must not count as model progress");
    };
    assert!(!semantic_output);
    assert!(
        error
            .to_string()
            .contains("response stream made no progress")
    );
    assert!(
        event_rx.try_recv().is_err(),
        "pings must not announce a model response"
    );
}

#[tokio::test(start_paused = true)]
async fn non_output_provider_frames_do_not_extend_model_progress_timeout() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(4);
    let (stream_tx, stream_rx) = mpsc::channel(4);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let frame_task = tokio::spawn(async move {
        stream_tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "test-model".to_string(),
            })
            .await
            .expect("stream remains open before timeout");
        for _ in 0..2 {
            tokio::time::sleep(Duration::from_mins(4)).await;
            stream_tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: None,
                    usage: Some(Usage::default()),
                })
                .await
                .expect("stream remains open before timeout");
        }
        pending::<()>().await;
    });
    let started = tokio::time::Instant::now();

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 7,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await;

    frame_task.abort();
    let Err(request::ModelAttemptError::Failed {
        error,
        semantic_output,
    }) = result
    else {
        panic!("non-output frames must not count as model progress");
    };
    assert!(!semantic_output);
    assert!(
        error
            .to_string()
            .contains("response stream made no progress")
    );
    assert_eq!(started.elapsed(), request::MODEL_PROGRESS_TIMEOUT);
}

#[tokio::test]
async fn non_streaming_run_drains_large_event_burst() {
    let agent = Agent::builder()
        .provider(BurstStreamProvider)
        .build()
        .expect("agent should build");

    let output = tokio::time::timeout(
        Duration::from_secs(1),
        run_agent(&agent, RunInput::new("stream many deltas")),
    )
    .await
    .expect("non-streaming event delivery must not fill its internal channel")
    .expect("burst response should complete");

    assert_eq!(output.text().len(), 600);
}

#[tokio::test(start_paused = true)]
async fn streaming_backpressure_still_delivers_terminal_error() {
    let agent = Arc::new(
        Agent::builder()
            .provider(BurstStreamProvider)
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("stream without a reader"));
    for _ in 0..1_000 {
        tokio::task::yield_now().await;
    }

    tokio::time::advance(context_events::EVENT_DELIVERY_TIMEOUT).await;
    for _ in 0..1_000 {
        tokio::task::yield_now().await;
    }

    let mut terminal_error = None;
    for _ in 0..520 {
        let event = next_stream_event(&mut stream, "backpressure terminal event").await;
        if let SessionEvent::Run(RunEvent::Error(error)) = event {
            terminal_error = Some(error);
            break;
        }
    }
    assert!(
        terminal_error
            .as_deref()
            .is_some_and(|error| error.contains("event delivery made no progress")),
        "backpressure must end with the reserved terminal event"
    );
}

#[tokio::test(start_paused = true)]
async fn required_event_backpressure_fails_before_reserved_terminal_delivery() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, mut event_rx) = mpsc::channel(2);
    let terminal = event_tx
        .clone()
        .reserve_owned()
        .await
        .expect("terminal capacity should be reserved");
    event_tx
        .send(SessionEvent::Run(RunEvent::Status("queued".to_string())))
        .await
        .expect("remaining event capacity should fill");
    let started = tokio::time::Instant::now();

    let error = context_events::emit_required_agent_event(
        &agent,
        &event_tx,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-1".to_string(),
            plan: expected_plan_proposal(),
        }),
    )
    .await
    .expect_err("required event delivery must not be silently dropped");
    assert!(
        error
            .to_string()
            .contains("event delivery made no progress")
    );
    assert_eq!(started.elapsed(), context_events::EVENT_DELIVERY_TIMEOUT);

    terminal.send(SessionEvent::Run(RunEvent::Error(error.to_string())));
    assert!(matches!(
        event_rx.recv().await,
        Some(SessionEvent::Run(RunEvent::Status(status))) if status == "queued"
    ));
    assert!(matches!(
        event_rx.recv().await,
        Some(SessionEvent::Run(RunEvent::Error(error)))
            if error.contains("event delivery made no progress")
    ));
}

#[tokio::test(start_paused = true)]
async fn unbounded_event_delivery_stall_is_terminal() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(1);
    event_tx
        .send(SessionEvent::Stream(
            crate::events::StreamEvent::ContentBlockStop { index: 99 },
        ))
        .await
        .expect("event channel should accept its first event");
    let (stream_tx, stream_rx) = mpsc::channel(1);
    stream_tx
        .send(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        })
        .await
        .expect("provider event should send");
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let started = tokio::time::Instant::now();

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await;

    let Err(request::ModelAttemptError::EventDelivery(error)) = result else {
        panic!("blocked event delivery should stop after the progress timeout");
    };
    assert!(
        error
            .to_string()
            .contains("event delivery made no progress")
    );
    assert_eq!(started.elapsed(), context_events::EVENT_DELIVERY_TIMEOUT);
}

#[tokio::test(start_paused = true)]
async fn stream_deadline_preserves_prose_and_discards_incomplete_tool_json() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(16);
    let (stream_tx, stream_rx) = mpsc::channel(16);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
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
            text: "kept prose".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "tool_use".to_string(),
            id: Some("partial-tool".to_string()),
            name: Some("shell".to_string()),
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::InputJsonDelta {
            index: 1,
            partial_json: "{\"command\":".to_string(),
        },
    ] {
        stream_tx.send(event).await.expect("event sends");
    }
    let grant = crate::execution::RunnerGrant {
        deadline: tokio::time::Instant::now() + Duration::from_secs(5),
        boundary: crate::execution::ExecutionBoundary::HardDeadline,
    };

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: Some(grant),
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await;

    let Err(request::ModelAttemptError::Boundary {
        response: Some(response),
        ..
    }) = result
    else {
        panic!("stream should stop at its deadline");
    };
    assert_eq!(response.stop_reason, StopReason::Deadline);
    assert_eq!(response.message.display_text(), "kept prose");
    assert!(super::super::tool_events::tool_use_blocks(&response.message).is_empty());
}

#[tokio::test(start_paused = true)]
async fn stream_forwarding_stops_at_deadline_when_event_channel_is_full() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(1);
    event_tx
        .send(SessionEvent::Stream(
            crate::events::StreamEvent::ContentBlockStop { index: 99 },
        ))
        .await
        .expect("event channel should accept its first event");
    let (stream_tx, stream_rx) = mpsc::channel(2);
    stream_tx
        .send(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        })
        .await
        .expect("provider event should send");
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let grant = crate::execution::RunnerGrant {
        deadline: tokio::time::Instant::now() + Duration::from_secs(5),
        boundary: crate::execution::ExecutionBoundary::HardDeadline,
    };

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: Some(grant),
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await;

    assert_eq!(tokio::time::Instant::now(), grant.deadline);
    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Boundary {
            boundary: crate::execution::ExecutionBoundary::HardDeadline,
            ..
        })
    ));
}

#[tokio::test(start_paused = true)]
async fn retry_refusal_reports_finalization_boundary() {
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(84)).await;

    let error = CerseiError::Provider("HTTP 503: overloaded".to_string());
    let plan = retry_plan(&error, false, 0, false).expect("provider error should be retryable");
    let reason = retry_refusal_reason(&execution, ModelRequestKind::Ordinary, &error, plan)
        .expect("retry should be refused");

    assert!(reason.contains("Skipped provider retry 1"));
    assert!(reason.contains("finalization reserve"));

    let silent_error = CerseiError::ProviderStream {
        failure: ProviderFailure::retryable("stream stalled", None),
    };
    let silent_plan = retry_plan(&silent_error, false, 3, false)
        .expect("silent retry budget must be independent");
    assert!(matches!(silent_plan.request, RetryRequest::Unchanged));
    assert!(
        retry_refusal_reason(
            &execution,
            ModelRequestKind::Ordinary,
            &silent_error,
            silent_plan,
        )
        .is_some(),
        "silent retries must still honor the execution boundary"
    );
}

#[tokio::test]
async fn hard_cancel_takes_priority_over_graceful_during_provider_open() {
    let provider = PendingProvider::default();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();
    run_cancel.cancel();

    let execution = ExecutionController::new(None);

    let result = request::open_stream(
        &agent,
        empty_completion_request(),
        &mut control_rx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        None,
    )
    .await;

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled { graceful: false })
    ));
    assert_eq!(execution.snapshot().model_calls, 0);
}

#[tokio::test]
async fn closed_control_channel_cancels_provider_setup() {
    let provider = PendingProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .build()
        .expect("agent should build");
    let (control_tx, mut control_rx) = mpsc::channel(1);
    drop(control_tx);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let execution = ExecutionController::new(None);

    let result = tokio::time::timeout(
        Duration::from_millis(200),
        request::open_stream(
            &agent,
            empty_completion_request(),
            &mut control_rx,
            &run_cancel,
            &graceful_cancel,
            &execution,
            None,
        ),
    )
    .await
    .expect("closed control channel should not hang");

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled { graceful: false })
    ));
    assert!(run_cancel.is_cancelled());
    assert!(
        provider.calls() <= 1,
        "provider setup should not hot-loop after control channel closes"
    );
}

#[tokio::test]
async fn closed_control_channel_cancels_stream_collection() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(4);
    let (_stream_tx, stream_rx) = mpsc::channel(1);
    let (control_tx, mut control_rx) = mpsc::channel(1);
    drop(control_tx);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let result = tokio::time::timeout(
        Duration::from_millis(200),
        request::collect_stream_response(
            &agent,
            CompletionStream::new(stream_rx),
            StreamAccumulator::new(),
            request::StreamRequestContext {
                grant: None,
                event_tx: &event_tx,
                control_rx: &mut control_rx,
                turn: 1,
                run_cancel: &run_cancel,
                graceful_cancel: &graceful_cancel,
                model: "test-model",
            },
        ),
    )
    .await
    .expect("closed control channel should not hang");

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled { graceful: false })
    ));
    assert!(run_cancel.is_cancelled());
}

#[expect(
    clippy::too_many_lines,
    reason = "integration-style stream collection regression keeps event ordering assertions together"
)]
#[tokio::test]
async fn stream_collection_forwards_block_events_in_order() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let (event_tx, mut event_rx) = mpsc::channel(16);
    let (stream_tx, stream_rx) = mpsc::channel(16);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    for event in [
        StreamEvent::MessageStart {
            id: "message-1".to_string(),
            model: "test-model".to_string(),
        },
        StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::TextDelta {
            index: 0,
            text: "hello".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "thinking".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::ThinkingDelta {
            index: 1,
            thinking: "reason".to_string(),
            kind: ThinkingKind::Hidden,
        },
        StreamEvent::ContentBlockStop { index: 1 },
        StreamEvent::ContentBlockStart {
            index: 2,
            block_type: "tool_use".to_string(),
            id: Some("tool-call-1".to_string()),
            name: Some("lookup".to_string()),
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::InputJsonDelta {
            index: 2,
            partial_json: "{\"query\":\"value\"}".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 2 },
        StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::ToolUse),
            usage: None,
        },
        StreamEvent::MessageStop,
    ] {
        stream_tx
            .send(event)
            .await
            .expect("provider event should send");
    }
    drop(stream_tx);

    request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 9,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await
    .expect("stream should collect");

    let mut response_starts = Vec::new();
    let mut forwarded = Vec::new();
    while let Ok(event) = event_rx.try_recv() {
        match event {
            SessionEvent::Turn(TurnEvent::ModelResponseStarted { turn, model }) => {
                response_starts.push((turn, model));
            }
            SessionEvent::Stream(event) => forwarded.push(event),
            _ => {}
        }
    }

    assert_eq!(response_starts, vec![(9, "test-model".to_string())]);
    assert_eq!(forwarded.len(), 9);
    assert!(matches!(
        &forwarded[0],
        crate::events::StreamEvent::ContentBlockStart { index: 0, block_type, .. }
            if block_type == "text"
    ));
    assert!(matches!(
        &forwarded[1],
        crate::events::StreamEvent::TextDelta { index: 0, text } if text == "hello"
    ));
    assert!(matches!(
        &forwarded[2],
        crate::events::StreamEvent::ContentBlockStop { index: 0 }
    ));
    assert!(matches!(
        &forwarded[3],
        crate::events::StreamEvent::ContentBlockStart { index: 1, block_type, .. }
            if block_type == "thinking"
    ));
    assert!(matches!(
        &forwarded[4],
        crate::events::StreamEvent::ThinkingDelta {
            index: 1,
            thinking,
            kind: ThinkingKind::Hidden,
        } if thinking == "reason"
    ));
    assert!(matches!(
        &forwarded[5],
        crate::events::StreamEvent::ContentBlockStop { index: 1 }
    ));
    assert!(matches!(
        &forwarded[6],
        crate::events::StreamEvent::ContentBlockStart {
            index: 2,
            block_type,
            id: Some(id),
            name: Some(name),
            presentation: Some(presentation),
            ..
        } if block_type == "tool_use"
            && id == "tool-call-1"
            && name == "lookup"
            && presentation.display_kind == cersei_tools::ToolDisplayKind::Generic
    ));
    assert!(matches!(
        &forwarded[7],
        crate::events::StreamEvent::InputJsonDelta {
            index: 2,
            partial_json,
        } if partial_json == "{\"query\":\"value\"}"
    ));
    assert!(matches!(
        &forwarded[8],
        crate::events::StreamEvent::ContentBlockStop { index: 2 }
    ));
}

#[tokio::test]
async fn hard_cancel_takes_priority_over_graceful_during_stream_collection() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(4);
    let (_stream_tx, stream_rx) = mpsc::channel(1);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    graceful_cancel.cancel();
    run_cancel.cancel();

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
        },
    )
    .await;

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Cancelled { graceful: false })
    ));
}
