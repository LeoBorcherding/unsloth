//! Agent runner: the core agentic loop.

mod guidance;
mod history;
mod request;
mod stop;
mod tool_output;
mod tool_policy;
mod tools;

use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_provider::{CompletionRequest, CompletionResponse};
use cersei_types::{CerseiError, Message, Result, Role, StopReason, ToolResultContent, Usage};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, RunInput, ToolCallRecord,
    events::{AgentControl, ContextSnapshot, SessionEvent, ToolResultStats},
};

use self::{
    guidance::GuidanceQueue,
    stop::{EndTurnContext, StopDecision, StopPolicy, TerminalStopContext},
    tools::ToolExecutionState,
};

pub use tool_output::apply_tool_result_budget;

pub(crate) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> ToolCallRecord {
    tools::execute_tool_once(agent, tool_name, tool_input).await
}

/// Run the agent without streaming (blocking until complete).
pub async fn run_agent(agent: &Agent, input: RunInput) -> Result<AgentOutput> {
    let (event_tx, _event_rx) = mpsc::channel(512);
    let (_control_tx, control_rx) = mpsc::channel(64);

    let result = run_agent_streaming(agent, input, event_tx, control_rx).await;

    match result {
        Ok(output) => {
            agent.emit(&SessionEvent::Complete(output.clone()));
            Ok(output)
        }
        Err(error) => {
            agent.emit(&SessionEvent::Error(error.to_string()));
            Err(error)
        }
    }
}

/// Core agentic loop with streaming events.
pub async fn run_agent_streaming(
    agent: &Agent,
    input: RunInput,
    event_tx: mpsc::Sender<SessionEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
) -> Result<AgentOutput> {
    let prompt = input.visible_text().to_string();
    let run_cancel = install_active_run_cancel(agent)?;
    let tool_cancel = combined_cancellation(agent.runtime.cancel_token.clone(), run_cancel.clone());
    let _active_run = ActiveRunGuard { agent };
    load_context_for_run(agent, &event_tx, &prompt).await?;
    let mut state = StreamingRunState::new(agent, &input, prompt, tool_cancel);

    loop {
        let Some(turn) =
            prepare_next_turn(agent, &event_tx, &mut control_rx, &run_cancel, &mut state).await?
        else {
            break;
        };

        let response = stream_model_turn(
            agent,
            &event_tx,
            &mut control_rx,
            &run_cancel,
            turn,
            &mut state.guidance,
        )
        .await?;
        let cumulative = record_completed_model_turn(agent, &event_tx, turn, &response).await?;

        match handle_stop_reason(agent, &event_tx, &mut state, turn, &response, &cumulative).await {
            TurnAction::ContinueImmediately => continue,
            TurnAction::ContinueAfterCompact => {}
            TurnAction::Break => break,
        }

        request::compact_if_needed(agent, &event_tx, turn).await;
    }

    history::persist_session_history(agent, &event_tx).await?;
    Ok(build_output_and_report(agent, state.last_stop_reason, state.turn, state.tool_calls).await)
}

struct StreamingRunState {
    prompt: String,
    guidance: GuidanceQueue,
    tool_state: ToolExecutionState,
    stop_policy: StopPolicy,
    tool_calls: Vec<ToolCallRecord>,
    last_stop_reason: StopReason,
    turn: u32,
}

impl StreamingRunState {
    fn new(
        agent: &Agent,
        input: &RunInput,
        prompt: String,
        tool_cancel: CancellationToken,
    ) -> Self {
        let mut guidance = GuidanceQueue::new();
        if let Some(plan_intent) = input.plan_intent() {
            guidance.push_plan_intent(plan_intent);
        }

        Self {
            prompt,
            guidance,
            tool_state: ToolExecutionState::new(agent, tool_cancel),
            stop_policy: StopPolicy::new(),
            tool_calls: Vec::new(),
            last_stop_reason: StopReason::EndTurn,
            turn: 0,
        }
    }

    fn next_turn(&mut self) -> u32 {
        self.turn = self.turn.saturating_add(1);
        self.turn
    }

    fn reached_max_turns(&self, agent: &Agent) -> bool {
        agent
            .model
            .max_turns
            .is_some_and(|max_turns| self.turn >= max_turns)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnAction {
    ContinueImmediately,
    ContinueAfterCompact,
    Break,
}

async fn load_context_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    prompt: &str,
) -> Result<()> {
    history::load_session_history(agent, event_tx).await?;
    let mut messages = agent.conversation.messages.lock();
    crate::conversation::normalize_consecutive_assistant_messages(&mut messages);
    messages.push(Message::user(prompt));
    Ok(())
}

async fn prepare_next_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    state: &mut StreamingRunState,
) -> Result<Option<u32>> {
    if state.reached_max_turns(agent) {
        return Ok(None);
    }

    let turn = state.next_turn();
    handle_control_messages(control_rx, run_cancel)?;
    if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }

    emit_turn_start(agent, event_tx, turn).await;
    let compactions = {
        let mut messages = agent.conversation.messages.lock();
        tool_output::apply_tool_result_budget(&mut messages, agent.runtime.tool_result_budget)
    };
    for compaction in compactions {
        emit_agent_event(
            agent,
            event_tx,
            SessionEvent::ToolResultCompacted(compaction),
        )
        .await;
    }
    run_pre_model_hooks(agent, turn).await?;
    Ok(Some(turn))
}

async fn stream_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    turn: u32,
    guidance: &mut GuidanceQueue,
) -> Result<CompletionResponse> {
    let request_bundle = request::build_completion_request(
        agent,
        turn,
        agent.conversation.messages.lock().clone(),
        guidance,
    );
    let token_estimate = request_token_estimate(&request_bundle.request);
    emit_context_snapshot(
        agent,
        event_tx,
        turn,
        &request_bundle.request.messages,
        token_estimate,
        &request_bundle.model,
    )
    .await;
    emit_model_request_start(
        agent,
        event_tx,
        turn,
        request_bundle.message_count,
        token_estimate,
    )
    .await;

    let mut stream_retry_count = 0u32;
    loop {
        let (rx, accumulator) = request::open_stream_with_retry(
            agent,
            request_bundle.request.clone(),
            event_tx,
            control_rx,
            run_cancel,
        )
        .await?;
        emit_model_response_start(agent, event_tx, turn, &request_bundle.model).await;

        match request::collect_stream_response(
            agent,
            rx,
            accumulator,
            event_tx,
            control_rx,
            run_cancel,
        )
        .await
        {
            Ok(response) => return Ok(response),
            Err(error)
                if error.is_retryable() && request::can_retry_provider(stream_retry_count) =>
            {
                stream_retry_count = stream_retry_count.saturating_add(1);
                request::wait_before_provider_retry(
                    agent,
                    event_tx,
                    control_rx,
                    run_cancel,
                    stream_retry_count,
                    &error,
                )
                .await?;
            }
            Err(error) => return Err(error),
        }
    }
}

async fn record_completed_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let cumulative = record_model_response(agent, event_tx, model, response).await;
    run_post_model_hooks(agent, turn, &cumulative).await?;
    run_turns_elapsed_hooks(agent, turn, &cumulative).await;
    emit_turn_complete(
        agent,
        event_tx,
        turn,
        &response.stop_reason,
        &response.usage,
    )
    .await;
    Ok(cumulative)
}

async fn handle_stop_reason(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    cumulative: &Usage,
) -> TurnAction {
    state.last_stop_reason = response.stop_reason.clone();

    match response.stop_reason {
        StopReason::EndTurn => {
            match state
                .stop_policy
                .handle_end_turn(EndTurnContext {
                    agent,
                    prompt: &state.prompt,
                    tool_calls: &state.tool_calls,
                    turn,
                    event_tx,
                    guidance: &mut state.guidance,
                })
                .await
            {
                StopDecision::Continue => TurnAction::ContinueImmediately,
                StopDecision::Break => TurnAction::Break,
            }
        }
        StopReason::ToolUse => {
            state.stop_policy.reset_max_tokens();
            tools::execute_tool_calls(
                agent,
                &mut state.tool_state,
                &response.message,
                turn,
                cumulative.cost_usd.unwrap_or(0.0),
                event_tx,
                &mut state.tool_calls,
            )
            .await;
            if state.stop_policy.handle_after_tool_use(
                agent,
                &state.tool_calls,
                &mut state.guidance,
            ) == StopDecision::Break
            {
                return TurnAction::Break;
            }
            if state.stop_policy.detect_doom_loop(&state.tool_calls) {
                state.guidance.push_doom_loop();
                emit_status(agent, event_tx, "Repeated failing tool pattern detected").await;
            }
            TurnAction::ContinueAfterCompact
        }
        StopReason::MaxTokens => {
            if state.stop_policy.handle_max_tokens(&mut state.guidance) == StopDecision::Break {
                return handle_terminal_stop(agent, event_tx, state).await;
            }
            TurnAction::ContinueAfterCompact
        }
        StopReason::StopSequence | StopReason::ContentFilter => {
            handle_terminal_stop(agent, event_tx, state).await
        }
    }
}

async fn handle_terminal_stop(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut StreamingRunState,
) -> TurnAction {
    match state
        .stop_policy
        .handle_terminal_stop(TerminalStopContext {
            agent,
            tool_calls: &state.tool_calls,
            event_tx,
            guidance: &mut state.guidance,
        })
        .await
    {
        StopDecision::Continue => TurnAction::ContinueImmediately,
        StopDecision::Break => TurnAction::Break,
    }
}

fn install_active_run_cancel(agent: &Agent) -> Result<CancellationToken> {
    let run_cancel = CancellationToken::new();
    let mut active_run_cancel = agent.runtime.active_run_cancel.lock();
    if active_run_cancel.is_some() {
        return Err(CerseiError::AlreadyRunning);
    }
    *active_run_cancel = Some(run_cancel.clone());
    Ok(run_cancel)
}

fn combined_cancellation(
    global_cancel: CancellationToken,
    run_cancel: CancellationToken,
) -> CancellationToken {
    let combined = CancellationToken::new();
    let child = combined.clone();
    tokio::spawn(async move {
        tokio::select! {
            () = global_cancel.cancelled() => child.cancel(),
            () = run_cancel.cancelled() => child.cancel(),
        }
    });
    combined
}

struct ActiveRunGuard<'a> {
    agent: &'a Agent,
}

impl Drop for ActiveRunGuard<'_> {
    fn drop(&mut self) {
        self.agent.runtime.active_run_cancel.lock().take();
    }
}

fn handle_control_messages(
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
) -> Result<()> {
    if let Ok(AgentControl::Cancel) = control_rx.try_recv() {
        run_cancel.cancel();
        return Err(CerseiError::Cancelled);
    }

    if run_cancel.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }
    Ok(())
}

async fn emit_turn_start(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, turn: u32) {
    let event = SessionEvent::TurnStart { turn };
    emit_agent_event(agent, event_tx, event).await;
}

async fn emit_model_request_start(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    message_count: usize,
    token_estimate: u64,
) {
    let event = SessionEvent::ModelRequestStart {
        turn,
        message_count,
        token_estimate,
    };
    emit_agent_event(agent, event_tx, event).await;
}

async fn emit_context_snapshot(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    messages: &[Message],
    token_estimate: u64,
    model: &str,
) {
    let (tool_result_chars, tool_results_by_tool) = tool_result_stats(messages);
    let event = SessionEvent::ContextSnapshot(ContextSnapshot {
        turn,
        message_count: messages.len(),
        token_estimate,
        context_window: agent.provider.context_window(model),
        tool_result_chars,
        tool_result_budget: agent.runtime.tool_result_budget,
        compression_level: "off".to_string(),
        tool_results_by_tool,
    });
    emit_agent_event(agent, event_tx, event).await;
}

fn request_token_estimate(request: &CompletionRequest) -> u64 {
    let tool_defs = serde_json::to_string(&request.tools).ok();
    crate::context_analyzer::analyze_context(
        request.system.as_deref(),
        tool_defs.as_deref(),
        &request.messages,
    )
    .total_tokens
}

fn tool_result_stats(messages: &[Message]) -> (usize, Vec<ToolResultStats>) {
    let mut total = 0usize;
    let mut by_tool = std::collections::BTreeMap::<String, ToolResultStats>::new();

    for message in messages {
        let Message::ToolResult(result) = message else {
            continue;
        };
        let chars = tool_result_chars(&result.content);
        total = total.saturating_add(chars);
        let stats = by_tool
            .entry(result.tool_name.clone())
            .or_insert_with(|| ToolResultStats {
                tool_name: result.tool_name.clone(),
                count: 0,
                chars: 0,
            });
        stats.count = stats.count.saturating_add(1);
        stats.chars = stats.chars.saturating_add(chars);
    }

    (total, by_tool.into_values().collect())
}

fn tool_result_chars(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                cersei_types::ContentBlock::Text { text } => text.len(),
                cersei_types::ContentBlock::Image { .. }
                | cersei_types::ContentBlock::ToolCall { .. }
                | cersei_types::ContentBlock::Thinking { .. }
                | cersei_types::ContentBlock::RedactedThinking { .. }
                | cersei_types::ContentBlock::Document { .. }
                | cersei_types::ContentBlock::Unknown { .. } => 0,
            })
            .sum(),
    }
}

async fn emit_model_response_start(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    model: &str,
) {
    let event = SessionEvent::ModelResponseStart {
        turn,
        model: model.to_string(),
    };
    emit_agent_event(agent, event_tx, event).await;
}

async fn emit_cost_update(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn_usage: &Usage,
    cumulative: &Usage,
) {
    let event = SessionEvent::CumulativeUsage {
        turn_cost: turn_usage.cost_usd.unwrap_or(0.0),
        cumulative_cost: cumulative.cost_usd.unwrap_or(0.0),
        input_tokens: cumulative.input_tokens,
        output_tokens: cumulative.output_tokens,
    };
    emit_agent_event(agent, event_tx, event).await;
}

async fn emit_turn_complete(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    stop_reason: &StopReason,
    usage: &Usage,
) {
    let event = SessionEvent::TurnComplete {
        turn,
        stop_reason: stop_reason.clone(),
        usage: usage.clone(),
    };
    emit_agent_event(agent, event_tx, event).await;
}

async fn emit_status(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, status: &str) {
    let event = SessionEvent::Status(status.to_string());
    emit_agent_event(agent, event_tx, event).await;
}

async fn emit_agent_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    event: SessionEvent,
) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn record_model_response(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    model: &str,
    response: &CompletionResponse,
) -> Usage {
    agent
        .conversation
        .cumulative_usage
        .lock()
        .merge(&response.usage);
    agent
        .runtime
        .cost_tracker
        .add_with_model(&response.usage, model);

    let cumulative = agent.conversation.cumulative_usage.lock().clone();
    emit_cost_update(agent, event_tx, &response.usage, &cumulative).await;
    crate::conversation::push_message(
        &mut agent.conversation.messages.lock(),
        response.message.clone(),
    );
    cumulative
}

async fn build_output_and_report(
    agent: &Agent,
    stop_reason: StopReason,
    turns: u32,
    tool_calls: Vec<crate::ToolCallRecord>,
) -> AgentOutput {
    let last_message = agent
        .conversation
        .messages
        .lock()
        .iter()
        .rev()
        .find(|message| message.role() == Role::Assistant)
        .cloned()
        .unwrap_or_else(|| Message::assistant(""));

    let output = AgentOutput {
        message: last_message,
        usage: agent.conversation.cumulative_usage.lock().clone(),
        stop_reason,
        turns,
        tool_calls,
    };

    for reporter in &agent.integrations.reporters {
        reporter.on_complete(&output).await;
    }

    output
}

async fn run_pre_model_hooks(agent: &Agent, turn: u32) -> Result<()> {
    let hook_ctx = HookContext {
        event: HookEvent::PreModelTurn,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn,
        cumulative_cost_usd: agent
            .conversation
            .cumulative_usage
            .lock()
            .cost_usd
            .unwrap_or(0.0),
        message_count: agent.conversation.messages.lock().len(),
    };
    match cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await {
        HookAction::Block(reason) => {
            Err(CerseiError::Provider(format!("Blocked by hook: {reason}")))
        }
        HookAction::Continue | HookAction::ModifyInput(_) => Ok(()),
    }
}

async fn run_post_model_hooks(agent: &Agent, turn: u32, cumulative: &Usage) -> Result<()> {
    let hook_ctx = HookContext {
        event: HookEvent::PostModelTurn,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn,
        cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
        message_count: agent.conversation.messages.lock().len(),
    };
    match cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await {
        HookAction::Block(reason) => {
            Err(CerseiError::Provider(format!("Blocked by hook: {reason}")))
        }
        HookAction::Continue | HookAction::ModifyInput(_) => Ok(()),
    }
}

async fn run_turns_elapsed_hooks(agent: &Agent, turn: u32, cumulative: &Usage) {
    if turn == 0 || !turn.is_multiple_of(agent.runtime.turns_elapsed_cadence) {
        return;
    }

    let cadence_ctx = HookContext {
        event: HookEvent::TurnsElapsed,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn,
        cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
        message_count: agent.conversation.messages.lock().len(),
    };
    let _ = cersei_hooks::run_hooks(&agent.integrations.hooks, &cadence_ctx).await;
}

#[cfg(test)]
mod tests {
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
    use cersei_provider::{
        CompletionRequest, CompletionStream, Provider, ProviderCapabilities, StreamAccumulator,
    };
    use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab, Role, StreamEvent};

    use super::*;

    #[derive(Clone)]
    struct CapturingProvider {
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        stop_reasons: Arc<Mutex<VecDeque<StopReason>>>,
    }

    #[derive(Clone, Default)]
    struct PendingProvider {
        calls: Arc<AtomicUsize>,
    }

    #[derive(Clone, Default)]
    struct SubmitPlanOnceProvider {
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        calls: Arc<AtomicUsize>,
        submit_on_call: usize,
    }

    #[derive(Clone, Default)]
    struct SubmitPlanEveryProvider;

    #[derive(Clone, Default)]
    struct RetryableStreamErrorProvider {
        requests: Arc<Mutex<Vec<CompletionRequest>>>,
        calls: Arc<AtomicUsize>,
    }

    struct UnavailableReadTool;
    struct SlowTool;

    #[derive(Clone, Default)]
    struct SlowToolOnceProvider {
        calls: Arc<AtomicUsize>,
    }

    impl CapturingProvider {
        fn new(stop_reasons: impl IntoIterator<Item = StopReason>) -> Self {
            Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                stop_reasons: Arc::new(Mutex::new(stop_reasons.into_iter().collect())),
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

    impl SubmitPlanOnceProvider {
        fn after_end_turns(end_turns: usize) -> Self {
            Self {
                submit_on_call: end_turns,
                ..Self::default()
            }
        }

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

    #[async_trait]
    impl cersei_tools::Tool for UnavailableReadTool {
        fn name(&self) -> &'static str {
            "UnavailableRead"
        }

        fn description(&self) -> &'static str {
            "Read-only test tool that is not configured."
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
    impl cersei_tools::Tool for SlowTool {
        fn name(&self) -> &'static str {
            "SlowTool"
        }

        fn description(&self) -> &'static str {
            "Never completes unless cancelled by the runner."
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
    impl Provider for CapturingProvider {
        fn name(&self) -> &'static str {
            "capture"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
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
            Ok(streaming_text_response(stop_reason))
        }
    }

    #[async_trait]
    impl Provider for PendingProvider {
        fn name(&self) -> &'static str {
            "pending"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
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
    impl Provider for SlowToolOnceProvider {
        fn name(&self) -> &'static str {
            "slow-tool-once"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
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
    impl Provider for SubmitPlanOnceProvider {
        fn name(&self) -> &'static str {
            "submit-plan-once"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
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
            if call_index == self.submit_on_call {
                Ok(streaming_submit_plan_tool_call_response())
            } else {
                Ok(streaming_text_response(StopReason::EndTurn))
            }
        }
    }

    #[async_trait]
    impl Provider for SubmitPlanEveryProvider {
        fn name(&self) -> &'static str {
            "submit-plan-every"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities {
                streaming: true,
                tool_use: true,
                ..Default::default()
            }
        }

        async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
            Ok(streaming_submit_plan_tool_call_response())
        }
    }

    #[async_trait]
    impl Provider for RetryableStreamErrorProvider {
        fn name(&self) -> &'static str {
            "retryable-stream-error"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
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
                Ok(streaming_error_response(
                    "HTTP 520: {\"error\":{\"message\":\"Provider returned error\"}}",
                ))
            } else {
                Ok(streaming_text_response(StopReason::EndTurn))
            }
        }
    }

    fn streaming_text_response(stop_reason: StopReason) -> CompletionStream {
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
                    text: "answer".to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(stop_reason),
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

    fn streaming_error_response(message: &'static str) -> CompletionStream {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::Error {
                    message: message.to_string(),
                })
                .await;
        });
        CompletionStream::new(rx)
    }

    fn streaming_submit_plan_tool_call_response() -> CompletionStream {
        streaming_tool_call_response(
            cersei_tools::tool_names::SUBMIT_PLAN,
            submit_plan_arguments(),
        )
    }

    fn streaming_tool_call_response(
        tool_name: &str,
        arguments: serde_json::Value,
    ) -> CompletionStream {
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

    fn submit_plan_arguments() -> serde_json::Value {
        serde_json::json!({
            "name": "Implement configurable formatter",
            "proposal": [
                {
                    "title": "Requirements",
                    "body": "Add a configurable output formatter while preserving the current default behavior."
                },
                {
                    "title": "Technical Design",
                    "body": "Update `crates/example/src/format.rs`, the FormatOptions dispatch, and the output rendering path."
                },
                {
                    "title": "Testing",
                    "body": "Add unit coverage for option selection, formatted output, and default behavior."
                }
            ],
            "delivery_plan": [
                {
                    "title": "Option selection",
                    "body": "Introduce formatter selection and keep the current formatter as the default."
                },
                {
                    "title": "Formatter execution",
                    "body": "Apply the selected formatter and normalize the output."
                },
                {
                    "title": "Verification",
                    "body": "Run focused formatter tests and cargo check."
                }
            ]
        })
    }

    fn expected_plan_proposal() -> PlanProposal {
        PlanProposal {
            name: "Implement configurable formatter".to_string(),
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
        let mut stream = agent.run_stream(RunInput::new(input));
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            let done = matches!(event, SessionEvent::Complete(_) | SessionEvent::Error(_));
            events.push(event);
            if done {
                break;
            }
        }
        events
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
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        run_agent(
            &agent,
            RunInput::accepted_plan(
                "# Plan\nShip the typed plan protocol",
                crate::AcceptedPlanContext::CurrentSession,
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
        assert!(system.contains("# Plan\nShip the typed plan protocol"));
        assert!(agent.messages().iter().all(|message| {
            !message
                .get_all_text()
                .contains("# Plan\nShip the typed plan protocol")
        }));
    }

    #[tokio::test]
    async fn end_turn_after_tool_use_does_not_force_depth_retry() {
        let provider = CapturingProvider::new([StopReason::ToolUse, StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        let output = run_agent(&agent, RunInput::new("what is auto dream feature for?"))
            .await
            .expect("agent should complete");

        assert_eq!(captured.requests().len(), 2);
        assert_eq!(output.turns, 2);
        assert_eq!(output.stop_reason, StopReason::EndTurn);
    }

    #[tokio::test]
    async fn max_tokens_continuation_is_request_local_system_text() {
        let provider = CapturingProvider::new([StopReason::MaxTokens, StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .max_turns(3)
            .auto_compact(false)
            .build()
            .await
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
                .get_all_text()
                .contains("Continue from exactly where you stopped.")
        }));
    }

    #[tokio::test]
    async fn appended_system_prompt_is_sent_with_base_prompt() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .system_prompt("base instructions")
            .append_system_prompt("appended instructions")
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        run_agent(&agent, RunInput::new("hello"))
            .await
            .expect("agent should complete");

        let requests = captured.requests();
        let system = requests[0]
            .system
            .as_deref()
            .expect("system prompt should be present");

        assert!(system.contains("base instructions"));
        assert!(system.contains("appended instructions"));
    }

    #[tokio::test]
    async fn model_request_events_include_context_snapshot_and_token_estimate() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let agent = Arc::new(
            Agent::builder()
                .provider(provider)
                .auto_compact(false)
                .build()
                .await
                .expect("agent should build"),
        );

        let events = collect_stream_events(agent, "hello").await;

        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::ContextSnapshot(snapshot)
                    if snapshot.token_estimate > 0
                        && snapshot.message_count > 0
                        && snapshot.context_window > 0
            )
        }));
        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::ModelRequestStart {
                    token_estimate,
                    message_count,
                    ..
                } if *token_estimate > 0 && *message_count > 0
            )
        }));
    }

    #[tokio::test]
    async fn retryable_stream_http_error_retries_model_turn() {
        let provider = RetryableStreamErrorProvider::default();
        let captured = provider.clone();
        let agent = Arc::new(
            Agent::builder()
                .provider(provider)
                .auto_compact(false)
                .build()
                .await
                .expect("agent should build"),
        );

        let events = collect_stream_events(agent, "hello").await;

        assert_eq!(captured.requests().len(), 2);
        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Status(status)
                    if status.starts_with("Provider error. Retrying in ")
            )
        }));
        assert!(events.iter().any(|event| {
            matches!(event, SessionEvent::Complete(output) if output.stop_reason == StopReason::EndTurn)
        }));
        assert!(
            !events
                .iter()
                .any(|event| { matches!(event, SessionEvent::Error(_)) })
        );
    }

    #[tokio::test]
    async fn plan_mode_instructions_are_request_local_system_text() {
        let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .system_prompt("base instructions")
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        run_agent(&agent, RunInput::new("hello"))
            .await
            .expect("default-mode run should complete");
        agent.set_mode(crate::SessionMode::Plan);
        run_agent(&agent, RunInput::new("plan this"))
            .await
            .expect("plan-mode run should complete");

        let requests = captured.requests();
        assert_eq!(requests.len(), 2);
        assert!(
            !requests[0]
                .system
                .as_deref()
                .is_some_and(|system| system.contains("SDK Plan Mode"))
        );
        assert!(
            requests[1]
                .system
                .as_deref()
                .is_some_and(|system| system.contains("SDK Plan Mode"))
        );
        assert!(
            agent
                .messages()
                .iter()
                .all(|message| { !message.get_all_text().contains("SDK Plan Mode") })
        );
    }

    #[tokio::test]
    async fn plan_mode_request_exposes_only_planning_and_read_tools() {
        let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::file_read::FileReadTool)
            .tool(cersei_tools::file_write::FileWriteTool)
            .tool(cersei_tools::file_edit::FileEditTool)
            .tool(cersei_tools::bash::BashTool)
            .tool(cersei_tools::plan_mode::EnterPlanModeTool)
            .tool(cersei_tools::plan_mode::ExitPlanModeTool)
            .tool(cersei_tools::todo_write::TodoWriteTool)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .max_turns(2)
            .auto_compact(false)
            .build()
            .await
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
        assert!(default_tools.contains(&cersei_tools::tool_names::READ));
        assert!(default_tools.contains(&cersei_tools::tool_names::WRITE));
        assert!(default_tools.contains(&cersei_tools::tool_names::EDIT));
        assert!(default_tools.contains(&cersei_tools::tool_names::BASH));
        assert!(default_tools.contains(&cersei_tools::tool_names::TODO_WRITE));
        assert!(!default_tools.contains(&cersei_tools::tool_names::SUBMIT_PLAN));

        let plan_tools: Vec<_> = requests[1]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert!(plan_tools.contains(&cersei_tools::tool_names::READ));
        assert!(plan_tools.contains(&cersei_tools::tool_names::BASH));
        assert!(plan_tools.contains(&cersei_tools::tool_names::TODO_WRITE));
        assert!(plan_tools.contains(&cersei_tools::tool_names::SUBMIT_PLAN));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::ENTER_PLAN_MODE));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::EXIT_PLAN_MODE));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::WRITE));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::EDIT));
    }

    #[tokio::test]
    async fn default_main_agent_can_exceed_ten_turns() {
        let provider = CapturingProvider::new(
            std::iter::repeat_n(StopReason::ToolUse, 11).chain([StopReason::EndTurn]),
        );
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        let output = run_agent(&agent, RunInput::new("keep using tools"))
            .await
            .expect("run should complete");

        assert_eq!(captured.requests().len(), 12);
        assert_eq!(output.turns, 12);
    }

    #[tokio::test]
    async fn explicit_max_turns_caps_run() {
        let provider = CapturingProvider::new(std::iter::repeat_n(StopReason::ToolUse, 8));
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .max_turns(3)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        let output = run_agent(&agent, RunInput::new("keep using tools"))
            .await
            .expect("run should complete at explicit cap");

        assert_eq!(captured.requests().len(), 3);
        assert_eq!(output.turns, 3);
    }

    #[tokio::test]
    async fn plan_mode_continues_after_model_stop_without_submit_plan() {
        let provider = SubmitPlanOnceProvider::after_end_turns(1);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);

        let output = run_agent(&agent, RunInput::new("plan configurable formatting"))
            .await
            .expect("plan-mode run should complete");

        let requests = captured.requests();
        assert_eq!(requests.len(), 2);
        assert!(
            requests[1]
                .system
                .as_deref()
                .is_some_and(|system| system.contains("call SubmitPlan now"))
        );
        assert_eq!(output.stop_reason, StopReason::ToolUse);
    }

    #[tokio::test]
    async fn plan_mode_model_stop_emits_typed_submit_plan_nudge() {
        let agent = Arc::new(
            Agent::builder()
                .provider(SubmitPlanOnceProvider::after_end_turns(1))
                .tool(cersei_tools::submit_plan::SubmitPlanTool)
                .auto_compact(false)
                .build()
                .await
                .expect("agent should build"),
        );
        agent.set_mode(crate::SessionMode::Plan);

        let events = collect_stream_events(agent, "plan configurable formatting").await;

        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::PlanModeNudged(nudge)
                    if nudge.kind == crate::events::PlanModeNudgeKind::SubmitPlan
                        && nudge.count == 1
                        && nudge.max == crate::plan_mode::MAX_PLAN_SUBMIT_NUDGES
            )
        }));
    }

    #[tokio::test]
    async fn plan_mode_internal_continuation_does_not_persist_adjacent_assistants() {
        let agent = Agent::builder()
            .provider(SubmitPlanOnceProvider::after_end_turns(1))
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);

        run_agent(&agent, RunInput::new("plan configurable formatting"))
            .await
            .expect("plan-mode run should complete");

        let messages = agent.messages();
        assert!(
            !messages
                .windows(2)
                .any(|pair| pair[0].role() == Role::Assistant && pair[1].role() == Role::Assistant),
            "history must not end up with adjacent assistant messages: {messages:#?}",
        );
    }

    #[tokio::test]
    async fn plan_mode_stop_sequence_uses_terminal_plan_nudge() {
        let provider = CapturingProvider::new([StopReason::StopSequence, StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .max_turns(2)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);

        run_agent(&agent, RunInput::new("implement configurable formatting"))
            .await
            .expect("plan-mode run should complete");

        let requests = captured.requests();
        assert!(requests.len() >= 2);
        assert!(
            requests[1]
                .system
                .as_deref()
                .is_some_and(|system| system.contains("call SubmitPlan now"))
        );
    }

    #[tokio::test]
    async fn plan_mode_successful_submit_plan_stops_after_tool_result() {
        let provider = SubmitPlanOnceProvider::default();
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);

        let output = run_agent(&agent, RunInput::new("plan configurable formatting"))
            .await
            .expect("plan-mode run should complete");

        assert_eq!(captured.requests().len(), 1);
        assert_eq!(output.stop_reason, StopReason::ToolUse);
        assert!(output.tool_calls.iter().any(|tool_call| tool_call.name
            == cersei_tools::tool_names::SUBMIT_PLAN
            && !tool_call.is_error));
    }

    #[tokio::test]
    async fn successful_submit_plan_emits_tool_end_then_plan_submitted() {
        let agent = Arc::new(
            Agent::builder()
                .provider(SubmitPlanEveryProvider)
                .tool(cersei_tools::submit_plan::SubmitPlanTool)
                .session_id("plan-session")
                .auto_compact(false)
                .build()
                .await
                .expect("agent should build"),
        );
        agent.set_mode(crate::SessionMode::Plan);

        let events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;
        let tool_end_index = events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    SessionEvent::ToolFinished { name, is_error: false, .. }
                        if name == cersei_tools::tool_names::SUBMIT_PLAN
                )
            })
            .expect("SubmitPlan ToolFinished should be emitted");
        let plan_event = events
            .get(tool_end_index + 1)
            .expect("plan event should follow ToolFinished");

        match plan_event {
            SessionEvent::PlanSubmitted {
                id,
                session_id,
                plan,
            } => {
                assert_eq!(id, "tool-call-1");
                assert_eq!(session_id, "plan-session");
                assert_eq!(plan, &expected_plan_proposal());
            }
            event => panic!("expected PlanSubmitted after ToolFinished, got {event:?}"),
        }
    }

    #[tokio::test]
    async fn second_successful_submit_plan_emits_plan_updated() {
        let agent = Arc::new(
            Agent::builder()
                .provider(SubmitPlanEveryProvider)
                .tool(cersei_tools::submit_plan::SubmitPlanTool)
                .session_id("plan-session")
                .auto_compact(false)
                .build()
                .await
                .expect("agent should build"),
        );
        agent.set_mode(crate::SessionMode::Plan);

        let first_events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;
        assert!(first_events.iter().any(|event| {
            matches!(event, SessionEvent::PlanSubmitted { plan, .. } if plan == &expected_plan_proposal())
        }));

        let second_events = collect_stream_events(Arc::clone(&agent), "revise plan").await;

        assert!(second_events.iter().any(|event| {
            matches!(event, SessionEvent::PlanUpdated { plan, .. } if plan == &expected_plan_proposal())
        }));
        assert!(
            !second_events
                .iter()
                .any(|event| { matches!(event, SessionEvent::PlanSubmitted { .. }) })
        );
    }

    #[tokio::test]
    async fn stale_build_mode_submit_plan_emits_no_plan_event() {
        let agent = Arc::new(
            Agent::builder()
                .provider(SubmitPlanEveryProvider)
                .tool(cersei_tools::submit_plan::SubmitPlanTool)
                .max_turns(2)
                .auto_compact(false)
                .build()
                .await
                .expect("agent should build"),
        );

        let events = collect_stream_events(agent, "chat normally").await;

        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::ToolFinished { name, is_error: true, .. }
                    if name == cersei_tools::tool_names::SUBMIT_PLAN
            )
        }));
        assert!(!events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::PlanSubmitted { .. } | SessionEvent::PlanUpdated { .. }
            )
        }));
    }

    #[tokio::test]
    async fn stale_build_mode_submit_plan_model_call_is_rejected() {
        let provider = SubmitPlanOnceProvider::default();
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .max_turns(2)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        let output = run_agent(&agent, RunInput::new("chat normally"))
            .await
            .expect("run should complete");

        let submit_plan = output
            .tool_calls
            .iter()
            .find(|tool_call| tool_call.name == cersei_tools::tool_names::SUBMIT_PLAN)
            .expect("stale model call should be recorded");
        assert!(submit_plan.is_error);
        assert!(submit_plan.result.contains("not visible in Build mode"));
    }

    #[tokio::test]
    async fn explicit_user_submit_plan_can_execute_in_build_mode() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        let result = agent
            .execute_tool_once(
                cersei_tools::tool_names::SUBMIT_PLAN,
                submit_plan_arguments(),
            )
            .await
            .expect("explicit tool execution should complete");

        assert_eq!(result.name, cersei_tools::tool_names::SUBMIT_PLAN);
        assert!(!result.is_error);
        assert!(result.result.contains("Plan submitted"));
    }

    #[tokio::test]
    async fn cancellation_during_slow_tool_returns_promptly() {
        let cancel_token = tokio_util::sync::CancellationToken::new();
        let agent = Agent::builder()
            .provider(SlowToolOnceProvider::default())
            .tool(SlowTool)
            .cancel_token(cancel_token.clone())
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        let run =
            tokio::spawn(async move { run_agent(&agent, RunInput::new("use slow tool")).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel_token.cancel();

        let joined = tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .expect("run should return after cancellation")
            .expect("runner task should not panic");

        assert!(matches!(joined, Err(CerseiError::Cancelled)));
    }

    #[tokio::test]
    async fn unavailable_tools_are_hidden_from_model_requests() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .tool(cersei_tools::file_read::FileReadTool)
            .tool(UnavailableReadTool)
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        run_agent(&agent, RunInput::new("hello"))
            .await
            .expect("run should complete");

        let requests = captured.requests();
        assert_eq!(requests.len(), 1);
        let tools: Vec<_> = requests[0]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert!(tools.contains(&cersei_tools::tool_names::READ));
        assert!(!tools.contains(&"UnavailableRead"));
    }

    #[test]
    fn sync_build_rejects_mcp_servers() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let result = Agent::builder()
            .provider(provider)
            .mcp_server(cersei_mcp::McpServerConfig::stdio("docs", "node", &[]))
            .build_sync();
        let Err(error) = result else {
            panic!("sync build should reject MCP config");
        };

        assert!(error.to_string().contains("build().await"));
    }

    #[tokio::test]
    async fn idle_agent_cancel_does_not_cancel_future_run() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let agent = Agent::builder()
            .provider(provider)
            .auto_compact(false)
            .build()
            .await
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
                .auto_compact(false)
                .build()
                .await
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

    #[tokio::test]
    async fn closed_control_channel_cancels_provider_setup() {
        let provider = PendingProvider::default();
        let agent = Agent::builder()
            .provider(provider.clone())
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");
        let (event_tx, _event_rx) = mpsc::channel(4);
        let (control_tx, mut control_rx) = mpsc::channel(1);
        drop(control_tx);
        let run_cancel = CancellationToken::new();

        let result = tokio::time::timeout(
            Duration::from_millis(200),
            request::open_stream_with_retry(
                &agent,
                empty_completion_request(),
                &event_tx,
                &mut control_rx,
                &run_cancel,
            ),
        )
        .await
        .expect("closed control channel should not hang");

        assert!(matches!(result, Err(CerseiError::Cancelled)));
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
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");
        let (event_tx, _event_rx) = mpsc::channel(4);
        let (_stream_tx, stream_rx) = mpsc::channel(1);
        let (control_tx, mut control_rx) = mpsc::channel(1);
        drop(control_tx);
        let run_cancel = CancellationToken::new();

        let result = tokio::time::timeout(
            Duration::from_millis(200),
            request::collect_stream_response(
                &agent,
                stream_rx,
                StreamAccumulator::new(),
                &event_tx,
                &mut control_rx,
                &run_cancel,
            ),
        )
        .await
        .expect("closed control channel should not hang");

        assert!(matches!(result, Err(CerseiError::Cancelled)));
        assert!(run_cancel.is_cancelled());
    }
}
