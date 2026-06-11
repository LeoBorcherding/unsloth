//! Agent runner: the core agentic loop.

mod guidance;
mod history;
mod plan_stop;
mod request;
mod stop;
mod tool_policy;
mod tools;

use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_provider::CompletionResponse;
use cersei_types::{CerseiError, Message, Result, Role, StopReason, Usage};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, RunInput, ToolCallRecord,
    events::{AgentControl, AgentEvent},
};

use self::{
    guidance::GuidanceQueue,
    stop::{EndTurnContext, StopDecision, StopPolicy, TerminalStopContext},
    tools::ToolExecutionState,
};

pub use tools::apply_tool_result_budget;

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
            agent.emit(&AgentEvent::Complete(output.clone()));
            Ok(output)
        }
        Err(error) => {
            agent.emit(&AgentEvent::Error(error.to_string()));
            Err(error)
        }
    }
}

/// Core agentic loop with streaming events.
#[expect(
    clippy::too_many_lines,
    reason = "public runner loop intentionally stays as orchestration over focused helpers"
)]
pub async fn run_agent_streaming(
    agent: &Agent,
    input: RunInput,
    event_tx: mpsc::Sender<AgentEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
) -> Result<AgentOutput> {
    let prompt = input.visible_text().to_string();
    let run_cancel = install_active_run_cancel(agent)?;
    let tool_cancel = combined_cancellation(agent.runtime.cancel_token.clone(), run_cancel.clone());
    let _active_run = ActiveRunGuard { agent };
    history::load_session_history(agent, &event_tx).await?;

    {
        let mut messages = agent.conversation.messages.lock();
        crate::conversation::normalize_consecutive_assistant_messages(&mut messages);
        messages.push(Message::user(&prompt));
    }
    let mut guidance = GuidanceQueue::new();
    for transient in input.transient_guidance() {
        guidance.push_transient(transient);
    }
    if guidance::is_analysis_prompt(&prompt) {
        guidance.push_analysis_hint();
    }

    let mut tool_calls = Vec::new();
    let mut tool_state = ToolExecutionState::new(agent, tool_cancel);
    let mut stop_policy = StopPolicy::new();
    let mut had_tool_use = false;
    let mut last_stop_reason = StopReason::EndTurn;
    let mut turn = 0u32;

    loop {
        if agent
            .model
            .max_turns
            .is_some_and(|max_turns| turn >= max_turns)
        {
            break;
        }

        turn = turn.saturating_add(1);
        handle_control_messages(&mut control_rx, &run_cancel)?;
        if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
            return Err(CerseiError::Cancelled);
        }

        emit_turn_start(agent, &event_tx, turn).await;
        {
            let mut messages = agent.conversation.messages.lock();
            apply_tool_result_budget(&mut messages, agent.runtime.tool_result_budget);
        }

        let request_bundle = request::build_completion_request(
            agent,
            turn,
            agent.conversation.messages.lock().clone(),
            &mut guidance,
        );
        emit_model_request_start(agent, &event_tx, turn, request_bundle.message_count).await;

        let (rx, accumulator) = request::open_stream_with_retry(
            agent,
            request_bundle.request,
            &event_tx,
            &mut control_rx,
            &run_cancel,
        )
        .await?;
        emit_model_response_start(agent, &event_tx, turn, &request_bundle.model).await;

        let response = request::collect_stream_response(
            agent,
            rx,
            accumulator,
            &event_tx,
            &mut control_rx,
            &run_cancel,
        )
        .await?;
        last_stop_reason = response.stop_reason.clone();

        let cumulative =
            record_model_response(agent, &event_tx, &request_bundle.model, &response).await;

        run_post_model_hooks(agent, turn, &cumulative).await?;
        run_turns_elapsed_hooks(agent, turn, &cumulative).await;
        emit_turn_complete(
            agent,
            &event_tx,
            turn,
            &response.stop_reason,
            &response.usage,
        )
        .await;

        match response.stop_reason {
            StopReason::EndTurn => {
                match stop_policy
                    .handle_end_turn(EndTurnContext {
                        agent,
                        prompt: &prompt,
                        tool_calls: &tool_calls,
                        had_tool_use,
                        turn,
                        event_tx: &event_tx,
                        guidance: &mut guidance,
                    })
                    .await
                {
                    StopDecision::Continue => {
                        continue;
                    }
                    StopDecision::Break => break,
                }
            }
            StopReason::ToolUse => {
                stop_policy.reset_max_tokens();
                had_tool_use = true;
                tools::execute_tool_calls(
                    agent,
                    &mut tool_state,
                    &response.message,
                    turn,
                    cumulative.cost_usd.unwrap_or(0.0),
                    &event_tx,
                    &mut tool_calls,
                )
                .await;
                if stop_policy.handle_after_tool_use(agent, &tool_calls, &mut guidance)
                    == StopDecision::Break
                {
                    break;
                }
                if stop_policy.detect_doom_loop(&tool_calls) {
                    guidance.push_doom_loop();
                    emit_status(agent, &event_tx, "Repeated failing tool pattern detected").await;
                }
            }
            StopReason::MaxTokens => {
                if stop_policy.handle_max_tokens(&mut guidance) == StopDecision::Break {
                    match stop_policy
                        .handle_terminal_stop(TerminalStopContext {
                            agent,
                            tool_calls: &tool_calls,
                            event_tx: &event_tx,
                            guidance: &mut guidance,
                        })
                        .await
                    {
                        StopDecision::Continue => {
                            continue;
                        }
                        StopDecision::Break => break,
                    }
                }
            }
            StopReason::StopSequence | StopReason::ContentFilter => {
                match stop_policy
                    .handle_terminal_stop(TerminalStopContext {
                        agent,
                        tool_calls: &tool_calls,
                        event_tx: &event_tx,
                        guidance: &mut guidance,
                    })
                    .await
                {
                    StopDecision::Continue => {
                        continue;
                    }
                    StopDecision::Break => break,
                }
            }
        }

        request::compact_if_needed(agent, &event_tx).await;
    }

    history::persist_session_history(agent, &event_tx).await?;
    Ok(build_output_and_report(agent, last_stop_reason, turn, tool_calls).await)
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

async fn emit_turn_start(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>, turn: u32) {
    let event = AgentEvent::TurnStart { turn };
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn emit_model_request_start(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    turn: u32,
    message_count: usize,
) {
    let event = AgentEvent::ModelRequestStart {
        turn,
        message_count,
        token_estimate: 0,
    };
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn emit_model_response_start(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    turn: u32,
    model: &str,
) {
    let event = AgentEvent::ModelResponseStart {
        turn,
        model: model.to_string(),
    };
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn emit_cost_update(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    turn_usage: &Usage,
    cumulative: &Usage,
) {
    let event = AgentEvent::CostUpdate {
        turn_cost: turn_usage.cost_usd.unwrap_or(0.0),
        cumulative_cost: cumulative.cost_usd.unwrap_or(0.0),
        input_tokens: cumulative.input_tokens,
        output_tokens: cumulative.output_tokens,
    };
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn emit_turn_complete(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    turn: u32,
    stop_reason: &StopReason,
    usage: &Usage,
) {
    let event = AgentEvent::TurnComplete {
        turn,
        stop_reason: stop_reason.clone(),
        usage: usage.clone(),
    };
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn emit_status(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>, status: &str) {
    let event = AgentEvent::Status(status.to_string());
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

async fn record_model_response(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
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

async fn run_post_model_hooks(agent: &Agent, turn: u32, cumulative: &Usage) -> Result<()> {
    let hook_ctx = HookContext {
        event: HookEvent::PostModelTurn,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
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

    #[async_trait]
    impl cersei_tools::Tool for UnavailableReadTool {
        fn name(&self) -> &str {
            "UnavailableRead"
        }

        fn description(&self) -> &str {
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
        fn name(&self) -> &str {
            "SlowTool"
        }

        fn description(&self) -> &str {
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
        fn name(&self) -> &str {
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
        fn name(&self) -> &str {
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
        fn name(&self) -> &str {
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
        fn name(&self) -> &str {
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
        fn name(&self) -> &str {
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

    async fn collect_stream_events(agent: Arc<Agent>, input: &str) -> Vec<AgentEvent> {
        let mut stream = agent.run_stream(RunInput::new(input));
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            let done = matches!(event, AgentEvent::Complete(_) | AgentEvent::Error(_));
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
    async fn analysis_guidance_is_request_local_system_text() {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .system_prompt("base")
            .auto_compact(false)
            .build()
            .await
            .expect("agent should build");

        run_agent(&agent, RunInput::new("analyze this repo"))
            .await
            .expect("agent should complete");

        let requests = captured.requests();
        let system = requests[0]
            .system
            .as_deref()
            .expect("analysis guidance should be system text");
        assert!(system.contains("base"));
        assert!(system.contains("repository-analysis"));
        assert!(
            agent
                .messages()
                .iter()
                .all(|message| !message.get_all_text().contains("repository-analysis"))
        );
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
        assert!(plan_tools.contains(&cersei_tools::tool_names::TODO_WRITE));
        assert!(plan_tools.contains(&cersei_tools::tool_names::SUBMIT_PLAN));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::ENTER_PLAN_MODE));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::EXIT_PLAN_MODE));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::WRITE));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::EDIT));
        assert!(!plan_tools.contains(&cersei_tools::tool_names::BASH));
    }

    #[tokio::test]
    async fn default_main_agent_can_exceed_ten_turns() {
        let provider = CapturingProvider::new(
            std::iter::repeat(StopReason::ToolUse)
                .take(11)
                .chain([StopReason::EndTurn]),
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
        let provider = CapturingProvider::new(std::iter::repeat(StopReason::ToolUse).take(8));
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
                .is_some_and(|system| system.contains("stopped without calling SubmitPlan"))
        );
        assert_eq!(output.stop_reason, StopReason::ToolUse);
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
                .is_some_and(|system| system.contains("stopped without calling SubmitPlan"))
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
                    AgentEvent::ToolEnd { name, is_error: false, .. }
                        if name == cersei_tools::tool_names::SUBMIT_PLAN
                )
            })
            .expect("SubmitPlan ToolEnd should be emitted");
        let plan_event = events
            .get(tool_end_index + 1)
            .expect("plan event should follow ToolEnd");

        match plan_event {
            AgentEvent::PlanSubmitted {
                id,
                session_id,
                plan,
            } => {
                assert_eq!(id, "tool-call-1");
                assert_eq!(session_id, "plan-session");
                assert_eq!(plan, &expected_plan_proposal());
            }
            event => panic!("expected PlanSubmitted after ToolEnd, got {event:?}"),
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
            matches!(event, AgentEvent::PlanSubmitted { plan, .. } if plan == &expected_plan_proposal())
        }));

        let second_events = collect_stream_events(Arc::clone(&agent), "revise plan").await;

        assert!(second_events.iter().any(|event| {
            matches!(event, AgentEvent::PlanUpdated { plan, .. } if plan == &expected_plan_proposal())
        }));
        assert!(
            !second_events
                .iter()
                .any(|event| { matches!(event, AgentEvent::PlanSubmitted { .. }) })
        );
    }

    #[tokio::test]
    async fn stale_default_mode_submit_plan_emits_no_plan_event() {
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
                AgentEvent::ToolEnd { name, is_error: true, .. }
                    if name == cersei_tools::tool_names::SUBMIT_PLAN
            )
        }));
        assert!(!events.iter().any(|event| {
            matches!(
                event,
                AgentEvent::PlanSubmitted { .. } | AgentEvent::PlanUpdated { .. }
            )
        }));
    }

    #[tokio::test]
    async fn stale_default_mode_submit_plan_model_call_is_rejected() {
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
        assert!(submit_plan.result.contains("not visible in Default mode"));
    }

    #[tokio::test]
    async fn explicit_user_submit_plan_can_execute_in_default_mode() {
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
        let error = match result {
            Ok(_) => panic!("sync build should reject MCP config"),
            Err(error) => error,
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
