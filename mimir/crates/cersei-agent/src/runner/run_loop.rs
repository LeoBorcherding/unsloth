use cersei_provider::CompletionResponse;
use cersei_types::{CerseiError, Result, StopReason, Usage};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, PlanRunIntent, RunInput, SessionMode, ToolCallRecord,
    context_analyzer::ContextAnalysis,
    contract::ContractNudge,
    events::{AgentControl, RunEvent, SessionEvent, ToolEvent},
    turn_mode::{BuildSubmode, ESCALATE_TO_CODE_TOOL, ModeClassification, TurnMode, classify_turn},
};

use super::{
    compaction,
    context_events::{
        emit_agent_event, emit_context_snapshot, emit_model_request_start,
        emit_model_response_start, emit_status, emit_turn_complete, emit_turn_start,
        record_model_response, request_context_analysis,
    },
    guidance::GuidanceQueue,
    history,
    model_hooks::{run_post_model_hooks, run_pre_model_hooks, run_turns_elapsed_hooks},
    output::build_output_and_report,
    reference_context, request,
    stop::{EndTurnContext, StopDecision, StopPolicy, TerminalStopContext},
    tool_output, tool_pipeline,
    tool_state::ToolExecutionState,
};

const TOOL_RESULT_CHARS_PER_TOKEN: u64 = 4;

/// Run the agent without streaming (blocking until complete).
pub async fn run_agent(agent: &Agent, input: RunInput) -> Result<AgentOutput> {
    let (event_tx, _event_rx) = mpsc::channel(512);
    let (_control_tx, control_rx) = mpsc::channel(64);

    let result = run_agent_streaming(agent, input, event_tx, control_rx).await;

    match result {
        Ok(output) => {
            agent.emit(&SessionEvent::Run(RunEvent::Complete(Box::new(
                output.clone(),
            ))));
            Ok(output)
        }
        Err(error) => {
            agent.emit(&SessionEvent::Run(RunEvent::Error(error.to_string())));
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
    let run_cancel = install_active_run_cancel(agent)?;
    let tool_cancel = combined_cancellation(agent.runtime.cancel_token.clone(), run_cancel.clone());
    let _active_run = ActiveRunGuard { agent };
    load_context_for_run(agent, &event_tx, &input).await?;
    let classification = classify_mode_for_run(agent, &event_tx, &input, &run_cancel).await?;
    agent.set_mode(classification.mode.session_mode());
    let mut state = StreamingRunState::new(agent, &input, tool_cancel, classification.mode);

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
            state.turn_mode,
        )
        .await?;
        let cumulative = record_completed_model_turn(agent, &event_tx, turn, &response).await?;

        match handle_stop_reason(agent, &event_tx, &mut state, turn, &response, &cumulative).await?
        {
            TurnAction::ContinueImmediately | TurnAction::ContinueAfterCompact => {}
            TurnAction::Break => break,
        }
    }

    history::persist_session_history(agent, &event_tx).await?;
    Ok(build_output_and_report(agent, state.last_stop_reason, state.turn, state.tool_calls).await)
}

struct StreamingRunState {
    guidance: GuidanceQueue,
    tool_state: ToolExecutionState,
    stop_policy: StopPolicy,
    tool_calls: Vec<ToolCallRecord>,
    last_stop_reason: StopReason,
    turn: u32,
    turn_mode: TurnMode,
}

impl StreamingRunState {
    fn new(
        agent: &Agent,
        input: &RunInput,
        tool_cancel: CancellationToken,
        turn_mode: TurnMode,
    ) -> Self {
        configure_plan_artifact_for_run(agent, input);
        let mut guidance = GuidanceQueue::new();
        if let Some(plan_intent) = input.plan_intent() {
            guidance.push_plan_intent(plan_intent);
        }

        Self {
            guidance,
            tool_state: ToolExecutionState::new(agent, tool_cancel),
            stop_policy: StopPolicy::new(),
            tool_calls: Vec::new(),
            last_stop_reason: StopReason::EndTurn,
            turn: 0,
            turn_mode,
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

fn configure_plan_artifact_for_run(agent: &Agent, input: &RunInput) {
    let session_id = agent.session_id();
    let Some(plan_intent) = input.plan_intent() else {
        return;
    };

    if let Some(path) = plan_intent.plan_artifact_path() {
        agent.runtime.tool_runtime.set_plan_file(
            session_id,
            cersei_tools::PlanFileArtifact::new(
                path.to_path_buf(),
                plan_intent.plan_name().map(ToString::to_string),
            ),
        );
    } else {
        agent.runtime.tool_runtime.clear_plan_file(session_id);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnAction {
    ContinueImmediately,
    ContinueAfterCompact,
    Break,
}

async fn apply_request_tool_result_budget(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) -> bool {
    let budget_chars = request_tool_result_budget_chars(
        agent,
        &request_bundle.model,
        analysis,
        request_bundle.request.max_tokens,
    );
    if budget_chars >= agent.runtime.tool_result_budget {
        return false;
    }

    let compactions = tool_output::budget::apply_request_tool_result_budget(
        &mut request_bundle.request.messages,
        budget_chars,
    );
    for compaction in &compactions {
        emit_agent_event(
            agent,
            event_tx,
            SessionEvent::Tool(ToolEvent::ResultCompacted(compaction.clone())),
        )
        .await;
    }
    !compactions.is_empty()
}

fn request_tool_result_budget_chars(
    agent: &Agent,
    model: &str,
    analysis: &ContextAnalysis,
    max_tokens: u32,
) -> usize {
    if analysis.tool_results_tokens == 0 {
        return agent.runtime.tool_result_budget;
    }

    let context_window = agent.provider.context_window(model);
    if context_window == 0 {
        return agent.runtime.tool_result_budget;
    }

    let target_tokens = compaction::compaction_target_tokens(
        context_window,
        u64::from(max_tokens),
        agent.runtime.compact_threshold,
    );
    let non_tool_tokens = analysis
        .total_tokens
        .saturating_sub(analysis.tool_results_tokens);
    let tool_budget_tokens = target_tokens.saturating_sub(non_tool_tokens);
    token_budget_to_chars(tool_budget_tokens).min(agent.runtime.tool_result_budget)
}

fn token_budget_to_chars(tokens: u64) -> usize {
    usize::try_from(tokens.saturating_mul(TOOL_RESULT_CHARS_PER_TOKEN)).unwrap_or(usize::MAX)
}

fn build_analyzed_request(
    agent: &Agent,
    nudges: &[ContractNudge],
    turn_mode: TurnMode,
) -> (request::CompletionRequestBundle, ContextAnalysis) {
    let messages = agent.conversation.messages.lock().clone();
    let request_bundle =
        request::build_completion_request_with_nudges(agent, messages, nudges.to_vec(), turn_mode);
    let analysis = request_context_analysis(&request_bundle.request);
    (request_bundle, analysis)
}

async fn classify_mode_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    run_cancel: &CancellationToken,
) -> Result<ModeClassification> {
    let session_mode = if matches!(input.plan_intent(), Some(PlanRunIntent::Implement { .. })) {
        SessionMode::Build
    } else {
        agent.mode()
    };
    let classification = classify_turn(
        agent.runtime.turn_classifier.as_ref(),
        session_mode,
        input.visible_text(),
        &agent.runtime.cancel_token,
        run_cancel,
    )
    .await?;
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(crate::events::TurnEvent::ModeClassified {
            mode: classification.mode,
            source: classification.source,
            provider: classification.provider.clone(),
            model: classification.model.clone(),
            fallback_reason: classification.fallback_reason.clone(),
        }),
    )
    .await;
    Ok(classification)
}

async fn load_context_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
) -> Result<()> {
    history::load_session_history(agent, event_tx).await?;
    {
        let mut messages = agent.conversation.messages.lock();
        messages.push(reference_context::user_message_for_input(agent, input)?);
    }
    history::checkpoint_session_history(agent).await?;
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
    turn_mode: TurnMode,
) -> Result<CompletionResponse> {
    let nudges = request::request_local_nudges(agent, turn, turn_mode, guidance.drain_nudges());
    let nudge_names = nudge_trace_names(&nudges);
    let (mut request_bundle, mut analysis) = build_analyzed_request(agent, &nudges, turn_mode);
    if apply_request_tool_result_budget(agent, event_tx, &mut request_bundle, &analysis).await {
        analysis = request_context_analysis(&request_bundle.request);
    }
    if let Some(pending_compaction) = compaction::preflight_compact_if_needed(
        agent,
        event_tx,
        turn,
        &request_bundle.model,
        &analysis,
        request_bundle.message_count,
        request_bundle.request.max_tokens,
    )
    .await?
    {
        (request_bundle, analysis) = build_analyzed_request(agent, &nudges, turn_mode);
        compaction::complete_preflight_compaction(agent, event_tx, pending_compaction, &analysis)
            .await?;
    }
    let context_window = agent.provider.context_window(&request_bundle.model);
    if context_window > 0 && analysis.total_tokens > context_window {
        return Err(CerseiError::ContextOverflow {
            used: analysis.total_tokens,
            limit: context_window,
            breakdown: compaction::token_breakdown(&analysis),
        });
    }
    emit_context_snapshot(
        agent,
        event_tx,
        turn,
        &request_bundle.request.messages,
        &analysis,
        &request_bundle.model,
    )
    .await;
    emit_model_request_start(
        agent,
        event_tx,
        turn,
        request_bundle.message_count,
        &analysis,
        nudge_names,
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

fn nudge_trace_names(nudges: &[ContractNudge]) -> Vec<String> {
    nudges
        .iter()
        .map(ContractNudge::trace_name)
        .map(ToString::to_string)
        .collect()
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
) -> Result<TurnAction> {
    state.last_stop_reason = response.stop_reason.clone();

    match response.stop_reason {
        StopReason::EndTurn => {
            let action = match state
                .stop_policy
                .handle_end_turn(EndTurnContext {
                    agent,
                    tool_calls: &state.tool_calls,
                    turn,
                    event_tx,
                    guidance: &mut state.guidance,
                })
                .await
            {
                StopDecision::Continue => TurnAction::ContinueImmediately,
                StopDecision::Break => TurnAction::Break,
            };
            history::checkpoint_session_history(agent).await?;
            Ok(action)
        }
        StopReason::ToolUse => {
            state.stop_policy.reset_max_tokens();
            let previous_tool_count = state.tool_calls.len();
            tool_pipeline::execute_tool_calls(
                agent,
                &mut state.tool_state,
                &response.message,
                event_tx,
                &mut state.tool_calls,
                tool_pipeline::ToolExecutionRunContext {
                    turn,
                    cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
                    turn_mode: state.turn_mode,
                },
            )
            .await;
            handle_mode_escalation(agent, event_tx, state, previous_tool_count).await;
            history::checkpoint_session_history(agent).await?;
            if state.stop_policy.handle_after_tool_use(
                agent,
                &state.tool_calls,
                &mut state.guidance,
            ) == StopDecision::Break
            {
                return Ok(TurnAction::Break);
            }
            if state.stop_policy.detect_doom_loop(&state.tool_calls) {
                state.guidance.push_doom_loop();
                emit_status(agent, event_tx, "Repeated failing tool pattern detected").await;
            }
            Ok(TurnAction::ContinueAfterCompact)
        }
        StopReason::MaxTokens => {
            if state.stop_policy.handle_max_tokens(&mut state.guidance) == StopDecision::Break {
                return handle_terminal_stop(agent, event_tx, state).await;
            }
            Ok(TurnAction::ContinueAfterCompact)
        }
        StopReason::StopSequence | StopReason::ContentFilter => {
            handle_terminal_stop(agent, event_tx, state).await
        }
    }
}

async fn handle_mode_escalation(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut StreamingRunState,
    previous_tool_count: usize,
) {
    let Some(from) = state.turn_mode.build_submode() else {
        return;
    };
    if !from.can_escalate_to_code() {
        return;
    }

    let Some(reason) = state.tool_calls[previous_tool_count..]
        .iter()
        .find(|record| record.name == ESCALATE_TO_CODE_TOOL && !record.is_error)
        .map(escalation_reason)
    else {
        return;
    };

    state.turn_mode = TurnMode::Build(BuildSubmode::Code);
    agent.set_mode(SessionMode::Build);
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(crate::events::TurnEvent::ModeEscalated {
            from,
            to: BuildSubmode::Code,
            reason,
        }),
    )
    .await;
}

fn escalation_reason(record: &ToolCallRecord) -> String {
    record
        .input
        .get("reason")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
        .unwrap_or("Code mode requested")
        .to_string()
}

async fn handle_terminal_stop(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut StreamingRunState,
) -> Result<TurnAction> {
    let action = match state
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
    };
    history::checkpoint_session_history(agent).await?;
    Ok(action)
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

#[cfg(test)]
mod tests;
