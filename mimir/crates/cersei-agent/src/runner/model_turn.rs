use cersei_provider::{CompletionResponse, CompletionStream, StreamAccumulator};
use cersei_types::{CerseiError, Result, StopReason};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, ExecutionController,
    context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
    events::{AgentControl, SessionEvent},
    turn_mode::{SelectedMode, tool_policy::ModelRequestKind},
};

use super::{
    cancel,
    context_events::{
        current_cumulative_cost_usd, emit_context_snapshot, emit_model_request_start, emit_status,
        record_completed_model_turn,
    },
    context_frame,
    guidance::{GuidanceQueue, guidance_trace_names},
    history, request,
    retry::{self, RetryRequest},
    tool_hooks,
    tool_state::ToolExecutionState,
};

const CONTEXT_SAFETY_TOKENS: u64 = 4_096;
pub(super) const FINALIZATION_MAX_TOKENS: u32 = 1_024;

pub(super) fn request_input_tokens(
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) -> u64 {
    let Some((assistant_index, observed)) = request_bundle
        .request
        .messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, message)| match message {
            cersei_types::Message::Assistant(assistant) => assistant
                .usage
                .as_ref()
                .map(cersei_types::Usage::observed_input_tokens)
                .filter(|tokens| *tokens > 0)
                .map(|tokens| (index, tokens)),
            cersei_types::Message::User(_)
            | cersei_types::Message::System(_)
            | cersei_types::Message::ToolResult(_) => None,
        })
    else {
        return analysis.total_tokens;
    };

    let mut prefix = request_bundle.request.clone();
    prefix.messages.truncate(assistant_index);
    let prefix_estimate = super::context_events::request_context_analysis(&prefix).total_tokens;
    observed.saturating_add(analysis.total_tokens.saturating_sub(prefix_estimate))
}

pub(super) fn request_needs_checkpoint(
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
    context_window: u64,
) -> bool {
    crate::history_compression::checkpoint_input_pressure(
        request_input_tokens(request_bundle, analysis),
        context_window,
    )
}

fn fit_request_output_budget(
    request_bundle: &mut request::CompletionRequestBundle,
    input_tokens: u64,
    context_window: u64,
) -> bool {
    if context_window == 0 {
        return true;
    }

    let available = context_window
        .saturating_sub(input_tokens)
        .saturating_sub(CONTEXT_SAFETY_TOKENS);
    let Ok(available) = u32::try_from(available) else {
        return true;
    };
    if available == 0 {
        return false;
    }

    request_bundle.request.max_tokens = request_bundle.request.max_tokens.min(available);
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "request activation emits one consistent frame to hooks, events, and the context ledger"
)]
async fn activate_request_frame(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_state: &mut ToolExecutionState,
    turn: u32,
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
    context_outcome: &mut super::context::ContextFrameOutcome,
    guidance_names: Vec<String>,
) {
    let analysis = authoritative_request_analysis(request_bundle, analysis);
    tool_state
        .context_ledger
        .replace_with(std::mem::take(&mut context_outcome.ledger));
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
        guidance_names.clone(),
        acceptance_pack_ids(&guidance_names),
    )
    .await;
    tool_hooks::run_before_model_request_hooks(
        agent,
        turn,
        &request_bundle.model,
        request_bundle.message_count,
        current_cumulative_cost_usd(agent),
        &analysis,
        guidance_names,
    )
    .await;
}

fn authoritative_request_analysis(
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) -> ContextAnalysis {
    let authoritative = request_input_tokens(request_bundle, analysis);
    let mut adjusted = analysis.clone();
    let observed_delta = authoritative.saturating_sub(adjusted.total_tokens);
    adjusted.conversation_history_tokens = adjusted
        .conversation_history_tokens
        .saturating_add(observed_delta);
    adjusted.active_input_tokens = adjusted.active_input_tokens.saturating_add(observed_delta);
    adjusted.total_tokens = adjusted.total_tokens.saturating_add(observed_delta);
    adjusted
}

fn context_overflow_without_checkpoint(error: &CerseiError) -> CerseiError {
    CerseiError::Provider(format!(
        "Provider context overflow; no legal reducing active-run checkpoint is available: {error}"
    ))
}

pub(super) async fn process_active_checkpoint(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
    cause: &str,
) -> Result<Option<crate::HistoryCompressionOutcome>> {
    match agent
        .runtime
        .history_compression
        .process_active_run(
            agent,
            crate::history_compression::ActiveCheckpointContext {
                event_tx,
                run_cancel,
                graceful_cancel,
                execution,
                cause,
            },
        )
        .await
    {
        Ok(outcome) => Ok(Some(outcome)),
        Err(CerseiError::Cancelled)
            if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "overflow recovery needs the current request, cancellation, and event state"
)]
async fn checkpoint_and_rebuild_after_overflow(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
    before_request_tokens: u64,

    model: &str,
    error: &CerseiError,
) -> Result<Option<request::CompletionRequestBundle>> {
    retry::promote_to_finalization(execution, request_kind, request_guidance, guidance_names);

    let Some(outcome) = process_active_checkpoint(
        agent,
        event_tx,
        run_cancel,
        graceful_cancel,
        execution,
        "provider context overflow",
    )
    .await?
    else {
        return Ok(None);
    };
    if !matches!(
        outcome,
        crate::HistoryCompressionOutcome::Applied { .. }
            | crate::HistoryCompressionOutcome::TimeUnavailable
    ) {
        let error = context_overflow_without_checkpoint(error);
        let failed_response = request::provider_error_response(model, &error);
        record_completed_model_turn(
            agent,
            event_tx,
            turn,
            &failed_response,
            selection.session_mode(),
        )
        .await?;
        return Err(error);
    }
    let checkpoint_applied = matches!(outcome, crate::HistoryCompressionOutcome::Applied { .. });

    let (mut request_bundle, analysis, mut context_outcome) =
        context_frame::build_analyzed_request(
            agent,
            request_guidance,
            *selection,
            execution,
            *request_kind,
        )?;
    let context_window = agent.provider.context_window(&request_bundle.model);
    let input_tokens = request_input_tokens(&request_bundle, &analysis);

    if checkpoint_applied {
        crate::history_compression::HistoryProcessor::emit_active_measurement(
            agent,
            event_tx,
            "provider context overflow",
            before_request_tokens,
            input_tokens,
            execution,
        );
    }
    if !fit_request_output_budget(&mut request_bundle, input_tokens, context_window) {
        let error = context_overflow_without_checkpoint(error);
        let failed_response = request::provider_error_response(&request_bundle.model, &error);
        record_completed_model_turn(
            agent,
            event_tx,
            turn,
            &failed_response,
            selection.session_mode(),
        )
        .await?;
        return Err(error);
    }
    clamp_finalization_output(&mut request_bundle, *request_kind);
    activate_request_frame(
        agent,
        event_tx,
        tool_state,
        turn,
        &request_bundle,
        &analysis,
        &mut context_outcome,
        guidance_names.clone(),
    )
    .await;
    Ok(Some(request_bundle))
}

fn clamp_finalization_output(
    request_bundle: &mut request::CompletionRequestBundle,
    request_kind: ModelRequestKind,
) {
    if request_kind == ModelRequestKind::Finalization {
        request_bundle.request.max_tokens = request_bundle
            .request
            .max_tokens
            .min(FINALIZATION_MAX_TOKENS);
    }
}

struct ModelTurnState {
    request_kind: ModelRequestKind,
    request_guidance: Vec<RequestGuidance>,
    guidance_names: Vec<String>,
    request_bundle: request::CompletionRequestBundle,
    analysis: ContextAnalysis,
    context_outcome: super::context::ContextFrameOutcome,
    retry_count: u32,
    silent_attempt_retried: bool,
    overflow_checkpoint_attempted: bool,
}

enum ModelTurnPreparation {
    Ready(Box<ModelTurnState>),
    Complete(Box<CompletionResponse>, ModelRequestKind),
}

fn prepare_request_guidance(
    agent: &Agent,
    guidance: &mut GuidanceQueue,
    request_kind: ModelRequestKind,
) -> (Vec<RequestGuidance>, Vec<String>) {
    let mut request_guidance = request::merge_request_guidance(agent, guidance.drain());
    if request_kind == ModelRequestKind::Finalization {
        request_guidance
            .retain(|guidance| !matches!(guidance, RequestGuidance::AcceptancePacks { .. }));
        request_guidance.push(RequestGuidance::Finalization);
    }
    let guidance_names = guidance_trace_names(&request_guidance);
    (request_guidance, guidance_names)
}

fn initial_cancellation(
    agent: &Agent,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    model: &str,
    request_kind: ModelRequestKind,
) -> Result<Option<ModelTurnPreparation>> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(CerseiError::Cancelled);
    }
    Ok(graceful_cancel.is_cancelled().then(|| {
        ModelTurnPreparation::Complete(Box::new(request::cancelled_response(model)), request_kind)
    }))
}

fn fit_assembled_request(
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
    context_window: u64,
    request_kind: ModelRequestKind,
) -> Result<()> {
    let input_tokens = request_input_tokens(request_bundle, analysis);
    if !fit_request_output_budget(request_bundle, input_tokens, context_window) {
        return Err(CerseiError::Provider(
            "Assembled request exceeds the model context window and has no legal reducing active-run checkpoint"
                .to_string(),
        ));
    }
    clamp_finalization_output(request_bundle, request_kind);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "checkpoint outcomes rebuild one cohesive request frame"
)]
fn apply_assembled_checkpoint_outcome(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    selection: &SelectedMode,
    execution: &ExecutionController,
    outcome: crate::HistoryCompressionOutcome,
    before_checkpoint_tokens: u64,
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &mut ContextAnalysis,
    context_outcome: &mut super::context::ContextFrameOutcome,
    context_window: &mut u64,
) -> Result<()> {
    match outcome {
        crate::HistoryCompressionOutcome::Applied { .. } => {
            (*request_bundle, *analysis, *context_outcome) = context_frame::build_analyzed_request(
                agent,
                request_guidance,
                *selection,
                execution,
                *request_kind,
            )?;
            *context_window = agent.provider.context_window(&request_bundle.model);
            crate::history_compression::HistoryProcessor::emit_active_measurement(
                agent,
                event_tx,
                "assembled request pressure",
                before_checkpoint_tokens,
                request_input_tokens(request_bundle, analysis),
                execution,
            );
        }
        crate::HistoryCompressionOutcome::TimeUnavailable => {
            retry::promote_to_finalization(
                execution,
                request_kind,
                request_guidance,
                guidance_names,
            );
            (*request_bundle, *analysis, *context_outcome) = context_frame::build_analyzed_request(
                agent,
                request_guidance,
                *selection,
                execution,
                *request_kind,
            )?;
            *context_window = agent.provider.context_window(&request_bundle.model);
        }
        _ => {}
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "request preparation needs the active cancellation and execution context"
)]
async fn prepare_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    guidance: &mut GuidanceQueue,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    mut request_kind: ModelRequestKind,
) -> Result<ModelTurnPreparation> {
    let (mut request_guidance, mut guidance_names) =
        prepare_request_guidance(agent, guidance, request_kind);
    let (mut request_bundle, mut analysis, mut context_outcome) =
        context_frame::build_analyzed_request(
            agent,
            &request_guidance,
            *selection,
            execution,
            request_kind,
        )?;
    if let Some(completion) = initial_cancellation(
        agent,
        run_cancel,
        graceful_cancel,
        &request_bundle.model,
        request_kind,
    )? {
        return Ok(completion);
    }

    let mut context_window = agent.provider.context_window(&request_bundle.model);
    let before_checkpoint_tokens = request_input_tokens(&request_bundle, &analysis);
    if request_needs_checkpoint(&request_bundle, &analysis, context_window) {
        let Some(outcome) = process_active_checkpoint(
            agent,
            event_tx,
            run_cancel,
            graceful_cancel,
            execution,
            "assembled request pressure",
        )
        .await?
        else {
            return Ok(ModelTurnPreparation::Complete(
                Box::new(request::cancelled_response(&request_bundle.model)),
                request_kind,
            ));
        };
        apply_assembled_checkpoint_outcome(
            agent,
            event_tx,
            selection,
            execution,
            outcome,
            before_checkpoint_tokens,
            &mut request_kind,
            &mut request_guidance,
            &mut guidance_names,
            &mut request_bundle,
            &mut analysis,
            &mut context_outcome,
            &mut context_window,
        )?;
    }
    fit_assembled_request(&mut request_bundle, &analysis, context_window, request_kind)?;
    activate_request_frame(
        agent,
        event_tx,
        tool_state,
        turn,
        &request_bundle,
        &analysis,
        &mut context_outcome,
        guidance_names.clone(),
    )
    .await;
    Ok(ModelTurnPreparation::Ready(Box::new(ModelTurnState {
        request_kind,
        request_guidance,
        guidance_names,
        request_bundle,
        analysis,
        context_outcome,
        retry_count: 0,
        silent_attempt_retried: false,
        overflow_checkpoint_attempted: false,
    })))
}

enum ModelAttemptOutcome {
    Complete(CompletionResponse),
    Failed {
        error: CerseiError,
        semantic_output: bool,
    },
    RebuildForCutoff,
}

enum OpenAttemptOutcome {
    Stream(CompletionStream, Box<StreamAccumulator>),
    Transition(Box<ModelAttemptOutcome>),
}

enum AttemptRecovery {
    Retry,
    Complete(Box<CompletionResponse>),
}

#[expect(
    clippy::too_many_arguments,
    reason = "the model-turn boundary receives the active run state explicitly"
)]
pub(super) async fn stream_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    turn: u32,
    guidance: &mut GuidanceQueue,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    request_kind: ModelRequestKind,
    graceful_cancel: &CancellationToken,
) -> Result<(CompletionResponse, ModelRequestKind)> {
    let mut state = match prepare_model_turn(
        agent,
        event_tx,
        run_cancel,
        graceful_cancel,
        turn,
        guidance,
        tool_state,
        selection,
        execution,
        request_kind,
    )
    .await?
    {
        ModelTurnPreparation::Ready(state) => state,
        ModelTurnPreparation::Complete(response, request_kind) => {
            return Ok((*response, request_kind));
        }
    };

    loop {
        if execution.snapshot().hard_deadline_reached {
            return Ok((
                request::deadline_response(request::cancelled_response(
                    &state.request_bundle.model,
                )),
                state.request_kind,
            ));
        }
        if let Some(response) = advance_model_turn(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            turn,
            tool_state,
            selection,
            execution,
            &mut state,
        )
        .await?
        {
            return Ok((response, state.request_kind));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "an attempt transition updates the active request and retry state together"
)]
async fn advance_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
) -> Result<Option<CompletionResponse>> {
    match run_model_attempt(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        execution,
        state,
    )
    .await?
    {
        ModelAttemptOutcome::Complete(response) => Ok(Some(response)),
        ModelAttemptOutcome::RebuildForCutoff => {
            retry::promote_to_finalization(
                execution,
                &mut state.request_kind,
                &mut state.request_guidance,
                &mut state.guidance_names,
            );
            rebuild_retry_request(
                agent, event_tx, tool_state, turn, selection, execution, state,
            )
            .await?;
            Ok(None)
        }
        ModelAttemptOutcome::Failed {
            error,
            semantic_output,
        } => match recover_failed_attempt(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            turn,
            tool_state,
            selection,
            execution,
            state,
            error,
            semantic_output,
        )
        .await?
        {
            AttemptRecovery::Retry => Ok(None),
            AttemptRecovery::Complete(response) => Ok(Some(*response)),
        },
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "one attempt uses the active request and cancellation boundaries"
)]
async fn run_model_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    execution: &ExecutionController,
    state: &ModelTurnState,
) -> Result<ModelAttemptOutcome> {
    let (rx, accumulator) = match open_model_attempt(
        agent,
        control_rx,
        run_cancel,
        graceful_cancel,
        execution,
        state,
    )
    .await?
    {
        OpenAttemptOutcome::Stream(rx, accumulator) => (rx, *accumulator),
        OpenAttemptOutcome::Transition(transition) => return Ok(*transition),
    };

    collect_model_attempt(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        execution,
        state,
        rx,
        accumulator,
    )
    .await
}

async fn open_model_attempt(
    agent: &Agent,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
    state: &ModelTurnState,
) -> Result<OpenAttemptOutcome> {
    let result = request::open_stream(
        agent,
        state.request_bundle.request.clone(),
        control_rx,
        run_cancel,
        graceful_cancel,
        execution,
        execution.provider_grant(state.request_kind == ModelRequestKind::Finalization),
    )
    .await;
    match result {
        Ok((rx, accumulator)) => Ok(OpenAttemptOutcome::Stream(rx, Box::new(accumulator))),
        Err(error) => normalize_open_error(agent, state, error).await,
    }
}

async fn normalize_open_error(
    agent: &Agent,
    state: &ModelTurnState,
    error: request::ModelAttemptError,
) -> Result<OpenAttemptOutcome> {
    let transition = match error {
        request::ModelAttemptError::Cancelled { graceful: true } => {
            ModelAttemptOutcome::Complete(request::cancelled_response(&state.request_bundle.model))
        }
        request::ModelAttemptError::Cancelled { graceful: false } => {
            return Err(CerseiError::Cancelled);
        }
        request::ModelAttemptError::Boundary { boundary, response } => match boundary {
            crate::execution::ExecutionBoundary::WorkCutoff => {
                ModelAttemptOutcome::RebuildForCutoff
            }
            crate::execution::ExecutionBoundary::HardDeadline => {
                agent
                    .runtime
                    .tool_runtime
                    .cancel_active_shell_executions()
                    .await;
                ModelAttemptOutcome::Complete(response.unwrap_or_else(|| {
                    request::deadline_response(request::cancelled_response(
                        &state.request_bundle.model,
                    ))
                }))
            }
        },
        request::ModelAttemptError::EventDelivery(error) => return Err(error),
        request::ModelAttemptError::Failed { error, .. } => ModelAttemptOutcome::Failed {
            error,
            semantic_output: false,
        },
    };
    Ok(OpenAttemptOutcome::Transition(Box::new(transition)))
}

#[expect(
    clippy::too_many_arguments,
    reason = "stream collection needs the active event and cancellation boundaries"
)]
async fn collect_model_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    execution: &ExecutionController,
    state: &ModelTurnState,
    rx: CompletionStream,
    accumulator: StreamAccumulator,
) -> Result<ModelAttemptOutcome> {
    let result = request::collect_stream_response(
        agent,
        rx,
        accumulator,
        request::StreamRequestContext {
            grant: execution.provider_grant(state.request_kind == ModelRequestKind::Finalization),
            event_tx,
            control_rx,
            turn,
            run_cancel,
            graceful_cancel,
            model: &state.request_bundle.model,
        },
    )
    .await;
    match result {
        Ok(response) => {
            tool_hooks::run_after_model_response_hooks(
                agent,
                turn,
                &state.request_bundle.model,
                state.request_bundle.message_count,
                current_cumulative_cost_usd(agent),
                &response.stop_reason,
                &response.usage,
            )
            .await;
            Ok(ModelAttemptOutcome::Complete(response))
        }
        Err(error) => normalize_collection_error(agent, state, error).await,
    }
}

async fn normalize_collection_error(
    agent: &Agent,
    state: &ModelTurnState,
    error: request::ModelAttemptError,
) -> Result<ModelAttemptOutcome> {
    match error {
        request::ModelAttemptError::Cancelled { graceful: true } => Ok(
            ModelAttemptOutcome::Complete(request::cancelled_response(&state.request_bundle.model)),
        ),
        request::ModelAttemptError::Cancelled { graceful: false } => Err(CerseiError::Cancelled),
        request::ModelAttemptError::Boundary { boundary, response } => match boundary {
            crate::execution::ExecutionBoundary::WorkCutoff => Ok(ModelAttemptOutcome::Complete(
                response.unwrap_or_else(|| {
                    request::cutoff_response(request::cancelled_response(
                        &state.request_bundle.model,
                    ))
                }),
            )),
            crate::execution::ExecutionBoundary::HardDeadline => {
                agent
                    .runtime
                    .tool_runtime
                    .cancel_active_shell_executions()
                    .await;
                Ok(ModelAttemptOutcome::Complete(response.unwrap_or_else(
                    || {
                        request::deadline_response(request::cancelled_response(
                            &state.request_bundle.model,
                        ))
                    },
                )))
            }
        },
        request::ModelAttemptError::EventDelivery(error) => Err(error),
        request::ModelAttemptError::Failed {
            error,
            semantic_output,
        } => Ok(ModelAttemptOutcome::Failed {
            error,
            semantic_output,
        }),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "failure recovery coordinates retry, overflow, and cancellation state"
)]
async fn recover_failed_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    error: CerseiError,
    semantic_output: bool,
) -> Result<AttemptRecovery> {
    if !semantic_output && error.is_context_limit() && !state.overflow_checkpoint_attempted {
        return recover_context_overflow(
            agent,
            event_tx,
            run_cancel,
            graceful_cancel,
            turn,
            tool_state,
            selection,
            execution,
            state,
            &error,
        )
        .await;
    }

    let retry_plan = retry::retry_plan(
        &error,
        semantic_output,
        state.retry_count,
        state.silent_attempt_retried,
    );
    if let Some(reason) = retry_plan
        .and_then(|plan| retry::retry_refusal_reason(execution, state.request_kind, &error, plan))
    {
        return handle_retry_refusal(
            agent, event_tx, turn, tool_state, selection, execution, state, error, reason,
        )
        .await;
    }

    perform_provider_retry(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        tool_state,
        selection,
        execution,
        state,
        retry_plan,
        error,
    )
    .await
}

#[expect(
    clippy::too_many_arguments,
    reason = "overflow recovery rebuilds the active model request in place"
)]
async fn recover_context_overflow(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    error: &CerseiError,
) -> Result<AttemptRecovery> {
    state.overflow_checkpoint_attempted = true;
    let before_request_tokens = request_input_tokens(&state.request_bundle, &state.analysis);
    let rebuilt_request = checkpoint_and_rebuild_after_overflow(
        agent,
        event_tx,
        run_cancel,
        graceful_cancel,
        turn,
        tool_state,
        selection,
        execution,
        &mut state.request_kind,
        &mut state.request_guidance,
        &mut state.guidance_names,
        before_request_tokens,
        &state.request_bundle.model,
        error,
    )
    .await?;
    let Some(rebuilt_request) = rebuilt_request else {
        return Ok(AttemptRecovery::Complete(Box::new(
            request::cancelled_response(&state.request_bundle.model),
        )));
    };
    state.request_bundle = rebuilt_request;
    Ok(AttemptRecovery::Retry)
}

#[expect(
    clippy::too_many_arguments,
    reason = "a refused retry persists the failed attempt before finalization"
)]
async fn handle_retry_refusal(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    error: CerseiError,
    reason: String,
) -> Result<AttemptRecovery> {
    emit_status(agent, event_tx, &reason).await;
    let failed_response = request::provider_error_response(&state.request_bundle.model, &error);
    if state.request_kind == ModelRequestKind::Finalization {
        record_completed_model_turn(
            agent,
            event_tx,
            turn,
            &failed_response,
            selection.session_mode(),
        )
        .await?;
        return Err(error);
    }

    let _ = retry::persist_retry_failed_attempt(agent, &failed_response).await?;
    retry::enter_finalization(
        &mut state.request_kind,
        &mut state.request_guidance,
        &mut state.guidance_names,
        Some(reason),
    );
    rebuild_retry_request(
        agent, event_tx, tool_state, turn, selection, execution, state,
    )
    .await?;
    Ok(AttemptRecovery::Retry)
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry waiting needs explicit cancellation and attempt state"
)]
async fn perform_provider_retry(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
    retry_plan: Option<retry::RetryPlan>,
    error: CerseiError,
) -> Result<AttemptRecovery> {
    let retry_request = match retry::handle_failed_provider_attempt(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        selection.session_mode(),
        &state.request_bundle.model,
        &mut state.retry_count,
        &mut state.silent_attempt_retried,
        retry_plan,
        error,
    )
    .await
    {
        Ok(retry_request) => retry_request,
        Err(CerseiError::Cancelled)
            if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
        {
            return Ok(AttemptRecovery::Complete(Box::new(
                request::cancelled_response(&state.request_bundle.model),
            )));
        }
        Err(error) => return Err(error),
    };
    if matches!(retry_request, RetryRequest::Rebuild) {
        rebuild_retry_request(
            agent, event_tx, tool_state, turn, selection, execution, state,
        )
        .await?;
    }
    Ok(AttemptRecovery::Retry)
}

async fn rebuild_retry_request(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_state: &mut ToolExecutionState,
    turn: u32,
    selection: &SelectedMode,
    execution: &ExecutionController,
    state: &mut ModelTurnState,
) -> Result<()> {
    retry::promote_to_finalization(
        execution,
        &mut state.request_kind,
        &mut state.request_guidance,
        &mut state.guidance_names,
    );
    let (mut rebuilt, rebuilt_analysis, mut rebuilt_outcome) =
        context_frame::build_analyzed_request(
            agent,
            &state.request_guidance,
            *selection,
            execution,
            state.request_kind,
        )?;
    let context_window = agent.provider.context_window(&rebuilt.model);
    let input_tokens = request_input_tokens(&rebuilt, &rebuilt_analysis);
    if !fit_request_output_budget(&mut rebuilt, input_tokens, context_window) {
        return Err(CerseiError::Provider(
            "Retry request exceeds the model context window".to_string(),
        ));
    }
    clamp_finalization_output(&mut rebuilt, state.request_kind);
    activate_request_frame(
        agent,
        event_tx,
        tool_state,
        turn,
        &rebuilt,
        &rebuilt_analysis,
        &mut rebuilt_outcome,
        state.guidance_names.clone(),
    )
    .await;
    state.request_bundle = rebuilt;
    state.analysis = rebuilt_analysis;
    state.context_outcome = rebuilt_outcome;
    Ok(())
}

fn acceptance_pack_ids(guidance_names: &[String]) -> Vec<String> {
    guidance_names
        .iter()
        .filter_map(|name| name.strip_prefix("acceptance_pack:"))
        .map(ToString::to_string)
        .collect()
}

pub(super) fn should_mark_response_deadline(
    response: &CompletionResponse,
    snapshot: &crate::ExecutionSnapshot,
) -> bool {
    snapshot.hard_deadline_reached && response.stop_reason != StopReason::Cancelled
}
pub(super) async fn record_cutoff_tool_results(
    agent: &Agent,
    response: &CompletionResponse,
) -> Result<()> {
    let results = super::tool_events::tool_use_blocks(&response.message)
        .into_iter()
        .map(|(id, name, _)| {
            cersei_types::Message::tool_result(
                id,
                name,
                "Tool execution skipped because the run entered its finalization reserve.",
                true,
            )
        })
        .collect();
    history::append_messages_and_pending_file_contexts(agent, results).await
}
