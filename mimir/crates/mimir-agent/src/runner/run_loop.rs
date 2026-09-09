use mimir_memory::{RunLifecycleStatus, SessionAppendItem, SessionAppendParent};
use mimir_provider::CompletionResponse;
use mimir_types::{MimirError, Result, StopReason};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, ExecutionController, ExecutionTerminalCause, FinishedTool, RunInput,
    SessionMode,
    events::{AgentControl, RunEvent, SessionEvent},
    turn_mode::{
        ModeCandidates, ModeSelectionOrigin, SelectedMode, default_selection_for_session_mode,
        spec::{candidate_fallback, default_build_selection},
    },
};
use mimir_types::{PromptIntent, TaskIntent};

use super::{
    cancel::{self, ActiveRunGuard},
    context_events::{
        emit_agent_event, emit_projected_context_snapshot, emit_status, emit_turn_start,
        record_auxiliary_usage_event, record_model_turn, record_pending_tool_model_turn,
    },
    guidance::GuidanceQueue,
    history,
    model_turn::stream_model_turn,
    output::finalize_output,
    reference_context, request,
    run_lifecycle::{
        RunLifecycleScope, complete_cancelled_before_turn, configure_plan_artifact_for_run,
        prepare_plan_input_for_run, reconcile_interrupted_run, record_cancelled_turn_if_needed,
        run_lifecycle_status, terminal_cause_for_error, terminal_cause_for_stop_reason,
    },
    stop::{StopDecision, StopPolicy},
    tool_pipeline,
    tool_state::ToolExecutionState,
};

/// Run the agent without streaming (blocking until complete).
pub async fn run_agent(agent: &Agent, input: RunInput) -> Result<AgentOutput> {
    let event_tx = agent.event_emitter().new_activity();
    let (_control_tx, control_rx) = mpsc::channel(64);
    let (_steering_tx, steering_rx) = mpsc::unbounded_channel();

    let steering_gate = crate::events::SteeringGate::default();
    let graceful_cancel = CancellationToken::new();
    let result = Box::pin(run_agent_streaming(
        agent,
        input,
        event_tx.clone(),
        control_rx,
        steering_rx,
        steering_gate,
        graceful_cancel,
    ))
    .await;

    match result {
        Ok(output) => {
            event_tx.emit(SessionEvent::Run(RunEvent::Complete(Box::new(
                output.clone(),
            ))));
            Ok(output)
        }
        Err(error) => {
            event_tx.emit(SessionEvent::Run(RunEvent::Error(error.to_string())));
            Err(error)
        }
    }
}

struct GoalExtensionScope {
    extensions: mimir_tools::Extensions,
    installed: bool,
}

impl GoalExtensionScope {
    fn new(extensions: mimir_tools::Extensions, goal: Option<mimir_types::GoalContext>) -> Self {
        let installed = goal.is_some();
        if let Some(goal) = goal {
            extensions.insert(goal);
        }
        Self {
            extensions,
            installed,
        }
    }
}

impl Drop for GoalExtensionScope {
    fn drop(&mut self) {
        if self.installed {
            self.extensions.remove::<mimir_types::GoalContext>();
        }
    }
}

/// Core agentic loop with streaming events.
pub async fn run_agent_streaming(
    agent: &Agent,
    input: RunInput,
    event_tx: crate::SessionEventEmitter,
    mut control_rx: mpsc::Receiver<AgentControl>,
    mut steering_rx: mpsc::UnboundedReceiver<RunInput>,

    steering_gate: crate::events::SteeringGate,
    graceful_cancel: CancellationToken,
) -> Result<AgentOutput> {
    let requested_mode = agent.mode();

    history::load_session_history(agent, &event_tx).await?;
    let input = prepare_plan_input_for_run(agent, input, requested_mode).await?;
    let input = effective_input_for_run(agent, input);
    let turn_input_deadline = input
        .execution_window()
        .map(crate::ExecutionWindow::deadline);
    let intercepted = agent
        .interception
        .turn_input(crate::TurnInput::new(input.visible_text()));
    let effective_turn_input = tokio::select! {
        biased;
        result = intercepted => result
            .map_err(|failure| MimirError::Other(anyhow::anyhow!(failure)))?,
        () = agent.runtime.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = graceful_cancel.cancelled() => return Err(MimirError::Cancelled),
        () = async {
            match turn_input_deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        } => return Err(MimirError::Cancelled),
    };
    let input = input.with_visible_text(effective_turn_input.visible_text().to_string());

    emit_agent_event(
        agent,
        &event_tx,
        SessionEvent::Turn(crate::TurnEvent::InputAccepted {
            visible_text: input.visible_text().to_string(),
        }),
    )
    .await;
    let _goal_scope = GoalExtensionScope::new(
        agent.runtime.tool_extensions.clone(),
        input.goal_context().cloned(),
    );

    agent.flush_goal_changes().await?;
    let execution = ExecutionController::new(input.execution_window());
    emit_agent_event(
        agent,
        &event_tx,
        SessionEvent::Run(RunEvent::ExecutionStarted(execution.snapshot())),
    )
    .await;

    let prepared = match prepare_streaming_run(
        agent,
        &event_tx,
        input,
        requested_mode,
        &graceful_cancel,
        &execution,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(error) => {
            let error = pause_goal_after_failure(agent, error).await;
            emit_execution_error(agent, &event_tx, &execution, &error).await;
            return Err(error);
        }
    };
    let PreparedStreamingRun {
        _active_run,
        run_cancel,
        tool_cancel,
        requested_mode,
        input,

        prompt_context,
        status_boundary,
        lifecycle,
    } = prepared;

    let result = run_streaming_turns(
        agent,
        &event_tx,
        &mut control_rx,
        &mut steering_rx,
        steering_gate,
        &run_cancel,
        &graceful_cancel,
        tool_cancel,
        requested_mode,
        &input,
        prompt_context,
        status_boundary,
        &execution,
    )
    .await;
    let result = match result {
        Err(error) => Err(pause_goal_after_failure(agent, error).await),
        output => output,
    };

    finish_streaming_run(agent, &event_tx, lifecycle, &execution, result).await
}

struct PreparedStreamingRun<'a> {
    _active_run: ActiveRunGuard<'a>,
    run_cancel: CancellationToken,
    tool_cancel: CancellationToken,
    requested_mode: SessionMode,
    input: RunInput,

    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    status_boundary: bool,
    lifecycle: RunLifecycleScope,
}

async fn prepare_streaming_run<'a>(
    agent: &'a Agent,
    event_tx: &crate::SessionEventEmitter,
    input: RunInput,
    requested_mode: SessionMode,

    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
) -> Result<PreparedStreamingRun<'a>> {
    if super::tool_output::recover_pending_artifact_deletion(agent).await? {
        return Err(MimirError::Config(
            "pending artifact deletion was recovered; rebuild the session runtime".to_string(),
        ));
    }
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let tool_cancel = cancel::combined_cancellation(
        agent.runtime.cancel_token.clone(),
        run_cancel.clone(),
        graceful_cancel.clone(),
    );
    let active_run = ActiveRunGuard::new(agent);
    let subagent_usage = input
        .subagent_completions()
        .iter()
        .map(|completion| completion.usage.clone())
        .collect::<Vec<_>>();
    let (input, status_boundary, starting_auxiliary_usage, prompt_context) = load_context_for_run(
        agent,
        event_tx,
        input,
        &run_cancel,
        graceful_cancel,
        execution,
    )
    .await?;
    for usage in subagent_usage {
        record_auxiliary_usage_event(agent, event_tx, &usage).await;
    }
    let lifecycle =
        RunLifecycleScope::start(agent, &input, execution, starting_auxiliary_usage).await?;
    Ok(PreparedStreamingRun {
        _active_run: active_run,
        run_cancel,
        tool_cancel,
        requested_mode,
        input,

        prompt_context,
        status_boundary,
        lifecycle,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "the turn loop receives the active run channels and immutable run boundaries"
)]
async fn run_streaming_turns(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,

    steering_gate: crate::events::SteeringGate,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    tool_cancel: CancellationToken,
    requested_mode: SessionMode,
    input: &RunInput,

    prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    status_boundary: bool,
    execution: &ExecutionController,
) -> Result<AgentOutput> {
    if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
        return Err(MimirError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        return complete_cancelled_before_turn(agent, event_tx, input, execution).await;
    }

    let selection = select_mode_for_run(
        agent,
        event_tx,
        input,
        requested_mode,
        execution,
        run_cancel,
        graceful_cancel,
    )
    .await;
    let selection = match selection {
        Err(MimirError::Cancelled)
            if graceful_cancel.is_cancelled()
                && !agent.runtime.cancel_token.is_cancelled()
                && !run_cancel.is_cancelled() =>
        {
            return complete_cancelled_before_turn(agent, event_tx, input, execution).await;
        }
        result => result?,
    };
    if status_boundary {
        agent.runtime.tools.tool_runtime.clear_status_update();
    }
    let state = StreamingRunState::new(
        agent,
        input,
        tool_cancel,
        selection,
        steering_gate,
        prompt_context,
    );
    run_turn_loop(
        agent,
        event_tx,
        control_rx,
        steering_rx,
        run_cancel,
        graceful_cancel,
        state,
        execution,
    )
    .await
}

#[expect(
    clippy::too_many_arguments,
    reason = "turn progression needs the active control channels and execution boundary"
)]
#[expect(
    clippy::too_many_lines,
    reason = "turn transitions keep steering, goal checks, and shutdown ordering explicit"
)]
async fn run_turn_loop(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    mut state: StreamingRunState,
    execution: &ExecutionController,
) -> Result<AgentOutput> {
    loop {
        if settle_pending_goal_check(
            agent,
            event_tx,
            steering_rx,
            run_cancel,
            graceful_cancel,
            &mut state,
            execution,
        )
        .await?
            == TurnAction::Break
        {
            break;
        }
        // Accepted goals have a sealed, optional closing response, not another work turn.
        if !state.goal_closing_pending {
            apply_pending_steering(
                agent,
                event_tx,
                steering_rx,
                run_cancel,
                graceful_cancel,
                execution,
            )
            .await?;
        }
        let prepared_turn = prepare_next_turn(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            &mut state,
            execution,
        )
        .await;
        let turn = match prepared_turn {
            Ok(Some(turn)) => turn,
            Ok(None) if state.goal_closing_pending => {
                let reason = format!(
                    "closing response was not started ({:?})",
                    state.last_stop_reason
                );
                state.interrupt_goal_closing(reason);
                break;
            }
            Ok(None) => break,
            Err(error) if state.goal_closing_pending => {
                state.interrupt_goal_closing(error.to_string());
                break;
            }
            Err(error) => return Err(error),
        };

        let response = match stream_model_turn(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            turn,
            &mut state.guidance,
            &mut state.tool_state,
            &state.selection,
            execution,
            graceful_cancel,
        )
        .await
        {
            Ok(response) => response,
            Err(error) if state.goal_closing_pending => {
                state.goal_closing_pending = false;
                emit_status(
                    agent,
                    event_tx,
                    &format!("goal complete; optional closing response failed: {error}"),
                )
                .await;
                state.goal_closing_interruption = Some(error.to_string());
                state.last_stop_reason = StopReason::EndTurn;
                break;
            }
            Err(error) => return Err(error),
        };

        let record_result =
            if response.stop_reason == StopReason::ToolUse && !state.goal_closing_pending {
                record_pending_tool_model_turn(agent, event_tx, turn, &response).await
            } else {
                record_model_turn(
                    agent,
                    event_tx,
                    turn,
                    &response,
                    state.selection.session_mode(),
                )
                .await
            };
        if let Err(error) = record_result {
            if state.goal_closing_pending {
                state.goal_closing_pending = false;
                emit_status(
                    agent,
                    event_tx,
                    &format!(
                        "goal complete; optional closing response could not be saved: {error}"
                    ),
                )
                .await;
                state.goal_closing_interruption = Some(error.to_string());
                state.last_stop_reason = StopReason::EndTurn;
                break;
            }
            return Err(error);
        }
        if state.goal_closing_pending {
            let closing_is_complete = response.stop_reason == StopReason::EndTurn
                && response
                    .message
                    .get_text()
                    .is_some_and(|text| !text.trim().is_empty());
            if closing_is_complete {
                state.goal_closing_pending = false;
                state.last_stop_reason = StopReason::EndTurn;
            } else {
                state.interrupt_goal_closing(format!(
                    "closing response stopped with {:?}",
                    response.stop_reason
                ));
            }
            break;
        }
        if handle_stop_reason(agent, event_tx, &mut state, turn, &response, execution).await?
            == TurnAction::Break
        {
            if !execution.snapshot().hard_deadline_reached
                && apply_pending_steering(
                    agent,
                    event_tx,
                    steering_rx,
                    run_cancel,
                    graceful_cancel,
                    execution,
                )
                .await?
            {
                continue;
            }
            break;
        }
    }

    pause_goal_after_interruption(agent, &state.last_stop_reason).await?;

    let terminal_cause = terminal_cause_for_stop_reason(&state.last_stop_reason);
    let output = finalize_output(
        agent,
        event_tx,
        state.last_stop_reason,
        state.turn,
        state.tool_calls,
        execution.finish(terminal_cause),
        state.goal_closing_interruption,
    )
    .await?;
    history::emit_session_saved(agent, event_tx);
    Ok(output)
}

#[expect(
    clippy::too_many_lines,
    reason = "goal-check settlement keeps persistence and follow-up admission in one lifecycle operation"
)]
async fn settle_pending_goal_check(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    state: &mut StreamingRunState,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    let Some(goal) = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
    else {
        return Ok(TurnAction::ContinueImmediately);
    };
    let Some(record) = goal.controller.snapshot() else {
        return Ok(TurnAction::ContinueImmediately);
    };
    if record.phase != mimir_types::GoalPhase::Checking {
        return Ok(TurnAction::ContinueImmediately);
    }
    if record.proposal.is_none() {
        goal.controller
            .pause(
                record.revision,
                mimir_types::GoalCause::CompletionCheckUnavailable,
                Some("Completion proposal is unavailable".to_string()),
            )
            .map_err(MimirError::Config)?;
        agent.flush_goal_changes().await?;
        return Ok(TurnAction::Break);
    }

    emit_status(agent, event_tx, "checking goal completion").await;
    let verification = crate::goal::verifier::verify(
        agent,
        execution,
        event_tx,
        &record,
        run_cancel,
        graceful_cancel,
    );
    tokio::pin!(verification);
    let verification = loop {
        let selected = tokio::select! {
            biased;
            Some(message) = steering_rx.recv() => {
                if preempt_goal_check_with_steering(
                    agent,
                    event_tx,
                    steering_rx,
                    goal.as_ref(),
                    &record,
                    message,
                )
                .await?
                {
                    return Ok(TurnAction::ContinueImmediately);
                }
                None
            }
            result = &mut verification => Some(result),
        };
        if let Some(result) = selected {
            break result;
        }
    };
    if let Ok(message) = steering_rx.try_recv()
        && preempt_goal_check_with_steering(
            agent,
            event_tx,
            steering_rx,
            goal.as_ref(),
            &record,
            message,
        )
        .await?
    {
        return Ok(TurnAction::ContinueImmediately);
    }

    match verification {
        Ok(verification) => {
            if !goal_check_is_current(goal.as_ref(), &record) {
                return Ok(TurnAction::ContinueImmediately);
            }
            match verification.verdict {
                Ok(crate::goal::verifier::GoalVerdict::Accept) => {
                    state.steering_gate.close();
                    if let Ok(message) = steering_rx.try_recv() {
                        let preempted = preempt_goal_check_with_steering(
                            agent,
                            event_tx,
                            steering_rx,
                            goal.as_ref(),
                            &record,
                            message,
                        )
                        .await?;
                        state.steering_gate.open();
                        if preempted {
                            return Ok(TurnAction::ContinueImmediately);
                        }
                    }

                    let complete = match goal.controller.accept(record.revision) {
                        Ok(complete) => complete,
                        Err(_) if !goal_check_is_current(goal.as_ref(), &record) => {
                            state.steering_gate.open();
                            return Ok(TurnAction::ContinueImmediately);
                        }
                        Err(error) => {
                            state.steering_gate.open();
                            return Err(MimirError::Config(error));
                        }
                    };
                    let completion = complete
                        .completion
                        .clone()
                        .expect("accepted goals contain completion evidence");
                    if let Err(error) = agent.flush_goal_changes().await {
                        goal.controller
                            .rollback_unpersisted(complete.revision, record.clone())
                            .map_err(MimirError::Config)?;
                        state.steering_gate.open();

                        return Err(error);
                    }
                    state
                        .guidance
                        .push_goal_closing(&completion.outcome, &completion.verification);

                    state.goal_closing_pending = true;
                    emit_status(agent, event_tx, "goal complete").await;
                    Ok(TurnAction::ContinueImmediately)
                }
                Ok(crate::goal::verifier::GoalVerdict::Retry(reason)) => {
                    match goal.controller.retry(record.revision, reason.clone()) {
                        Ok(_) => {}
                        Err(_) if !goal_check_is_current(goal.as_ref(), &record) => {
                            return Ok(TurnAction::ContinueImmediately);
                        }
                        Err(error) => return Err(MimirError::Config(error)),
                    }
                    agent.flush_goal_changes().await?;
                    emit_status(agent, event_tx, "completion check requested more work").await;
                    Ok(TurnAction::ContinueImmediately)
                }
                Err(error) => {
                    pause_goal_check_after_error(
                        agent,
                        event_tx,
                        goal.as_ref(),
                        &record,
                        error,
                        state,
                        execution,
                    )
                    .await
                }
            }
        }
        Err(error) => {
            pause_goal_check_after_error(
                agent,
                event_tx,
                goal.as_ref(),
                &record,
                error,
                state,
                execution,
            )
            .await
        }
    }
}

fn goal_check_is_current(
    goal: &mimir_types::GoalContext,
    checked: &mimir_types::GoalRecord,
) -> bool {
    goal.controller.snapshot().is_some_and(|current| {
        current.revision == checked.revision && current.phase == mimir_types::GoalPhase::Checking
    })
}

async fn preempt_goal_check_with_steering(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    goal: &mimir_types::GoalContext,
    checked: &mimir_types::GoalRecord,
    first: RunInput,
) -> Result<bool> {
    let mut messages = vec![first];
    while let Ok(message) = steering_rx.try_recv() {
        messages.push(message);
    }
    let messages = messages
        .into_iter()
        .filter(|message| !message.visible_text().trim().is_empty() || !message.images().is_empty())
        .collect::<Vec<_>>();
    if messages.is_empty() {
        return Ok(false);
    }

    match goal.controller.change(checked.revision, |record| {
        if record.phase != mimir_types::GoalPhase::Checking {
            return Err("Only a checking goal can be preempted by guidance".to_string());
        }
        record.phase = mimir_types::GoalPhase::Active;
        record.cause = mimir_types::GoalCause::UserInput;
        record.reason = None;
        record.proposal = None;
        Ok(())
    }) {
        Ok(_) => agent.flush_goal_changes().await?,
        Err(_) if !goal_check_is_current(goal, checked) => {}
        Err(error) => return Err(MimirError::Config(error)),
    }
    apply_pending_steering_from(agent, event_tx, steering_rx, messages).await?;
    emit_status(agent, event_tx, "completion check preempted by guidance").await;
    Ok(true)
}

async fn pause_goal_check_after_error(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    goal: &mimir_types::GoalContext,
    checked: &mimir_types::GoalRecord,
    error: MimirError,
    state: &mut StreamingRunState,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    let current = goal.controller.snapshot().ok_or_else(|| {
        MimirError::Config("Goal state is unavailable after completion check".to_string())
    })?;
    if current.revision != checked.revision || current.phase != mimir_types::GoalPhase::Checking {
        return Ok(TurnAction::ContinueImmediately);
    }
    let deadline = execution.snapshot().hard_deadline_reached;
    let cause = if deadline {
        mimir_types::GoalCause::TimeLimit
    } else if matches!(error, MimirError::Cancelled) {
        mimir_types::GoalCause::CompletionCheckInterrupted
    } else {
        mimir_types::GoalCause::CompletionCheckUnavailable
    };
    goal.controller
        .pause(current.revision, cause, Some(error.to_string()))
        .map_err(MimirError::Config)?;
    agent.flush_goal_changes().await?;
    if deadline {
        state.last_stop_reason = StopReason::Deadline;
    } else if matches!(error, MimirError::Cancelled) {
        state.last_stop_reason = StopReason::Cancelled;
    }
    emit_status(agent, event_tx, "goal completion check paused").await;
    Ok(TurnAction::Break)
}
async fn pause_goal_after_interruption(agent: &Agent, stop_reason: &StopReason) -> Result<()> {
    let (cause, reason) = match stop_reason {
        StopReason::Deadline => (mimir_types::GoalCause::TimeLimit, None),
        StopReason::Cancelled => (mimir_types::GoalCause::Manual, None),
        other => (
            mimir_types::GoalCause::RuntimeFailure,
            Some(format!("Goal run stopped before completion: {other:?}")),
        ),
    };
    pause_running_goal(agent, cause, reason).await
}

async fn pause_goal_after_failure(agent: &Agent, error: MimirError) -> MimirError {
    let cause = if matches!(error, MimirError::Cancelled) {
        mimir_types::GoalCause::Manual
    } else {
        mimir_types::GoalCause::RuntimeFailure
    };
    match pause_running_goal(agent, cause, Some(error.to_string())).await {
        Ok(()) => error,
        Err(pause_error) => pause_error,
    }
}

async fn pause_running_goal(
    agent: &Agent,
    cause: mimir_types::GoalCause,
    reason: Option<String>,
) -> Result<()> {
    let Some(task) = agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
    else {
        return Ok(());
    };
    let Some(record) = task.controller.snapshot() else {
        return Ok(());
    };
    if !record.phase.is_running() {
        return Ok(());
    }
    task.controller
        .pause(record.revision, cause, reason)
        .map_err(MimirError::Config)?;
    agent.flush_goal_changes().await
}

async fn finish_streaming_run(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    lifecycle: RunLifecycleScope,
    execution: &ExecutionController,
    result: Result<AgentOutput>,
) -> Result<AgentOutput> {
    if matches!(&result, Err(MimirError::Cancelled)) {
        agent
            .runtime
            .tools
            .tool_runtime
            .terminate_shell_processes()
            .await;
    }
    let lifecycle_result = lifecycle.finish(agent, &result, execution).await;
    let terminal_summary = if lifecycle_result.is_err() {
        execution.finish(ExecutionTerminalCause::Error)
    } else {
        result.as_ref().map_or_else(
            |error| execution.finish(terminal_cause_for_error(error)),
            |output| output.execution.clone(),
        )
    };
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(RunEvent::ExecutionFinished(terminal_summary)),
    )
    .await;
    lifecycle_result?;
    if run_lifecycle_status(&result) == RunLifecycleStatus::Completed {
        // Preparation is best effort here; a later run retries from persisted history.
        let _ = agent
            .runtime
            .history_compression
            .prepare_after_run(agent)
            .await;
    }
    result
}

async fn emit_execution_error(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    execution: &ExecutionController,
    error: &MimirError,
) {
    let cause = terminal_cause_for_error(error);
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(RunEvent::ExecutionFinished(execution.finish(cause))),
    )
    .await;
}

async fn apply_pending_steering(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
) -> Result<bool> {
    let applied = apply_pending_steering_from(agent, event_tx, steering_rx, Vec::new()).await?;
    let Some(source) = &agent.runtime.boundary_input_source else {
        return Ok(applied);
    };
    agent.flush_goal_changes().await?;
    // Poll only here, never in the goal verifier's guidance preemption path.
    // Check after awaits so an already-stopped run does not destructively claim work.
    if run_cancel.is_cancelled()
        || graceful_cancel.is_cancelled()
        || execution.snapshot().hard_deadline_reached
    {
        return Ok(applied);
    }
    let Some(input) = source() else {
        return Ok(applied);
    };
    append_boundary_input(agent, event_tx, &input).await?;
    Ok(true)
}

async fn apply_pending_steering_from(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    steering_rx: &mut mpsc::UnboundedReceiver<RunInput>,
    mut inputs: Vec<RunInput>,
) -> Result<bool> {
    while let Ok(input) = steering_rx.try_recv() {
        inputs.push(input);
    }
    if inputs.is_empty() {
        return Ok(false);
    }
    agent.flush_goal_changes().await?;
    emit_status(agent, event_tx, "applying guidance").await;
    for input in inputs {
        let input = input.realtime_follow_up();
        append_boundary_input(agent, event_tx, &input).await?;
        emit_agent_event(
            agent,
            event_tx,
            SessionEvent::Turn(crate::TurnEvent::SteeringApplied {
                command_id: input.prompt_command_id().map(str::to_string),
                visible_text: input.visible_text().to_string(),
            }),
        )
        .await;
    }
    Ok(true)
}

async fn append_boundary_input(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
) -> Result<()> {
    let message = reference_context::user_message_for_input_with_prompt_context(
        agent,
        input,
        &agent.prompt_context.snapshot(),
        mimir_tools::prompt_context::SkillLoadContext::new(
            agent.runtime.cancel_token.clone(),
            input
                .execution_window()
                .map(crate::ExecutionWindow::deadline),
        ),
    )
    .await?;
    history::append_messages_and_pending_file_contexts(agent, vec![message]).await?;
    for completion in input.subagent_completions() {
        record_auxiliary_usage_event(agent, event_tx, &completion.usage).await;
    }
    Ok(())
}

struct StreamingRunState {
    guidance: GuidanceQueue,
    status_reminder: StatusReminderCadence,
    tool_state: ToolExecutionState,
    stop_policy: StopPolicy,
    tool_calls: Vec<FinishedTool>,
    last_stop_reason: StopReason,

    goal_closing_interruption: Option<String>,

    goal_closing_pending: bool,

    steering_gate: crate::events::SteeringGate,

    goal_round_start_pending: bool,
    turn: u32,
    selection: SelectedMode,
}

impl StreamingRunState {
    fn new(
        agent: &Agent,
        input: &RunInput,
        tool_cancel: CancellationToken,
        selection: SelectedMode,

        steering_gate: crate::events::SteeringGate,

        prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    ) -> Self {
        configure_plan_artifact_for_run(agent, input);
        let mut guidance = GuidanceQueue::new();
        guidance.push_plan_intent(input, &agent.runtime.tools.working_dir);

        if selection.session_mode() == SessionMode::Build {
            guidance.push_acceptance_packs(input, &router_history_messages(agent, input));
        }

        let mut tool_state = ToolExecutionState::new(agent, tool_cancel);

        tool_state.pin_first_request_prompt_context(prompt_context);
        let history = router_history_messages(agent, input);
        tool_state
            .tool_ctx
            .extensions
            .insert(input.delegation_context(selection.session_mode(), selection.mode(), &history));
        tool_state.tool_ctx.session_mode = selection.session_mode();
        Self {
            guidance,
            status_reminder: StatusReminderCadence::default(),
            tool_state,
            stop_policy: StopPolicy::new(),
            tool_calls: Vec::new(),
            last_stop_reason: StopReason::EndTurn,

            goal_closing_interruption: None,

            goal_closing_pending: false,

            steering_gate,

            goal_round_start_pending: false,
            turn: 0,
            selection,
        }
    }

    fn interrupt_goal_closing(&mut self, reason: String) {
        self.goal_closing_pending = false;
        self.goal_closing_interruption = Some(reason);
        self.last_stop_reason = StopReason::EndTurn;
    }

    fn next_turn(&mut self) -> u32 {
        self.turn = self.turn.saturating_add(1);
        self.turn
    }
}

const STATUS_REMINDER_ABSENT_BATCHES: u8 = 2;
const STATUS_REMINDER_ACTIVE_BATCHES: u8 = 4;

#[derive(Debug, Default)]
struct StatusReminderCadence {
    substantive_batches: u8,
    reminded: bool,
}

impl StatusReminderCadence {
    fn record_tool_batch(
        &mut self,
        successful_status_update: bool,
        successful_substantive_tool: bool,
    ) {
        if successful_status_update {
            self.substantive_batches = 0;
            self.reminded = false;
            return;
        }

        if successful_substantive_tool {
            self.substantive_batches = self.substantive_batches.saturating_add(1);
        }
    }

    fn should_attach(&self, status: StatusSnapshotKind) -> bool {
        if self.reminded {
            return false;
        }
        let threshold = match status {
            StatusSnapshotKind::Absent => STATUS_REMINDER_ABSENT_BATCHES,
            StatusSnapshotKind::Active => STATUS_REMINDER_ACTIVE_BATCHES,
            StatusSnapshotKind::Terminal => return false,
        };
        self.substantive_batches >= threshold
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusSnapshotKind {
    Absent,
    Active,
    Terminal,
}

fn status_snapshot_kind(agent: &Agent) -> StatusSnapshotKind {
    let Some(snapshot) = agent.runtime.tools.tool_runtime.get_status_update() else {
        return StatusSnapshotKind::Absent;
    };
    if snapshot.items.iter().all(|item| item.status.is_terminal()) {
        StatusSnapshotKind::Terminal
    } else {
        StatusSnapshotKind::Active
    }
}

fn status_boundary_for_run(agent: &Agent, input: &RunInput) -> bool {
    if let Some(goal) = input.goal_context() {
        return matches!(
            input.prompt_intent(),
            mimir_types::PromptIntent::Fresh | mimir_types::PromptIntent::Ask
        ) && goal
            .controller
            .snapshot()
            .is_some_and(|record| record.cause == mimir_types::GoalCause::Started);
    }
    !input.visible_text().trim().is_empty()
        && input_targets_build(agent, input)
        && status_snapshot_kind(agent) == StatusSnapshotKind::Terminal
}

fn input_targets_build(agent: &Agent, input: &RunInput) -> bool {
    match input.task_intent() {
        TaskIntent::PlanDraft | TaskIntent::PlanRefine { .. } => false,
        TaskIntent::PlanImplement { .. } | TaskIntent::CodeTask | TaskIntent::Goal { .. } => true,
        TaskIntent::Mode { mode } => mode.session_mode() == SessionMode::Build,
        TaskIntent::AutoRoute => agent.mode() == SessionMode::Build,
    }
}

fn status_tool_available(agent: &Agent, selection: SelectedMode) -> bool {
    agent
        .tools
        .snapshot_where(|tool| {
            tool.name() == mimir_tools::tool_names::UPDATE_STATUS
                && crate::turn_mode::tool_policy::model_visible_tool(
                    &selection,
                    tool,
                    false,
                    agent
                        .runtime
                        .tool_extensions
                        .get::<mimir_types::GoalContext>()
                        .is_some(),
                )
        })
        .get(mimir_tools::tool_names::UPDATE_STATUS)
        .is_some()
}

fn is_substantive_tool_name(name: &str) -> bool {
    !matches!(
        name,
        mimir_tools::tool_names::UPDATE_STATUS
            | mimir_tools::tool_names::ASK_USER
            | mimir_tools::tool_names::SUBMIT
            | mimir_tools::tool_names::INTERMEDIATE_ANSWER
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnAction {
    ContinueImmediately,
    Break,
}

async fn select_mode_for_run(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
    requested_mode: SessionMode,
    execution: &ExecutionController,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<SelectedMode> {
    if input.prompt_intent() == PromptIntent::Continue
        && input.visible_text().is_empty()
        && !input.subagent_completions().is_empty()
        && let Some(selected) = agent.selected_mode()
        && selected.compatible_with_session_mode(requested_mode)
        && (!matches!(
            selected.mode(),
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm)
        ) || agent.build_brainstorm_enabled())
    {
        return Ok(selected);
    }

    if let Some((selection, origin)) = request_local_mode_selection(input, requested_mode) {
        let selected = resolve_mode_candidates(
            agent,
            event_tx,
            input,
            selection,
            origin,
            execution,
            run_cancel,
            graceful_cancel,
        )
        .await?;
        activate_selected_mode(agent, event_tx, selected).await?;
        return Ok(selected);
    }

    if requested_mode == SessionMode::Build
        && let Some(selection) = route_build_request(
            agent,
            event_tx,
            input,
            execution,
            run_cancel,
            graceful_cancel,
        )
        .await?
    {
        return Ok(selection);
    }

    let selection = if requested_mode == SessionMode::Build {
        default_build_selection()
    } else {
        default_selection_for_session_mode(requested_mode)
    };
    let selected = selection
        .resolve(ModeSelectionOrigin::Default)
        .expect("default session candidates contain one mode");
    activate_selected_mode(agent, event_tx, selected).await?;
    Ok(selected)
}

async fn route_build_request(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
    execution: &ExecutionController,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<Option<SelectedMode>> {
    let Some(router) = &agent.router else {
        return Ok(None);
    };
    let messages = router_history_messages(agent, input);
    let active_selection = agent
        .selected_mode()
        .filter(|selection| selection.compatible_with_session_mode(SessionMode::Build));
    let context = crate::turn_mode::router::RoutingContext::assemble(
        &agent.runtime.tools.tool_runtime,
        active_selection.as_ref(),
    );
    let selected = match classify_mode(
        agent,
        event_tx,
        router,
        input,
        &messages,
        &context,
        agent.build_brainstorm_enabled(),
        execution,
        run_cancel,
        graceful_cancel,
    )
    .await
    {
        Ok(result) => {
            record_auxiliary_usage_event(agent, event_tx, &result.usage).await;
            SelectedMode::new(result.mode, ModeSelectionOrigin::Router)
        }
        Err(MimirError::Cancelled) => return Err(MimirError::Cancelled),
        Err(error) => {
            emit_status(
                agent,
                event_tx,
                &format!("Mode router failed; using default mode selection: {error}"),
            )
            .await;
            default_build_selection()
                .resolve(ModeSelectionOrigin::Default)
                .expect("default Build candidates contain one mode")
        }
    };
    activate_selected_mode(agent, event_tx, selected).await?;
    Ok(Some(selected))
}

#[expect(
    clippy::too_many_arguments,
    reason = "mode classification needs routing context, cancellation, and usage delivery"
)]
async fn classify_mode(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    router: &crate::turn_mode::router::ModeRouter,
    input: &RunInput,
    messages: &[mimir_types::Message],
    context: &crate::turn_mode::router::RoutingContext,
    brainstorm_enabled: bool,
    execution: &ExecutionController,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<crate::turn_mode::router::ModeRoutingResult> {
    let mut observed_usage = None;
    let admitted = tokio::select! {
        biased;
        () = agent.runtime.cancel_token.cancelled() => None,
        () = run_cancel.cancelled() => None,
        () = graceful_cancel.cancelled() => None,
        admitted = request::admit_provider_call(
            execution,
            execution.grant(),
            router.classify(
                input,
                messages,
                context,
                brainstorm_enabled,
                &mut observed_usage,
            ),
        ) => Some(admitted),
    };
    let Some(admitted) = admitted else {
        record_preempted_classifier_usage(agent, event_tx, router, observed_usage.as_ref()).await?;
        return Err(MimirError::Cancelled);
    };
    let attempt = match admitted {
        Ok(attempt) => attempt,
        Err(boundary) => {
            record_preempted_classifier_usage(agent, event_tx, router, observed_usage.as_ref())
                .await?;
            return Err(MimirError::Provider(format!(
                "Mode router stopped at execution boundary: {boundary:?}"
            )));
        }
    };
    if let Err(failure) = &attempt
        && let Some(usage) = &failure.usage
    {
        record_auxiliary_usage_event(agent, event_tx, usage).await;
    }

    agent
        .usage_recorder()
        .finalize(
            mimir_memory::UsageSource::Classifier,
            router.provider_name(),
            router.model(),
            attempt,
            |result| &result.usage,
        )
        .await
}

async fn record_preempted_classifier_usage(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    router: &crate::turn_mode::router::ModeRouter,
    usage: Option<&mimir_types::Usage>,
) -> Result<()> {
    let Some(usage) = usage else {
        return Ok(());
    };
    record_auxiliary_usage_event(agent, event_tx, usage).await;
    agent
        .usage_recorder()
        .record(
            mimir_memory::UsageSource::Classifier,
            router.provider_name(),
            router.model(),
            usage,
        )
        .await
}

fn router_history_messages(agent: &Agent, input: &RunInput) -> Vec<mimir_types::Message> {
    let mut messages = agent.conversation.messages.lock().clone();
    if messages.last().is_some_and(|message| {
        matches!(message, mimir_types::Message::User(_))
            && message.display_text() == input.visible_text()
    }) {
        messages.pop();
    }
    messages
}

fn request_local_mode_selection(
    input: &RunInput,
    requested_mode: SessionMode,
) -> Option<(ModeCandidates, ModeSelectionOrigin)> {
    match input.task_intent() {
        TaskIntent::PlanDraft | TaskIntent::PlanRefine { .. } => Some((
            default_selection_for_session_mode(SessionMode::Plan),
            ModeSelectionOrigin::Requested,
        )),
        TaskIntent::PlanImplement { .. } | TaskIntent::CodeTask | TaskIntent::Goal { .. } => {
            Some((
                crate::turn_mode::code_task_selection(),
                ModeSelectionOrigin::Requested,
            ))
        }
        TaskIntent::Mode { mode } => Some((
            ModeCandidates::single(*mode),
            ModeSelectionOrigin::Requested,
        )),
        TaskIntent::AutoRoute if requested_mode == SessionMode::Plan => Some((
            default_selection_for_session_mode(SessionMode::Plan),
            ModeSelectionOrigin::Requested,
        )),
        TaskIntent::AutoRoute => None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "candidate routing needs cancellation-aware classifier collection"
)]
async fn resolve_mode_candidates(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: &RunInput,
    candidates: ModeCandidates,
    origin: ModeSelectionOrigin,
    execution: &ExecutionController,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<SelectedMode> {
    if candidates.single_mode().is_some() {
        return Ok(candidates
            .resolve(origin)
            .expect("single mode candidate resolves"));
    }

    if candidates.session_mode() == SessionMode::Build
        && let Some(router) = &agent.router
    {
        let messages = router_history_messages(agent, input);
        let active_selection = agent
            .selected_mode()
            .filter(|selection| selection.compatible_with_session_mode(SessionMode::Build));
        match classify_mode(
            agent,
            event_tx,
            router,
            input,
            &messages,
            &crate::turn_mode::router::RoutingContext::assemble(
                &agent.runtime.tools.tool_runtime,
                active_selection.as_ref(),
            ),
            agent.build_brainstorm_enabled(),
            execution,
            run_cancel,
            graceful_cancel,
        )
        .await
        {
            Ok(result) if candidates.contains(result.mode) => {
                record_auxiliary_usage_event(agent, event_tx, &result.usage).await;
                return Ok(SelectedMode::new(result.mode, ModeSelectionOrigin::Router));
            }
            Ok(result) => {
                record_auxiliary_usage_event(agent, event_tx, &result.usage).await;
                emit_status(
                    agent,
                    event_tx,
                    "Mode router selected a mode outside the allowed candidates; using safe fallback",
                )
                .await;
            }
            Err(MimirError::Cancelled) => return Err(MimirError::Cancelled),
            Err(error) => {
                emit_status(
                    agent,
                    event_tx,
                    &format!("Mode router failed; using safe candidate fallback: {error}"),
                )
                .await;
            }
        }
    }

    Ok(SelectedMode::new(
        candidate_fallback(&candidates),
        ModeSelectionOrigin::Default,
    ))
}

const CONTINUE_TASK_FALLBACK: &str = "Continue the previous task.";

fn effective_input_for_run(agent: &Agent, input: RunInput) -> RunInput {
    match input.prompt_intent() {
        PromptIntent::Continue
            if input.visible_text().trim().is_empty()
                && input.subagent_completions().is_empty()
                && !matches!(input.task_intent(), TaskIntent::Goal { .. }) =>
        {
            input.with_effective_visible_text(continuation_visible_text(agent))
        }
        _ => input,
    }
}

fn continuation_visible_text(agent: &Agent) -> String {
    agent
        .conversation
        .messages
        .lock()
        .iter()
        .rev()
        .find(|message| {
            matches!(message, mimir_types::Message::User(_))
                && !message.display_text().trim().is_empty()
        })
        .map_or_else(
            || CONTINUE_TASK_FALLBACK.to_string(),
            |message| message.display_text().clone(),
        )
}

async fn activate_selected_mode(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    selected: SelectedMode,
) -> Result<()> {
    let previous_mode = agent.selected_mode().map(mimir_types::SelectedMode::mode);
    agent.remember_selected_mode(selected);
    persist_selected_mode(agent, selected).await?;
    emit_mode_selected_event(agent, event_tx, selected, previous_mode).await;
    Ok(())
}

async fn emit_mode_selected_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    selected: SelectedMode,
    previous_mode: Option<crate::turn_mode::TurnMode>,
) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(crate::events::TurnEvent::ModeSelected {
            selected,
            previous_mode,
        }),
    )
    .await;
}

async fn persist_selected_mode(agent: &Agent, selected: SelectedMode) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::SelectedMode(selected)],
        )
        .await
        .map_err(MimirError::from)?;
    Ok(())
}

async fn load_context_for_run(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    input: RunInput,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
) -> Result<(
    RunInput,
    bool,
    mimir_types::Usage,
    mimir_tools::prompt_context::PromptContextSnapshot,
)> {
    let status_boundary = status_boundary_for_run(agent, &input);
    reconcile_interrupted_run(agent).await?;
    let starting_auxiliary_usage = agent.auxiliary_usage();
    let prompt_context = agent.prompt_context.snapshot();
    let mut user_message = reference_context::user_message_for_input_with_prompt_context(
        agent,
        &input,
        &prompt_context,
        mimir_tools::prompt_context::SkillLoadContext::new(
            run_cancel.clone(),
            input
                .execution_window()
                .map(crate::ExecutionWindow::deadline),
        ),
    )
    .await?;
    if status_boundary {
        mimir_tools::status_update::mark_status_boundary(&mut user_message);
    }
    agent
        .runtime
        .history_compression
        .process_before_run(
            agent,
            event_tx,
            run_cancel,
            graceful_cancel,
            execution,
            &user_message,
        )
        .await?;
    history::append_messages_and_pending_file_contexts(agent, vec![user_message]).await?;

    emit_projected_context_snapshot(agent, event_tx, 0).await;
    Ok((
        input,
        status_boundary,
        starting_auxiliary_usage,
        prompt_context,
    ))
}

async fn prepare_next_turn(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    state: &mut StreamingRunState,
    execution: &ExecutionController,
) -> Result<Option<u32>> {
    match cancel::poll_cancellation(control_rx, run_cancel, graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => {
            agent
                .runtime
                .tools
                .tool_runtime
                .terminate_shell_processes()
                .await;
            state.last_stop_reason = StopReason::Cancelled;
            let turn = state.next_turn();
            record_cancelled_turn_if_needed(agent, event_tx, turn).await?;
            return Ok(None);
        }
        Some(cancel::CancellationKind::Hard) => {
            agent
                .runtime
                .tools
                .tool_runtime
                .terminate_shell_processes()
                .await;
            return Err(MimirError::Cancelled);
        }
        None => {}
    }
    if agent.runtime.cancel_token.is_cancelled() {
        agent
            .runtime
            .tools
            .tool_runtime
            .terminate_shell_processes()
            .await;
        return Err(MimirError::Cancelled);
    }

    if execution.snapshot().hard_deadline_reached {
        state.last_stop_reason = StopReason::Deadline;
        return Ok(None);
    }

    if state.goal_round_start_pending {
        let Some(goal) = agent
            .runtime
            .tool_extensions
            .get::<mimir_types::GoalContext>()
        else {
            return Ok(None);
        };
        let Some(record) = goal.controller.snapshot() else {
            return Ok(None);
        };
        if record.phase != mimir_types::GoalPhase::Active {
            return Ok(None);
        }
        goal.controller
            .start_round(record.revision)
            .map_err(MimirError::Config)?;
        agent.flush_goal_changes().await?;
        state.goal_round_start_pending = false;
    }

    let turn = state.next_turn();
    emit_turn_start(agent, event_tx, turn).await;
    if status_tool_available(agent, state.selection)
        && state
            .status_reminder
            .should_attach(status_snapshot_kind(agent))
    {
        state.guidance.push_status_reminder();
        state.status_reminder.reminded = true;
    }
    Ok(Some(turn))
}

async fn handle_stop_reason(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    let first_new_tool_call = state.tool_calls.len();
    let proposed =
        handle_stop_reason_base(agent, event_tx, state, turn, response, execution).await?;
    let stopping = agent.interception.turn_stopping(crate::TurnStopping {
        turn,
        message_count: super::context_events::current_message_count(agent),
        stop_reason: response.stop_reason.clone(),
        proposed_stop: proposed == TurnAction::Break,
        tool_calls: state.tool_calls[first_new_tool_call..].to_vec(),
    });
    let grant = execution.grant();
    let decision = tokio::select! {
        biased;
        result = stopping => result
            .map_err(|failure| MimirError::Other(anyhow::anyhow!(failure)))?,
        () = state.tool_state.tool_ctx.cancel_token.cancelled() => return Err(MimirError::Cancelled),
        () = async {
            match grant {
                Some(grant) => tokio::time::sleep_until(grant.deadline).await,
                None => std::future::pending().await,
            }
        } => return Err(MimirError::Cancelled),
    };
    for steering in decision.steering {
        state.guidance.push_tool_outcome(steering);
    }
    Ok(if decision.stop {
        TurnAction::Break
    } else {
        TurnAction::ContinueImmediately
    })
}

async fn handle_stop_reason_base(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    state.last_stop_reason = response.stop_reason.clone();
    match response.stop_reason {
        StopReason::EndTurn => {
            let Some(task) = agent
                .runtime
                .tool_extensions
                .get::<mimir_types::GoalContext>()
            else {
                return Ok(stop_decision_action(StopPolicy::handle_end_turn()));
            };
            let Some(record) = task.controller.snapshot() else {
                return Ok(TurnAction::Break);
            };
            match record.phase {
                mimir_types::GoalPhase::Active => {
                    if execution.snapshot().hard_deadline_reached {
                        state.last_stop_reason = StopReason::Deadline;
                        return Ok(TurnAction::Break);
                    }
                    state.goal_round_start_pending = true;
                    state.guidance.push_goal_continuation();
                    Ok(TurnAction::ContinueImmediately)
                }
                mimir_types::GoalPhase::Checking
                | mimir_types::GoalPhase::Paused
                | mimir_types::GoalPhase::Blocked
                | mimir_types::GoalPhase::Complete
                | mimir_types::GoalPhase::Cleared => Ok(TurnAction::Break),
            }
        }
        StopReason::ToolUse => {
            handle_tool_use_stop(agent, event_tx, state, turn, response, execution).await
        }
        StopReason::MaxTokens => Ok(handle_max_tokens_stop(state)),
        StopReason::StopSequence | StopReason::ContentFilter | StopReason::Error => {
            Ok(handle_terminal_stop())
        }
        StopReason::Cancelled | StopReason::Deadline => Ok(TurnAction::Break),
    }
}

async fn handle_tool_use_stop(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    state.stop_policy.reset_max_tokens();

    let first_new_tool_call = state.tool_calls.len();
    tool_pipeline::execute_tool_calls(
        agent,
        &mut state.tool_state,
        &response.message,
        event_tx,
        &mut state.tool_calls,
        tool_pipeline::ToolExecutionRunContext {
            turn,
            mode_selection: state.selection,
            execution,
        },
        &mut state.guidance,
    )
    .await?;
    record_tool_batch_status(state, first_new_tool_call);

    if StopPolicy::handle_after_tool_use(&state.tool_calls, state.tool_state.terminal_tool_seen)
        == StopDecision::Break
    {
        return Ok(TurnAction::Break);
    }
    if agent
        .runtime
        .tool_extensions
        .get::<mimir_types::GoalContext>()
        .and_then(|goal| goal.controller.snapshot())
        .is_some_and(|record| {
            matches!(
                record.phase,
                mimir_types::GoalPhase::Paused
                    | mimir_types::GoalPhase::Blocked
                    | mimir_types::GoalPhase::Complete
                    | mimir_types::GoalPhase::Cleared
            )
        })
    {
        return Ok(TurnAction::Break);
    }

    if state.stop_policy.detect_doom_loop(&state.tool_calls) {
        state.guidance.push_doom_loop();
        emit_status(agent, event_tx, "Repeated failing tool pattern detected").await;
    }
    Ok(TurnAction::ContinueImmediately)
}

fn record_tool_batch_status(state: &mut StreamingRunState, first_new_tool_call: usize) {
    let new_tool_calls = &state.tool_calls[first_new_tool_call..];
    let successful_status_update = new_tool_calls
        .iter()
        .any(|call| call.name == mimir_tools::tool_names::UPDATE_STATUS && !call.is_error);
    let successful_substantive_tool = new_tool_calls
        .iter()
        .any(|call| !call.is_error && is_substantive_tool_name(&call.name));
    state
        .status_reminder
        .record_tool_batch(successful_status_update, successful_substantive_tool);
}

fn handle_max_tokens_stop(state: &mut StreamingRunState) -> TurnAction {
    if state.stop_policy.handle_max_tokens(&mut state.guidance) == StopDecision::Break {
        return handle_terminal_stop();
    }
    TurnAction::ContinueImmediately
}

fn stop_decision_action(decision: StopDecision) -> TurnAction {
    match decision {
        StopDecision::Continue => TurnAction::ContinueImmediately,
        StopDecision::Break => TurnAction::Break,
    }
}

fn handle_terminal_stop() -> TurnAction {
    match StopPolicy::handle_terminal_stop() {
        StopDecision::Continue => TurnAction::ContinueImmediately,
        StopDecision::Break => TurnAction::Break,
    }
}

#[cfg(test)]
mod tests;
