use cersei_memory::{
    PromptCommandStatus, RunLifecycleStatus, SessionAppendItem, SessionAppendOutcome,
    SessionAppendParent, SessionPromptCommand, SessionRunLifecycle,
};
use cersei_provider::CompletionResponse;
use cersei_types::{CerseiError, Result, Role, StopReason, Usage};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, ExecutionController, ExecutionSummary, ExecutionTerminalCause,
    FinishedTool, RunInput, SessionMode,
    context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
    events::{AgentControl, RunEvent, SessionEvent},
    turn_mode::{
        ModeCandidates, ModeSelectionOrigin, SelectedMode, default_selection_for_session_mode,
        spec::{candidate_fallback, default_build_selection},
        tool_policy::ModelRequestKind,
    },
};
use cersei_types::{PromptIntent, TaskIntent};

use super::{
    cancel::{self, ActiveRunGuard},
    context_events::{
        emit_agent_event, emit_context_snapshot, emit_model_request_start, emit_status,
        emit_turn_complete, emit_turn_start, record_model_response,
        record_model_response_as_distinct_turn,
    },
    context_frame,
    guidance::GuidanceQueue,
    history,
    output::build_output,
    reference_context, request,
    stop::{StopDecision, StopPolicy},
    tool_hooks, tool_pipeline,
    tool_state::ToolExecutionState,
};

// Match the original request-level output clamp: preserve a small buffer for provider-side
// tokenization differences instead of reserving the model's full output ceiling.
const CONTEXT_SAFETY_TOKENS: u64 = 4_096;

// Finalization is intentionally short so the protected reserve produces an answer.
const FINALIZATION_MAX_TOKENS: u32 = 1_024;

/// Run the agent without streaming (blocking until complete).
pub async fn run_agent(agent: &Agent, input: RunInput) -> Result<AgentOutput> {
    let (event_tx, mut event_rx) = mpsc::channel(512);
    let (_control_tx, control_rx) = mpsc::channel(64);
    let (_steering_tx, steering_rx) = mpsc::unbounded_channel();
    let graceful_cancel = CancellationToken::new();
    // Callbacks still receive events; this channel is only the unused streaming transport.
    let event_drain = tokio::spawn(async move { while event_rx.recv().await.is_some() {} });

    let result = run_agent_streaming(
        agent,
        input,
        event_tx,
        control_rx,
        steering_rx,
        graceful_cancel,
    )
    .await;
    let _ = event_drain.await;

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
#[expect(
    clippy::too_many_lines,
    reason = "top-level run orchestration keeps lifecycle cleanup on every exit path"
)]
pub async fn run_agent_streaming(
    agent: &Agent,
    input: RunInput,
    event_tx: mpsc::Sender<SessionEvent>,
    mut control_rx: mpsc::Receiver<AgentControl>,
    mut steering_rx: mpsc::UnboundedReceiver<String>,
    graceful_cancel: CancellationToken,
) -> Result<AgentOutput> {
    let execution = ExecutionController::new(input.execution_window());

    emit_agent_event(
        agent,
        &event_tx,
        SessionEvent::Run(RunEvent::ExecutionStarted(execution.snapshot())),
    )
    .await;
    let recovered = match super::tool_output::recover_pending_artifact_deletion(agent).await {
        Ok(recovered) => recovered,
        Err(error) => {
            emit_execution_error(agent, &event_tx, &execution, &error).await;
            return Err(error);
        }
    };
    if recovered {
        let error = CerseiError::Config(
            "pending artifact deletion was recovered; rebuild the session runtime".to_string(),
        );
        emit_execution_error(agent, &event_tx, &execution, &error).await;
        return Err(error);
    }
    let run_cancel = match cancel::install_active_run_cancel(agent) {
        Ok(cancel) => cancel,
        Err(error) => {
            emit_execution_error(agent, &event_tx, &execution, &error).await;
            return Err(error);
        }
    };
    let tool_cancel = cancel::combined_cancellation(
        agent.runtime.cancel_token.clone(),
        run_cancel.clone(),
        graceful_cancel.clone(),
    );
    let _active_run = ActiveRunGuard::new(agent);
    let requested_mode = agent.mode();
    let (input, status_boundary) = match load_context_for_run(
        agent,
        &event_tx,
        input,
        &run_cancel,
        &graceful_cancel,
        &execution,
    )
    .await
    {
        Ok(input) => input,
        Err(error) => {
            emit_execution_error(agent, &event_tx, &execution, &error).await;
            return Err(error);
        }
    };
    let lifecycle = match RunLifecycleScope::start(agent, &input, &execution).await {
        Ok(lifecycle) => lifecycle,
        Err(error) => {
            emit_execution_error(agent, &event_tx, &execution, &error).await;
            return Err(error);
        }
    };
    let result = async {
        if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
            return Err(CerseiError::Cancelled);
        }

        if graceful_cancel.is_cancelled() {
            return complete_cancelled_before_turn(agent, &event_tx, &input, &execution).await;
        }

        let selection = tokio::select! {
            biased;
            () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
            () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
            () = graceful_cancel.cancelled() => {
                return complete_cancelled_before_turn(agent, &event_tx, &input, &execution).await;
            }
            result = select_mode_for_run(agent, &event_tx, &input, requested_mode, &execution) => result?,
        };

        if status_boundary {
            agent.runtime.tool_runtime.clear_status_update();
        }
        let mut state = StreamingRunState::new(agent, &input, tool_cancel, selection);

        let mut observed_phase = execution.snapshot().phase;

        loop {
            let snapshot = execution.snapshot();
            if snapshot.phase != observed_phase {
                observed_phase = snapshot.phase;
                emit_agent_event(
                    agent,
                    &event_tx,
                    SessionEvent::Run(RunEvent::ExecutionPhaseChanged(snapshot)),
                )
                .await;
            }
            apply_pending_steering(agent, &event_tx, &mut steering_rx).await?;
            let Some((turn, request_kind)) = prepare_next_turn(
                agent,
                &event_tx,
                &mut control_rx,
                &run_cancel,
                &graceful_cancel,
                &mut state,
                &execution,
            )
            .await?
            else {
                break;
            };

            let (mut response, request_kind) = stream_model_turn(
                agent,
                &event_tx,
                &mut control_rx,
                &run_cancel,
                turn,
                &mut state.guidance,
                &mut state.tool_state,
                &state.selection,
                &execution,
                request_kind,
                &graceful_cancel,
            )
            .await?;
            let snapshot = execution.snapshot();
            if should_mark_response_deadline(&response, &snapshot) {
                response = request::deadline_response(response);
            }

            if snapshot.phase != observed_phase {
                observed_phase = snapshot.phase;
                emit_agent_event(
                    agent,
                    &event_tx,
                    SessionEvent::Run(RunEvent::ExecutionPhaseChanged(snapshot)),
                )
                .await;
            }

            let cumulative = record_model_turn(
                agent,
                &event_tx,
                turn,
                &response,
                state.selection.session_mode(),
            )
            .await?;
            match handle_stop_reason(
                agent,
                &event_tx,
                &mut state,
                turn,
                &response,
                &cumulative,
                request_kind,
                &execution,
            )
            .await?
            {
                TurnAction::ContinueImmediately => {}
                TurnAction::Break => {
                    if request_kind == ModelRequestKind::Ordinary
                        && !execution.snapshot().work_cutoff_reached
                        && apply_pending_steering(agent, &event_tx, &mut steering_rx).await?
                    {
                        continue;
                    }
                    break;
                }
            }
        }

        history::emit_session_saved(agent, &event_tx);
        let terminal_cause = terminal_cause_for_stop_reason(&state.last_stop_reason);
        Ok(build_output(
            agent,
            state.last_stop_reason,
            state.turn,
            state.tool_calls,
            execution.finish(terminal_cause),
        ))
    }
    .await;

    agent.runtime.tool_runtime.terminate_shell_processes().await;
    let lifecycle_result = lifecycle.finish(agent, &result, &execution).await;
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
        &event_tx,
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
    event_tx: &mpsc::Sender<SessionEvent>,
    execution: &ExecutionController,
    error: &CerseiError,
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
    event_tx: &mpsc::Sender<SessionEvent>,
    steering_rx: &mut mpsc::UnboundedReceiver<String>,
) -> Result<bool> {
    let mut messages = Vec::new();
    while let Ok(message) = steering_rx.try_recv() {
        let message = message.trim();
        if !message.is_empty() {
            messages.push(message.to_string());
        }
    }
    if messages.is_empty() {
        return Ok(false);
    }

    emit_status(agent, event_tx, "applying guidance").await;
    history::append_messages_and_pending_file_contexts(
        agent,
        vec![cersei_types::Message::user(
            crate::run_input::realtime_follow_up_text(&messages.join("\n\n")),
        )],
    )
    .await?;
    Ok(true)
}

struct RunLifecycleScope {
    prompt_command_id: String,
    run_id: String,
    prompt: SessionPromptCommand,
}

impl RunLifecycleScope {
    async fn start(
        agent: &Agent,
        input: &RunInput,
        execution: &ExecutionController,
    ) -> Result<Self> {
        let command_id = input.prompt_command_id().map_or_else(
            || format!("prompt-{}", uuid::Uuid::new_v4()),
            ToOwned::to_owned,
        );
        let run_id = format!("run-{}", uuid::Uuid::new_v4());
        let prompt = input.prompt_command(command_id.clone(), PromptCommandStatus::Started);
        append_session_entries(
            agent,
            vec![
                SessionAppendItem::PromptCommand(prompt.clone()),
                SessionAppendItem::RunLifecycle(run_lifecycle_record(
                    run_id.clone(),
                    RunLifecycleStatus::Started,
                    command_id.clone(),
                    &execution.finish(ExecutionTerminalCause::Completed),
                )),
            ],
        )
        .await?;
        Ok(Self {
            prompt_command_id: command_id,
            run_id,
            prompt,
        })
    }

    async fn finish(
        &self,
        agent: &Agent,
        result: &Result<AgentOutput>,
        execution: &ExecutionController,
    ) -> Result<()> {
        let status = run_lifecycle_status(result);
        let mut prompt = self.prompt.clone();
        prompt.status = prompt_command_terminal_status(result);
        let summary = result.as_ref().map_or_else(
            |error| execution.finish(terminal_cause_for_error(error)),
            |output| output.execution.clone(),
        );
        append_session_entries(
            agent,
            vec![
                SessionAppendItem::RunLifecycle(run_lifecycle_record(
                    self.run_id.clone(),
                    status,
                    self.prompt_command_id.clone(),
                    &summary,
                )),
                SessionAppendItem::PromptCommand(prompt),
            ],
        )
        .await?;

        Ok(())
    }
}

async fn append_session_entries(
    agent: &Agent,
    entries: Vec<SessionAppendItem>,
) -> Result<SessionAppendOutcome> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(SessionAppendOutcome::default());
    };
    let outcome = memory
        .append_entries(session_id, SessionAppendParent::Active, &entries)
        .await
        .map_err(CerseiError::from)?;
    Ok(outcome)
}

fn run_lifecycle_record(
    run_id: String,
    status: RunLifecycleStatus,
    prompt_command_id: String,
    summary: &ExecutionSummary,
) -> SessionRunLifecycle {
    let started = status == RunLifecycleStatus::Started;
    SessionRunLifecycle {
        run_id,
        status,
        prompt_command_id,
        budget_source: summary.budget_source,
        budget_limit_ms: summary.budget_limit_ms,
        started_at: summary.started_at.clone(),
        deadline_at: summary.deadline_at.clone(),
        finished_at: (!started).then(utc_now),

        terminal_cause: (!started).then_some(summary.terminal_cause),
        final_phase: (!started).then_some(summary.final_phase),
        consumed_ms: if started { 0 } else { summary.consumed_ms },
        model_calls: if started { 0 } else { summary.model_calls },
        tool_calls: if started { 0 } else { summary.tool_calls },
    }
}

async fn reconcile_interrupted_run(agent: &Agent) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    let active_leaf = memory.active_leaf_target(session_id).await?;
    let projection = memory.project_session(session_id, active_leaf).await?;
    let Some(mut lifecycle) = projection
        .run_lifecycle
        .clone()
        .filter(|run| run.status == RunLifecycleStatus::Started)
    else {
        return Ok(());
    };
    lifecycle.status = RunLifecycleStatus::Interrupted;

    lifecycle.finished_at = Some(utc_now());
    lifecycle.terminal_cause = Some(ExecutionTerminalCause::ParentCancelled);
    lifecycle.final_phase = Some(lifecycle.final_phase.unwrap_or(
        if lifecycle.budget_limit_ms.is_some() {
            crate::ExecutionPhase::Explore
        } else {
            crate::ExecutionPhase::Unbounded
        },
    ));
    let mut entries = vec![SessionAppendItem::RunLifecycle(lifecycle.clone())];
    if let Some(mut command) = projection
        .prompt_commands
        .iter()
        .find(|command| {
            command.command_id == lifecycle.prompt_command_id
                && command.status == PromptCommandStatus::Started
        })
        .cloned()
    {
        command.status = PromptCommandStatus::Cancelled;
        entries.push(SessionAppendItem::PromptCommand(command));
    }
    append_session_entries(agent, entries).await?;
    Ok(())
}

fn terminal_cause_for_stop_reason(reason: &StopReason) -> ExecutionTerminalCause {
    match reason {
        StopReason::Cancelled => ExecutionTerminalCause::UserCancelled,
        StopReason::Deadline => ExecutionTerminalCause::Deadline,
        StopReason::Error | StopReason::ContentFilter => ExecutionTerminalCause::ProviderFailure,
        StopReason::EndTurn
        | StopReason::MaxTokens
        | StopReason::ToolUse
        | StopReason::StopSequence => ExecutionTerminalCause::Completed,
    }
}

const fn terminal_cause_for_error(error: &CerseiError) -> ExecutionTerminalCause {
    match error {
        CerseiError::Cancelled => ExecutionTerminalCause::ParentCancelled,
        CerseiError::Auth(_)
        | CerseiError::Http(_)
        | CerseiError::Provider(_)
        | CerseiError::ProviderStatus { .. }
        | CerseiError::ProviderStream { .. }
        | CerseiError::RateLimit { .. }
        | CerseiError::ContextOverflow { .. } => ExecutionTerminalCause::ProviderFailure,
        _ => ExecutionTerminalCause::Error,
    }
}

fn utc_now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn run_lifecycle_status(result: &Result<AgentOutput>) -> RunLifecycleStatus {
    match result {
        Ok(output) if output.stop_reason == StopReason::Cancelled => RunLifecycleStatus::Cancelled,
        Ok(output) if output.stop_reason == StopReason::Deadline => RunLifecycleStatus::Deadline,
        Ok(_) => RunLifecycleStatus::Completed,
        Err(CerseiError::Cancelled) => RunLifecycleStatus::Interrupted,
        Err(_) => RunLifecycleStatus::Errored,
    }
}

fn prompt_command_terminal_status(result: &Result<AgentOutput>) -> PromptCommandStatus {
    match result {
        Ok(output) if output.stop_reason == StopReason::Cancelled => PromptCommandStatus::Cancelled,
        Ok(output) if output.stop_reason == StopReason::Deadline => PromptCommandStatus::Errored,
        Ok(_) => PromptCommandStatus::Completed,
        Err(CerseiError::Cancelled) => PromptCommandStatus::Cancelled,
        Err(_) => PromptCommandStatus::Errored,
    }
}

async fn complete_cancelled_before_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    execution: &ExecutionController,
) -> Result<AgentOutput> {
    configure_plan_artifact_for_run(agent, input);
    record_cancelled_turn_if_needed(agent, event_tx, 1).await?;
    history::emit_session_saved(agent, event_tx);
    let response =
        request::cancelled_response(agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"));
    Ok(AgentOutput {
        message: response.message,
        usage: response.usage,
        stop_reason: StopReason::Cancelled,
        turns: 1,
        tool_calls: Vec::new(),
        execution: execution.finish(ExecutionTerminalCause::UserCancelled),
    })
}

struct StreamingRunState {
    guidance: GuidanceQueue,
    status_reminder: StatusReminderCadence,
    tool_state: ToolExecutionState,
    stop_policy: StopPolicy,
    tool_calls: Vec<FinishedTool>,
    last_stop_reason: StopReason,
    turn: u32,
    selection: SelectedMode,
}

impl StreamingRunState {
    fn new(
        agent: &Agent,
        input: &RunInput,
        tool_cancel: CancellationToken,
        selection: SelectedMode,
    ) -> Self {
        configure_plan_artifact_for_run(agent, input);
        let mut guidance = GuidanceQueue::new();
        guidance.push_plan_intent(input, &agent.runtime.working_dir);

        if selection.session_mode() == SessionMode::Build {
            guidance.push_acceptance_packs(input, &router_history_messages(agent, input));
        }

        let mut tool_state = ToolExecutionState::new(agent, tool_cancel);
        tool_state.tool_ctx.session_mode = selection.session_mode();
        Self {
            guidance,
            status_reminder: StatusReminderCadence::default(),
            tool_state,
            stop_policy: StopPolicy::new(),
            tool_calls: Vec::new(),
            last_stop_reason: StopReason::EndTurn,
            turn: 0,
            selection,
        }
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
    let Some(snapshot) = agent.runtime.tool_runtime.get_status_update() else {
        return StatusSnapshotKind::Absent;
    };
    if snapshot.items.iter().all(|item| item.status.is_terminal()) {
        StatusSnapshotKind::Terminal
    } else {
        StatusSnapshotKind::Active
    }
}

fn terminal_status_boundary_for_run(agent: &Agent, input: &RunInput) -> bool {
    !input.visible_text().trim().is_empty()
        && input_targets_build(agent, input)
        && status_snapshot_kind(agent) == StatusSnapshotKind::Terminal
}

fn input_targets_build(agent: &Agent, input: &RunInput) -> bool {
    match input.task_intent() {
        TaskIntent::PlanDraft | TaskIntent::PlanRefine { .. } => false,
        TaskIntent::PlanImplement { .. } | TaskIntent::CodeTask => true,
        TaskIntent::Mode { mode } => mode.session_mode() == SessionMode::Build,
        TaskIntent::AutoRoute => agent.mode() == SessionMode::Build,
    }
}

fn status_tool_available(agent: &Agent, selection: SelectedMode) -> bool {
    agent.tools.iter().any(|tool| {
        tool.name() == cersei_tools::tool_names::UPDATE_STATUS
            && crate::turn_mode::tool_policy::model_visible_tool(
                &selection,
                tool.as_ref(),
                false,
                ModelRequestKind::Ordinary,
            )
    })
}

fn is_substantive_tool_name(name: &str) -> bool {
    !matches!(
        name,
        cersei_tools::tool_names::UPDATE_STATUS
            | cersei_tools::tool_names::ASK_USER
            | cersei_tools::tool_names::SUBMIT
            | cersei_tools::tool_names::INTERMEDIATE_ANSWER
    )
}

fn configure_plan_artifact_for_run(agent: &Agent, input: &RunInput) {
    match input.task_intent() {
        TaskIntent::PlanRefine { artifact } | TaskIntent::PlanImplement { artifact, .. } => {
            agent
                .runtime
                .tool_runtime
                .set_plan_file(cersei_tools::PlanFileArtifact::new(
                    artifact.path_in(&agent.runtime.working_dir),
                    Some(artifact.display_name.clone()),
                ));
        }
        TaskIntent::AutoRoute
        | TaskIntent::CodeTask
        | TaskIntent::Mode { .. }
        | TaskIntent::PlanDraft => {
            agent.runtime.tool_runtime.clear_plan_file();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnAction {
    ContinueImmediately,
    Break,
}

async fn select_mode_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    requested_mode: SessionMode,

    execution: &ExecutionController,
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
        let selected =
            resolve_mode_candidates(agent, event_tx, input, selection, origin, execution).await;
        activate_selected_mode(agent, event_tx, selected).await?;
        return Ok(selected);
    }

    if requested_mode == SessionMode::Build
        && let Some(selection) = route_build_request(agent, event_tx, input, execution).await?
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
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    execution: &ExecutionController,
) -> Result<Option<SelectedMode>> {
    let Some(router) = &agent.router else {
        return Ok(None);
    };
    let messages = router_history_messages(agent, input);
    let active_selection = agent
        .selected_mode()
        .filter(|selection| selection.compatible_with_session_mode(SessionMode::Build));
    let context = crate::turn_mode::router::RoutingContext::assemble(
        &agent.runtime.tool_runtime,
        active_selection.as_ref(),
    );
    let selected = match classify_mode(
        router,
        input,
        &messages,
        &context,
        agent.build_brainstorm_enabled(),
        execution,
    )
    .await
    {
        Ok(mode) => SelectedMode::new(mode, ModeSelectionOrigin::Router),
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

async fn classify_mode(
    router: &crate::turn_mode::router::ModeRouter,
    input: &RunInput,
    messages: &[cersei_types::Message],
    context: &crate::turn_mode::router::RoutingContext,
    brainstorm_enabled: bool,
    execution: &ExecutionController,
) -> Result<crate::turn_mode::TurnMode> {
    request::admit_provider_call(
        execution,
        execution.provider_grant(false),
        router.classify(input, messages, context, brainstorm_enabled),
    )
    .await
    .map_err(|boundary| {
        CerseiError::Provider(format!(
            "Mode router stopped at execution boundary: {boundary:?}"
        ))
    })?
}

fn router_history_messages(agent: &Agent, input: &RunInput) -> Vec<cersei_types::Message> {
    let mut messages = agent.conversation.messages.lock().clone();
    if messages.last().is_some_and(|message| {
        matches!(message, cersei_types::Message::User(_))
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
        TaskIntent::PlanImplement { .. } | TaskIntent::CodeTask => Some((
            crate::turn_mode::code_task_selection(),
            ModeSelectionOrigin::Requested,
        )),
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

async fn resolve_mode_candidates(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    candidates: ModeCandidates,
    origin: ModeSelectionOrigin,
    execution: &ExecutionController,
) -> SelectedMode {
    if candidates.single_mode().is_some() {
        return candidates
            .resolve(origin)
            .expect("single mode candidate resolves");
    }

    if candidates.session_mode() == SessionMode::Build
        && let Some(router) = &agent.router
    {
        let messages = router_history_messages(agent, input);
        let active_selection = agent
            .selected_mode()
            .filter(|selection| selection.compatible_with_session_mode(SessionMode::Build));
        match classify_mode(
            router,
            input,
            &messages,
            &crate::turn_mode::router::RoutingContext::assemble(
                &agent.runtime.tool_runtime,
                active_selection.as_ref(),
            ),
            agent.build_brainstorm_enabled(),
            execution,
        )
        .await
        {
            Ok(mode) if candidates.contains(mode) => {
                return SelectedMode::new(mode, ModeSelectionOrigin::Router);
            }
            Ok(_) => {
                emit_status(
                    agent,
                    event_tx,
                    "Mode router selected a mode outside the allowed candidates; using safe fallback",
                )
                .await;
            }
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

    SelectedMode::new(
        candidate_fallback(&candidates),
        ModeSelectionOrigin::Default,
    )
}
const CONTINUE_TASK_FALLBACK: &str = "Continue the previous task.";

fn effective_input_for_run(agent: &Agent, input: RunInput) -> RunInput {
    match input.prompt_intent() {
        PromptIntent::Continue
            if input.visible_text().trim().is_empty()
                && input.subagent_completions().is_empty() =>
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
            matches!(message, cersei_types::Message::User(_))
                && !message.display_text().trim().is_empty()
        })
        .map_or_else(
            || CONTINUE_TASK_FALLBACK.to_string(),
            |message| message.display_text().clone(),
        )
}

async fn activate_selected_mode(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    selected: SelectedMode,
) -> Result<()> {
    let previous_mode = agent.selected_mode().map(|selection| selection.mode());
    agent.remember_selected_mode(selected);
    persist_selected_mode(agent, selected).await?;
    emit_mode_selected_event(agent, event_tx, selected, previous_mode).await;
    Ok(())
}

async fn emit_mode_selected_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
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
        .map_err(CerseiError::from)?;
    Ok(())
}

async fn load_context_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: RunInput,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    execution: &ExecutionController,
) -> Result<(RunInput, bool)> {
    history::load_session_history(agent, event_tx).await?;
    let status_boundary = terminal_status_boundary_for_run(agent, &input);
    reconcile_interrupted_run(agent).await?;
    let input = effective_input_for_run(agent, input);
    let mut user_message = reference_context::user_message_for_input(agent, &input)?;
    if status_boundary {
        cersei_tools::status_update::mark_status_boundary(&mut user_message);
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
    Ok((input, status_boundary))
}

async fn prepare_next_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    state: &mut StreamingRunState,
    execution: &ExecutionController,
) -> Result<Option<(u32, ModelRequestKind)>> {
    match cancel::poll_cancellation(control_rx, run_cancel, graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => {
            state.last_stop_reason = StopReason::Cancelled;
            let turn = state.next_turn();
            record_cancelled_turn_if_needed(agent, event_tx, turn).await?;
            return Ok(None);
        }
        Some(cancel::CancellationKind::Hard) => return Err(CerseiError::Cancelled),
        None => {}
    }
    if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }

    if execution.snapshot().hard_deadline_reached {
        agent.runtime.tool_runtime.terminate_shell_processes().await;
        state.last_stop_reason = StopReason::Deadline;
        return Ok(None);
    }

    let turn = state.next_turn();
    emit_turn_start(agent, event_tx, turn).await;
    tool_hooks::run_turn_start_hooks(
        agent,
        turn,
        current_message_count(agent),
        current_cumulative_cost_usd(agent),
    )
    .await;
    let request_kind = if execution.snapshot().work_cutoff_reached {
        agent.runtime.tool_runtime.terminate_shell_processes().await;
        ModelRequestKind::Finalization
    } else {
        ModelRequestKind::Ordinary
    };
    if request_kind == ModelRequestKind::Ordinary
        && status_tool_available(agent, state.selection)
        && state
            .status_reminder
            .should_attach(status_snapshot_kind(agent))
    {
        state.guidance.push_status_reminder();
        state.status_reminder.reminded = true;
    }
    Ok(Some((turn, request_kind)))
}

async fn record_cancelled_turn_if_needed(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
) -> Result<()> {
    if latest_user_has_no_cancelled_assistant_after(agent) {
        emit_turn_start(agent, event_tx, turn).await;
        let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
        let response = request::cancelled_response(model);
        record_cancelled_model_turn(agent, event_tx, turn, &response).await?;
    }
    Ok(())
}

async fn record_cancelled_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let cumulative =
        record_model_response_as_distinct_turn(agent, event_tx, model, response).await?;
    emit_turn_complete(
        agent,
        event_tx,
        turn,
        &response.stop_reason,
        &response.usage,
    )
    .await;
    tool_hooks::run_turn_complete_hooks(
        agent,
        turn,
        model,
        current_message_count(agent),
        current_cumulative_cost_usd(agent),
        &response.stop_reason,
        &response.usage,
    )
    .await;
    Ok(cumulative)
}

fn latest_user_has_no_cancelled_assistant_after(agent: &Agent) -> bool {
    let messages = agent.conversation.messages.lock();
    let Some(user_index) = messages
        .iter()
        .rposition(|message| message.role() == Role::User)
    else {
        return false;
    };
    !messages[user_index.saturating_add(1)..]
        .iter()
        .any(|message| {
            matches!(
                message,
                cersei_types::Message::Assistant(assistant)
                    if assistant.stop_reason == Some(StopReason::Cancelled)
            )
        })
}

fn current_message_count(agent: &Agent) -> usize {
    agent.conversation.messages.lock().len()
}

fn current_cumulative_cost_usd(agent: &Agent) -> f64 {
    agent
        .conversation
        .cumulative_usage
        .lock()
        .cost_usd
        .unwrap_or(0.0)
}

fn request_input_tokens(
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

fn request_needs_checkpoint(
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

async fn process_active_checkpoint(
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
    promote_to_finalization(execution, request_kind, request_guidance, guidance_names);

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
        record_final_failed_attempt(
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
        record_final_failed_attempt(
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

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "central turn orchestration keeps request setup, streaming, retry, and cancellation together for auditability"
)]
async fn stream_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    turn: u32,
    guidance: &mut GuidanceQueue,
    tool_state: &mut ToolExecutionState,
    selection: &SelectedMode,
    execution: &ExecutionController,
    mut request_kind: ModelRequestKind,
    graceful_cancel: &CancellationToken,
) -> Result<(CompletionResponse, ModelRequestKind)> {
    let mut request_guidance = request::merge_request_guidance(agent, guidance.drain());
    if request_kind == ModelRequestKind::Finalization {
        request_guidance
            .retain(|guidance| !matches!(guidance, RequestGuidance::AcceptancePacks { .. }));
        request_guidance.push(RequestGuidance::Finalization);
    }
    let mut guidance_names = guidance_trace_names(&request_guidance);

    let (mut request_bundle, mut analysis, mut context_outcome) =
        context_frame::build_analyzed_request(
            agent,
            &request_guidance,
            *selection,
            execution,
            request_kind,
        )?;
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(CerseiError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        return Ok((
            request::cancelled_response(&request_bundle.model),
            request_kind,
        ));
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
            return Ok((
                request::cancelled_response(&request_bundle.model),
                request_kind,
            ));
        };
        if matches!(outcome, crate::HistoryCompressionOutcome::Applied { .. }) {
            (request_bundle, analysis, context_outcome) = context_frame::build_analyzed_request(
                agent,
                &request_guidance,
                *selection,
                execution,
                request_kind,
            )?;
            context_window = agent.provider.context_window(&request_bundle.model);

            let after_checkpoint_tokens = request_input_tokens(&request_bundle, &analysis);
            crate::history_compression::HistoryProcessor::emit_active_measurement(
                agent,
                event_tx,
                "assembled request pressure",
                before_checkpoint_tokens,
                after_checkpoint_tokens,
                execution,
            );
        } else if matches!(outcome, crate::HistoryCompressionOutcome::TimeUnavailable) {
            promote_to_finalization(
                execution,
                &mut request_kind,
                &mut request_guidance,
                &mut guidance_names,
            );
            (request_bundle, analysis, context_outcome) = context_frame::build_analyzed_request(
                agent,
                &request_guidance,
                *selection,
                execution,
                request_kind,
            )?;
            context_window = agent.provider.context_window(&request_bundle.model);
        }
    }
    let input_tokens = request_input_tokens(&request_bundle, &analysis);
    if !fit_request_output_budget(&mut request_bundle, input_tokens, context_window) {
        return Err(CerseiError::Provider(
            "Assembled request exceeds the model context window and has no legal reducing active-run checkpoint"
                .to_string(),
        ));
    }
    clamp_finalization_output(&mut request_bundle, request_kind);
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

    let mut retry_count = 0u32;
    let mut silent_attempt_retried = false;
    let mut overflow_checkpoint_attempted = false;
    loop {
        if execution.snapshot().hard_deadline_reached {
            return Ok((
                request::deadline_response(request::cancelled_response(&request_bundle.model)),
                request_kind,
            ));
        }
        let attempt_error = match request::open_stream(
            agent,
            request_bundle.request.clone(),
            control_rx,
            run_cancel,
            graceful_cancel,
            execution,
            execution.provider_grant(request_kind == ModelRequestKind::Finalization),
        )
        .await
        {
            Ok(stream) => Ok(stream),
            Err(request::ModelAttemptError::Cancelled { graceful: true }) => {
                return Ok((
                    request::cancelled_response(&request_bundle.model),
                    request_kind,
                ));
            }
            Err(request::ModelAttemptError::Cancelled { graceful: false }) => {
                return Err(CerseiError::Cancelled);
            }
            Err(request::ModelAttemptError::Boundary { boundary, response }) => match boundary {
                crate::execution::ExecutionBoundary::WorkCutoff => {
                    promote_to_finalization(
                        execution,
                        &mut request_kind,
                        &mut request_guidance,
                        &mut guidance_names,
                    );
                    rebuild_retry_request(
                        agent,
                        event_tx,
                        tool_state,
                        turn,
                        selection,
                        execution,
                        &mut request_kind,
                        &mut request_guidance,
                        &mut guidance_names,
                        &mut request_bundle,
                        &mut analysis,
                        &mut context_outcome,
                    )
                    .await?;
                    continue;
                }
                crate::execution::ExecutionBoundary::HardDeadline => {
                    agent.runtime.tool_runtime.terminate_shell_processes().await;
                    return Ok((
                        response.unwrap_or_else(|| {
                            request::deadline_response(request::cancelled_response(
                                &request_bundle.model,
                            ))
                        }),
                        request_kind,
                    ));
                }
            },
            Err(request::ModelAttemptError::EventDelivery(error)) => return Err(error),
            Err(request::ModelAttemptError::Failed { error, .. }) => Err(error),
        };

        let (rx, accumulator) = match attempt_error {
            Ok(stream) => stream,
            Err(error) => {
                if error.is_context_limit() && !overflow_checkpoint_attempted {
                    overflow_checkpoint_attempted = true;
                    let Some(rebuilt_request) = checkpoint_and_rebuild_after_overflow(
                        agent,
                        event_tx,
                        run_cancel,
                        graceful_cancel,
                        turn,
                        tool_state,
                        selection,
                        execution,
                        &mut request_kind,
                        &mut request_guidance,
                        &mut guidance_names,
                        request_input_tokens(&request_bundle, &analysis),
                        &request_bundle.model,
                        &error,
                    )
                    .await?
                    else {
                        return Ok((
                            request::cancelled_response(&request_bundle.model),
                            request_kind,
                        ));
                    };
                    request_bundle = rebuilt_request;
                    continue;
                }
                let retry_plan = retry_plan(&error, false, retry_count, silent_attempt_retried);
                if let Some(reason) = retry_plan
                    .and_then(|plan| retry_refusal_reason(execution, request_kind, &error, plan))
                {
                    emit_status(agent, event_tx, &reason).await;
                    let failed_response =
                        request::provider_error_response(&request_bundle.model, &error);
                    if request_kind == ModelRequestKind::Finalization {
                        record_final_failed_attempt(
                            agent,
                            event_tx,
                            turn,
                            &failed_response,
                            selection.session_mode(),
                        )
                        .await?;
                        return Err(error);
                    }
                    let _ = persist_retry_failed_attempt(agent, &failed_response).await?;
                    enter_finalization(
                        &mut request_kind,
                        &mut request_guidance,
                        &mut guidance_names,
                        Some(reason),
                    );
                    rebuild_retry_request(
                        agent,
                        event_tx,
                        tool_state,
                        turn,
                        selection,
                        execution,
                        &mut request_kind,
                        &mut request_guidance,
                        &mut guidance_names,
                        &mut request_bundle,
                        &mut analysis,
                        &mut context_outcome,
                    )
                    .await?;
                    continue;
                }

                let retry_request = match handle_failed_provider_attempt(
                    agent,
                    event_tx,
                    control_rx,
                    run_cancel,
                    graceful_cancel,
                    turn,
                    selection.session_mode(),
                    &request_bundle.model,
                    &mut retry_count,
                    &mut silent_attempt_retried,
                    retry_plan,
                    error,
                )
                .await
                {
                    Ok(retry_request) => retry_request,
                    Err(CerseiError::Cancelled)
                        if graceful_cancel.is_cancelled()
                            && !cancel::hard_cancelled(agent, run_cancel) =>
                    {
                        return Ok((
                            request::cancelled_response(&request_bundle.model),
                            request_kind,
                        ));
                    }
                    Err(error) => return Err(error),
                };
                if matches!(retry_request, RetryRequest::Rebuild) {
                    rebuild_retry_request(
                        agent,
                        event_tx,
                        tool_state,
                        turn,
                        selection,
                        execution,
                        &mut request_kind,
                        &mut request_guidance,
                        &mut guidance_names,
                        &mut request_bundle,
                        &mut analysis,
                        &mut context_outcome,
                    )
                    .await?;
                }
                continue;
            }
        };
        let attempt_error = match request::collect_stream_response(
            agent,
            rx,
            accumulator,
            request::StreamRequestContext {
                grant: execution.provider_grant(request_kind == ModelRequestKind::Finalization),
                event_tx,
                control_rx: &mut *control_rx,
                turn,
                run_cancel,
                graceful_cancel,
                model: &request_bundle.model,
            },
        )
        .await
        {
            Ok(response) => {
                tool_hooks::run_after_model_response_hooks(
                    agent,
                    turn,
                    &request_bundle.model,
                    request_bundle.message_count,
                    current_cumulative_cost_usd(agent),
                    &response.stop_reason,
                    &response.usage,
                )
                .await;
                return Ok((response, request_kind));
            }
            Err(request::ModelAttemptError::Cancelled { graceful: true }) => {
                return Ok((
                    request::cancelled_response(&request_bundle.model),
                    request_kind,
                ));
            }
            Err(request::ModelAttemptError::Cancelled { graceful: false }) => {
                return Err(CerseiError::Cancelled);
            }
            Err(request::ModelAttemptError::Boundary { boundary, response }) => match boundary {
                crate::execution::ExecutionBoundary::WorkCutoff => {
                    return Ok((
                        response.unwrap_or_else(|| {
                            request::cutoff_response(request::cancelled_response(
                                &request_bundle.model,
                            ))
                        }),
                        request_kind,
                    ));
                }
                crate::execution::ExecutionBoundary::HardDeadline => {
                    agent.runtime.tool_runtime.terminate_shell_processes().await;
                    return Ok((
                        response.unwrap_or_else(|| {
                            request::deadline_response(request::cancelled_response(
                                &request_bundle.model,
                            ))
                        }),
                        request_kind,
                    ));
                }
            },
            Err(request::ModelAttemptError::EventDelivery(error)) => return Err(error),
            Err(request::ModelAttemptError::Failed {
                error,
                semantic_output,
            }) => (error, semantic_output),
        };

        let (attempt_error, semantic_output) = attempt_error;

        if !semantic_output && attempt_error.is_context_limit() && !overflow_checkpoint_attempted {
            overflow_checkpoint_attempted = true;
            let Some(rebuilt_request) = checkpoint_and_rebuild_after_overflow(
                agent,
                event_tx,
                run_cancel,
                graceful_cancel,
                turn,
                tool_state,
                selection,
                execution,
                &mut request_kind,
                &mut request_guidance,
                &mut guidance_names,
                request_input_tokens(&request_bundle, &analysis),
                &request_bundle.model,
                &attempt_error,
            )
            .await?
            else {
                return Ok((
                    request::cancelled_response(&request_bundle.model),
                    request_kind,
                ));
            };
            request_bundle = rebuilt_request;
            continue;
        }

        let retry_plan = retry_plan(
            &attempt_error,
            semantic_output,
            retry_count,
            silent_attempt_retried,
        );
        if let Some(reason) = retry_plan
            .and_then(|plan| retry_refusal_reason(execution, request_kind, &attempt_error, plan))
        {
            emit_status(agent, event_tx, &reason).await;
            let failed_response =
                request::provider_error_response(&request_bundle.model, &attempt_error);
            if request_kind == ModelRequestKind::Finalization {
                record_final_failed_attempt(
                    agent,
                    event_tx,
                    turn,
                    &failed_response,
                    selection.session_mode(),
                )
                .await?;
                return Err(attempt_error);
            }
            let _ = persist_retry_failed_attempt(agent, &failed_response).await?;
            enter_finalization(
                &mut request_kind,
                &mut request_guidance,
                &mut guidance_names,
                Some(reason),
            );
            rebuild_retry_request(
                agent,
                event_tx,
                tool_state,
                turn,
                selection,
                execution,
                &mut request_kind,
                &mut request_guidance,
                &mut guidance_names,
                &mut request_bundle,
                &mut analysis,
                &mut context_outcome,
            )
            .await?;
            continue;
        }

        let retry_request = match handle_failed_provider_attempt(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            turn,
            selection.session_mode(),
            &request_bundle.model,
            &mut retry_count,
            &mut silent_attempt_retried,
            retry_plan,
            attempt_error,
        )
        .await
        {
            Ok(retry_request) => retry_request,
            Err(CerseiError::Cancelled)
                if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
            {
                return Ok((
                    request::cancelled_response(&request_bundle.model),
                    request_kind,
                ));
            }
            Err(error) => return Err(error),
        };
        if matches!(retry_request, RetryRequest::Rebuild) {
            rebuild_retry_request(
                agent,
                event_tx,
                tool_state,
                turn,
                selection,
                execution,
                &mut request_kind,
                &mut request_guidance,
                &mut guidance_names,
                &mut request_bundle,
                &mut analysis,
                &mut context_outcome,
            )
            .await?;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry rebuild refreshes execution state and request accounting together"
)]
async fn rebuild_retry_request(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_state: &mut ToolExecutionState,
    turn: u32,
    selection: &SelectedMode,
    execution: &ExecutionController,
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &mut ContextAnalysis,
    context_outcome: &mut super::context::ContextFrameOutcome,
) -> Result<()> {
    promote_to_finalization(execution, request_kind, request_guidance, guidance_names);
    let (mut rebuilt, rebuilt_analysis, mut rebuilt_outcome) =
        context_frame::build_analyzed_request(
            agent,
            request_guidance,
            *selection,
            execution,
            *request_kind,
        )?;
    let context_window = agent.provider.context_window(&rebuilt.model);
    let input_tokens = request_input_tokens(&rebuilt, &rebuilt_analysis);
    if !fit_request_output_budget(&mut rebuilt, input_tokens, context_window) {
        return Err(CerseiError::Provider(
            "Retry request exceeds the model context window".to_string(),
        ));
    }
    clamp_finalization_output(&mut rebuilt, *request_kind);
    activate_request_frame(
        agent,
        event_tx,
        tool_state,
        turn,
        &rebuilt,
        &rebuilt_analysis,
        &mut rebuilt_outcome,
        guidance_names.clone(),
    )
    .await;
    *request_bundle = rebuilt;
    *analysis = rebuilt_analysis;
    *context_outcome = rebuilt_outcome;
    Ok(())
}

#[derive(Clone, Copy)]
enum RetryRequest {
    Unchanged,
    Rebuild,
}

#[derive(Clone, Copy)]
struct RetryPlan {
    request: RetryRequest,
    attempt: u32,
    max_retries: u32,
}

fn retry_plan(
    error: &CerseiError,
    semantic_output: bool,
    retry_count: u32,
    silent_attempt_retried: bool,
) -> Option<RetryPlan> {
    if semantic_output || !error.is_retryable() {
        return None;
    }
    if matches!(error, CerseiError::ProviderStream { .. }) {
        return (!silent_attempt_retried).then_some(RetryPlan {
            request: RetryRequest::Unchanged,
            attempt: 1,
            max_retries: request::SILENT_ATTEMPT_MAX_RETRIES,
        });
    }
    request::can_retry_assistant(retry_count).then_some(RetryPlan {
        request: RetryRequest::Rebuild,
        attempt: retry_count.saturating_add(1),
        max_retries: request::ASSISTANT_RETRY_MAX_RETRIES,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry handling needs explicit cancellation, event, turn, and attempt state"
)]
async fn handle_failed_provider_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    session_mode: SessionMode,
    model: &str,
    retry_count: &mut u32,
    silent_attempt_retried: &mut bool,
    retry_plan: Option<RetryPlan>,
    error: CerseiError,
) -> Result<RetryRequest> {
    let failed_response = request::provider_error_response(model, &error);
    if error.is_context_limit() {
        record_final_failed_attempt(agent, event_tx, turn, &failed_response, session_mode).await?;
        return Err(error);
    }
    if let Some(retry_plan) = retry_plan {
        match retry_plan.request {
            RetryRequest::Unchanged => *silent_attempt_retried = true,
            RetryRequest::Rebuild => *retry_count = retry_plan.attempt,
        }
        let removed_from_active_context =
            persist_retry_failed_attempt(agent, &failed_response).await?;
        match request::wait_before_assistant_retry(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            retry_plan.attempt,
            retry_plan.max_retries,
            &error,
            removed_from_active_context,
        )
        .await
        {
            Ok(()) => return Ok(retry_plan.request),
            Err(request::ModelAttemptError::Cancelled { .. }) => {
                return Err(CerseiError::Cancelled);
            }
            Err(request::ModelAttemptError::Boundary { .. }) => {
                unreachable!("retry waits do not carry execution grants")
            }
            Err(
                request::ModelAttemptError::EventDelivery(error)
                | request::ModelAttemptError::Failed { error, .. },
            ) => return Err(error),
        }
    }

    record_final_failed_attempt(agent, event_tx, turn, &failed_response, session_mode).await?;
    Err(error)
}

async fn persist_retry_failed_attempt(
    agent: &Agent,
    response: &CompletionResponse,
) -> Result<bool> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(false);
    };
    let active_leaf = memory.active_leaf_target(session_id).await?;
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(response.message.clone())],
        )
        .await
        .map_err(CerseiError::from)?;
    memory
        .set_active_leaf_target(session_id, active_leaf)
        .await?;
    Ok(true)
}

async fn record_final_failed_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
    session_mode: SessionMode,
) -> Result<()> {
    record_completed_model_turn(agent, event_tx, turn, response, session_mode).await?;
    Ok(())
}

fn guidance_trace_names(request_guidance: &[RequestGuidance]) -> Vec<String> {
    let mut names = request_guidance
        .iter()
        .map(RequestGuidance::trace_name)
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    for guidance in request_guidance {
        if let RequestGuidance::AcceptancePacks { identifiers, .. } = guidance {
            names.extend(
                identifiers
                    .iter()
                    .map(|identifier| format!("acceptance_pack:{identifier}")),
            );
        }
    }
    names
}

fn acceptance_pack_ids(guidance_names: &[String]) -> Vec<String> {
    guidance_names
        .iter()
        .filter_map(|name| name.strip_prefix("acceptance_pack:"))
        .map(ToString::to_string)
        .collect()
}

async fn record_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
    session_mode: SessionMode,
) -> Result<Usage> {
    if response.stop_reason == StopReason::Cancelled {
        return record_cancelled_model_turn(agent, event_tx, turn, response).await;
    }

    record_completed_model_turn(agent, event_tx, turn, response, session_mode).await
}

async fn record_completed_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
    session_mode: SessionMode,
) -> Result<Usage> {
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let cumulative = if session_mode == SessionMode::Plan {
        // Plan submissions and intermediate answers should remain visible as separate
        // assistant turns in the transcript.
        record_model_response_as_distinct_turn(agent, event_tx, model, response).await?
    } else {
        record_model_response(agent, event_tx, model, response).await?
    };
    emit_turn_complete(
        agent,
        event_tx,
        turn,
        &response.stop_reason,
        &response.usage,
    )
    .await;
    tool_hooks::run_turn_complete_hooks(
        agent,
        turn,
        model,
        current_message_count(agent),
        current_cumulative_cost_usd(agent),
        &response.stop_reason,
        &response.usage,
    )
    .await;
    Ok(cumulative)
}

fn should_mark_response_deadline(
    response: &CompletionResponse,
    snapshot: &crate::ExecutionSnapshot,
) -> bool {
    snapshot.hard_deadline_reached && response.stop_reason != StopReason::Cancelled
}

fn retry_refusal_reason(
    execution: &ExecutionController,
    request_kind: ModelRequestKind,
    error: &CerseiError,
    retry_plan: RetryPlan,
) -> Option<String> {
    let delay = request::assistant_retry_wait_duration(error, retry_plan.attempt);
    (!execution.retry_fits(request_kind == ModelRequestKind::Finalization, delay)).then(|| {
        format!(
            "Skipped provider retry {}: its {}ms delay plus the minimum attempt allowance would cross the {} boundary.",
            retry_plan.attempt,
            delay.as_millis(),
            if request_kind == ModelRequestKind::Finalization {
                "hard deadline"
            } else {
                "finalization reserve"
            }
        )
    })
}

fn enter_finalization(
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
    reason: Option<String>,
) {
    *request_kind = ModelRequestKind::Finalization;
    request_guidance.retain(|guidance| !matches!(guidance, RequestGuidance::StatusReminder));
    request_guidance.push(RequestGuidance::Finalization);
    if let Some(reason) = reason {
        request_guidance.push(RequestGuidance::Custom(reason));
    }
    *guidance_names = guidance_trace_names(request_guidance);
}

fn promote_to_finalization(
    execution: &ExecutionController,
    request_kind: &mut ModelRequestKind,
    request_guidance: &mut Vec<RequestGuidance>,
    guidance_names: &mut Vec<String>,
) {
    if *request_kind == ModelRequestKind::Ordinary && execution.snapshot().work_cutoff_reached {
        *request_kind = ModelRequestKind::Finalization;
        request_guidance.retain(|guidance| !matches!(guidance, RequestGuidance::StatusReminder));
        request_guidance.push(RequestGuidance::Finalization);
        *guidance_names = guidance_trace_names(request_guidance);
    }
}

async fn record_cutoff_tool_results(agent: &Agent, response: &CompletionResponse) -> Result<()> {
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

#[expect(
    clippy::too_many_arguments,
    reason = "stop handling coordinates the current response and mutable run state"
)]
async fn handle_stop_reason(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut StreamingRunState,
    turn: u32,
    response: &CompletionResponse,
    cumulative: &Usage,
    request_kind: ModelRequestKind,
    execution: &ExecutionController,
) -> Result<TurnAction> {
    state.last_stop_reason = response.stop_reason.clone();

    match response.stop_reason {
        StopReason::EndTurn => {
            let action = match StopPolicy::handle_end_turn() {
                StopDecision::Continue => TurnAction::ContinueImmediately,
                StopDecision::Break => TurnAction::Break,
            };
            Ok(action)
        }
        StopReason::ToolUse => {
            state.stop_policy.reset_max_tokens();
            if request_kind == ModelRequestKind::Ordinary
                && execution.snapshot().work_cutoff_reached
            {
                record_cutoff_tool_results(agent, response).await?;
                return Ok(TurnAction::ContinueImmediately);
            }
            let first_new_tool_call = state.tool_calls.len();
            tool_pipeline::execute_tool_calls(
                agent,
                &mut state.tool_state,
                &response.message,
                event_tx,
                &mut state.tool_calls,
                tool_pipeline::ToolExecutionRunContext {
                    turn,
                    cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
                    mode_selection: state.selection,

                    request_kind,
                    execution,
                },
                &mut state.guidance,
            )
            .await?;
            let new_tool_calls = &state.tool_calls[first_new_tool_call..];
            let successful_status_update = new_tool_calls
                .iter()
                .any(|call| call.name == cersei_tools::tool_names::UPDATE_STATUS && !call.is_error);
            let successful_substantive_tool = new_tool_calls
                .iter()
                .any(|call| !call.is_error && is_substantive_tool_name(&call.name));
            state
                .status_reminder
                .record_tool_batch(successful_status_update, successful_substantive_tool);
            if request_kind == ModelRequestKind::Finalization {
                return Ok(TurnAction::Break);
            }
            if StopPolicy::handle_after_tool_use(
                state.selection.session_mode(),
                &state.tool_calls,
                state.tool_state.plan_terminal_tool_seen,
            ) == StopDecision::Break
            {
                return Ok(TurnAction::Break);
            }
            if state.stop_policy.detect_doom_loop(&state.tool_calls) {
                state.guidance.push_doom_loop();
                emit_status(agent, event_tx, "Repeated failing tool pattern detected").await;
            }
            Ok(TurnAction::ContinueImmediately)
        }
        StopReason::MaxTokens => {
            if request_kind == ModelRequestKind::Finalization {
                return Ok(TurnAction::Break);
            }
            if state.stop_policy.handle_max_tokens(&mut state.guidance) == StopDecision::Break {
                return Ok(handle_terminal_stop());
            }
            Ok(TurnAction::ContinueImmediately)
        }
        StopReason::StopSequence | StopReason::ContentFilter | StopReason::Error => {
            Ok(handle_terminal_stop())
        }
        StopReason::Cancelled | StopReason::Deadline => Ok(TurnAction::Break),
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
