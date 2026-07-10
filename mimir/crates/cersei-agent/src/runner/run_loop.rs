use cersei_memory::{
    PromptCommandStatus, RunLifecycleStatus, SessionAppendItem, SessionAppendOutcome,
    SessionAppendParent, SessionPromptCommand, SessionRunLifecycle,
};
use cersei_provider::CompletionResponse;
use cersei_types::{CerseiError, Result, Role, StopReason, Usage};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, AgentOutput, RunInput, SessionMode, ToolCallRecord,
    context_analyzer::ContextAnalysis,
    contract::RequestGuidance,
    events::{AgentControl, RunEvent, SessionEvent},
    turn_mode::{
        BuildSubmode, ModeSelection, ModeSelectionOrigin, TurnMode,
        default_selection_for_session_mode,
    },
};
use cersei_types::{PromptIntent, TaskIntent};

use super::{
    cancel::{self, ActiveRunGuard},
    compaction,
    context::ContextFrameOutcome,
    context_events::{
        emit_agent_event, emit_context_snapshot, emit_model_request_start,
        emit_model_response_start, emit_status, emit_turn_complete, emit_turn_start,
        record_model_response, record_model_response_as_distinct_turn,
    },
    context_frame,
    guidance::GuidanceQueue,
    history,
    output::build_output,
    reference_context, request, runtime_awareness,
    stop::{StopDecision, StopPolicy},
    tool_hooks, tool_pipeline,
    tool_state::ToolExecutionState,
};

/// Run the agent without streaming (blocking until complete).
pub async fn run_agent(agent: &Agent, input: RunInput) -> Result<AgentOutput> {
    let (event_tx, _event_rx) = mpsc::channel(512);
    let (_control_tx, control_rx) = mpsc::channel(64);
    let (_steering_tx, steering_rx) = mpsc::unbounded_channel();
    let graceful_cancel = CancellationToken::new();

    let result = run_agent_streaming(
        agent,
        input,
        event_tx,
        control_rx,
        steering_rx,
        graceful_cancel,
    )
    .await;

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
    mut steering_rx: mpsc::UnboundedReceiver<String>,
    graceful_cancel: CancellationToken,
) -> Result<AgentOutput> {
    let run_cancel = cancel::install_active_run_cancel(agent)?;
    let tool_cancel = cancel::combined_cancellation(
        agent.runtime.cancel_token.clone(),
        run_cancel.clone(),
        graceful_cancel.clone(),
    );
    let _active_run = ActiveRunGuard::new(agent);
    let requested_mode = agent.mode();
    let input = load_context_for_run(agent, &event_tx, input).await?;
    let lifecycle = RunLifecycleScope::start(agent, &input).await?;
    let result = async {
        if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
            return Err(CerseiError::Cancelled);
        }

        if graceful_cancel.is_cancelled() {
            return complete_cancelled_before_turn(agent, &event_tx, &input).await;
        }

        let selection = tokio::select! {
            result = select_mode_for_run(agent, &event_tx, &input, requested_mode) => result?,
            () = graceful_cancel.cancelled() => {
                return complete_cancelled_before_turn(agent, &event_tx, &input).await;
            }
            () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
            () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
        };
        let mut state = StreamingRunState::new(agent, &input, tool_cancel, selection);

        loop {
            apply_pending_steering(agent, &event_tx, &mut steering_rx).await?;
            let Some(turn) = prepare_next_turn(
                agent,
                &event_tx,
                &mut control_rx,
                &run_cancel,
                &graceful_cancel,
                &mut state,
            )
            .await?
            else {
                break;
            };

            let runtime_context = runtime_context(agent, turn);

            let response = stream_model_turn(
                agent,
                &event_tx,
                &mut control_rx,
                &run_cancel,
                turn,
                &mut state.guidance,
                &mut state.tool_state,
                &state.selection,
                runtime_context,
                &graceful_cancel,
            )
            .await?;
            let cumulative = record_model_turn(agent, &event_tx, turn, &response).await?;
            match handle_stop_reason(agent, &event_tx, &mut state, turn, &response, &cumulative)
                .await?
            {
                TurnAction::ContinueImmediately | TurnAction::ContinueAfterCompact => {}
                TurnAction::Break => {
                    if apply_pending_steering(agent, &event_tx, &mut steering_rx).await? {
                        continue;
                    }
                    break;
                }
            }
        }

        history::emit_session_saved(agent, &event_tx).await?;
        Ok(build_output(
            agent,
            state.last_stop_reason,
            state.turn,
            state.tool_calls,
        ))
    }
    .await;
    lifecycle.finish(agent, &result).await?;
    result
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
        vec![cersei_types::Message::user(messages.join("\n\n"))],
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
    async fn start(agent: &Agent, input: &RunInput) -> Result<Self> {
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

    async fn finish(&self, agent: &Agent, result: &Result<AgentOutput>) -> Result<()> {
        let status = run_lifecycle_status(result);
        let mut prompt = self.prompt.clone();
        prompt.status = prompt_command_terminal_status(result);
        append_session_entries(
            agent,
            vec![
                SessionAppendItem::RunLifecycle(run_lifecycle_record(
                    self.run_id.clone(),
                    status,
                    self.prompt_command_id.clone(),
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
) -> SessionRunLifecycle {
    let timestamp = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    SessionRunLifecycle {
        run_id,
        status,
        prompt_command_id: Some(prompt_command_id),
        started_at: (status == RunLifecycleStatus::Started).then(|| timestamp.clone()),
        cancelled_at: (status == RunLifecycleStatus::Cancelled).then(|| timestamp.clone()),
        completed_at: matches!(
            status,
            RunLifecycleStatus::Completed | RunLifecycleStatus::Errored
        )
        .then_some(timestamp),
    }
}

fn run_lifecycle_status(result: &Result<AgentOutput>) -> RunLifecycleStatus {
    match result {
        Ok(output) if output.stop_reason == StopReason::Cancelled => RunLifecycleStatus::Cancelled,
        Ok(output) if output.stop_reason == StopReason::MaxTurns => RunLifecycleStatus::Errored,
        Ok(_) => RunLifecycleStatus::Completed,
        Err(CerseiError::Cancelled) => RunLifecycleStatus::Cancelled,
        Err(_) => RunLifecycleStatus::Errored,
    }
}

fn prompt_command_terminal_status(result: &Result<AgentOutput>) -> PromptCommandStatus {
    match result {
        Ok(output) if output.stop_reason == StopReason::Cancelled => PromptCommandStatus::Cancelled,
        Ok(output) if output.stop_reason == StopReason::MaxTurns => PromptCommandStatus::Errored,
        Ok(_) => PromptCommandStatus::Completed,
        Err(CerseiError::Cancelled) => PromptCommandStatus::Cancelled,
        Err(_) => PromptCommandStatus::Errored,
    }
}

async fn complete_cancelled_before_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
) -> Result<AgentOutput> {
    configure_plan_artifact_for_run(agent, input);
    record_cancelled_turn_if_needed(agent, event_tx, 1).await?;
    history::emit_session_saved(agent, event_tx).await?;
    let response =
        request::cancelled_response(agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"));
    Ok(AgentOutput {
        message: response.message,
        usage: response.usage,
        stop_reason: StopReason::Cancelled,
        turns: 1,
        tool_calls: Vec::new(),
    })
}

struct StreamingRunState {
    guidance: GuidanceQueue,
    tool_state: ToolExecutionState,
    stop_policy: StopPolicy,
    tool_calls: Vec<ToolCallRecord>,
    last_stop_reason: StopReason,
    turn: u32,
    selection: ModeSelection,
}

impl StreamingRunState {
    fn new(
        agent: &Agent,
        input: &RunInput,
        tool_cancel: CancellationToken,
        selection: ModeSelection,
    ) -> Self {
        configure_plan_artifact_for_run(agent, input);
        let mut guidance = GuidanceQueue::new();
        guidance.push_plan_intent(input);

        Self {
            guidance,
            tool_state: ToolExecutionState::new(agent, tool_cancel),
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

    fn reached_hard_turn_limit(&self, agent: &Agent) -> bool {
        agent
            .model
            .turn_limit
            .is_some_and(|limit| self.turn >= limit.hard_limit())
    }
}

fn runtime_context(agent: &Agent, turn: u32) -> runtime_awareness::RuntimePromptContext {
    runtime_awareness::RuntimePromptContext::new(turn, agent.model.turn_limit)
}

fn configure_plan_artifact_for_run(agent: &Agent, input: &RunInput) {
    let session_id = agent.session_id();
    match input.task_intent() {
        TaskIntent::PlanRefine { artifact } | TaskIntent::PlanImplement { artifact, .. } => {
            agent.runtime.tool_runtime.set_plan_file(
                session_id,
                cersei_tools::PlanFileArtifact::new(
                    artifact.path.clone(),
                    Some(artifact.display_name.clone()),
                ),
            );
        }
        TaskIntent::AutoRoute | TaskIntent::Mode { .. } | TaskIntent::PlanDraft => {
            agent.runtime.tool_runtime.clear_plan_file(session_id);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnAction {
    ContinueImmediately,
    ContinueAfterCompact,
    Break,
}

async fn select_mode_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    requested_mode: SessionMode,
) -> Result<ModeSelection> {
    if let Some((selection, origin)) = request_local_mode_selection(agent, input, requested_mode) {
        let (selection, origin) =
            resolve_mode_candidates(agent, event_tx, input, selection, origin).await;
        activate_mode_selection(agent, event_tx, selection.clone(), origin).await?;
        return Ok(selection);
    }

    if requested_mode == SessionMode::Build
        && let Some(selection) = route_fresh_build_request(agent, event_tx, input).await?
    {
        return Ok(selection);
    }

    let selection = if requested_mode == SessionMode::Build {
        ModeSelection::single(TurnMode::Build(BuildSubmode::Code))
    } else {
        default_selection_for_session_mode(requested_mode)
    };
    activate_mode_selection(
        agent,
        event_tx,
        selection.clone(),
        ModeSelectionOrigin::Default,
    )
    .await?;
    Ok(selection)
}

async fn route_fresh_build_request(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
) -> Result<Option<ModeSelection>> {
    let Some(router) = &agent.router else {
        return Ok(None);
    };
    let messages = router_history_messages(agent, input);
    let (selection, origin) = match router
        .classify(input, &messages, agent.build_brainstorm_enabled())
        .await
    {
        Ok(selection) => (selection, ModeSelectionOrigin::Router),
        Err(error) => {
            emit_status(
                agent,
                event_tx,
                &format!("Mode router failed; using default mode selection: {error}"),
            )
            .await;
            (
                ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
                ModeSelectionOrigin::Default,
            )
        }
    };
    activate_mode_selection(agent, event_tx, selection.clone(), origin).await?;
    Ok(Some(selection))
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
    agent: &Agent,
    input: &RunInput,
    requested_mode: SessionMode,
) -> Option<(ModeSelection, ModeSelectionOrigin)> {
    match input.task_intent() {
        TaskIntent::PlanDraft | TaskIntent::PlanRefine { .. } => Some((
            default_selection_for_session_mode(SessionMode::Plan),
            ModeSelectionOrigin::Requested,
        )),
        TaskIntent::PlanImplement { .. } => Some((
            ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
            ModeSelectionOrigin::Requested,
        )),
        TaskIntent::Mode { selection } => Some((selection.clone(), ModeSelectionOrigin::Requested)),
        TaskIntent::AutoRoute if requested_mode == SessionMode::Plan => Some((
            default_selection_for_session_mode(SessionMode::Plan),
            ModeSelectionOrigin::Requested,
        )),
        TaskIntent::AutoRoute => match input.prompt_intent() {
            PromptIntent::Fresh | PromptIntent::RealtimeFollowUp => None,
            PromptIntent::Ask => Some((
                ModeSelection::single(TurnMode::Build(BuildSubmode::AdvancedChat)),
                ModeSelectionOrigin::Requested,
            )),
            PromptIntent::Continue => Some(continued_mode_selection(agent, requested_mode)),
        },
    }
}

async fn resolve_mode_candidates(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: &RunInput,
    candidates: ModeSelection,
    origin: ModeSelectionOrigin,
) -> (ModeSelection, ModeSelectionOrigin) {
    if candidates.single_mode().is_some() {
        return (candidates, origin);
    }

    if matches!(
        input.prompt_intent(),
        PromptIntent::Fresh | PromptIntent::RealtimeFollowUp
    ) && candidates.session_mode() == SessionMode::Build
        && let Some(router) = &agent.router
    {
        let messages = router_history_messages(agent, input);
        match router
            .classify(input, &messages, agent.build_brainstorm_enabled())
            .await
        {
            Ok(selection)
                if selection
                    .single_mode()
                    .is_some_and(|mode| candidates.contains(mode)) =>
            {
                return (selection, ModeSelectionOrigin::Router);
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

    (
        ModeSelection::single(candidate_fallback(&candidates, input.prompt_intent())),
        ModeSelectionOrigin::Default,
    )
}

fn candidate_fallback(candidates: &ModeSelection, prompt_intent: PromptIntent) -> TurnMode {
    let preferred = match prompt_intent {
        PromptIntent::Ask => [
            TurnMode::Build(BuildSubmode::AdvancedChat),
            TurnMode::Build(BuildSubmode::Chat),
            TurnMode::Build(BuildSubmode::RunVerify),
            TurnMode::Build(BuildSubmode::Code),
        ],
        PromptIntent::Fresh | PromptIntent::Continue | PromptIntent::RealtimeFollowUp => [
            TurnMode::Build(BuildSubmode::Code),
            TurnMode::Build(BuildSubmode::RunVerify),
            TurnMode::Build(BuildSubmode::AdvancedChat),
            TurnMode::Build(BuildSubmode::Chat),
        ],
    };
    preferred
        .into_iter()
        .find(|mode| candidates.contains(*mode))
        .unwrap_or(candidates.modes()[0])
}

fn continued_mode_selection(
    agent: &Agent,
    requested_mode: SessionMode,
) -> (ModeSelection, ModeSelectionOrigin) {
    if let Some(selection) = agent
        .mode_selection()
        .filter(|selection| selection.compatible_with_session_mode(requested_mode))
    {
        (selection, ModeSelectionOrigin::Persisted)
    } else {
        (
            default_selection_for_session_mode(requested_mode),
            ModeSelectionOrigin::Default,
        )
    }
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

async fn activate_mode_selection(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    selection: ModeSelection,
    origin: ModeSelectionOrigin,
) -> Result<()> {
    agent.remember_mode_selection(selection.clone());
    agent.set_mode(selection.session_mode());
    persist_mode_selection(agent, selection.clone()).await?;
    emit_mode_selected_event(agent, event_tx, &selection, origin).await;
    Ok(())
}

async fn emit_mode_selected_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    selection: &ModeSelection,
    origin: ModeSelectionOrigin,
) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Turn(crate::events::TurnEvent::ModeSelected {
            mode_selection: selection.clone(),
            origin,
        }),
    )
    .await;
}

async fn persist_mode_selection(agent: &Agent, selection: ModeSelection) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::ModeSelection(selection)],
        )
        .await
        .map_err(CerseiError::from)?;
    Ok(())
}

async fn load_context_for_run(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    input: RunInput,
) -> Result<RunInput> {
    history::load_session_history(agent, event_tx).await?;
    let input = effective_input_for_run(agent, input);
    let user_message = reference_context::user_message_for_input(agent, &input)?;
    history::append_messages_and_pending_file_contexts(agent, vec![user_message]).await?;
    Ok(input)
}

async fn prepare_next_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    state: &mut StreamingRunState,
) -> Result<Option<u32>> {
    if state.reached_hard_turn_limit(agent) {
        state.last_stop_reason = StopReason::MaxTurns;
        return Ok(None);
    }

    let turn = state.next_turn();
    match cancel::poll_cancellation(control_rx, run_cancel, graceful_cancel) {
        Some(cancel::CancellationKind::Graceful) => {
            state.last_stop_reason = StopReason::Cancelled;
            record_cancelled_turn_if_needed(agent, event_tx, turn).await?;
            return Ok(None);
        }
        Some(cancel::CancellationKind::Hard) => return Err(CerseiError::Cancelled),
        None => {}
    }
    if agent.runtime.cancel_token.is_cancelled() || run_cancel.is_cancelled() {
        return Err(CerseiError::Cancelled);
    }

    emit_turn_start(agent, event_tx, turn).await;
    tool_hooks::run_turn_start_hooks(
        agent,
        turn,
        current_message_count(agent),
        current_cumulative_cost_usd(agent),
    )
    .await;
    Ok(Some(turn))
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
    selection: &ModeSelection,
    runtime_context: runtime_awareness::RuntimePromptContext,

    graceful_cancel: &CancellationToken,
) -> Result<CompletionResponse> {
    let request_guidance = request::merge_request_guidance(agent, guidance.drain());
    let guidance_names = guidance_trace_names(&request_guidance);

    let request_plan_guidance = plan_guidance(&request_guidance);
    let (mut request_bundle, mut analysis, mut context_outcome) =
        context_frame::build_analyzed_request(
            agent,
            &request_guidance,
            selection,
            Some(runtime_context),
        )?;
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(CerseiError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        return Ok(request::cancelled_response(&request_bundle.model));
    }
    if let Some(pending_compaction) = tokio::select! {
        result = compaction::preflight_compact_if_needed(
            agent,
            event_tx,
            turn,
            compaction::ContextCompactionRequest::new(
                &request_bundle.model,
                &analysis,
                request_bundle.message_count,

                request_plan_guidance,
            ),
        ) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, run_cancel) {
                return Err(CerseiError::Cancelled);
            }
            return Ok(request::cancelled_response(&request_bundle.model));
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    } {
        if cancel::hard_cancelled(agent, run_cancel) {
            compaction::abort_pending_compaction(agent, pending_compaction);
            return Err(CerseiError::Cancelled);
        }
        if graceful_cancel.is_cancelled() {
            compaction::abort_pending_compaction(agent, pending_compaction);
            return Ok(request::cancelled_response(&request_bundle.model));
        }
        (request_bundle, analysis, context_outcome) = context_frame::build_analyzed_request(
            agent,
            &request_guidance,
            selection,
            Some(runtime_context),
        )?;
        let completed = compaction::complete_preflight_compaction(
            agent,
            event_tx,
            pending_compaction,
            &analysis,
            run_cancel,
            graceful_cancel,
        )
        .await;
        let completed = match completed {
            Ok(completed) => completed,
            Err(CerseiError::Cancelled)
                if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
            {
                return Ok(request::cancelled_response(&request_bundle.model));
            }
            Err(error) => return Err(error),
        };
        if !completed {
            (request_bundle, analysis, context_outcome) = context_frame::build_analyzed_request(
                agent,
                &request_guidance,
                selection,
                Some(runtime_context),
            )?;
        }
    }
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

    let mut retry_count = 0u32;
    let mut overflow_recovery_attempted = false;
    loop {
        let attempt_error = match request::open_stream(
            agent,
            request_bundle.request.clone(),
            control_rx,
            run_cancel,
            graceful_cancel,
        )
        .await
        {
            Ok(stream) => Ok(stream),
            Err(request::ModelAttemptError::Cancelled { graceful: true }) => {
                return Ok(request::cancelled_response(&request_bundle.model));
            }
            Err(request::ModelAttemptError::Cancelled { graceful: false }) => {
                return Err(CerseiError::Cancelled);
            }
            Err(request::ModelAttemptError::Failed(error)) => Err(error),
        };

        let (rx, accumulator) = match attempt_error {
            Ok(stream) => stream,
            Err(error) => {
                match handle_failed_provider_attempt(
                    agent,
                    event_tx,
                    control_rx,
                    run_cancel,
                    graceful_cancel,
                    turn,
                    &request_guidance,
                    selection,
                    runtime_context,
                    request_plan_guidance,
                    &mut retry_count,
                    &mut overflow_recovery_attempted,
                    tool_state,
                    &mut request_bundle,
                    &mut analysis,
                    &mut context_outcome,
                    error,
                )
                .await
                {
                    Ok(()) => {}
                    Err(CerseiError::Cancelled)
                        if graceful_cancel.is_cancelled()
                            && !cancel::hard_cancelled(agent, run_cancel) =>
                    {
                        return Ok(request::cancelled_response(&request_bundle.model));
                    }
                    Err(error) => return Err(error),
                }
                continue;
            }
        };
        emit_model_response_start(agent, event_tx, turn, &request_bundle.model).await;

        let attempt_error = match request::collect_stream_response(
            agent,
            rx,
            accumulator,
            request::StreamRequestContext {
                event_tx,
                control_rx: &mut *control_rx,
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
                return Ok(response);
            }
            Err(request::ModelAttemptError::Cancelled { graceful: true }) => {
                return Ok(request::cancelled_response(&request_bundle.model));
            }
            Err(request::ModelAttemptError::Cancelled { graceful: false }) => {
                return Err(CerseiError::Cancelled);
            }
            Err(request::ModelAttemptError::Failed(error)) => error,
        };

        match handle_failed_provider_attempt(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            turn,
            &request_guidance,
            selection,
            runtime_context,
            request_plan_guidance,
            &mut retry_count,
            &mut overflow_recovery_attempted,
            tool_state,
            &mut request_bundle,
            &mut analysis,
            &mut context_outcome,
            attempt_error,
        )
        .await
        {
            Ok(()) => {}
            Err(CerseiError::Cancelled)
                if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
            {
                return Ok(request::cancelled_response(&request_bundle.model));
            }
            Err(error) => return Err(error),
        }
    }
}

enum ProviderAttemptAction {
    Retry,
    Cancelled,
    RecoverOverflow(CerseiError),
}

type RecoveredProviderRequest = (
    request::CompletionRequestBundle,
    ContextAnalysis,
    ContextFrameOutcome,
);

#[expect(
    clippy::too_many_arguments,
    reason = "failed attempt handling owns retry, overflow recovery, and request state updates"
)]
async fn handle_failed_provider_attempt(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    request_guidance: &[RequestGuidance],
    selection: &ModeSelection,
    runtime_context: runtime_awareness::RuntimePromptContext,
    request_plan_guidance: Option<&str>,
    retry_count: &mut u32,
    overflow_recovery_attempted: &mut bool,
    tool_state: &mut ToolExecutionState,
    request_bundle: &mut request::CompletionRequestBundle,
    analysis: &mut ContextAnalysis,
    context_outcome: &mut ContextFrameOutcome,
    error: CerseiError,
) -> Result<()> {
    match handle_provider_attempt_failure(
        agent,
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        turn,
        &request_bundle.model,
        retry_count,
        error,
    )
    .await?
    {
        ProviderAttemptAction::Retry => Ok(()),
        ProviderAttemptAction::Cancelled => Err(CerseiError::Cancelled),
        ProviderAttemptAction::RecoverOverflow(error) => {
            match recover_after_provider_context_overflow(
                agent,
                event_tx,
                run_cancel,
                graceful_cancel,
                turn,
                request_guidance,
                selection,
                runtime_context,
                request_plan_guidance,
                overflow_recovery_attempted,
                request_bundle,
                analysis,
            )
            .await?
            {
                Some((next_request_bundle, next_analysis, next_context_outcome)) => {
                    *request_bundle = next_request_bundle;
                    *analysis = next_analysis;
                    *context_outcome = next_context_outcome;
                    tool_state
                        .context_ledger
                        .replace_with(std::mem::take(&mut context_outcome.ledger));
                    Ok(())
                }
                None if graceful_cancel.is_cancelled()
                    && !cancel::hard_cancelled(agent, run_cancel) =>
                {
                    Err(CerseiError::Cancelled)
                }
                None => {
                    let failed_response =
                        request::provider_error_response(&request_bundle.model, &error);
                    record_final_failed_attempt(agent, event_tx, turn, &failed_response).await?;
                    Err(error)
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "overflow recovery rebuilds the same request state as the provider turn"
)]
async fn recover_after_provider_context_overflow(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    request_guidance: &[RequestGuidance],
    selection: &ModeSelection,
    runtime_context: runtime_awareness::RuntimePromptContext,
    request_plan_guidance: Option<&str>,
    recovery_attempted: &mut bool,
    request_bundle: &request::CompletionRequestBundle,
    analysis: &ContextAnalysis,
) -> Result<Option<RecoveredProviderRequest>> {
    if *recovery_attempted || !agent.runtime.auto_compact {
        return Ok(None);
    }
    *recovery_attempted = true;

    let Some(pending_compaction) = (tokio::select! {
        result = compaction::compact_context_for_request(
            agent,
            event_tx,
            turn,
            None,
            compaction::ContextCompactionRequest::new(
                &request_bundle.model,
                analysis,
                request_bundle.message_count,
                request_plan_guidance,
            ),
        ) => result?,
        () = graceful_cancel.cancelled() => {
            if cancel::hard_cancelled(agent, run_cancel) {
                return Err(CerseiError::Cancelled);
            }
            return Ok(None);
        }
        () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
    }) else {
        return Ok(None);
    };

    if cancel::hard_cancelled(agent, run_cancel) {
        compaction::abort_pending_compaction(agent, pending_compaction);
        return Err(CerseiError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        compaction::abort_pending_compaction(agent, pending_compaction);
        return Ok(None);
    }

    let (next_request_bundle, next_analysis, next_context_outcome) =
        context_frame::build_analyzed_request(
            agent,
            request_guidance,
            selection,
            Some(runtime_context),
        )?;
    let completed = compaction::complete_preflight_compaction(
        agent,
        event_tx,
        pending_compaction,
        &next_analysis,
        run_cancel,
        graceful_cancel,
    )
    .await;
    let completed = match completed {
        Ok(completed) => completed,
        Err(CerseiError::Cancelled)
            if graceful_cancel.is_cancelled() && !cancel::hard_cancelled(agent, run_cancel) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    if !completed {
        return Ok(None);
    }

    Ok(Some((
        next_request_bundle,
        next_analysis,
        next_context_outcome,
    )))
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry handling needs explicit cancellation, event, and turn state"
)]
async fn handle_provider_attempt_failure(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    turn: u32,
    model: &str,
    retry_count: &mut u32,
    error: CerseiError,
) -> Result<ProviderAttemptAction> {
    let failed_response = request::provider_error_response(model, &error);
    if error.is_context_limit() {
        return Ok(ProviderAttemptAction::RecoverOverflow(error));
    }
    if error.is_retryable() && request::can_retry_assistant(*retry_count) {
        *retry_count = retry_count.saturating_add(1);
        let removed_from_active_context =
            persist_retry_failed_attempt(agent, &failed_response).await?;
        match request::wait_before_assistant_retry(
            agent,
            event_tx,
            control_rx,
            run_cancel,
            graceful_cancel,
            *retry_count,
            &error,
            removed_from_active_context,
        )
        .await
        {
            Ok(()) => return Ok(ProviderAttemptAction::Retry),
            Err(request::ModelAttemptError::Cancelled { graceful: true }) => {
                return Ok(ProviderAttemptAction::Cancelled);
            }
            Err(request::ModelAttemptError::Cancelled { graceful: false }) => {
                return Err(CerseiError::Cancelled);
            }
            Err(request::ModelAttemptError::Failed(error)) => return Err(error),
        }
    }

    record_final_failed_attempt(agent, event_tx, turn, &failed_response).await?;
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
) -> Result<()> {
    record_completed_model_turn(agent, event_tx, turn, response).await?;
    Ok(())
}

fn plan_guidance(request_guidance: &[RequestGuidance]) -> Option<&str> {
    request_guidance.iter().find_map(|guidance| match guidance {
        RequestGuidance::PlanIntent(guidance) => Some(guidance.as_str()),
        RequestGuidance::RepeatedToolErrors
        | RequestGuidance::MaxTokenContinuation
        | RequestGuidance::FileContextChanged(_)
        | RequestGuidance::ToolOutcome(_)
        | RequestGuidance::Custom(_) => None,
    })
}

fn guidance_trace_names(request_guidance: &[RequestGuidance]) -> Vec<String> {
    request_guidance
        .iter()
        .map(RequestGuidance::trace_name)
        .map(ToString::to_string)
        .collect()
}

async fn record_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    if response.stop_reason == StopReason::Cancelled {
        return record_cancelled_model_turn(agent, event_tx, turn, response).await;
    }

    record_completed_model_turn(agent, event_tx, turn, response).await
}

async fn record_completed_model_turn(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    response: &CompletionResponse,
) -> Result<Usage> {
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let cumulative = if agent.mode() == SessionMode::Plan {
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
            let action = match StopPolicy::handle_end_turn() {
                StopDecision::Continue => TurnAction::ContinueImmediately,
                StopDecision::Break => TurnAction::Break,
            };
            Ok(action)
        }
        StopReason::ToolUse => {
            state.stop_policy.reset_max_tokens();
            tool_pipeline::execute_tool_calls(
                agent,
                &mut state.tool_state,
                &response.message,
                event_tx,
                &mut state.tool_calls,
                tool_pipeline::ToolExecutionRunContext {
                    turn,
                    cumulative_cost_usd: cumulative.cost_usd.unwrap_or(0.0),
                    mode_selection: state.selection.clone(),
                },
                &mut state.guidance,
            )
            .await?;
            if StopPolicy::handle_after_tool_use(
                agent,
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
            Ok(TurnAction::ContinueAfterCompact)
        }
        StopReason::MaxTokens => {
            if state.stop_policy.handle_max_tokens(&mut state.guidance) == StopDecision::Break {
                return Ok(handle_terminal_stop());
            }
            Ok(TurnAction::ContinueAfterCompact)
        }
        StopReason::MaxTurns
        | StopReason::StopSequence
        | StopReason::ContentFilter
        | StopReason::Error => Ok(handle_terminal_stop()),
        StopReason::Cancelled => Ok(TurnAction::Break),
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
