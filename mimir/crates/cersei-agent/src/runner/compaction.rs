use cersei_memory::{
    PlanLifecycleStatus, ProjectedSessionEntry, PromptCommandStatus, RunLifecycleStatus,
    SessionAppendItem, SessionAppendParent, SessionCompaction, SessionCompactionDetails,
    SessionLeafTarget, SessionPlanLifecycle, SessionProjectionSnapshot, SessionPromptCommand,
    SessionRunLifecycle,
};
use cersei_types::{
    CerseiError, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, Message, PromptIntent, Result, TaskIntent,
    text::truncate_middle_with_marker,
};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, compact,
    context_analyzer::ContextAnalysis,
    events::{
        ContextCompactionOutcome, ContextCompactionStart, ContextEvent, SessionEvent, WarningState,
    },
};

use super::{cancel, context_events::emit_agent_event, history};

const PROMPT_COMMAND_PREVIEW_CHAR_LIMIT: usize = 240;

#[derive(Debug, Clone, Default)]
struct CompactionDecision {
    compact_start: usize,

    kept_start: Option<usize>,
    first_kept_entry_id: Option<String>,
    summary_only: bool,
    previous_summary: bool,
    session_state: bool,
}

impl CompactionDecision {
    fn from_context(context: &compact::CompactContext) -> Self {
        Self {
            compact_start: context.compact_start,

            kept_start: context.kept_start,
            first_kept_entry_id: context.first_kept_entry_id.clone(),
            summary_only: context.kept_start.is_none(),
            previous_summary: context.previous_summary.is_some(),
            session_state: context.session_state.is_some(),
        }
    }
}

#[derive(Debug)]
struct ContextPressure {
    model_name: String,
    tokens_used: u64,
    input_tokens: u64,
    output_tokens: u64,
    messages_before: usize,
    context_window: u64,
    pct_used: f64,
    before_breakdown: ContextTokenBreakdown,
}

#[derive(Debug)]
pub(super) struct PendingContextCompaction {
    turn: u32,
    tokens_before: u64,
    messages_before: usize,
    messages_after: usize,
    context_window: u64,
    strategy: Option<ContextCompactionStrategy>,
    summary: String,
    kept_message_count: usize,
    kept_token_estimate: u64,

    decision: CompactionDecision,
    file_operations: compact::FileOperations,
    original_messages: Vec<Message>,
    before_breakdown: ContextTokenBreakdown,
}

#[derive(Clone, Copy)]
pub(super) struct ContextCompactionRequest<'a> {
    model: &'a str,
    analysis: &'a ContextAnalysis,
    message_count: usize,

    request_plan_guidance: Option<&'a str>,
}

impl<'a> ContextCompactionRequest<'a> {
    pub(super) const fn new(
        model: &'a str,
        analysis: &'a ContextAnalysis,
        message_count: usize,

        request_plan_guidance: Option<&'a str>,
    ) -> Self {
        Self {
            model,
            analysis,
            message_count,

            request_plan_guidance,
        }
    }
}

pub(super) async fn preflight_compact_if_needed(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    request: ContextCompactionRequest<'_>,
) -> Result<Option<PendingContextCompaction>> {
    if !agent.runtime.auto_compact {
        return Ok(None);
    }

    let pressure = context_pressure(
        agent,
        request.model,
        request.analysis,
        request.message_count,
    );
    emit_token_warning_if_needed(agent, event_tx, pressure.pct_used).await;

    let trigger_tokens = compaction_trigger_tokens(
        pressure.context_window,
        agent.runtime.auto_compact_threshold,
    );
    if pressure.context_window == 0 || pressure.tokens_used <= trigger_tokens {
        return Ok(None);
    }

    compact_for_pressure(
        agent,
        event_tx,
        turn,
        pressure,
        None,
        request.request_plan_guidance,
    )
    .await
}

pub(super) async fn compact_context_for_request(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    custom_instructions: Option<&str>,
    request: ContextCompactionRequest<'_>,
) -> Result<Option<PendingContextCompaction>> {
    let pressure = context_pressure(
        agent,
        request.model,
        request.analysis,
        request.message_count,
    );
    compact_for_pressure(
        agent,
        event_tx,
        turn,
        pressure,
        custom_instructions,
        request.request_plan_guidance,
    )
    .await
}

fn context_pressure(
    agent: &Agent,
    model: &str,
    analysis: &ContextAnalysis,
    message_count: usize,
) -> ContextPressure {
    let context_window = agent.provider.context_window(model);
    let tokens_used = compaction_pressure_tokens(analysis.total_tokens, agent.model.max_tokens);
    ContextPressure {
        model_name: model.to_string(),
        tokens_used,
        input_tokens: analysis.active_input_tokens,
        output_tokens: analysis.active_output_tokens,
        messages_before: message_count,
        context_window,
        pct_used: context_pct(tokens_used, context_window),
        before_breakdown: token_breakdown(analysis),
    }
}

async fn compact_for_pressure(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    pressure: ContextPressure,
    custom_instructions: Option<&str>,
    request_plan_guidance: Option<&str>,
) -> Result<Option<PendingContextCompaction>> {
    if static_overhead_from_breakdown(&pressure.before_breakdown) >= pressure.context_window {
        emit_compaction_started(agent, event_tx, turn, &pressure).await;
        emit_completed_without_mutation(
            agent,
            event_tx,
            turn,
            &pressure,
            ContextCompactionStatus::Failed,
            Some(ContextCompactionReason::StaticOverheadExceedsContextWindow),
            "Static system prompt, tool definitions, and attachments exceed the model context window.",
        )
        .await;
        return Ok(None);
    }
    emit_compaction_started(agent, event_tx, turn, &pressure).await;
    let applied = compact_conversation_for_pressure(
        agent,
        &pressure,
        custom_instructions,
        request_plan_guidance,
    )
    .await?;
    if !applied.applied {
        let reason = applied
            .reason
            .unwrap_or(ContextCompactionReason::NoSafeCompletedHistory);
        let summary = if applied.summary.is_empty() {
            compaction_failure_summary(reason)
        } else {
            applied.summary.as_str()
        };

        emit_completed_without_mutation(
            agent,
            event_tx,
            turn,
            &pressure,
            ContextCompactionStatus::Failed,
            Some(reason),
            summary,
        )
        .await;
        return Ok(None);
    }

    Ok(Some(PendingContextCompaction {
        turn,
        tokens_before: pressure.tokens_used,
        messages_before: pressure.messages_before,
        messages_after: applied.messages_after,
        context_window: pressure.context_window,
        strategy: applied.strategy,
        summary: applied.summary,
        kept_message_count: applied.kept_message_count,
        kept_token_estimate: applied.kept_token_estimate,

        decision: applied.decision,
        file_operations: applied.file_operations,
        original_messages: applied.original_messages,
        before_breakdown: pressure.before_breakdown,
    }))
}

#[expect(
    clippy::too_many_lines,
    reason = "preflight compaction keeps cancellation, persistence, and projection emission ordered"
)]
pub(super) async fn complete_preflight_compaction(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    pending: PendingContextCompaction,
    after_analysis: &ContextAnalysis,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> Result<bool> {
    if cancel::hard_cancelled(agent, run_cancel) {
        abort_pending_compaction(agent, pending);
        return Err(CerseiError::Cancelled);
    }
    if graceful_cancel.is_cancelled() {
        abort_pending_compaction(agent, pending);
        return Err(CerseiError::Cancelled);
    }
    let after_breakdown = token_breakdown(after_analysis);
    let after_pressure_tokens =
        compaction_pressure_tokens(after_analysis.total_tokens, agent.model.max_tokens);
    let (status, reason) = compaction_status_and_reason(&pending, after_pressure_tokens);
    let turn = pending.turn;
    let succeeded = status == ContextCompactionStatus::Succeeded;
    if status != ContextCompactionStatus::Succeeded {
        restore_messages(agent, pending.original_messages.clone());
    }
    let tokens_after = if succeeded {
        after_pressure_tokens
    } else {
        pending.tokens_before
    };
    let input_token_estimate = if succeeded {
        after_analysis.active_input_tokens
    } else {
        pending
            .before_breakdown
            .conversation_history_tokens
            .saturating_add(pending.before_breakdown.tool_results_tokens)
    };
    let output_token_estimate = if succeeded {
        after_analysis.active_output_tokens
    } else {
        0
    };
    let messages_after = if succeeded {
        pending.messages_after
    } else {
        pending.messages_before
    };
    let after_breakdown = if succeeded {
        after_breakdown
    } else {
        pending.before_breakdown
    };
    let outcome = ContextCompactionOutcome {
        turn,
        tokens_before: pending.tokens_before,
        tokens_after,
        input_token_estimate,
        output_token_estimate,
        messages_before: pending.messages_before,
        messages_after,
        context_window: pending.context_window,
        kept_message_count: pending.kept_message_count,
        kept_token_estimate: pending.kept_token_estimate,
        status,
        reason,
        strategy: pending.strategy,

        compact_start: pending.decision.compact_start,
        first_kept_entry_id: pending.decision.first_kept_entry_id.clone(),
        summary_only: pending.decision.summary_only,
        previous_summary: pending.decision.previous_summary,
        session_state: pending.decision.session_state,
        before_breakdown: pending.before_breakdown,
        after_breakdown,
        summary: pending.summary.clone(),
    };
    let projection = if succeeded {
        let original_messages = pending.original_messages.clone();
        let projection = tokio::select! {
            result = append_persisted_compaction(agent, &pending, &outcome) => result?,
            () = agent.runtime.cancel_token.cancelled() => {
                restore_messages(agent, original_messages);
                return Err(CerseiError::Cancelled);
            }
            () = run_cancel.cancelled() => {
                restore_messages(agent, original_messages);
                return Err(CerseiError::Cancelled);
            }
            () = graceful_cancel.cancelled() => {
                restore_messages(agent, original_messages);
                return Err(CerseiError::Cancelled);
            }
        };
        if let Some(session_id) = agent.conversation.session_id.as_deref() {
            agent
                .runtime
                .tool_runtime
                .clear_session_file_state(session_id);
        }

        let _ = crate::session_memory::append_compaction_handoff(agent);
        projection
    } else {
        None
    };
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)),
    )
    .await;
    if let Some(projection) = projection {
        emit_agent_event(
            agent,
            event_tx,
            SessionEvent::Context(ContextEvent::Projection(projection)),
        )
        .await;
    }
    Ok(succeeded)
}

pub(super) fn abort_pending_compaction(agent: &Agent, pending: PendingContextCompaction) {
    restore_messages(agent, pending.original_messages);
}

pub(super) fn token_breakdown(analysis: &ContextAnalysis) -> ContextTokenBreakdown {
    ContextTokenBreakdown {
        total_tokens: analysis.total_tokens,
        system_prompt_tokens: analysis.system_prompt_tokens,
        tool_definitions_tokens: analysis.tool_definitions_tokens,
        conversation_history_tokens: analysis.conversation_history_tokens,
        tool_results_tokens: analysis.tool_results_tokens,
        attachments_tokens: analysis.attachments_tokens,
    }
}

fn compaction_status_and_reason(
    pending: &PendingContextCompaction,
    tokens_after: u64,
) -> (ContextCompactionStatus, Option<ContextCompactionReason>) {
    if tokens_after < pending.tokens_before {
        return (ContextCompactionStatus::Succeeded, None);
    }
    (
        ContextCompactionStatus::Ineffective,
        Some(ContextCompactionReason::NoTokenSavings),
    )
}

fn static_overhead_from_breakdown(breakdown: &ContextTokenBreakdown) -> u64 {
    breakdown
        .system_prompt_tokens
        .saturating_add(breakdown.tool_definitions_tokens)
        .saturating_add(breakdown.attachments_tokens)
}

fn restore_messages(agent: &Agent, original_messages: Vec<Message>) {
    *agent.conversation.messages.lock() = original_messages;
}

async fn emit_completed_without_mutation(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    pressure: &ContextPressure,
    status: ContextCompactionStatus,
    reason: Option<ContextCompactionReason>,
    summary: &str,
) {
    let outcome = ContextCompactionOutcome {
        turn,
        tokens_before: pressure.tokens_used,
        tokens_after: pressure.tokens_used,
        input_token_estimate: pressure.input_tokens,
        output_token_estimate: pressure.output_tokens,
        messages_before: pressure.messages_before,
        messages_after: pressure.messages_before,
        context_window: pressure.context_window,
        kept_message_count: 0,
        kept_token_estimate: 0,
        status,
        reason,
        strategy: None,

        compact_start: 0,
        first_kept_entry_id: None,
        summary_only: false,
        previous_summary: false,
        session_state: false,
        before_breakdown: pressure.before_breakdown,
        after_breakdown: pressure.before_breakdown,
        summary: summary.to_string(),
    };
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)),
    )
    .await;
}

/// the original default compaction reserve, in tokens.
///
/// legacy reserves 16,384 tokens regardless of model window size. Cersei uses the
/// same floor for auto-compaction pressure while keeping the exact requested
/// output-token check separate for hard overflow rejection.
const DEFAULT_COMPACTION_RESERVE_TOKENS: u64 = 16_384;

/// Fixed early-compaction buffer before the hard context boundary.
///
/// This absorbs estimator drift and one-turn prompt/tool growth without
/// reintroducing the old 85% haircut. It only changes the auto-compaction
/// trigger; hard overflow rejection still uses the exact request size.
const COMPACTION_TRIGGER_SAFETY_MARGIN_TOKENS: u64 = 4_096;

pub(super) fn request_pressure_tokens(total_tokens: u64, max_output_tokens: u32) -> u64 {
    total_tokens.saturating_add(u64::from(max_output_tokens))
}

fn compaction_pressure_tokens(total_tokens: u64, max_output_tokens: u32) -> u64 {
    let reserve_tokens = u64::from(max_output_tokens).max(DEFAULT_COMPACTION_RESERVE_TOKENS);
    total_tokens.saturating_add(reserve_tokens)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "context compaction threshold is a user-facing approximate percentage"
)]
pub(super) fn compaction_trigger_tokens(context_window: u64, threshold: f64) -> u64 {
    if context_window == 0 {
        return 0;
    }
    let threshold = threshold.clamp(0.0, 1.0);
    let threshold_tokens = (context_window as f64 * threshold) as u64;
    if context_window <= COMPACTION_TRIGGER_SAFETY_MARGIN_TOKENS {
        return threshold_tokens;
    }
    threshold_tokens.min(context_window - COMPACTION_TRIGGER_SAFETY_MARGIN_TOKENS)
}

fn compactable_tokens(breakdown: &ContextTokenBreakdown) -> u64 {
    breakdown
        .conversation_history_tokens
        .saturating_add(breakdown.tool_results_tokens)
}

fn kept_suffix_token_budget(compactable_tokens: u64) -> u64 {
    if compactable_tokens < 4_000 {
        return 0;
    }
    (compactable_tokens / 5).clamp(2_048, 20_000)
}

fn context_pct(tokens_used: u64, context_window: u64) -> f64 {
    if context_window > 0 {
        tokens_as_f64(tokens_used) / tokens_as_f64(context_window)
    } else {
        0.0
    }
}

fn tokens_as_f64(tokens: u64) -> f64 {
    u32::try_from(tokens).map_or(f64::from(u32::MAX), f64::from)
}

async fn emit_token_warning_if_needed(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    pct_used: f64,
) {
    if pct_used < compact::WARNING_PCT {
        return;
    }

    let state = if pct_used >= compact::CRITICAL_PCT {
        WarningState::Critical
    } else {
        WarningState::Warning
    };
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::TokenWarning { pct_used, state }),
    )
    .await;
}

async fn emit_compaction_started(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    pressure: &ContextPressure,
) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::CompactionStarted(ContextCompactionStart {
            turn,
            tokens_before: pressure.tokens_used,
            messages_before: pressure.messages_before,
            context_window: pressure.context_window,
        })),
    )
    .await;
}

#[derive(Debug)]
struct AppliedCompaction {
    applied: bool,
    messages_after: usize,
    strategy: Option<ContextCompactionStrategy>,
    summary: String,
    kept_message_count: usize,
    kept_token_estimate: u64,

    decision: CompactionDecision,
    file_operations: compact::FileOperations,
    original_messages: Vec<Message>,
    reason: Option<ContextCompactionReason>,
}

async fn compact_conversation_for_pressure(
    agent: &Agent,
    pressure: &ContextPressure,
    custom_instructions: Option<&str>,
    request_plan_guidance: Option<&str>,
) -> Result<AppliedCompaction> {
    let msgs_snapshot = agent.conversation.messages.lock().clone();
    let compactable_token_estimate = compactable_tokens(&pressure.before_breakdown);
    let kept_suffix_tokens = kept_suffix_token_budget(compactable_token_estimate);
    let compact_context =
        compact_context_for_agent(agent, kept_suffix_tokens, request_plan_guidance).await?;
    let decision = CompactionDecision::from_context(&compact_context);
    let budget = compact_budget(agent, pressure, compactable_token_estimate);
    match compact::compact_conversation_with_summary_messages(
        agent.provider.as_ref(),
        &msgs_snapshot,
        &msgs_snapshot,
        &pressure.model_name,
        budget,
        compact_context,
        custom_instructions,
    )
    .await
    {
        Ok(result) if !result.summary.is_empty() && result.tokens_after < result.tokens_before => {
            Ok(apply_llm_summary(agent, &msgs_snapshot, result, decision))
        }
        Ok(result) if !result.summary.is_empty() => Ok(AppliedCompaction {
            applied: false,
            messages_after: pressure.messages_before,
            strategy: None,
            summary: String::new(),
            kept_message_count: 0,
            kept_token_estimate: 0,
            decision,
            file_operations: compact::FileOperations::default(),
            original_messages: msgs_snapshot,
            reason: Some(ContextCompactionReason::NoTokenSavings),
        }),
        Ok(result) => Ok(AppliedCompaction {
            applied: false,
            messages_after: pressure.messages_before,
            strategy: None,
            summary: String::new(),
            kept_message_count: 0,
            kept_token_estimate: 0,
            decision: CompactionDecision {
                first_kept_entry_id: result.first_kept_entry_id,
                compact_start: result.compact_start,
                ..decision
            },
            file_operations: compact::FileOperations::default(),
            original_messages: msgs_snapshot,
            reason: result
                .reason
                .or_else(|| Some(compact::empty_compaction_reason())),
        }),
        Err(error @ CerseiError::Config(_)) => Err(error),
        Err(error) => {
            tracing::warn!(
                summary_error = %error,
                "LLM context compaction summary failed"
            );
            Ok(AppliedCompaction {
                applied: false,
                messages_after: pressure.messages_before,
                strategy: None,
                summary: format!("summary model failed: {error}"),
                kept_message_count: 0,
                kept_token_estimate: 0,
                decision,
                file_operations: compact::FileOperations::default(),
                original_messages: msgs_snapshot,
                reason: Some(ContextCompactionReason::SummaryModelFailed),
            })
        }
    }
}
async fn compact_context_for_agent(
    agent: &Agent,
    kept_suffix_token_budget: u64,
    request_plan_guidance: Option<&str>,
) -> Result<compact::CompactContext> {
    let messages = agent.conversation.messages.lock().clone();
    let request_state = request_plan_guidance.map(|guidance| compact::CompactionSessionState {
        request_plan_guidance: Some(guidance.to_string()),
        ..compact::CompactionSessionState::default()
    });
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(compact_context_from_active_messages(
            &messages,
            kept_suffix_token_budget,
            request_state,
        ));
    };

    let target = memory.active_leaf_target(session_id).await?;
    let projection = memory.project_session(session_id, target).await?;
    let session_state = compaction_session_state(&projection, request_plan_guidance);
    let mut context = compact_context_from_projected_entries(
        &projection.projected_entries,
        kept_suffix_token_budget,
        session_state,
    );
    apply_active_message_boundary(
        &mut context,
        &messages,
        kept_suffix_token_budget,
        &projection.projected_entries,
    );
    Ok(context)
}
fn compact_context_from_projected_entries(
    projected: &[ProjectedSessionEntry],
    kept_suffix_token_budget: u64,
    session_state: Option<compact::CompactionSessionState>,
) -> compact::CompactContext {
    let previous = projected
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, entry)| match entry {
            ProjectedSessionEntry::Compaction(compaction) => Some((index, &compaction.compaction)),
            ProjectedSessionEntry::Message(_) | ProjectedSessionEntry::BranchSummary(_) => None,
        });
    let (compact_start, previous_summary, previous_file_operations) = previous.map_or_else(
        || (0, None, compact::FileOperations::default()),
        |(index, compaction)| {
            let file_operations = compaction.details.as_ref().map_or_else(
                compact::FileOperations::default,
                |details| compact::FileOperations {
                    read_files: details.read_files.clone(),
                    modified_files: details.modified_files.clone(),
                },
            );
            (index + 1, Some(compaction.summary.clone()), file_operations)
        },
    );
    let kept_start = selected_kept_start(
        projected.len(),
        compact_start,
        kept_suffix_token_budget,
        |index| projected.get(index).and_then(projected_message),
    );
    let first_kept_entry_id = kept_start.map(|index| projected[index].entry_id().to_string());

    compact::CompactContext {
        compact_start,
        kept_start,
        first_kept_entry_id,
        previous_summary,
        previous_file_operations,
        session_state,
    }
}

fn apply_active_message_boundary(
    context: &mut compact::CompactContext,
    messages: &[Message],
    kept_suffix_token_budget: u64,
    projected: &[ProjectedSessionEntry],
) {
    let kept_start = selected_kept_start(
        messages.len(),
        context.compact_start,
        kept_suffix_token_budget,
        |index| messages.get(index),
    );
    context.kept_start = kept_start;
    context.first_kept_entry_id =
        kept_start.and_then(|index| projected_first_kept_entry_id(projected, index));
}

fn projected_first_kept_entry_id(
    projected: &[ProjectedSessionEntry],
    index: usize,
) -> Option<String> {
    match projected.get(index) {
        Some(
            ProjectedSessionEntry::Message(message) | ProjectedSessionEntry::BranchSummary(message),
        ) => Some(message.entry_id.clone()),
        Some(ProjectedSessionEntry::Compaction(_)) | None => None,
    }
}

fn projected_message(entry: &ProjectedSessionEntry) -> Option<&Message> {
    match entry {
        ProjectedSessionEntry::Message(message) | ProjectedSessionEntry::BranchSummary(message) => {
            Some(&message.message)
        }
        ProjectedSessionEntry::Compaction(_) => None,
    }
}

fn selected_kept_start<'a, F>(
    len: usize,
    compact_start: usize,
    token_budget: u64,
    message_at: F,
) -> Option<usize>
where
    F: Fn(usize) -> Option<&'a Message>,
{
    if compact_start >= len {
        return None;
    }

    let mut latest_safe = None;
    for index in compact_start.saturating_add(1)..len {
        let Some(message) = message_at(index) else {
            continue;
        };
        if !compact::can_start_kept_suffix(message) {
            continue;
        }
        latest_safe = Some(index);
        if suffix_token_estimate(len, index, &message_at) <= token_budget {
            return Some(index);
        }
    }
    latest_safe
}

fn suffix_token_estimate<'a, F>(len: usize, start: usize, message_at: &F) -> u64
where
    F: Fn(usize) -> Option<&'a Message>,
{
    (start..len)
        .filter_map(message_at)
        .map(|message| compact::estimate_tokens(&message.model_text()))
        .sum()
}

fn compaction_session_state(
    projection: &SessionProjectionSnapshot,
    request_plan_guidance: Option<&str>,
) -> Option<compact::CompactionSessionState> {
    let state = compact::CompactionSessionState {
        active_leaf: Some(active_leaf_label(&projection.active_leaf)),
        plan: projection
            .latest_plan_lifecycle
            .as_ref()
            .map(compaction_plan_state),
        pending_prompt_commands: projection
            .pending_prompt_commands
            .iter()
            .map(compaction_prompt_command_state)
            .collect(),
        run: projection.run_lifecycle.as_ref().map(compaction_run_state),
        request_plan_guidance: request_plan_guidance.map(ToString::to_string),
    };
    (!state.is_empty()).then_some(state)
}

fn active_leaf_label(target: &SessionLeafTarget) -> String {
    match target {
        SessionLeafTarget::Entry(id) => id.clone(),
        SessionLeafTarget::Default | SessionLeafTarget::Root => "root".to_string(),
    }
}

fn compaction_plan_state(lifecycle: &SessionPlanLifecycle) -> compact::CompactionPlanState {
    compact::CompactionPlanState {
        status: plan_status_label(lifecycle.status).to_string(),
        plan_id: lifecycle.artifact.plan_id.clone(),
        slug: lifecycle.artifact.slug.clone(),
        display_name: lifecycle.artifact.display_name.clone(),
        path: lifecycle.artifact.path.display().to_string(),
    }
}

fn compaction_prompt_command_state(
    command: &SessionPromptCommand,
) -> compact::CompactionPromptCommandState {
    compact::CompactionPromptCommandState {
        command_id: command.command_id.clone(),
        status: prompt_status_label(command.status).to_string(),
        text_preview: prompt_command_preview(&command.text),
        prompt_intent: prompt_intent_label(command.prompt_intent).to_string(),
        task_intent: task_intent_label(&command.task_intent),
        reference_count: command.references.len(),
        skill_count: command.skills.len(),
    }
}

fn compaction_run_state(lifecycle: &SessionRunLifecycle) -> compact::CompactionRunState {
    compact::CompactionRunState {
        run_id: lifecycle.run_id.clone(),
        status: run_status_label(lifecycle.status).to_string(),
        prompt_command_id: lifecycle.prompt_command_id.clone(),
    }
}

fn prompt_command_preview(text: &str) -> String {
    truncate_middle_with_marker(
        text.trim(),
        PROMPT_COMMAND_PREVIEW_CHAR_LIMIT,
        " [... prompt command text omitted ...] ",
    )
}

fn plan_status_label(status: PlanLifecycleStatus) -> &'static str {
    match status {
        PlanLifecycleStatus::Drafting => "drafting",
        PlanLifecycleStatus::ReviewPending => "review_pending",
        PlanLifecycleStatus::SavedStopped => "saved_stopped",
        PlanLifecycleStatus::Accepted => "accepted",
        PlanLifecycleStatus::Implementing => "implementing",
        PlanLifecycleStatus::Completed => "completed",
        PlanLifecycleStatus::Abandoned => "abandoned",
    }
}

fn prompt_status_label(status: PromptCommandStatus) -> &'static str {
    match status {
        PromptCommandStatus::Queued => "queued",
        PromptCommandStatus::Started => "started",
        PromptCommandStatus::Cancelled => "cancelled",
        PromptCommandStatus::Completed => "completed",
        PromptCommandStatus::Errored => "errored",
    }
}

fn run_status_label(status: RunLifecycleStatus) -> &'static str {
    match status {
        RunLifecycleStatus::Started => "started",
        RunLifecycleStatus::Cancelled => "cancelled",
        RunLifecycleStatus::Completed => "completed",
        RunLifecycleStatus::Errored => "errored",
    }
}

fn prompt_intent_label(intent: PromptIntent) -> &'static str {
    match intent {
        PromptIntent::Fresh => "fresh",
        PromptIntent::Ask => "ask",
        PromptIntent::Continue => "continue",
        PromptIntent::RealtimeFollowUp => "realtime_follow_up",
    }
}

fn task_intent_label(intent: &TaskIntent) -> String {
    match intent {
        TaskIntent::AutoRoute => "auto_route".to_string(),
        TaskIntent::Mode { selection } => {
            let modes = selection
                .modes()
                .iter()
                .map(|mode| mode.mode_id())
                .collect::<Vec<_>>()
                .join("+");
            format!("mode:{modes}")
        }
        TaskIntent::PlanDraft => "plan_draft".to_string(),
        TaskIntent::PlanRefine { artifact } => {
            format!("plan_refine:{}", artifact.path.display())
        }
        TaskIntent::PlanImplement { artifact, context } => {
            format!("plan_implement:{context:?}:{}", artifact.path.display())
        }
    }
}

fn compact_context_from_active_messages(
    messages: &[Message],
    kept_suffix_token_budget: u64,
    session_state: Option<compact::CompactionSessionState>,
) -> compact::CompactContext {
    let previous = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, message)| compact::is_checkpoint_summary(&message.model_text()));
    let (compact_start, previous_summary) = previous.map_or((0, None), |(index, message)| {
        (index + 1, Some(message.model_text()))
    });
    let kept_start = selected_kept_start(
        messages.len(),
        compact_start,
        kept_suffix_token_budget,
        |index| messages.get(index),
    );

    compact::CompactContext {
        compact_start,
        kept_start,
        first_kept_entry_id: None,
        previous_summary,
        previous_file_operations: compact::FileOperations::default(),
        session_state,
    }
}
fn compact_budget(
    agent: &Agent,
    pressure: &ContextPressure,
    compactable_tokens: u64,
) -> compact::CompactBudget {
    let summary_reserve = 512;
    let summary_max_tokens = summary_max_tokens(compactable_tokens);
    let summary_input_tokens = pressure
        .context_window
        .saturating_sub(u64::from(summary_max_tokens))
        .saturating_sub(summary_reserve);
    compact::CompactBudget {
        summary_input_char_budget: tokens_to_chars(summary_input_tokens),
        summary_max_tokens: summary_max_tokens.min(agent.model.max_tokens),
    }
}
fn summary_max_tokens(compactable_tokens: u64) -> u32 {
    let tokens = (compactable_tokens / 8).clamp(1_024, 8_192);
    u32::try_from(tokens).unwrap_or(8_192)
}

const SUMMARY_INPUT_CHARS_PER_TOKEN: u64 = 2;

fn tokens_to_chars(tokens: u64) -> usize {
    usize::try_from(tokens.saturating_mul(SUMMARY_INPUT_CHARS_PER_TOKEN)).unwrap_or(usize::MAX)
}

fn apply_llm_summary(
    agent: &Agent,
    messages_before_compaction: &[Message],
    result: compact::CompactResult,
    decision: CompactionDecision,
) -> AppliedCompaction {
    let file_operations = result.file_operations.clone();
    let (before, after) = {
        let mut msgs = agent.conversation.messages.lock();
        let before = msgs.len();
        msgs.clone_from(&result.replacement_messages);
        (before, msgs.len())
    };
    tracing::info!(
        messages_before = before,
        messages_after = after,
        "LLM context compaction applied"
    );
    AppliedCompaction {
        applied: !result.summary.trim().is_empty() && result.tokens_after < result.tokens_before,
        messages_after: after,
        strategy: Some(result.strategy),
        summary: result.summary,
        kept_message_count: result.kept_message_count,
        kept_token_estimate: result.kept_token_estimate,
        decision,
        file_operations,
        original_messages: messages_before_compaction.to_vec(),
        reason: None,
    }
}
async fn append_persisted_compaction(
    agent: &Agent,
    pending: &PendingContextCompaction,
    outcome: &ContextCompactionOutcome,
) -> Result<Option<Arc<SessionProjectionSnapshot>>> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(None);
    };

    let details = SessionCompactionDetails {
        turn: Some(outcome.turn),
        status: Some(outcome.status),
        reason: outcome.reason,
        strategy: outcome.strategy,
        tokens_after: Some(outcome.tokens_after),
        input_token_estimate: Some(outcome.input_token_estimate),
        output_token_estimate: Some(outcome.output_token_estimate),
        messages_before: Some(outcome.messages_before),
        messages_after: Some(outcome.messages_after),
        context_window: Some(outcome.context_window),
        kept_message_count: Some(outcome.kept_message_count),
        kept_token_estimate: Some(outcome.kept_token_estimate),
        before_breakdown: Some(outcome.before_breakdown),
        after_breakdown: Some(outcome.after_breakdown),
        read_files: pending.file_operations.read_files.clone(),
        modified_files: pending.file_operations.modified_files.clone(),
        file_context: agent
            .runtime
            .tool_runtime
            .file_context_snapshot(session_id)
            .into_iter()
            .map(history::session_file_context_record)
            .collect(),
    };
    let first_kept_entry_id = if pending.decision.first_kept_entry_id.is_some()
        || pending.decision.kept_start.is_some()
    {
        let target = memory.active_leaf_target(session_id).await?;
        let projection = memory.project_session(session_id, target).await?;
        let projected = &projection.projected_entries;
        if let Some(first_kept_entry_id) = &pending.decision.first_kept_entry_id {
            let valid = projected.iter().any(|entry| {
                entry.entry_id() == first_kept_entry_id
                    && matches!(
                        entry,
                        ProjectedSessionEntry::Message(_) | ProjectedSessionEntry::BranchSummary(_)
                    )
            });
            if !valid {
                return Err(CerseiError::Config(format!(
                    "Compaction firstKeptEntryId '{first_kept_entry_id}' is not on the active projected path"
                )));
            }
            Some(first_kept_entry_id.clone())
        } else {
            let kept_start = pending
                .decision
                .kept_start
                .expect("checked kept_start is present");
            projected_first_kept_entry_id(projected, kept_start).ok_or_else(|| {
                CerseiError::Config(format!(
                    "Compaction kept suffix start {kept_start} does not reference a projected message"
                ))
            })?
            .into()
        }
    } else {
        None
    };
    let compaction = SessionCompaction {
        summary: outcome.summary.clone(),
        first_kept_entry_id,
        tokens_before: outcome.tokens_before,
        details: Some(details),
    };
    memory
        .append_entries(
            session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Compaction(compaction)],
        )
        .await
        .map_err(CerseiError::from)?;
    let active_leaf = memory.active_leaf_target(session_id).await?;
    Ok(Some(memory.project_session(session_id, active_leaf).await?))
}

fn compaction_failure_summary(reason: ContextCompactionReason) -> &'static str {
    match reason {
        ContextCompactionReason::StaticOverheadExceedsContextWindow => {
            "static prompt/tools exceed context window"
        }
        ContextCompactionReason::NothingNew => "nothing new to compact",
        ContextCompactionReason::ActiveTurnOnly => "only active/pending turn is present",
        ContextCompactionReason::NoSafeCompletedHistory => {
            "no safe completed history to checkpoint"
        }
        ContextCompactionReason::NoTokenSavings => "summary produced no token savings",
        ContextCompactionReason::SummaryModelFailed => "summary model failed",
    }
}

#[cfg(test)]
mod tests;
