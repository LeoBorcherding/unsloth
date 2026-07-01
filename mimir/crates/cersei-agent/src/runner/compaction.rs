use cersei_memory::{ProjectedSessionEntry, SessionCompaction, SessionCompactionDetails};
use cersei_types::{
    CerseiError, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, Message, Result,
};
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
    kept_start: Option<usize>,
    kept_message_count: usize,
    kept_token_estimate: u64,
    file_operations: compact::FileOperations,
    original_messages: Vec<Message>,
    before_breakdown: ContextTokenBreakdown,
}

#[derive(Clone, Copy)]
pub(super) struct ContextCompactionRequest<'a> {
    model: &'a str,
    analysis: &'a ContextAnalysis,
    message_count: usize,
}

impl<'a> ContextCompactionRequest<'a> {
    pub(super) const fn new(
        model: &'a str,
        analysis: &'a ContextAnalysis,
        message_count: usize,
    ) -> Self {
        Self {
            model,
            analysis,
            message_count,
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
        compact::CompactPolicy::AutoStrict,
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
        compact::CompactPolicy::ManualCheckpoint,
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
    ContextPressure {
        model_name: model.to_string(),
        tokens_used: analysis.total_tokens,
        input_tokens: analysis.active_input_tokens,
        output_tokens: analysis.active_output_tokens,
        messages_before: message_count,
        context_window,
        pct_used: context_pct(analysis.total_tokens, context_window),
        before_breakdown: token_breakdown(analysis),
    }
}

async fn compact_for_pressure(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    pressure: ContextPressure,
    custom_instructions: Option<&str>,
    policy: compact::CompactPolicy,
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
    let applied =
        compact_conversation_for_pressure(agent, &pressure, custom_instructions, policy).await?;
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
        kept_start: applied.kept_start,
        kept_message_count: applied.kept_message_count,
        kept_token_estimate: applied.kept_token_estimate,
        file_operations: applied.file_operations,
        original_messages: applied.original_messages,
        before_breakdown: pressure.before_breakdown,
    }))
}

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
    let (status, reason) = compaction_status_and_reason(&pending, after_analysis.total_tokens);
    let turn = pending.turn;
    let succeeded = status == ContextCompactionStatus::Succeeded;
    if status != ContextCompactionStatus::Succeeded {
        restore_messages(agent, pending.original_messages.clone());
    }
    let tokens_after = if succeeded {
        after_analysis.total_tokens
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
        before_breakdown: pending.before_breakdown,
        after_breakdown,
        summary: pending.summary.clone(),
    };
    if succeeded {
        let original_messages = pending.original_messages.clone();
        tokio::select! {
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
        }
        if let Some(session_id) = agent.conversation.session_id.as_deref() {
            agent
                .runtime
                .tool_runtime
                .clear_session_file_state(session_id);
        }
    }
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)),
    )
    .await;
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
    (context_window as f64 * threshold) as u64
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
    (compactable_tokens / 5).clamp(2_048, 16_384)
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
    kept_start: Option<usize>,
    kept_message_count: usize,
    kept_token_estimate: u64,
    file_operations: compact::FileOperations,
    original_messages: Vec<Message>,
    reason: Option<ContextCompactionReason>,
}

async fn compact_conversation_for_pressure(
    agent: &Agent,
    pressure: &ContextPressure,
    custom_instructions: Option<&str>,
    policy: compact::CompactPolicy,
) -> Result<AppliedCompaction> {
    let msgs_snapshot = agent.conversation.messages.lock().clone();
    let mut compact_context = compact_context_for_agent(agent).await?;
    compact_context.policy = policy;
    let budget = compact_budget(agent, pressure);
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
            Ok(apply_llm_summary(agent, &msgs_snapshot, result))
        }
        Ok(result) if !result.summary.is_empty() => Ok(AppliedCompaction {
            applied: false,
            messages_after: pressure.messages_before,
            strategy: None,
            summary: String::new(),
            kept_start: None,
            kept_message_count: 0,
            kept_token_estimate: 0,
            file_operations: compact::FileOperations::default(),
            original_messages: msgs_snapshot,
            reason: Some(ContextCompactionReason::NoTokenSavings),
        }),
        Ok(result) => Ok(AppliedCompaction {
            applied: false,
            messages_after: pressure.messages_before,
            strategy: None,
            summary: String::new(),
            kept_start: None,
            kept_message_count: 0,
            kept_token_estimate: 0,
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
                kept_start: None,
                kept_message_count: 0,
                kept_token_estimate: 0,
                file_operations: compact::FileOperations::default(),
                original_messages: msgs_snapshot,
                reason: Some(ContextCompactionReason::SummaryModelFailed),
            })
        }
    }
}

async fn compact_context_for_agent(agent: &Agent) -> Result<compact::CompactContext> {
    let fallback = compact_context_from_active_messages(agent);
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(fallback);
    };

    let transcript = memory.load_transcript(session_id).await?;
    let target = memory.active_leaf_target(session_id).await?;
    let projected = transcript.active_projected_entries(&target)?;
    let Some((index, compaction)) =
        projected
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, entry)| match entry {
                ProjectedSessionEntry::Compaction(compaction) => {
                    Some((index, &compaction.compaction))
                }
                ProjectedSessionEntry::Message(_) | ProjectedSessionEntry::BranchSummary(_) => None,
            })
    else {
        return Ok(fallback);
    };

    Ok(compact::CompactContext {
        compact_start: index + 1,
        previous_summary: Some(compaction.summary.clone()),
        previous_file_operations: compaction.details.as_ref().map_or_else(
            compact::FileOperations::default,
            |details| compact::FileOperations {
                read_files: details.read_files.clone(),
                modified_files: details.modified_files.clone(),
            },
        ),
        policy: compact::CompactPolicy::AutoStrict,
    })
}

fn compact_context_from_active_messages(agent: &Agent) -> compact::CompactContext {
    let messages = agent.conversation.messages.lock();
    let Some(index) = messages
        .iter()
        .rposition(|message| compact::is_checkpoint_summary(&message.model_text()))
    else {
        return compact::CompactContext::default();
    };
    compact::CompactContext {
        compact_start: index + 1,
        previous_summary: Some(messages[index].model_text()),
        previous_file_operations: compact::FileOperations::default(),
        policy: compact::CompactPolicy::AutoStrict,
    }
}

fn compact_budget(agent: &Agent, pressure: &ContextPressure) -> compact::CompactBudget {
    let summary_reserve = 512;
    let compactable_tokens = compactable_tokens(&pressure.before_breakdown);
    let summary_max_tokens = summary_max_tokens(compactable_tokens);
    let summary_input_tokens = pressure
        .context_window
        .saturating_sub(u64::from(summary_max_tokens))
        .saturating_sub(summary_reserve);
    compact::CompactBudget {
        kept_suffix_token_budget: kept_suffix_token_budget(compactable_tokens),
        summary_input_char_budget: tokens_to_chars(summary_input_tokens),
        summary_max_tokens: summary_max_tokens.min(agent.model.max_tokens),
    }
}

fn summary_max_tokens(compactable_tokens: u64) -> u32 {
    let tokens = (compactable_tokens / 8).clamp(1_024, 8_192);
    u32::try_from(tokens).unwrap_or(8_192)
}

fn tokens_to_chars(tokens: u64) -> usize {
    usize::try_from(tokens.saturating_mul(4)).unwrap_or(usize::MAX)
}

fn apply_llm_summary(
    agent: &Agent,
    messages_before_compaction: &[Message],
    result: compact::CompactResult,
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
        kept_start: result.kept_start,
        kept_message_count: result.kept_message_count,
        kept_token_estimate: result.kept_token_estimate,
        file_operations,
        original_messages: messages_before_compaction.to_vec(),
        reason: None,
    }
}

async fn append_persisted_compaction(
    agent: &Agent,
    pending: &PendingContextCompaction,
    outcome: &ContextCompactionOutcome,
) -> Result<()> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(());
    };
    memory.store(session_id, &pending.original_messages).await?;
    history::append_pending_file_contexts(agent).await?;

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
    let transcript = memory.load_transcript(session_id).await?;
    let target = memory.active_leaf_target(session_id).await?;
    let projected = transcript.active_projected_entries(&target)?;
    let first_kept_entry_id = match pending.kept_start {
        Some(kept_start) => match projected.get(kept_start) {
            Some(
                ProjectedSessionEntry::Message(message)
                | ProjectedSessionEntry::BranchSummary(message),
            ) => Some(message.entry_id.clone()),
            Some(ProjectedSessionEntry::Compaction(compaction)) => {
                return Err(CerseiError::Config(format!(
                    "Compaction kept suffix cannot start at compaction entry '{}'",
                    compaction.entry_id
                )));
            }
            None => {
                return Err(CerseiError::Config(format!(
                    "Compaction kept suffix start {kept_start} exceeds projected transcript length {}",
                    projected.len()
                )));
            }
        },
        None => None,
    };
    let compaction = SessionCompaction {
        summary: outcome.summary.clone(),
        first_kept_entry_id,
        tokens_before: outcome.tokens_before,
        details: Some(details),
    };
    memory.append_compaction(session_id, compaction).await?;
    Ok(())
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
