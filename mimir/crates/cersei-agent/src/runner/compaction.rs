use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_memory::{ProjectedSessionEntry, SessionCompaction, SessionCompactionDetails};
use cersei_types::{
    CerseiError, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, Message, Result,
};
use tokio::sync::mpsc;

use crate::{
    Agent, compact,
    context_analyzer::ContextAnalysis,
    events::{
        ContextCompactionOutcome, ContextCompactionStart, ContextEvent, SessionEvent, WarningState,
    },
};

use super::context_events::emit_agent_event;

#[derive(Debug)]
struct ContextPressure {
    model_name: String,
    tokens_used: u64,
    input_tokens: u64,
    output_tokens: u64,
    messages_before: usize,
    context_window: u64,
    target_tokens: u64,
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
    target_tokens: u64,
    strategy: Option<ContextCompactionStrategy>,
    summary: String,
    first_kept_entry_id: Option<String>,
    file_ledger: Option<String>,
    before_breakdown: ContextTokenBreakdown,
}

pub(super) async fn preflight_compact_if_needed(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    model: &str,
    analysis: &ContextAnalysis,
    message_count: usize,
    max_tokens: u32,
) -> Result<Option<PendingContextCompaction>> {
    if !agent.runtime.auto_compact {
        return Ok(None);
    }

    let context_window = agent.provider.context_window(model);
    let target_tokens = compaction_target_tokens(
        context_window,
        u64::from(max_tokens),
        agent.runtime.compact_threshold,
    );
    let pressure = ContextPressure {
        model_name: model.to_string(),
        tokens_used: analysis.total_tokens,
        input_tokens: analysis.active_input_tokens,
        output_tokens: analysis.active_output_tokens,
        messages_before: message_count,
        context_window,
        target_tokens,
        pct_used: context_pct(analysis.total_tokens, context_window),
        before_breakdown: token_breakdown(analysis),
    };
    emit_token_warning_if_needed(agent, event_tx, pressure.pct_used).await;

    if pressure.context_window == 0 || pressure.tokens_used <= pressure.target_tokens {
        return Ok(None);
    }

    if static_overhead_tokens(analysis) >= pressure.context_window {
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
    if !run_compact_hook(agent, HookEvent::PreCompact, turn).await {
        tracing::warn!("PreCompact hook blocked context compaction");
        return Ok(None);
    }

    emit_compaction_started(agent, event_tx, turn, &pressure).await;
    let applied = compact_conversation_for_pressure(agent, &pressure).await?;
    if !applied.applied {
        let reason = applied
            .reason
            .unwrap_or(ContextCompactionReason::NoCompactableHistory);
        emit_completed_without_mutation(
            agent,
            event_tx,
            turn,
            &pressure,
            ContextCompactionStatus::Failed,
            Some(reason),
            compaction_failure_summary(reason),
        )
        .await;
        let _ = run_compact_hook(agent, HookEvent::PostCompact, turn).await;
        return Ok(None);
    }

    Ok(Some(PendingContextCompaction {
        turn,
        tokens_before: pressure.tokens_used,
        messages_before: pressure.messages_before,
        messages_after: applied.messages_after,
        context_window: pressure.context_window,
        target_tokens: pressure.target_tokens,
        strategy: applied.strategy,
        summary: applied.summary,
        first_kept_entry_id: applied.first_kept_entry_id,
        file_ledger: applied.file_ledger,
        before_breakdown: pressure.before_breakdown,
    }))
}

pub(super) async fn complete_preflight_compaction(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    pending: PendingContextCompaction,
    after_analysis: &ContextAnalysis,
) -> Result<()> {
    let after_breakdown = token_breakdown(after_analysis);
    let (status, reason) = compaction_status_and_reason(&pending, after_analysis.total_tokens);
    let turn = pending.turn;
    let outcome = ContextCompactionOutcome {
        turn,
        tokens_before: pending.tokens_before,
        tokens_after: after_analysis.total_tokens,
        input_token_estimate: after_analysis.active_input_tokens,
        output_token_estimate: after_analysis.active_output_tokens,
        messages_before: pending.messages_before,
        messages_after: pending.messages_after,
        context_window: pending.context_window,
        target_tokens: pending.target_tokens,
        status,
        reason,
        strategy: pending.strategy,
        before_breakdown: pending.before_breakdown,
        after_breakdown,
        summary: pending.summary.clone(),
    };
    append_persisted_compaction(agent, &pending, &outcome).await?;
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)),
    )
    .await;
    let _ = run_compact_hook(agent, HookEvent::PostCompact, turn).await;
    Ok(())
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
    if tokens_after < pending.tokens_before && tokens_after <= pending.target_tokens {
        return (ContextCompactionStatus::Succeeded, None);
    }
    if tokens_after >= pending.tokens_before {
        return (
            ContextCompactionStatus::Ineffective,
            Some(ContextCompactionReason::NoReduction),
        );
    }
    (
        ContextCompactionStatus::Ineffective,
        Some(ContextCompactionReason::StillOverTarget),
    )
}

fn static_overhead_tokens(analysis: &ContextAnalysis) -> u64 {
    analysis
        .system_prompt_tokens
        .saturating_add(analysis.tool_definitions_tokens)
        .saturating_add(analysis.attachments_tokens)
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
        target_tokens: pressure.target_tokens,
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
pub(super) fn compaction_target_tokens(
    context_window: u64,
    max_output_tokens: u64,
    threshold: f64,
) -> u64 {
    if context_window == 0 {
        return 0;
    }
    let threshold = threshold.clamp(0.0, 1.0);
    let threshold_target = (context_window as f64 * threshold) as u64;
    let output_reserve = max_output_tokens.min(context_window / 5);
    threshold_target.min(context_window.saturating_sub(output_reserve))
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
            target_tokens: pressure.target_tokens,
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
    first_kept_entry_id: Option<String>,
    file_ledger: Option<String>,
    reason: Option<ContextCompactionReason>,
}

async fn compact_conversation_for_pressure(
    agent: &Agent,
    pressure: &ContextPressure,
) -> Result<AppliedCompaction> {
    let msgs_snapshot = agent.conversation.messages.lock().clone();
    let compact_context = compact_context_for_agent(agent).await?;
    let budget = compact_budget(agent, pressure);
    match compact::compact_conversation(
        agent.provider.as_ref(),
        &msgs_snapshot,
        &pressure.model_name,
        budget,
        compact_context,
        None,
    )
    .await
    {
        Ok(result) if !result.summary.is_empty() => {
            apply_llm_summary(agent, &msgs_snapshot, result).await
        }
        Ok(_) => Ok(AppliedCompaction {
            applied: false,
            messages_after: pressure.messages_before,
            strategy: None,
            summary: String::new(),
            first_kept_entry_id: None,
            file_ledger: None,
            reason: Some(compact::empty_compaction_reason(
                &msgs_snapshot,
                budget.recent_token_budget,
            )),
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
                summary: String::new(),
                first_kept_entry_id: None,
                file_ledger: None,
                reason: Some(ContextCompactionReason::SummaryFailed),
            })
        }
    }
}

async fn compact_context_for_agent(agent: &Agent) -> Result<compact::CompactContext> {
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(compact::CompactContext::default());
    };
    if !memory.supports_ordered_transcripts() {
        return Ok(compact::CompactContext::default());
    }

    let transcript = memory.load_transcript(session_id).await?;
    let projected = transcript.active_projected_entries(None)?;
    let Some((index, compaction)) =
        projected
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, entry)| match entry {
                ProjectedSessionEntry::Compaction(compaction) => {
                    Some((index, &compaction.compaction))
                }
                ProjectedSessionEntry::Message(_) => None,
            })
    else {
        return Ok(compact::CompactContext::default());
    };

    Ok(compact::CompactContext {
        compact_start: index + 1,
        previous_summary: Some(compaction.summary.clone()),
        previous_file_ledger: compaction
            .details
            .as_ref()
            .and_then(|details| details.file_ledger.clone()),
    })
}

fn compact_budget(agent: &Agent, pressure: &ContextPressure) -> compact::CompactBudget {
    let static_overhead = pressure
        .before_breakdown
        .system_prompt_tokens
        .saturating_add(pressure.before_breakdown.tool_definitions_tokens)
        .saturating_add(pressure.before_breakdown.attachments_tokens);
    let summary_reserve = 512;
    let recent_token_budget = pressure
        .target_tokens
        .saturating_sub(static_overhead)
        .saturating_sub(summary_reserve);
    let summary_max_tokens = summary_max_tokens(pressure.context_window);
    let summary_input_tokens = pressure
        .context_window
        .saturating_sub(u64::from(summary_max_tokens))
        .saturating_sub(summary_reserve);
    compact::CompactBudget {
        recent_token_budget,
        summary_input_char_budget: tokens_to_chars(summary_input_tokens),
        summary_max_tokens: summary_max_tokens.min(agent.model.max_tokens),
    }
}

fn summary_max_tokens(context_window: u64) -> u32 {
    let tokens = (context_window / 5).clamp(256, 4096);
    u32::try_from(tokens).unwrap_or(4096)
}

fn tokens_to_chars(tokens: u64) -> usize {
    usize::try_from(tokens.saturating_mul(4)).unwrap_or(usize::MAX)
}

async fn apply_llm_summary(
    agent: &Agent,
    messages_before_compaction: &[Message],
    result: compact::CompactResult,
) -> Result<AppliedCompaction> {
    let first_kept_entry_id =
        first_kept_entry_id(agent, messages_before_compaction, result.recent_start).await?;
    let file_ledger = result.file_ledger.clone();
    let (before, after) = {
        let mut msgs = agent.conversation.messages.lock();
        let before = msgs.len();
        let split_idx = result.recent_start.min(msgs.len());
        let recent = msgs[split_idx..].to_vec();
        *msgs = vec![Message::user(&result.summary)];
        msgs.extend(recent);
        (before, msgs.len())
    };
    tracing::info!(
        messages_before = before,
        messages_after = after,
        "LLM context compaction applied"
    );
    Ok(AppliedCompaction {
        applied: result.recent_start > 0,
        messages_after: after,
        strategy: Some(result.strategy),
        summary: result.summary,
        first_kept_entry_id,
        file_ledger,
        reason: None,
    })
}

async fn first_kept_entry_id(
    agent: &Agent,
    messages_before_compaction: &[Message],
    recent_start: usize,
) -> Result<Option<String>> {
    let Some(first_kept_message) = messages_before_compaction.get(recent_start) else {
        return Ok(None);
    };
    let (Some(memory), Some(session_id)) =
        (&agent.integrations.memory, &agent.conversation.session_id)
    else {
        return Ok(None);
    };
    if !memory.supports_ordered_transcripts() {
        return Ok(None);
    }

    memory.store(session_id, messages_before_compaction).await?;
    let transcript = memory.load_transcript(session_id).await?;
    let projected = transcript.active_projection(None)?;
    let Some(projected) = projected.get(recent_start) else {
        return Err(cersei_types::CerseiError::Config(format!(
            "Compaction kept message index {recent_start} is missing from persisted projection"
        )));
    };
    if projected.message != *first_kept_message {
        return Err(cersei_types::CerseiError::Config(
            "Compaction kept message does not match persisted projection".to_string(),
        ));
    }
    Ok(Some(projected.entry_id.clone()))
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
    if !memory.supports_ordered_transcripts() {
        return Ok(());
    }
    let first_kept_entry_id = pending.first_kept_entry_id.clone().ok_or_else(|| {
        cersei_types::CerseiError::Config(
            "Applied compaction is missing first_kept_entry_id".to_string(),
        )
    })?;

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
        target_tokens: Some(outcome.target_tokens),
        before_breakdown: Some(outcome.before_breakdown),
        after_breakdown: Some(outcome.after_breakdown),
        file_ledger: pending.file_ledger.clone(),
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

async fn run_compact_hook(agent: &Agent, event: HookEvent, turn: u32) -> bool {
    let hook_ctx = HookContext {
        event,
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
    !matches!(
        cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await,
        HookAction::Block(_)
    )
}

fn compaction_failure_summary(reason: ContextCompactionReason) -> &'static str {
    match reason {
        ContextCompactionReason::NoSafeCompactionBoundary => {
            "The active turn exceeded the compaction target, but no safe split boundary was available."
        }
        ContextCompactionReason::SummaryFailed => {
            "Summary compaction failed; conversation history was left unchanged."
        }
        ContextCompactionReason::NoCompactableHistory
        | ContextCompactionReason::StaticOverheadExceedsContextWindow
        | ContextCompactionReason::NoReduction
        | ContextCompactionReason::StillOverTarget => {
            "No older conversation history was available to summarize."
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_memory::{InMemory, Memory, SessionCompaction, SessionTranscript};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{MemoryEntry, SessionInfo, StopReason, StreamEvent, Usage};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone)]
    struct CompactingProvider {
        context_window: u64,
        fail_summary: bool,
        summary_calls: Arc<AtomicUsize>,
        context_models: Arc<Mutex<Vec<String>>>,
    }

    impl CompactingProvider {
        fn summary(context_window: u64) -> Self {
            Self {
                context_window,
                fail_summary: false,
                summary_calls: Arc::new(AtomicUsize::new(0)),
                context_models: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn failing(context_window: u64) -> Self {
            Self {
                fail_summary: true,
                ..Self::summary(context_window)
            }
        }

        fn summary_calls(&self) -> usize {
            self.summary_calls.load(Ordering::SeqCst)
        }

        fn context_models(&self) -> Vec<String> {
            self.context_models
                .lock()
                .expect("context model capture mutex should not be poisoned")
                .clone()
        }
    }

    #[async_trait]
    impl Provider for CompactingProvider {
        fn name(&self) -> &'static str {
            "compacting"
        }

        fn context_window(&self, model: &str) -> u64 {
            self.context_models
                .lock()
                .expect("context model capture mutex should not be poisoned")
                .push(model.to_string());
            self.context_window
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            self.summary_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_summary {
                return Err(cersei_types::CerseiError::Provider(
                    "summary unavailable".to_string(),
                ));
            }
            Ok(summary_stream("Summary from the compaction model."))
        }
    }

    struct SearchOnlyMemory;

    #[async_trait]
    impl Memory for SearchOnlyMemory {
        fn supports_ordered_transcripts(&self) -> bool {
            false
        }

        async fn store(&self, _: &str, _: &[Message]) -> cersei_types::Result<()> {
            Ok(())
        }

        async fn load(&self, _: &str) -> cersei_types::Result<Vec<Message>> {
            Ok(Vec::new())
        }

        async fn append_compaction(
            &self,
            _: &str,
            _: SessionCompaction,
        ) -> cersei_types::Result<String> {
            Err(cersei_types::CerseiError::Config(
                "SearchOnlyMemory does not support ordered session compaction".to_string(),
            ))
        }

        async fn load_transcript(&self, _: &str) -> cersei_types::Result<SessionTranscript> {
            Err(cersei_types::CerseiError::Config(
                "SearchOnlyMemory does not support ordered session transcripts".to_string(),
            ))
        }

        async fn search(&self, _: &str, _: usize) -> cersei_types::Result<Vec<MemoryEntry>> {
            Ok(Vec::new())
        }

        async fn sessions(&self) -> cersei_types::Result<Vec<SessionInfo>> {
            Ok(Vec::new())
        }

        async fn delete(&self, _: &str) -> cersei_types::Result<()> {
            Ok(())
        }
    }

    fn compactable_messages(count: usize) -> Vec<Message> {
        (0..count)
            .map(|index| {
                Message::user(format!(
                    "message {index}: {}",
                    "large context payload ".repeat(20)
                ))
            })
            .collect()
    }

    fn file_read_details(path: &str, start_line: u64, end_line: u64) -> serde_json::Value {
        let mut details = serde_json::Value::Null;
        cersei_tools::ToolOutputProfile::FileRead {
            path: path.to_string(),
            anchors: None,
            start_line: Some(start_line),
            end_line: Some(end_line),
            total_lines: None,
            lines_returned: Some(end_line.saturating_sub(start_line).saturating_add(1)),
            requested_offset: None,
            requested_limit: None,
        }
        .write_to_details(&mut details);
        details
    }

    fn file_change_details(path: &str) -> serde_json::Value {
        let mut details = serde_json::Value::Null;
        cersei_tools::ToolOutputProfile::FileChange(cersei_tools::FileChangeProfile::single(
            cersei_tools::FileChangeFile {
                path: path.to_string(),
                status: cersei_tools::FileChangeStatus::Updated,
                additions: 4,
                deletions: 2,
                replacements: None,
                hunks: Vec::new(),
            },
        ))
        .write_to_details(&mut details);
        details
    }

    fn summary_stream(summary: &'static str) -> CompletionStream {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: "summary-message".to_string(),
                    model: "compacting".to_string(),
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
                    text: summary.to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage::default()),
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        CompletionStream::new(rx)
    }

    async fn compact_events(agent: &Agent) -> Vec<SessionEvent> {
        let (analysis, message_count) = {
            let messages = agent.conversation.messages.lock();
            (
                ContextAnalysis {
                    total_tokens: compact::estimate_messages_tokens(&messages),
                    conversation_history_tokens: compact::estimate_messages_tokens(&messages),
                    ..Default::default()
                },
                messages.len(),
            )
        };
        compact_events_for_analysis(agent, analysis, message_count).await
    }

    async fn compact_events_for_analysis(
        agent: &Agent,
        analysis: ContextAnalysis,
        message_count: usize,
    ) -> Vec<SessionEvent> {
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(16);
        if let Some(pending) = preflight_compact_if_needed(
            agent,
            &event_tx,
            2,
            agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"),
            &analysis,
            message_count,
            agent.model.max_tokens,
        )
        .await
        .unwrap()
        {
            let after_analysis = {
                let messages = agent.conversation.messages.lock();
                ContextAnalysis {
                    total_tokens: compact::estimate_messages_tokens(&messages),
                    conversation_history_tokens: compact::estimate_messages_tokens(&messages),
                    ..Default::default()
                }
            };
            complete_preflight_compaction(agent, &event_tx, pending, &after_analysis)
                .await
                .unwrap();
        }
        drop(event_tx);

        let mut events = Vec::new();
        while let Some(event) = event_rx.recv().await {
            events.push(event);
        }
        events
    }

    fn completed_compaction(events: &[SessionEvent]) -> &ContextCompactionOutcome {
        events
            .iter()
            .find_map(|event| match event {
                SessionEvent::Context(ContextEvent::CompactionCompleted(outcome)) => Some(outcome),
                _ => None,
            })
            .expect("compaction should complete")
    }

    #[tokio::test]
    async fn preflight_compaction_emits_llm_summary_events() {
        let provider = CompactingProvider::summary(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 1);
        assert_eq!(captured.context_models(), ["custom/tiny-context"]);
        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Context(ContextEvent::CompactionStarted(start))
                    if start.turn == 2 && start.tokens_before > 0 && start.messages_before == 20
            )
        }));
        assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
        assert_eq!(
            completed.strategy,
            Some(ContextCompactionStrategy::LlmSummary)
        );
        assert!(completed.summary.contains("<context_summary>"));
        assert!(
            completed
                .summary
                .contains("Summary from the compaction model.")
        );
        assert!(completed.tokens_after < completed.tokens_before);
        assert_eq!(agent.messages().len(), completed.messages_after);
    }

    #[tokio::test]
    async fn preflight_compaction_appends_persisted_compaction_entry() {
        let memory = InMemory::new();
        let memory_handle = memory.clone();
        let agent = Agent::builder()
            .provider(CompactingProvider::summary(10_000))
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .memory(memory)
            .session_id("persist-normal")
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);
        let transcript = memory_handle
            .load_transcript("persist-normal")
            .await
            .expect("typed transcript should be persisted");
        let persisted = transcript
            .entries
            .iter()
            .find_map(cersei_memory::SessionEntry::compaction)
            .expect("compaction entry should be appended");
        let projected = transcript
            .active_projection(None)
            .expect("typed transcript should project");

        assert_eq!(persisted.summary, completed.summary);
        assert_eq!(persisted.first_kept_entry_id, projected[1].entry_id);
        assert_eq!(persisted.tokens_before, completed.tokens_before);
        assert_eq!(
            persisted.details.and_then(|details| details.strategy),
            Some(ContextCompactionStrategy::LlmSummary)
        );
    }

    #[tokio::test]
    async fn repeated_compaction_persists_merged_file_ledger() {
        let memory = InMemory::new();
        let memory_handle = memory.clone();
        let session_id = "persist-repeated-ledger";
        memory
            .store(
                session_id,
                &[
                    Message::user("old request"),
                    Message::assistant("kept answer"),
                ],
            )
            .await
            .unwrap();
        let kept_id = memory.load_transcript(session_id).await.unwrap().entries[1]
            .id()
            .to_string();
        memory
            .append_compaction(
                session_id,
                SessionCompaction {
                    summary: "previous summary".to_string(),
                    first_kept_entry_id: kept_id,
                    tokens_before: 100,
                    details: Some(SessionCompactionDetails {
                        file_ledger: Some("- Read: crates/old.rs:1-2".to_string()),
                        ..Default::default()
                    }),
                },
            )
            .await
            .unwrap();
        let mut messages = memory.load(session_id).await.unwrap();
        messages.push(Message::tool_result_with_details(
            "new_read",
            cersei_tools::tool_names::OPEN,
            cersei_types::ToolResultContent::Text("new source lines ".repeat(2_000)),
            false,
            file_read_details("crates/new.rs", 10, 20),
        ));
        messages.push(Message::user("latest request"));
        let agent = Agent::builder()
            .provider(CompactingProvider::summary(10_000))
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .memory(memory)
            .session_id(session_id)
            .with_messages(messages)
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);
        let transcript = memory_handle
            .load_transcript(session_id)
            .await
            .expect("typed transcript should be persisted");
        let persisted = transcript
            .entries
            .iter()
            .filter_map(cersei_memory::SessionEntry::compaction)
            .next_back()
            .expect("second compaction entry should be appended");
        let ledger = persisted
            .details
            .and_then(|details| details.file_ledger.as_deref())
            .expect("merged file ledger should be persisted");

        assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
        assert!(ledger.contains("- Read: crates/old.rs:1-2"));
        assert!(ledger.contains("- Read: crates/new.rs:10-20"));
        assert!(completed.summary.contains("- Read: crates/old.rs:1-2"));
        assert!(completed.summary.contains("- Read: crates/new.rs:10-20"));
    }

    #[tokio::test]
    async fn preflight_compaction_skips_persistence_for_search_only_memory() {
        let provider = CompactingProvider::summary(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .memory(SearchOnlyMemory)
            .session_id("search-only")
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 1);
        assert_eq!(completed.status, ContextCompactionStatus::Succeeded);
        assert_eq!(
            completed.strategy,
            Some(ContextCompactionStrategy::LlmSummary)
        );
    }

    #[tokio::test]
    async fn preflight_compaction_reports_summary_failure_without_mutation() {
        let provider = CompactingProvider::failing(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 1);
        assert_eq!(completed.status, ContextCompactionStatus::Failed);
        assert_eq!(
            completed.reason,
            Some(ContextCompactionReason::SummaryFailed)
        );
        assert_eq!(completed.strategy, None);
        assert_eq!(completed.messages_after, 20);
        assert!(completed.summary.contains("Summary compaction failed"));
        assert_eq!(agent.conversation.messages.lock().len(), 20);
    }

    #[tokio::test]
    async fn preflight_compaction_reports_static_overhead_failure() {
        let provider = CompactingProvider::summary(100);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .with_messages(vec![Message::user("active request")])
            .build_sync()
            .expect("agent should build");
        let analysis = ContextAnalysis {
            system_prompt_tokens: 60,
            tool_definitions_tokens: 40,
            total_tokens: 125,
            ..Default::default()
        };

        let events = compact_events_for_analysis(&agent, analysis, 1).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 0);
        assert_eq!(completed.status, ContextCompactionStatus::Failed);
        assert_eq!(
            completed.reason,
            Some(ContextCompactionReason::StaticOverheadExceedsContextWindow)
        );
        assert_eq!(completed.tokens_before, completed.tokens_after);
    }

    #[tokio::test]
    async fn preflight_compaction_reports_no_safe_boundary_for_single_active_turn() {
        let provider = CompactingProvider::summary(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.0)
            .with_messages(vec![Message::user("active request ".repeat(200))])
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 0);
        assert_eq!(completed.status, ContextCompactionStatus::Failed);
        assert_eq!(
            completed.reason,
            Some(ContextCompactionReason::NoSafeCompactionBoundary)
        );
        assert_eq!(agent.messages().len(), 1);
    }

    #[tokio::test]
    async fn preflight_compaction_summarizes_active_turn_prefix() {
        let provider = CompactingProvider::summary(10_000);
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.0)
            .with_messages(vec![
                Message::user("inspect current implementation"),
                Message::assistant_blocks(vec![
                    cersei_types::ContentBlock::ToolCall {
                        id: "old_read".to_string(),
                        name: cersei_tools::tool_names::OPEN.to_string(),
                        arguments: serde_json::json!({ "file_path": "crates/read.rs" }),
                        provider_data: serde_json::Value::Null,
                    },
                    cersei_types::ContentBlock::ToolCall {
                        id: "old_replace".to_string(),
                        name: cersei_tools::tool_names::REPLACE_SYMBOL.to_string(),
                        arguments: serde_json::json!({
                            "replacements": [{
                                "path": "crates/write.rs",
                                "symbol": "write",
                                "text": "fn write() {}\n"
                            }]
                        }),
                        provider_data: serde_json::Value::Null,
                    },
                ]),
                Message::tool_result_with_details(
                    "old_read",
                    cersei_tools::tool_names::OPEN,
                    cersei_types::ToolResultContent::Text("old source lines ".repeat(1_000)),
                    false,
                    file_read_details("crates/read.rs", 10, 20),
                ),
                Message::tool_result_with_details(
                    "old_replace",
                    cersei_tools::tool_names::REPLACE_SYMBOL,
                    cersei_types::ToolResultContent::Text("replaced".to_string()),
                    false,
                    file_change_details("crates/write.rs"),
                ),
                Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                    id: "latest_read".to_string(),
                    name: cersei_tools::tool_names::OPEN.to_string(),
                    arguments: serde_json::json!({ "file_path": "crates/latest.rs" }),
                    provider_data: serde_json::Value::Null,
                }]),
                Message::tool_result(
                    "latest_read",
                    cersei_tools::tool_names::OPEN,
                    "latest source lines ".repeat(1_000),
                    false,
                ),
            ])
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);
        let messages = agent.messages();

        assert_eq!(
            completed.strategy,
            Some(ContextCompactionStrategy::SplitTurnLlmSummary)
        );
        assert!(completed.summary.contains("File operation ledger"));
        assert!(completed.summary.contains("Read: crates/read.rs:10-20"));
        assert!(completed.summary.contains("Modified: crates/write.rs"));
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1].role(), cersei_types::Role::Assistant);
        assert!(messages[1].has_tool_call());
        assert_eq!(messages[2].role(), cersei_types::Role::ToolResult);
    }

    #[tokio::test]
    async fn split_turn_compaction_separates_prior_history_from_active_prefix() {
        let provider = CompactingProvider::summary(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.0)
            .with_messages(vec![
                Message::user("previous request"),
                Message::assistant("previous answer ".repeat(1_000)),
                Message::user("inspect current implementation"),
                Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                    id: "old_read".to_string(),
                    name: cersei_tools::tool_names::OPEN.to_string(),
                    arguments: serde_json::json!({ "file_path": "crates/read.rs" }),
                    provider_data: serde_json::Value::Null,
                }]),
                Message::tool_result_with_details(
                    "old_read",
                    cersei_tools::tool_names::OPEN,
                    cersei_types::ToolResultContent::Text("old source lines ".repeat(1_000)),
                    false,
                    file_read_details("crates/read.rs", 10, 20),
                ),
                Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                    id: "latest_read".to_string(),
                    name: cersei_tools::tool_names::OPEN.to_string(),
                    arguments: serde_json::json!({ "file_path": "crates/latest.rs" }),
                    provider_data: serde_json::Value::Null,
                }]),
                Message::tool_result(
                    "latest_read",
                    cersei_tools::tool_names::OPEN,
                    "latest source lines ".repeat(1_000),
                    false,
                ),
            ])
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 2);
        assert_eq!(
            completed.strategy,
            Some(ContextCompactionStrategy::SplitTurnLlmSummary)
        );
        assert!(completed.summary.contains("History summary:"));
        assert!(completed.summary.contains("Turn context (split turn):"));
    }

    #[tokio::test]
    async fn split_turn_compaction_appends_persisted_compaction_entry() {
        let memory = InMemory::new();
        let memory_handle = memory.clone();
        let agent = Agent::builder()
            .provider(CompactingProvider::summary(10_000))
            .model("custom/tiny-context")
            .compact_threshold(0.0)
            .memory(memory)
            .session_id("persist-split")
            .with_messages(vec![
                Message::user("inspect current implementation"),
                Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                    id: "old_read".to_string(),
                    name: cersei_tools::tool_names::OPEN.to_string(),
                    arguments: serde_json::json!({ "file_path": "crates/read.rs" }),
                    provider_data: serde_json::Value::Null,
                }]),
                Message::tool_result_with_details(
                    "old_read",
                    cersei_tools::tool_names::OPEN,
                    cersei_types::ToolResultContent::Text("old source lines ".repeat(1_000)),
                    false,
                    file_read_details("crates/read.rs", 10, 20),
                ),
                Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
                    id: "latest_read".to_string(),
                    name: cersei_tools::tool_names::OPEN.to_string(),
                    arguments: serde_json::json!({ "file_path": "crates/latest.rs" }),
                    provider_data: serde_json::Value::Null,
                }]),
                Message::tool_result(
                    "latest_read",
                    cersei_tools::tool_names::OPEN,
                    "latest source lines ".repeat(1_000),
                    false,
                ),
            ])
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);
        let transcript = memory_handle
            .load_transcript("persist-split")
            .await
            .expect("typed transcript should be persisted");
        let persisted = transcript
            .entries
            .iter()
            .find_map(cersei_memory::SessionEntry::compaction)
            .expect("split-turn compaction entry should be appended");
        let projected = transcript
            .active_projection(None)
            .expect("typed transcript should project");

        assert_eq!(
            completed.strategy,
            Some(ContextCompactionStrategy::SplitTurnLlmSummary)
        );
        assert_eq!(persisted.first_kept_entry_id, projected[1].entry_id);
        assert_eq!(
            persisted.details.and_then(|details| details.strategy),
            Some(ContextCompactionStrategy::SplitTurnLlmSummary)
        );
    }

    #[tokio::test]
    async fn preflight_compaction_completes_when_message_count_is_unchanged() {
        let provider = CompactingProvider::summary(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.0)
            .with_messages(vec![
                Message::user("old context ".repeat(1_000)),
                Message::user("active request"),
            ])
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let completed = completed_compaction(&events);

        assert_eq!(captured.summary_calls(), 1);
        assert_eq!(completed.messages_before, completed.messages_after);
        assert_eq!(completed.status, ContextCompactionStatus::Ineffective);
        assert_eq!(
            completed.reason,
            Some(ContextCompactionReason::StillOverTarget)
        );
    }

    #[tokio::test]
    async fn repeated_compaction_rejects_malformed_prior_file_ledger() {
        let memory = InMemory::new();
        let session_id = "malformed-prior-ledger";
        memory
            .store(
                session_id,
                &[
                    Message::user("old request"),
                    Message::assistant("kept answer"),
                ],
            )
            .await
            .unwrap();
        let kept_id = memory.load_transcript(session_id).await.unwrap().entries[1]
            .id()
            .to_string();
        memory
            .append_compaction(
                session_id,
                SessionCompaction {
                    summary: "previous summary".to_string(),
                    first_kept_entry_id: kept_id,
                    tokens_before: 100,
                    details: Some(SessionCompactionDetails {
                        file_ledger: Some("Read: missing bullet".to_string()),
                        ..Default::default()
                    }),
                },
            )
            .await
            .unwrap();
        let mut messages = memory.load(session_id).await.unwrap();
        messages.push(Message::user("new compacted history ".repeat(1_000)));
        messages.push(Message::user("latest request"));
        let provider = CompactingProvider::summary(10_000);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .memory(memory)
            .session_id(session_id)
            .with_messages(messages)
            .build_sync()
            .expect("agent should build");
        let (analysis, message_count) = {
            let messages = agent.conversation.messages.lock();
            (
                ContextAnalysis {
                    total_tokens: compact::estimate_messages_tokens(&messages),
                    conversation_history_tokens: compact::estimate_messages_tokens(&messages),
                    ..Default::default()
                },
                messages.len(),
            )
        };
        let (event_tx, _event_rx) = tokio::sync::mpsc::channel(16);

        let error = preflight_compact_if_needed(
            &agent,
            &event_tx,
            2,
            "custom/tiny-context",
            &analysis,
            message_count,
            agent.model.max_tokens,
        )
        .await
        .expect_err("malformed prior ledger should fail as configuration");

        assert!(matches!(error, CerseiError::Config(_)));
        assert!(
            error
                .to_string()
                .contains("Malformed prior file operation ledger")
        );
        assert_eq!(captured.summary_calls(), 0);
    }

    #[test]
    fn compaction_status_reports_reduced_but_still_over_target_as_ineffective() {
        let pending = PendingContextCompaction {
            turn: 1,
            tokens_before: 1_000,
            messages_before: 10,
            messages_after: 4,
            context_window: 500,
            target_tokens: 400,
            strategy: Some(ContextCompactionStrategy::LlmSummary),
            summary: String::new(),
            first_kept_entry_id: None,
            file_ledger: None,
            before_breakdown: ContextTokenBreakdown::default(),
        };

        let (status, reason) = compaction_status_and_reason(&pending, 450);

        assert_eq!(status, ContextCompactionStatus::Ineffective);
        assert_eq!(reason, Some(ContextCompactionReason::StillOverTarget));
    }

    #[tokio::test]
    async fn preflight_compaction_uses_provider_context_window() {
        let provider = CompactingProvider::summary(u64::MAX);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/huge-context")
            .compact_threshold(0.1)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;

        assert_eq!(captured.context_models(), ["custom/huge-context"]);
        assert_eq!(captured.summary_calls(), 0);
        assert!(!events.iter().any(|event| matches!(
            event,
            SessionEvent::Context(
                ContextEvent::CompactionStarted(_) | ContextEvent::CompactionCompleted(_)
            )
        )));
    }
}
