use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_types::Message;
use tokio::sync::mpsc;

use crate::{
    Agent, compact,
    context_analyzer::ContextAnalysis,
    events::{
        ContextCompactionResult, ContextCompactionStart, ContextCompactionStrategy, ContextEvent,
        SessionEvent, WarningState,
    },
};

use super::context_events::emit_agent_event;

#[derive(Debug)]
struct ContextPressure {
    model_name: String,
    tokens_used: u64,
    messages_before: usize,
    context_window: u64,
    pct_used: f64,
}

pub(super) async fn preflight_compact_if_needed(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
    model: &str,
    analysis: &ContextAnalysis,
    message_count: usize,
) -> bool {
    if !agent.runtime.auto_compact {
        return false;
    }

    let context_window = agent.provider.context_window(model);
    let pressure = ContextPressure {
        model_name: model.to_string(),
        tokens_used: analysis.total_tokens,
        messages_before: message_count,
        context_window,
        pct_used: context_pct(analysis.total_tokens, context_window),
    };
    emit_token_warning_if_needed(agent, event_tx, pressure.pct_used).await;

    if !should_compact_at_threshold(
        pressure.tokens_used,
        pressure.context_window,
        agent.runtime.compact_threshold,
    ) {
        return false;
    }
    if !run_compact_hook(agent, HookEvent::PreCompact, turn).await {
        tracing::warn!("PreCompact hook blocked context compaction");
        return false;
    }

    emit_compaction_started(agent, event_tx, turn, &pressure).await;
    let mut result = compact_conversation_or_fallback(agent, turn, &pressure).await;
    result.tokens_before = pressure.tokens_used;
    result.messages_before = pressure.messages_before;
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Context(ContextEvent::CompactionFinished(result)),
    )
    .await;
    let _ = run_compact_hook(agent, HookEvent::PostCompact, turn).await;
    true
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
        })),
    )
    .await;
}

async fn compact_conversation_or_fallback(
    agent: &Agent,
    turn: u32,
    pressure: &ContextPressure,
) -> ContextCompactionResult {
    let msgs_snapshot = agent.conversation.messages.lock().clone();
    match compact::compact_conversation(
        agent.provider.as_ref(),
        &msgs_snapshot,
        &pressure.model_name,
        compact::KEEP_RECENT_MESSAGES,
        None,
    )
    .await
    {
        Ok(result) if !result.summary.is_empty() => apply_llm_summary(agent, turn, result),
        Ok(_) | Err(_) => apply_fallback_snip(agent, turn, pressure.tokens_used),
    }
}

fn apply_llm_summary(
    agent: &Agent,
    turn: u32,
    result: compact::CompactResult,
) -> ContextCompactionResult {
    let (before, after, tokens_after) = {
        let mut msgs = agent.conversation.messages.lock();
        let before = msgs.len();
        let split_idx = compact::recent_messages_start(&msgs, compact::KEEP_RECENT_MESSAGES);
        let recent = msgs[split_idx..].to_vec();
        *msgs = vec![Message::user(&result.summary)];
        msgs.extend(recent);
        let tokens_after = compact::estimate_messages_tokens(&msgs);
        (before, msgs.len(), tokens_after)
    };
    let saved = result.tokens_before.saturating_sub(tokens_after);
    tracing::info!("LLM compact: {before} -> {after} messages, freed ~{saved} tokens",);
    ContextCompactionResult {
        turn,
        tokens_before: result.tokens_before,
        tokens_after,
        messages_before: before,
        messages_after: after,
        strategy: result.strategy,
        summary: result.summary,
    }
}

fn apply_fallback_snip(agent: &Agent, turn: u32, tokens_before: u64) -> ContextCompactionResult {
    let (before, after, tokens_after, freed) = {
        let mut msgs = agent.conversation.messages.lock();
        let before = msgs.len();
        let (compacted, freed) =
            compact::snip_compact(std::mem::take(&mut *msgs), compact::KEEP_RECENT_MESSAGES);
        *msgs = compacted;
        let tokens_after = compact::estimate_messages_tokens(&msgs);
        (before, msgs.len(), tokens_after, freed)
    };
    tracing::info!("Snip compact (fallback): {before} -> {after} messages, freed ~{freed} tokens");
    ContextCompactionResult {
        turn,
        tokens_before,
        tokens_after,
        messages_before: before,
        messages_after: after,
        strategy: ContextCompactionStrategy::FallbackSnip,
        summary: fallback_snip_summary(),
    }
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

#[expect(
    clippy::cast_precision_loss,
    reason = "context compaction thresholds are approximate percentages"
)]
fn should_compact_at_threshold(tokens_used: u64, context_limit: u64, threshold: f64) -> bool {
    if context_limit == 0 {
        return false;
    }
    let threshold = threshold.clamp(0.0, 1.0);
    (tokens_used as f64 / context_limit as f64) >= threshold
}

fn fallback_snip_summary() -> String {
    "Fallback snip kept the most recent messages after summary compaction was unavailable."
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{StopReason, StreamEvent, Usage};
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
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(16);
        let (analysis, message_count) = {
            let messages = agent.conversation.messages.lock();
            (
                ContextAnalysis {
                    total_tokens: compact::estimate_messages_tokens(&messages),
                    ..Default::default()
                },
                messages.len(),
            )
        };
        preflight_compact_if_needed(
            agent,
            &event_tx,
            2,
            agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6"),
            &analysis,
            message_count,
        )
        .await;
        drop(event_tx);

        let mut events = Vec::new();
        while let Some(event) = event_rx.recv().await {
            events.push(event);
        }
        events
    }

    fn finished_compaction(events: &[SessionEvent]) -> &ContextCompactionResult {
        events
            .iter()
            .find_map(|event| match event {
                SessionEvent::Context(ContextEvent::CompactionFinished(result)) => Some(result),
                _ => None,
            })
            .expect("compaction should finish")
    }

    #[tokio::test]
    async fn preflight_compaction_emits_llm_summary_events() {
        let provider = CompactingProvider::summary(100);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let finished = finished_compaction(&events);

        assert_eq!(captured.summary_calls(), 1);
        assert_eq!(captured.context_models(), ["custom/tiny-context"]);
        assert!(events.iter().any(|event| {
            matches!(
                event,
                SessionEvent::Context(ContextEvent::CompactionStarted(start))
                    if start.turn == 2 && start.tokens_before > 0 && start.messages_before == 20
            )
        }));
        assert_eq!(finished.strategy, ContextCompactionStrategy::LlmSummary);
        assert!(finished.summary.contains("<context_summary>"));
        assert!(
            finished
                .summary
                .contains("Summary from the compaction model.")
        );
        assert!(finished.tokens_after < finished.tokens_before);
        assert_eq!(agent.messages().len(), finished.messages_after);
    }

    #[tokio::test]
    async fn preflight_compaction_emits_fallback_snip_events() {
        let provider = CompactingProvider::failing(100);
        let captured = provider.clone();
        let agent = Agent::builder()
            .provider(provider)
            .model("custom/tiny-context")
            .compact_threshold(0.1)
            .with_messages(compactable_messages(20))
            .build_sync()
            .expect("agent should build");

        let events = compact_events(&agent).await;
        let finished = finished_compaction(&events);

        assert_eq!(captured.summary_calls(), 1);
        assert_eq!(finished.strategy, ContextCompactionStrategy::FallbackSnip);
        assert_eq!(finished.messages_after, compact::KEEP_RECENT_MESSAGES);
        assert!(finished.summary.contains("Fallback snip kept"));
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
                ContextEvent::CompactionStarted(_) | ContextEvent::CompactionFinished(_)
            )
        )));
    }
}
