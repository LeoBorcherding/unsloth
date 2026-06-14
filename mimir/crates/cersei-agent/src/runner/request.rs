use std::time::{Duration, SystemTime};

use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_provider::{CompletionRequest, CompletionResponse, ProviderOptions, StreamAccumulator};
use cersei_types::{CerseiError, Message, Result, StreamEvent, ToolDefinition};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, compact,
    events::{
        AgentControl, ContextCompactionResult, ContextCompactionStart, ContextCompactionStrategy,
        SessionEvent, WarningState,
    },
    plan_mode::PlanModeContract,
};

use super::guidance::GuidanceQueue;

const PROVIDER_MAX_RETRIES: u32 = 5;

pub(super) struct CompletionRequestBundle {
    pub(super) request: CompletionRequest,
    pub(super) model: String,
    pub(super) message_count: usize,
}

pub(super) fn build_completion_request(
    agent: &Agent,
    turn: u32,
    messages: Vec<Message>,
    guidance: &mut GuidanceQueue,
) -> CompletionRequestBundle {
    let model = agent
        .model
        .model
        .clone()
        .unwrap_or_else(|| "claude-sonnet-4-6".to_string());

    let mut options = ProviderOptions::default();
    if let Some(budget) = agent.model.thinking_budget {
        options.set("thinking_budget", budget);
    }

    let mode = agent.mode();
    let system = guidance.drain_into_system(system_prompt_for_turn(agent, turn));
    let tool_defs: Vec<ToolDefinition> = agent
        .tools
        .iter()
        .filter(|tool| PlanModeContract::new().tool_visible(mode, tool.as_ref()))
        .map(|tool| tool.to_definition())
        .collect();
    let message_count = messages.len();

    CompletionRequestBundle {
        request: CompletionRequest {
            model: model.clone(),
            messages,
            system,
            tools: tool_defs,
            max_tokens: agent.model.max_tokens,
            temperature: agent.model.temperature,
            stop_sequences: Vec::new(),
            options,
        },
        model,
        message_count,
    }
}

pub(super) async fn open_stream_with_retry(
    agent: &Agent,
    request: CompletionRequest,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
) -> Result<(mpsc::Receiver<StreamEvent>, StreamAccumulator)> {
    let mut retry_count = 0u32;

    loop {
        let complete_result = tokio::select! {
            result = agent.provider.complete(request.clone()) => result,
            () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
            () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
            _control = control_rx.recv() => {
                run_cancel.cancel();
                return Err(CerseiError::Cancelled);
            }
        };

        match complete_result {
            Ok(stream) => return Ok((stream.into_receiver(), StreamAccumulator::new())),
            Err(error) if error.is_retryable() && can_retry_provider(retry_count) => {
                retry_count = retry_count.saturating_add(1);
                wait_before_provider_retry(
                    agent,
                    event_tx,
                    control_rx,
                    run_cancel,
                    retry_count,
                    &error,
                )
                .await?;
            }
            Err(error) => return Err(error),
        }
    }
}

pub(super) async fn collect_stream_response(
    agent: &Agent,
    mut rx: mpsc::Receiver<StreamEvent>,
    mut accumulator: StreamAccumulator,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
) -> Result<CompletionResponse> {
    loop {
        tokio::select! {
            event = rx.recv() => {
                let Some(event) = event else {
                    break;
                };

                match &event {
                    StreamEvent::TextDelta { text, .. } => {
                        let event = SessionEvent::TextDelta(text.clone());
                        let _ = event_tx.send(event.clone()).await;
                        agent.emit(&event);
                    }
                    StreamEvent::ThinkingDelta { thinking, .. } => {
                        let event = SessionEvent::ThinkingDelta(thinking.clone());
                        let _ = event_tx.send(event.clone()).await;
                        agent.emit(&event);
                    }
                    StreamEvent::Error { message } => {
                        return Err(CerseiError::Provider(message.clone()));
                    }
                    StreamEvent::MessageStart { .. }
                    | StreamEvent::ContentBlockStart { .. }
                    | StreamEvent::InputJsonDelta { .. }
                    | StreamEvent::ThinkingSignatureDelta { .. }
                    | StreamEvent::ContentBlockStop { .. }
                    | StreamEvent::MessageDelta { .. }
                    | StreamEvent::MessageStop
                    | StreamEvent::Ping => {}
                }
                accumulator.process_event(event);
            }
            () = agent.runtime.cancel_token.cancelled() => {
                return Err(CerseiError::Cancelled);
            }
            () = run_cancel.cancelled() => {
                return Err(CerseiError::Cancelled);
            }
            _control = control_rx.recv() => {
                run_cancel.cancel();
                return Err(CerseiError::Cancelled);
            }
        }
    }

    accumulator.into_response()
}

pub(super) async fn compact_if_needed(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    turn: u32,
) {
    if !agent.runtime.auto_compact {
        return;
    }

    let model_name = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let (tokens_used, messages_before) = {
        let messages = agent.conversation.messages.lock();
        (compact::estimate_messages_tokens(&messages), messages.len())
    };
    let context_window = agent.provider.context_window(model_name);
    #[expect(
        clippy::cast_precision_loss,
        reason = "context windows are small estimates displayed as percentages"
    )]
    let pct = if context_window > 0 {
        tokens_used as f64 / context_window as f64
    } else {
        0.0
    };

    if pct >= compact::WARNING_PCT {
        let state = if pct >= compact::CRITICAL_PCT {
            WarningState::Critical
        } else {
            WarningState::Warning
        };
        send_agent_event(
            agent,
            event_tx,
            SessionEvent::TokenWarning {
                pct_used: pct,
                state,
            },
        )
        .await;
    }

    if !should_compact_at_threshold(tokens_used, context_window, agent.runtime.compact_threshold) {
        return;
    }
    if !run_compact_hook(agent, HookEvent::PreCompact, turn).await {
        tracing::warn!("PreCompact hook blocked context compaction");
        return;
    }

    send_agent_event(
        agent,
        event_tx,
        SessionEvent::ContextCompactionStarted(ContextCompactionStart {
            turn,
            tokens_before: tokens_used,
            messages_before,
        }),
    )
    .await;

    let msgs_snapshot = agent.conversation.messages.lock().clone();
    let model_name_owned = model_name.to_string();
    let result = match compact::compact_conversation(
        agent.provider.as_ref(),
        &msgs_snapshot,
        &model_name_owned,
        compact::KEEP_RECENT_MESSAGES,
        None,
    )
    .await
    {
        Ok(result) if !result.summary.is_empty() => {
            let (before, after, tokens_after) = {
                let mut msgs = agent.conversation.messages.lock();
                let before = msgs.len();
                let split_idx =
                    compact::recent_messages_start(&msgs, compact::KEEP_RECENT_MESSAGES);
                let recent = msgs[split_idx..].to_vec();
                *msgs = vec![Message::user(&result.summary)];
                msgs.extend(recent);
                let tokens_after = compact::estimate_messages_tokens(&msgs);
                (before, msgs.len(), tokens_after)
            };
            let saved = result.tokens_before.saturating_sub(tokens_after);
            tracing::info!("LLM compact: {before} → {after} messages, freed ~{saved} tokens",);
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
        Ok(_) | Err(_) => {
            let (before, after, tokens_after, freed) = {
                let mut msgs = agent.conversation.messages.lock();
                let before = msgs.len();
                let (compacted, freed) = compact::snip_compact(
                    std::mem::take(&mut *msgs),
                    compact::KEEP_RECENT_MESSAGES,
                );
                *msgs = compacted;
                let tokens_after = compact::estimate_messages_tokens(&msgs);
                (before, msgs.len(), tokens_after, freed)
            };
            tracing::info!(
                "Snip compact (fallback): {before} → {after} messages, freed ~{freed} tokens"
            );
            ContextCompactionResult {
                turn,
                tokens_before: tokens_used,
                tokens_after,
                messages_before: before,
                messages_after: after,
                strategy: ContextCompactionStrategy::FallbackSnip,
                summary: fallback_snip_summary(),
            }
        }
    };
    send_agent_event(
        agent,
        event_tx,
        SessionEvent::ContextCompactionFinished(result),
    )
    .await;
    let _ = run_compact_hook(agent, HookEvent::PostCompact, turn).await;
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

fn system_prompt_for_turn(agent: &Agent, turn: u32) -> Option<String> {
    let base_system = base_system_prompt(agent);
    if turn <= 2 {
        return base_system;
    }
    if agent.mode() == crate::SessionMode::Plan {
        return base_system;
    }

    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    let incomplete = agent
        .runtime
        .tool_runtime
        .get_todos(session_id)
        .iter()
        .filter(|todo| !todo.status.is_terminal())
        .count();

    if incomplete == 0 {
        return base_system;
    }

    let plural = if incomplete == 1 { "" } else { "s" };
    let nudge = format!(
        "\n\n[system reminder: You have {incomplete} incomplete task{plural} in your TodoWrite list. If the list is stale, revise it so it reflects the current work, but do not let bookkeeping delay progress.]"
    );
    match base_system {
        Some(system) if !system.is_empty() => Some(format!("{system}{nudge}")),
        Some(_) | None => Some(nudge.trim_start().to_string()),
    }
}

fn base_system_prompt(agent: &Agent) -> Option<String> {
    let mut sections = Vec::new();
    if let Some(system) = non_empty_prompt(agent.prompts.system_prompt.as_deref()) {
        sections.push(system.to_string());
    }
    if let Some(append) = non_empty_prompt(agent.prompts.append_system_prompt.as_deref()) {
        sections.push(append.to_string());
    }

    if agent.mode() == crate::SessionMode::Plan {
        let plan_prompt = PlanModeContract::new().system_instructions();
        sections.push(format!(
            "<plan_mode_instructions>\n{plan_prompt}\n</plan_mode_instructions>"
        ));
    }

    (!sections.is_empty()).then(|| sections.join("\n\n"))
}

fn non_empty_prompt(prompt: Option<&str>) -> Option<&str> {
    prompt.map(str::trim).filter(|prompt| !prompt.is_empty())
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

async fn send_status(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, status: String) {
    send_agent_event(agent, event_tx, SessionEvent::Status(status)).await;
}

async fn send_agent_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    event: SessionEvent,
) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

fn fallback_snip_summary() -> String {
    "Fallback snip kept the most recent messages after summary compaction was unavailable."
        .to_string()
}

pub(super) fn can_retry_provider(retry_count: u32) -> bool {
    retry_count < PROVIDER_MAX_RETRIES
}

pub(super) async fn wait_before_provider_retry(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    retry_count: u32,
    error: &CerseiError,
) -> Result<()> {
    let delay = provider_retry_delay(retry_count);
    tracing::warn!(
        error = %error,
        retry_count,
        max_retries = PROVIDER_MAX_RETRIES,
        retry_delay_ms = delay.as_millis(),
        "provider request failed with retryable error; retrying"
    );
    send_status(
        agent,
        event_tx,
        format!(
            "Provider error. Retrying in {:.1}s... ({retry_count}/{PROVIDER_MAX_RETRIES})",
            delay.as_secs_f64()
        ),
    )
    .await;
    agent.emit(&SessionEvent::Status(format!(
        "Retrying in {:.1}s ({retry_count}/{PROVIDER_MAX_RETRIES})",
        delay.as_secs_f64()
    )));
    tokio::select! {
        () = tokio::time::sleep(delay) => Ok(()),
        () = agent.runtime.cancel_token.cancelled() => Err(CerseiError::Cancelled),
        () = run_cancel.cancelled() => Err(CerseiError::Cancelled),
        _control = control_rx.recv() => {
            run_cancel.cancel();
            Err(CerseiError::Cancelled)
        }
    }
}

fn provider_retry_delay(retry_count: u32) -> Duration {
    let delay_ms = (1000 * 2u64.pow(retry_count.saturating_sub(1))).min(30_000);
    let jitter = delay_ms / 4;
    Duration::from_millis(delay_ms + (rand_jitter() % jitter.max(1)))
}

fn rand_jitter() -> u64 {
    let seed = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    let seed = u64::from(seed);
    seed ^ (seed >> 16) ^ (seed << 7)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{StopReason, StreamEvent, Usage};
    use serde_json::json;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    struct NoopProvider;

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
    impl Provider for NoopProvider {
        fn name(&self) -> &str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(cersei_types::CerseiError::Provider(
                "noop provider should not run".to_string(),
            ))
        }
    }

    #[async_trait]
    impl Provider for CompactingProvider {
        fn name(&self) -> &str {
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

    fn planning_agent() -> Agent {
        Agent::builder()
            .provider(NoopProvider)
            .tools(cersei_tools::planning())
            .auto_compact(false)
            .build_sync()
            .expect("planning agent should build")
    }

    fn request_for(agent: &Agent) -> CompletionRequest {
        let mut guidance = GuidanceQueue::new();
        build_completion_request(agent, 0, Vec::new(), &mut guidance).request
    }

    fn has_tool(request: &CompletionRequest, name: &str) -> bool {
        request.tools.iter().any(|tool| tool.name == name)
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
        compact_if_needed(agent, &event_tx, 2).await;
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
                SessionEvent::ContextCompactionFinished(result) => Some(result),
                _ => None,
            })
            .expect("compaction should finish")
    }

    #[test]
    fn build_mode_request_excludes_submit_plan_and_plan_instructions() {
        let agent = planning_agent();

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(!has_tool(&request, cersei_tools::tool_names::SUBMIT_PLAN));
        assert!(has_tool(
            &request,
            cersei_tools::tool_names::ENTER_PLAN_MODE
        ));
        assert!(!system.contains("<plan_mode_instructions>"));
        assert!(!system.contains("call SubmitPlan"));
    }

    #[tokio::test]
    async fn entered_plan_mode_request_includes_submit_plan_and_plan_instructions() {
        let agent = planning_agent();
        let result = agent
            .execute_tool_once(cersei_tools::tool_names::ENTER_PLAN_MODE, json!({}))
            .await
            .expect("EnterPlanMode should execute");
        assert!(!result.is_error);

        let request = request_for(&agent);
        let system = request
            .system
            .as_deref()
            .expect("plan mode should add system instructions");

        assert!(has_tool(&request, cersei_tools::tool_names::SUBMIT_PLAN));
        assert!(has_tool(&request, cersei_tools::tool_names::TODO_WRITE));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::ENTER_PLAN_MODE
        ));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::EXIT_PLAN_MODE
        ));
        assert!(system.contains("<plan_mode_instructions>"));
        assert!(system.contains("call SubmitPlan"));
        assert!(system.contains("SubmitPlan requirements"));
    }

    #[tokio::test]
    async fn compact_if_needed_emits_llm_summary_events() {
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
                SessionEvent::ContextCompactionStarted(start)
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
    async fn compact_if_needed_emits_fallback_snip_events() {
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
    async fn compact_if_needed_uses_provider_context_window() {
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
            SessionEvent::ContextCompactionStarted(_) | SessionEvent::ContextCompactionFinished(_)
        )));
    }
}
