use std::time::{Duration, SystemTime};

use cersei_hooks::{HookAction, HookContext, HookEvent};
use cersei_provider::{CompletionRequest, CompletionResponse, ProviderOptions, StreamAccumulator};
use cersei_types::{CerseiError, Message, Result, StreamEvent, ToolDefinition};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, compact,
    events::{AgentControl, AgentEvent, WarningState},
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
    event_tx: &mpsc::Sender<AgentEvent>,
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
    event_tx: &mpsc::Sender<AgentEvent>,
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
                        let event = AgentEvent::TextDelta(text.clone());
                        let _ = event_tx.send(event.clone()).await;
                        agent.emit(&event);
                    }
                    StreamEvent::ThinkingDelta { thinking, .. } => {
                        let event = AgentEvent::ThinkingDelta(thinking.clone());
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
    event_tx: &mpsc::Sender<AgentEvent>,
    turn: u32,
) {
    if !agent.runtime.auto_compact {
        return;
    }

    let model_name = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    let tokens_used = compact::estimate_messages_tokens(&agent.conversation.messages.lock());
    let context_window = compact::context_window_for_model(model_name);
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
        let event = AgentEvent::TokenWarning {
            pct_used: pct,
            state,
        };
        let _ = event_tx.send(event.clone()).await;
        agent.emit(&event);
    }

    if !should_compact_at_threshold(tokens_used, context_window, agent.runtime.compact_threshold) {
        return;
    }
    if !run_compact_hook(agent, HookEvent::PreCompact, turn).await {
        tracing::warn!("PreCompact hook blocked context compaction");
        return;
    }

    let msgs_snapshot = agent.conversation.messages.lock().clone();
    let model_name_owned = model_name.to_string();
    match compact::compact_conversation(
        agent.provider.as_ref(),
        &msgs_snapshot,
        &model_name_owned,
        compact::KEEP_RECENT_MESSAGES,
        None,
    )
    .await
    {
        Ok(result) if !result.summary.is_empty() => {
            let (before, after) = {
                let mut msgs = agent.conversation.messages.lock();
                let before = msgs.len();
                let split_idx =
                    compact::recent_messages_start(&msgs, compact::KEEP_RECENT_MESSAGES);
                let recent = msgs[split_idx..].to_vec();
                *msgs = vec![Message::user(&result.summary)];
                msgs.extend(recent);
                (before, msgs.len())
            };
            tracing::info!(
                "LLM compact: {before} → {after} messages, freed ~{} tokens",
                result.tokens_freed_estimate
            );
        }
        Ok(_) | Err(_) => {
            let (before, after, freed) = {
                let mut msgs = agent.conversation.messages.lock();
                let before = msgs.len();
                let (compacted, freed) = compact::snip_compact(
                    std::mem::take(&mut *msgs),
                    compact::KEEP_RECENT_MESSAGES,
                );
                *msgs = compacted;
                (before, msgs.len(), freed)
            };
            tracing::info!(
                "Snip compact (fallback): {before} → {after} messages, freed ~{freed} tokens"
            );
        }
    }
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

async fn send_status(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>, status: String) {
    let event = AgentEvent::Status(status);
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

pub(super) fn can_retry_provider(retry_count: u32) -> bool {
    retry_count < PROVIDER_MAX_RETRIES
}

pub(super) async fn wait_before_provider_retry(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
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
    agent.emit(&AgentEvent::Status(format!(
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
    use serde_json::json;

    struct NoopProvider;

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
}
