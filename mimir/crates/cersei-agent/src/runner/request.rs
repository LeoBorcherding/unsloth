use std::time::{Duration, SystemTime};

use cersei_provider::{CompletionRequest, CompletionResponse, ProviderOptions, StreamAccumulator};
use cersei_tools::{PermissionLevel, Tool};
use cersei_types::{CerseiError, Message, Result, StreamEvent, ToolDefinition};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, SessionMode, compact,
    events::{AgentControl, AgentEvent, WarningState},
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
        .filter(|tool| tool_visible_for_mode(mode, tool.as_ref()))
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

fn tool_visible_for_mode(mode: SessionMode, tool: &dyn Tool) -> bool {
    if !tool.is_available() {
        return false;
    }

    match mode {
        SessionMode::Default => true,
        SessionMode::Plan => {
            matches!(
                tool.name(),
                cersei_tools::tool_names::ENTER_PLAN_MODE
                    | cersei_tools::tool_names::EXIT_PLAN_MODE
                    | cersei_tools::tool_names::TODO_WRITE
                    | cersei_tools::tool_names::SUBMIT_PLAN
            ) || matches!(
                tool.permission_level(),
                PermissionLevel::None | PermissionLevel::ReadOnly
            )
        }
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
            Err(error) if error.is_retryable() && retry_count < PROVIDER_MAX_RETRIES => {
                retry_count = retry_count.saturating_add(1);
                let delay = provider_retry_delay(retry_count);
                tracing::warn!(
                    "Provider error (retryable, attempt {retry_count}/{PROVIDER_MAX_RETRIES}): {error}. Retrying in {}ms...",
                    delay.as_millis()
                );
                send_status(
                    agent,
                    event_tx,
                    format!(
                        "Rate limited. Retrying in {:.1}s... ({retry_count}/{PROVIDER_MAX_RETRIES})",
                        delay.as_secs_f64()
                    ),
                )
                .await;
                agent.emit(&AgentEvent::Status(format!(
                    "Retrying in {:.1}s ({retry_count}/{PROVIDER_MAX_RETRIES})",
                    delay.as_secs_f64()
                )));
                tokio::select! {
                    () = tokio::time::sleep(delay) => {}
                    () = agent.runtime.cancel_token.cancelled() => return Err(CerseiError::Cancelled),
                    () = run_cancel.cancelled() => return Err(CerseiError::Cancelled),
                    _control = control_rx.recv() => {
                        run_cancel.cancel();
                        return Err(CerseiError::Cancelled);
                    }
                }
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

pub(super) async fn compact_if_needed(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>) {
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
        .filter(|todo| todo.status != cersei_tools::todo_write::TodoStatus::Completed)
        .count();

    if incomplete == 0 {
        return base_system;
    }

    let plural = if incomplete == 1 { "" } else { "s" };
    let nudge = format!(
        "\n\n[system reminder: You have {incomplete} incomplete task{plural} in your TodoWrite list. Make sure to complete all tasks before ending your response. Use tools to make progress on each task.]"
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

    if agent.mode() == crate::SessionMode::Plan
        && let Some(plan_prompt) = non_empty_prompt(agent.prompts.plan_mode_prompt.as_deref())
    {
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
