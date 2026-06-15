use std::time::{Duration, SystemTime};

use cersei_provider::{CompletionRequest, CompletionResponse, ProviderOptions, StreamAccumulator};
use cersei_types::{CerseiError, Message, Result, StreamEvent, ToolDefinition};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent,
    events::{AgentControl, SessionEvent},
    plan_mode::PlanModeContract,
};

use super::{context_events::emit_agent_event, guidance::GuidanceQueue};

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
                        let event = SessionEvent::Stream(crate::events::StreamEvent::TextDelta(
                            text.clone(),
                        ));
                        let _ = event_tx.send(event.clone()).await;
                        agent.emit(&event);
                    }
                    StreamEvent::ThinkingDelta { thinking, .. } => {
                        let event = SessionEvent::Stream(
                            crate::events::StreamEvent::ThinkingDelta(thinking.clone()),
                        );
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

async fn send_status(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, status: String) {
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(crate::events::RunEvent::Status(status)),
    )
    .await;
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
    agent.emit(&SessionEvent::Run(crate::events::RunEvent::Status(
        format!(
            "Retrying in {:.1}s ({retry_count}/{PROVIDER_MAX_RETRIES})",
            delay.as_secs_f64()
        ),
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

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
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
        assert!(!system.contains("<plan_mode_instructions>"));
        assert!(!system.contains("call SubmitPlan"));
    }

    #[test]
    fn plan_session_request_includes_submit_plan_and_plan_instructions() {
        let agent = planning_agent();
        agent.set_mode(crate::SessionMode::Plan);

        let request = request_for(&agent);
        let system = request
            .system
            .as_deref()
            .expect("plan mode should add system instructions");

        assert!(has_tool(&request, cersei_tools::tool_names::SUBMIT_PLAN));
        assert!(has_tool(&request, cersei_tools::tool_names::TODO_WRITE));
        assert!(system.contains("<plan_mode_instructions>"));
        assert!(system.contains("call SubmitPlan"));
        assert!(system.contains("SubmitPlan requirements"));
    }
}
