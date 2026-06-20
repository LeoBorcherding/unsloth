use std::time::{Duration, SystemTime};

use cersei_provider::{CompletionRequest, CompletionResponse, ProviderOptions, StreamAccumulator};
use cersei_types::{CerseiError, Message, Result, StreamEvent};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent,
    contract::{
        AgentContractOptions, AgentToolProfile, ContractBlock, ContractNudge, StatusItem,
        StatusItemState, StatusUpdate, render_agent_contract,
    },
    events::{AgentControl, SessionEvent},
    plan_mode::PlanModeContract,
};

use super::context_events::emit_agent_event;
#[cfg(test)]
use super::guidance::GuidanceQueue;

const PROVIDER_MAX_RETRIES: u32 = 5;

pub(super) struct CompletionRequestBundle {
    pub(super) request: CompletionRequest,
    pub(super) model: String,
    pub(super) message_count: usize,
}

#[cfg(test)]
pub(super) fn build_completion_request(
    agent: &Agent,
    turn: u32,
    messages: Vec<Message>,
    guidance: &mut GuidanceQueue,
) -> CompletionRequestBundle {
    build_completion_request_with_nudges(agent, turn, messages, guidance.drain_nudges())
}

pub(super) fn build_completion_request_with_nudges(
    agent: &Agent,
    turn: u32,
    messages: Vec<Message>,
    nudges: Vec<ContractNudge>,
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
    let plan_submit_only = plan_graph_submit_only(agent, mode, &nudges);
    sync_plan_graph_submit_only(agent, plan_submit_only);
    let visible_tools = agent
        .tools
        .iter()
        .filter(|tool| model_visible_tool(agent, mode, tool.as_ref(), plan_submit_only))
        .collect::<Vec<_>>();
    let tool_contracts = visible_tools
        .iter()
        .map(|tool| tool.contract())
        .collect::<Vec<_>>();
    let contract = render_agent_contract(
        &contract_options_for_turn(agent, turn, nudges, plan_submit_only),
        tool_contracts,
    );
    let message_count = messages.len();

    CompletionRequestBundle {
        request: CompletionRequest {
            model: model.clone(),
            messages,
            system: Some(contract.system_prompt),
            tools: contract.tools,
            max_tokens: agent.model.max_tokens,
            temperature: agent.model.temperature,
            stop_sequences: Vec::new(),
            options,
        },
        model,
        message_count,
    }
}

fn model_visible_tool(
    agent: &Agent,
    mode: crate::SessionMode,
    tool: &dyn cersei_tools::Tool,
    plan_submit_only: bool,
) -> bool {
    if !PlanModeContract::new().tool_visible(mode, tool) {
        return false;
    }

    if mode == crate::SessionMode::Plan
        && agent
            .conversation
            .session_id
            .as_deref()
            .is_some_and(|session_id| agent.runtime.tool_runtime.is_graph_mode(session_id))
    {
        return plan_graph_model_visible_tool(tool.name(), plan_submit_only);
    }

    if mode != crate::SessionMode::Plan
        && cersei_tools::tool_names::is_graph_plan_context_tool(tool.name())
    {
        return false;
    }

    true
}

fn plan_graph_model_visible_tool(tool_name: &str, plan_submit_only: bool) -> bool {
    if plan_submit_only {
        return matches!(
            tool_name,
            cersei_tools::tool_names::SUBMIT_PLAN | cersei_tools::tool_names::UPDATE_STATUS
        );
    }

    tool_name != cersei_tools::tool_names::READ
        && !cersei_tools::tool_names::is_graph_raw_discovery_tool(tool_name)
}

fn plan_graph_submit_only(
    agent: &Agent,
    mode: crate::SessionMode,
    nudges: &[ContractNudge],
) -> bool {
    if mode != crate::SessionMode::Plan
        || !nudges
            .iter()
            .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
    {
        return false;
    }

    agent
        .conversation
        .session_id
        .as_deref()
        .is_some_and(|session_id| agent.runtime.tool_runtime.is_graph_mode(session_id))
}

fn sync_plan_graph_submit_only(agent: &Agent, active: bool) {
    if let Some(session_id) = agent.conversation.session_id.as_deref() {
        agent
            .runtime
            .tool_runtime
            .set_plan_graph_submit_only(session_id, active);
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

fn contract_options_for_turn(
    agent: &Agent,
    turn: u32,
    mut nudges: Vec<ContractNudge>,
    plan_submit_only: bool,
) -> AgentContractOptions {
    if let Some(nudge) = stale_status_nudge(agent, turn) {
        nudges.push(nudge);
    }

    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");

    AgentContractOptions {
        mode: agent.mode(),
        tool_profile: if agent.runtime.tool_runtime.is_graph_mode(session_id) {
            AgentToolProfile::Graph
        } else {
            AgentToolProfile::Default
        },
        provider: Some(agent.provider.name().to_string()),
        model: agent.model.model.clone(),
        working_directory: Some(agent.runtime.working_dir.display().to_string()),
        subordinate_guidelines: subordinate_guidelines(agent),
        status_update: status_update(agent, session_id),
        nudges,
        has_auto_compact: agent.runtime.auto_compact,
        graph_available: agent.integrations.mcp_manager.is_some(),
        plan_submit_only,
        ..Default::default()
    }
}

fn subordinate_guidelines(agent: &Agent) -> Vec<ContractBlock> {
    let mut blocks = Vec::new();
    if let Some(system) = non_empty_prompt(agent.prompts.system_prompt.as_deref()) {
        blocks.push(ContractBlock::new("guidelines", system));
    }
    if let Some(append) = non_empty_prompt(agent.prompts.append_system_prompt.as_deref()) {
        blocks.push(ContractBlock::new("additional_guidelines", append));
    }
    blocks
}

fn stale_status_nudge(agent: &Agent, turn: u32) -> Option<ContractNudge> {
    if turn <= 2 || agent.mode() == crate::SessionMode::Plan {
        return None;
    }
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    agent
        .runtime
        .tool_runtime
        .get_status_update(session_id)?
        .items
        .iter()
        .any(|item| !item.status.is_terminal())
        .then_some(ContractNudge::StaleStatus)
}

fn status_update(agent: &Agent, session_id: &str) -> Option<StatusUpdate> {
    let snapshot = agent.runtime.tool_runtime.get_status_update(session_id)?;
    Some(StatusUpdate {
        analysis: snapshot.analysis,
        items: snapshot
            .items
            .into_iter()
            .map(|item| StatusItem {
                step: item.step,
                status: match item.status {
                    cersei_tools::status_update::StatusItemStatus::Pending => {
                        StatusItemState::Pending
                    }
                    cersei_tools::status_update::StatusItemStatus::InProgress => {
                        StatusItemState::InProgress
                    }
                    cersei_tools::status_update::StatusItemStatus::Completed => {
                        StatusItemState::Completed
                    }
                    cersei_tools::status_update::StatusItemStatus::Cancelled => {
                        StatusItemState::Cancelled
                    }
                },
            })
            .collect(),
        next_step: snapshot.next_step,
    })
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

    fn planning_agent_with_graph_tools() -> Agent {
        let mut tools = vec![
            Box::new(cersei_tools::file_read::FileReadTool) as Box<dyn cersei_tools::Tool>,
            Box::new(cersei_tools::status_update::StatusUpdateTool),
            Box::new(cersei_tools::submit_plan::SubmitPlanTool),
            Box::new(cersei_tools::web_fetch::WebFetchTool),
            Box::new(cersei_tools::skill_tool::SkillTool::new()),
        ];
        tools.extend(cersei_tools::codebase_memory::tools());
        Agent::builder()
            .provider(NoopProvider)
            .tools(tools)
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
        assert!(!system.contains("Planning only"));
        assert!(!system.contains("call submit_plan"));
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
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("<mode_contract>"));
        assert!(system.contains("Planning only"));
        assert!(system.contains("call submit_plan"));
        assert!(system.contains("delivery_plan is required"));
    }

    #[test]
    fn plan_graph_request_hides_read_file_from_model() {
        let agent = planning_agent_with_graph_tools();
        agent.set_mode(crate::SessionMode::Plan);

        let plan_request = request_for(&agent);
        assert!(has_tool(&plan_request, cersei_tools::tool_names::READ));

        let session_id = agent
            .conversation
            .session_id
            .as_deref()
            .expect("agent session id should be assigned");
        agent.runtime.tool_runtime.set_graph_mode(session_id, true);

        let graph_request = request_for(&agent);
        assert!(!has_tool(&graph_request, cersei_tools::tool_names::READ));
        assert!(has_tool(
            &graph_request,
            cersei_tools::tool_names::GRAPH_FIND_CODE_CONTEXT
        ));
        assert!(has_tool(
            &graph_request,
            cersei_tools::tool_names::GRAPH_OPEN_CODE_CONTEXT
        ));
        assert!(has_tool(
            &graph_request,
            cersei_tools::tool_names::GRAPH_CHECK_CODE_IMPACT
        ));
        assert!(has_tool(
            &graph_request,
            cersei_tools::tool_names::WEB_FETCH
        ));
        assert!(has_tool(&graph_request, cersei_tools::tool_names::SKILL));
        assert!(!has_tool(
            &graph_request,
            cersei_tools::tool_names::GRAPH_FIND_CODE
        ));
        assert!(!has_tool(
            &graph_request,
            cersei_tools::tool_names::GRAPH_OPEN_SYMBOL
        ));
        assert!(!has_tool(
            &graph_request,
            cersei_tools::tool_names::GRAPH_SEARCH_TEXT
        ));
        assert!(has_tool(
            &graph_request,
            cersei_tools::tool_names::UPDATE_STATUS
        ));
        assert!(has_tool(
            &graph_request,
            cersei_tools::tool_names::SUBMIT_PLAN
        ));
        assert_eq!(graph_request.tools.len(), 7);
    }

    #[test]
    fn graph_submit_plan_nudge_switches_to_submit_only_tools() {
        let agent = planning_agent_with_graph_tools();
        agent.set_mode(crate::SessionMode::Plan);
        let session_id = agent
            .conversation
            .session_id
            .as_deref()
            .expect("agent session id should be assigned");
        agent.runtime.tool_runtime.set_graph_mode(session_id, true);

        let request = build_completion_request_with_nudges(
            &agent,
            10,
            Vec::new(),
            vec![ContractNudge::GraphSubmitPlanNow],
        )
        .request;
        let system = request.system.as_deref().unwrap_or_default();

        assert!(
            agent
                .runtime
                .tool_runtime
                .is_plan_graph_submit_only(session_id)
        );
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::GRAPH_FIND_CODE_CONTEXT
        ));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::GRAPH_OPEN_CODE_CONTEXT
        ));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::GRAPH_CHECK_CODE_IMPACT
        ));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::GRAPH_FIND_CODE
        ));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(has_tool(&request, cersei_tools::tool_names::SUBMIT_PLAN));
        assert_eq!(request.tools.len(), 2);
        assert!(system.contains("Submit the plan now unless"));
        assert!(system.contains("Planning investigation is complete"));
        assert!(!system.contains("<graph_contract>"));
        assert!(!system.contains("find_code_context"));
    }
}
