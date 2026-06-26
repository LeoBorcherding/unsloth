use std::time::{Duration, SystemTime};

use cersei_provider::{CompletionRequest, CompletionResponse, StreamAccumulator};
use cersei_types::{CerseiError, Message, Result, StreamEvent};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent,
    contract::{
        AgentContractOptions, ContractBlock, ContractNudge, StatusItem, StatusItemState,
        StatusUpdate, render_agent_contract,
    },
    events::{AgentControl, SessionEvent},
    plan_worker::{PlanPromptContext, PlanWorker},
    turn_mode::{BuildSubmode, TurnMode, tool_policy as turn_tool_policy},
};

use super::context_events::emit_agent_event;
#[cfg(test)]
use super::guidance::GuidanceQueue;

const PROVIDER_MAX_RETRIES: u32 = 5;
const PROVIDER_MAX_RETRY_AFTER: Duration = Duration::from_mins(1);

pub(super) struct CompletionRequestBundle {
    pub(super) request: CompletionRequest,
    pub(super) model: String,
    pub(super) message_count: usize,
}

#[derive(Debug)]
pub(super) struct StreamCollectionError {
    pub(super) error: CerseiError,
    pub(super) replay_safe: bool,
}

#[cfg(test)]
pub(super) fn build_completion_request(
    agent: &Agent,
    turn: u32,
    messages: Vec<Message>,
    guidance: &mut GuidanceQueue,
    turn_mode: TurnMode,
) -> CompletionRequestBundle {
    let nudges = request_local_nudges(agent, turn, turn_mode, guidance.drain_nudges());
    build_completion_request_with_nudges(agent, messages, nudges, turn_mode)
}

pub(super) fn build_completion_request_with_nudges(
    agent: &Agent,
    messages: Vec<Message>,
    nudges: Vec<ContractNudge>,
    turn_mode: TurnMode,
) -> CompletionRequestBundle {
    let model = agent
        .model
        .model
        .clone()
        .unwrap_or_else(|| "claude-sonnet-4-6".to_string());

    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    let has_existing_plan = agent.runtime.tool_runtime.plan_file(session_id).is_some();
    let visible_tools = agent
        .tools
        .iter()
        .filter(|tool| model_visible_tool(turn_mode, tool.as_ref(), has_existing_plan))
        .collect::<Vec<_>>();
    let tool_contracts = visible_tools
        .iter()
        .map(|tool| PlanWorker::tool_contract(tool.contract(), has_existing_plan))
        .collect::<Vec<_>>();
    let contract = render_agent_contract(
        &contract_options_for_turn(agent, nudges, turn_mode),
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
            options: cersei_provider::ProviderOptions {
                thinking_budget: agent.model.thinking_budget,
            },
        },
        model,
        message_count,
    }
}

fn model_visible_tool(
    mode: TurnMode,
    tool: &dyn cersei_tools::Tool,
    has_existing_plan: bool,
) -> bool {
    turn_tool_policy::model_visible_tool(mode, tool, has_existing_plan)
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
) -> std::result::Result<CompletionResponse, StreamCollectionError> {
    let mut saw_model_progress = false;

    loop {
        tokio::select! {
            event = rx.recv() => {
                let Some(event) = event else {
                    break;
                };

                saw_model_progress |= stream_event_has_model_progress(&event);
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
                    StreamEvent::Error {
                        message,
                        retryable,
                        retry_after,
                    } => {
                        return Err(StreamCollectionError {
                            error: CerseiError::ProviderStream {
                                message: message.clone(),
                                retryable: *retryable,
                                retry_after: *retry_after,
                            },
                            replay_safe: *retryable && !saw_model_progress,
                        });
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
                return Err(StreamCollectionError {
                    error: CerseiError::Cancelled,
                    replay_safe: false,
                });
            }
            () = run_cancel.cancelled() => {
                return Err(StreamCollectionError {
                    error: CerseiError::Cancelled,
                    replay_safe: false,
                });
            }
            _control = control_rx.recv() => {
                run_cancel.cancel();
                return Err(StreamCollectionError {
                    error: CerseiError::Cancelled,
                    replay_safe: false,
                });
            }
        }
    }

    accumulator
        .into_response()
        .map_err(|error| StreamCollectionError {
            error,
            replay_safe: false,
        })
}

fn stream_event_has_model_progress(event: &StreamEvent) -> bool {
    match event {
        StreamEvent::TextDelta { text, .. } => !text.is_empty(),
        StreamEvent::InputJsonDelta { partial_json, .. } => !partial_json.is_empty(),
        StreamEvent::ThinkingDelta { thinking, .. } => !thinking.is_empty(),
        StreamEvent::ThinkingSignatureDelta { signature, .. } => !signature.is_empty(),
        StreamEvent::ContentBlockStart { .. }
        | StreamEvent::ContentBlockStop { .. }
        | StreamEvent::MessageDelta { .. }
        | StreamEvent::MessageStop => true,
        StreamEvent::MessageStart { .. } | StreamEvent::Error { .. } | StreamEvent::Ping => false,
    }
}

fn contract_options_for_turn(
    agent: &Agent,
    nudges: Vec<ContractNudge>,
    turn_mode: TurnMode,
) -> AgentContractOptions {
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");

    AgentContractOptions {
        mode: agent.mode(),
        turn_mode: Some(turn_mode),
        provider: Some(agent.provider.name().to_string()),
        model: agent.model.model.clone(),
        working_directory: Some(agent.runtime.working_dir.display().to_string()),
        subordinate_guidelines: subordinate_guidelines(agent),
        status_update: status_update(agent, session_id),
        plan_context: plan_prompt_context(agent, session_id),
        nudges,
        has_auto_compact: agent.runtime.auto_compact,
        available_skills: agent.runtime.available_skills.clone(),
        ..Default::default()
    }
}

fn plan_prompt_context(agent: &Agent, session_id: &str) -> PlanPromptContext {
    PlanPromptContext {
        existing_plan_path: agent
            .runtime
            .tool_runtime
            .plan_file(session_id)
            .map(|artifact| artifact.path().display().to_string()),
    }
}

pub(super) fn request_local_nudges(
    agent: &Agent,
    turn: u32,
    turn_mode: TurnMode,
    mut nudges: Vec<ContractNudge>,
) -> Vec<ContractNudge> {
    if let Some(nudge) = stale_status_nudge(agent, turn, turn_mode) {
        nudges.push(nudge);
    }
    if let Some(nudge) = investigation_progress_nudge(agent, turn_mode) {
        nudges.push(nudge);
    }
    nudges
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

fn stale_status_nudge(agent: &Agent, turn: u32, turn_mode: TurnMode) -> Option<ContractNudge> {
    if turn <= 2 || !turn_mode.allows_status_updates() || turn_mode == TurnMode::Plan {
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

fn investigation_progress_nudge(agent: &Agent, turn_mode: TurnMode) -> Option<ContractNudge> {
    const INVESTIGATION_WINDOW: usize = 5;

    let messages = agent.conversation.messages.lock();
    let tool_names = messages
        .iter()
        .rev()
        .filter_map(Message::as_tool_result)
        .filter(|result| !result.is_error)
        .map(|result| result.tool_name.as_str())
        .take(INVESTIGATION_WINDOW)
        .collect::<Vec<_>>();

    if tool_names.len() < INVESTIGATION_WINDOW
        || !tool_names.iter().all(|name| is_investigation_tool(name))
    {
        return None;
    }

    match turn_mode {
        TurnMode::Build(BuildSubmode::Code | BuildSubmode::Setup | BuildSubmode::Niche) => {
            Some(ContractNudge::InvestigationProgressBuild)
        }
        TurnMode::Build(_) => None,
        TurnMode::Plan => Some(ContractNudge::InvestigationProgressPlan),
    }
}

fn is_investigation_tool(name: &str) -> bool {
    [
        cersei_tools::tool_names::READ_FILE,
        cersei_tools::tool_names::CODE_SEARCH,
        cersei_tools::tool_names::GREP,
        cersei_tools::tool_names::GLOB,
        cersei_tools::tool_names::LSP,
        cersei_tools::tool_names::SKILL,
        cersei_tools::tool_names::WEB_FETCH,
        cersei_tools::tool_names::WEB_SEARCH,
        cersei_tools::tool_names::EXA_SEARCH,
    ]
    .iter()
    .any(|tool| name.eq_ignore_ascii_case(tool))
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
    let delay = provider_retry_wait_duration(error, retry_count);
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

fn provider_retry_wait_duration(error: &CerseiError, retry_count: u32) -> Duration {
    error.retry_after().map_or_else(
        || provider_retry_delay(retry_count),
        |delay| delay.min(PROVIDER_MAX_RETRY_AFTER),
    )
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

    fn coding_planning_agent() -> Agent {
        let mut tools = cersei_tools::coding();
        tools.extend(cersei_tools::planning());
        tools.push(Box::new(crate::turn_mode::EscalateToCodeTool));
        Agent::builder()
            .provider(NoopProvider)
            .tools(tools)
            .auto_compact(false)
            .build_sync()
            .expect("coding planning agent should build")
    }

    fn request_for(agent: &Agent) -> CompletionRequest {
        let mut guidance = GuidanceQueue::new();
        let turn_mode = match agent.mode() {
            crate::SessionMode::Build => TurnMode::Build(BuildSubmode::Code),
            crate::SessionMode::Plan => TurnMode::Plan,
        };
        build_completion_request(agent, 0, Vec::new(), &mut guidance, turn_mode).request
    }

    fn has_tool(request: &CompletionRequest, name: &str) -> bool {
        request.tools.iter().any(|tool| tool.name == name)
    }

    fn push_successful_tool_result(agent: &Agent, id: &str, tool_name: &str) {
        agent
            .conversation
            .messages
            .lock()
            .push(Message::tool_result(id, tool_name, "ok", false));
    }

    #[test]
    fn build_mode_request_excludes_submit_plan_and_plan_instructions() {
        let agent = planning_agent();

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(!has_tool(&request, cersei_tools::tool_names::SUBMIT_PLAN));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::INTERMEDIATE_ANSWER
        ));
        assert!(!system.contains("Planning only"));
        assert!(!system.contains("call submit_plan"));
    }

    #[test]
    fn code_submode_request_allows_source_editing_tools() {
        let agent = coding_planning_agent();

        let request = request_for(&agent);

        assert!(has_tool(&request, cersei_tools::tool_names::WRITE));
        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::REPLACE_SYMBOL));
    }

    #[test]
    fn chat_submode_request_allows_web_lookup_only() {
        let agent = coding_planning_agent();
        let mut guidance = GuidanceQueue::new();

        let request = build_completion_request(
            &agent,
            0,
            Vec::new(),
            &mut guidance,
            TurnMode::Build(BuildSubmode::Chat),
        )
        .request;
        let system = request.system.as_deref().unwrap_or_default();

        assert!(has_tool(&request, cersei_tools::tool_names::WEB_FETCH));
        assert!(!has_tool(&request, cersei_tools::tool_names::READ_FILE));
        assert!(!has_tool(&request, cersei_tools::tool_names::BASH));
        assert!(!has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(!has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("## Tool Docs"));
        assert!(system.contains("Use web lookup only"));
        assert!(system.contains("[CHAT]"));
    }

    #[test]
    fn run_verify_submode_allows_shell_but_not_source_edits() {
        let agent = coding_planning_agent();
        let mut guidance = GuidanceQueue::new();

        let request = build_completion_request(
            &agent,
            0,
            Vec::new(),
            &mut guidance,
            TurnMode::Build(BuildSubmode::RunVerify),
        )
        .request;

        assert!(has_tool(&request, cersei_tools::tool_names::BASH));
        assert!(!has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(!has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(has_tool(&request, crate::turn_mode::ESCALATE_TO_CODE_TOOL));
    }

    #[test]
    fn fast_code_submode_allows_edits_without_status_updates() {
        let agent = coding_planning_agent();
        let mut guidance = GuidanceQueue::new();

        let request = build_completion_request(
            &agent,
            0,
            Vec::new(),
            &mut guidance,
            TurnMode::Build(BuildSubmode::FastCode),
        )
        .request;
        let system = request.system.as_deref().unwrap_or_default();

        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::REPLACE_SYMBOL));
        assert!(!has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(has_tool(&request, crate::turn_mode::ESCALATE_TO_CODE_TOOL));
        assert!(system.contains("[FAST_CODE]"));
        assert!(system.contains("escalate_to_code"));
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
        assert!(has_tool(
            &request,
            cersei_tools::tool_names::INTERMEDIATE_ANSWER
        ));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("## Mode Contract"));
        assert!(!system.contains("<mode_contract>"));
        assert!(system.contains("Planning only"));
        assert!(system.contains("call submit_plan"));
        assert!(system.contains("intermediate_answer"));
        assert!(system.contains("delivery_plan is required"));
    }

    #[test]
    fn existing_plan_request_uses_artifact_prompt_and_empty_submit_schema() {
        let agent = planning_agent();
        agent.set_mode(crate::SessionMode::Plan);
        agent.runtime.tool_runtime.set_plan_file(
            agent.session_id(),
            cersei_tools::PlanFileArtifact::new(
                "/repo/.mimir/plans/session-plan.md",
                Some("session-plan".into()),
            ),
        );

        let request = request_for(&agent);
        let system = request
            .system
            .as_deref()
            .expect("plan mode should add system instructions");
        let submit_plan = request
            .tools
            .iter()
            .find(|tool| tool.name == cersei_tools::tool_names::SUBMIT_PLAN)
            .expect("submit_plan should be visible");

        assert!(system.contains("## Existing Plan"));
        assert!(system.contains("/repo/.mimir/plans/session-plan.md"));
        assert!(system.contains("call submit_plan with no arguments"));
        assert_eq!(
            submit_plan.input_schema["properties"]
                .as_object()
                .expect("submit_plan schema should have properties")
                .len(),
            0
        );
        assert!(
            submit_plan
                .description
                .contains("Finalize the edited saved plan")
        );
    }

    #[test]
    fn existing_plan_request_exposes_edit_file_for_plan_artifact() {
        let agent = coding_planning_agent();
        agent.set_mode(crate::SessionMode::Plan);

        let request_without_plan = request_for(&agent);
        assert!(!has_tool(
            &request_without_plan,
            cersei_tools::tool_names::EDIT_FILE
        ));

        agent.runtime.tool_runtime.set_plan_file(
            agent.session_id(),
            cersei_tools::PlanFileArtifact::new(
                "/repo/.mimir/plans/session-plan.md",
                Some("session-plan".into()),
            ),
        );
        let request_with_plan = request_for(&agent);

        assert!(has_tool(
            &request_with_plan,
            cersei_tools::tool_names::EDIT_FILE
        ));
    }

    #[test]
    fn build_request_nudges_after_five_investigation_tools() {
        let agent = planning_agent();
        for index in 0..5 {
            push_successful_tool_result(
                &agent,
                &format!("read-{index}"),
                cersei_tools::tool_names::READ_FILE,
            );
        }

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(system.contains("<request_local_guidance>"));
        assert!(system.contains("last five successful tool calls"));
        assert!(system.contains("proceed to edit/answer"));
    }

    #[test]
    fn plan_request_nudges_after_five_investigation_tools() {
        let agent = planning_agent();
        agent.set_mode(crate::SessionMode::Plan);
        for index in 0..5 {
            push_successful_tool_result(
                &agent,
                &format!("read-{index}"),
                cersei_tools::tool_names::READ_FILE,
            );
        }

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(system.contains("call submit_plan if enough context exists"));
    }

    #[test]
    fn request_does_not_nudge_when_status_update_interrupts_investigation_run() {
        let agent = planning_agent();
        for index in 0..4 {
            push_successful_tool_result(
                &agent,
                &format!("read-{index}"),
                cersei_tools::tool_names::READ_FILE,
            );
        }
        push_successful_tool_result(&agent, "status-1", cersei_tools::tool_names::UPDATE_STATUS);

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(!system.contains("last five successful tool calls"));
    }

    #[test]
    fn provider_retry_wait_honors_and_caps_retry_after() {
        let retry_after = CerseiError::RateLimit {
            retry_after: Some(Duration::from_secs(2)),
        };
        assert_eq!(
            provider_retry_wait_duration(&retry_after, 4),
            Duration::from_secs(2)
        );

        let excessive_retry_after = CerseiError::RateLimit {
            retry_after: Some(Duration::from_mins(2)),
        };
        assert_eq!(
            provider_retry_wait_duration(&excessive_retry_after, 1),
            PROVIDER_MAX_RETRY_AFTER
        );

        let fallback = provider_retry_wait_duration(
            &CerseiError::Provider("HTTP 503: overloaded".to_string()),
            1,
        );
        assert!(fallback >= Duration::from_secs(1));
        assert!(fallback < Duration::from_millis(1_250));
    }
}
