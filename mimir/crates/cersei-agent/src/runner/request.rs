use std::{fmt::Write as _, time::Duration};

use cersei_provider::{CompletionRequest, CompletionResponse, PromptCacheHints, StreamAccumulator};
use cersei_types::{
    CerseiError, Message, MessageContent, MessageMetadata, Result, StopReason,
    StreamEvent as ProviderStreamEvent, Usage,
};
use sha2::{Digest, Sha256};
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
    turn_mode::{ModeSelection, tool_policy as turn_tool_policy},
};

#[cfg(test)]
use super::guidance::GuidanceQueue;
use super::{
    cancel, context_events::emit_agent_event, runtime_awareness,
    runtime_awareness::RuntimePromptContext, tool_invocation::tool_presentation,
};
#[cfg(test)]
use crate::turn_mode::{BuildSubmode, TurnMode};

const ASSISTANT_RETRY_MAX_RETRIES: u32 = 3;
const ASSISTANT_RETRY_BASE_DELAY: Duration = Duration::from_secs(2);
const ASSISTANT_RETRY_MAX_DELAY: Duration = Duration::from_mins(1);
const CACHE_FAMILY_VERSION: u32 = 2;

pub(super) struct CompletionRequestBundle {
    pub(super) request: CompletionRequest,
    pub(super) model: String,
    pub(super) message_count: usize,
}

pub(super) struct StreamRequestContext<'a> {
    pub(super) event_tx: &'a mpsc::Sender<SessionEvent>,
    pub(super) control_rx: &'a mut mpsc::Receiver<AgentControl>,
    pub(super) run_cancel: &'a CancellationToken,
    pub(super) graceful_cancel: &'a CancellationToken,
    pub(super) model: &'a str,
}

#[derive(Debug)]
pub(super) enum ModelAttemptError {
    Cancelled { graceful: bool },
    Failed(CerseiError),
}

#[cfg(test)]
pub(super) fn build_completion_request(
    agent: &Agent,
    turn: u32,
    messages: Vec<Message>,
    guidance: &mut GuidanceQueue,
    selection: &ModeSelection,
) -> CompletionRequestBundle {
    let nudges = request_local_nudges(agent, turn, selection, guidance.drain_nudges());
    build_completion_request_with_nudges(
        agent,
        messages,
        nudges,
        selection,
        Some(RuntimePromptContext::new(
            turn,
            agent.model.max_turns,
            Duration::ZERO,
        )),
    )
}

pub(super) fn build_completion_request_with_nudges(
    agent: &Agent,
    messages: Vec<Message>,
    nudges: Vec<ContractNudge>,
    selection: &ModeSelection,

    runtime_context: Option<RuntimePromptContext>,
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
        .filter(|tool| model_visible_tool(selection, tool.as_ref(), has_existing_plan))
        .collect::<Vec<_>>();
    let tool_contracts = visible_tools
        .iter()
        .map(|tool| PlanWorker::tool_contract(tool.contract(), has_existing_plan))
        .collect::<Vec<_>>();
    let contract = render_agent_contract(
        &contract_options_for_turn(agent, &messages, nudges, selection, runtime_context),
        tool_contracts,
    );
    let cache_hints = prompt_cache_hints(agent, &model, selection, &contract);
    let message_count = messages.len();

    CompletionRequestBundle {
        request: CompletionRequest {
            model: model.clone(),
            messages,
            system: Some(contract.system_prompt),
            request_context: contract.request_context,
            tools: contract.tools,
            max_tokens: agent.model.max_tokens,
            temperature: agent.model.temperature,
            stop_sequences: Vec::new(),
            options: cersei_provider::ProviderOptions {
                thinking_budget: agent.model.thinking_budget,
                reasoning_effort: agent.model.reasoning_effort,
                cache_hints,
                openai: agent.model.openai.clone(),
            },
        },
        model,
        message_count,
    }
}

fn prompt_cache_hints(
    agent: &Agent,
    model: &str,
    selection: &ModeSelection,
    contract: &crate::contract::AgentContract,
) -> PromptCacheHints {
    let policy = agent.provider.cache_hint_policy();
    if !policy.enabled {
        return PromptCacheHints::default();
    }

    let cache_family = cache_family(agent, model, selection, contract);
    PromptCacheHints {
        cache_family: Some(cache_family.clone()),
        provider_session_id: policy
            .session_id
            .then(|| provider_session_id(agent.session_id(), &cache_family)),
        system_cache_prefix: policy
            .system_cache_control
            .then(|| contract.stable_system_prompt.clone())
            .filter(|prefix| !prefix.trim().is_empty()),
        retention: None,
        local_cache_prompt: policy.local_cache_prompt.then_some(true),
    }
}

fn cache_family(
    agent: &Agent,
    model: &str,
    selection: &ModeSelection,
    contract: &crate::contract::AgentContract,
) -> String {
    let mut environment = agent.runtime.cache_environment.clone();
    environment.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let identity = serde_json::json!({
        "version": CACHE_FAMILY_VERSION,
        "provider": agent.provider.name(),
        "model": model,
        "mode_set": selection.mode_labels(),
        "stable_prompt": contract.cache_identity.stable_prompt_hash,
        "tools": contract.cache_identity.tool_schema_hash,
        "cwd": agent.runtime.working_dir.display().to_string(),
        "auto_compact": agent.runtime.auto_compact,
        "environment": environment,
    });
    let encoded =
        serde_json::to_string(&identity).expect("cache family identity should serialize to JSON");
    format!("mimir:v{CACHE_FAMILY_VERSION}:{}", short_hash(&encoded))
}

fn provider_session_id(session_id: &str, cache_family: &str) -> String {
    format!(
        "mimir-{}",
        short_hash(&format!("{session_id}:{cache_family}"))
    )
}

fn short_hash(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut text = String::with_capacity(32);
    for byte in digest.iter().take(16) {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn model_visible_tool(
    selection: &ModeSelection,
    tool: &dyn cersei_tools::Tool,
    has_existing_plan: bool,
) -> bool {
    turn_tool_policy::model_visible_tool(selection, tool, has_existing_plan)
}

pub(super) async fn open_stream(
    agent: &Agent,
    request: CompletionRequest,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> std::result::Result<(mpsc::Receiver<ProviderStreamEvent>, StreamAccumulator), ModelAttemptError>
{
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(ModelAttemptError::Cancelled { graceful: false });
    }
    if graceful_cancel.is_cancelled() {
        return Err(ModelAttemptError::Cancelled { graceful: true });
    }

    let complete_result = tokio::select! {
        result = agent.provider.complete(request) => result,
        () = agent.runtime.cancel_token.cancelled() => {
            return Err(ModelAttemptError::Cancelled { graceful: false });
        }
        () = run_cancel.cancelled() => {
            return Err(ModelAttemptError::Cancelled { graceful: false });
        }
        () = graceful_cancel.cancelled() => {
            return Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),
            });
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            return Err(ModelAttemptError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),
            });
        }
    };

    complete_result
        .map(|stream| (stream.into_receiver(), StreamAccumulator::new()))
        .map_err(ModelAttemptError::Failed)
}

pub(super) fn cancelled_response(model: &str) -> CompletionResponse {
    let usage = Usage::default();
    CompletionResponse {
        message: Message::assistant_with_metadata(
            MessageContent::Text(String::new()),
            MessageMetadata {
                model: Some(model.to_string()),
                usage: Some(usage.clone()),
                stop_reason: Some(StopReason::Cancelled),
                ..MessageMetadata::default()
            },
        ),
        usage,
        stop_reason: StopReason::Cancelled,
    }
}

pub(super) fn provider_error_response(model: &str, error: &CerseiError) -> CompletionResponse {
    let usage = Usage::default();
    CompletionResponse {
        message: Message::assistant_with_metadata(
            MessageContent::Text(error.to_string()),
            MessageMetadata {
                model: Some(model.to_string()),
                usage: Some(usage.clone()),
                stop_reason: Some(StopReason::Error),
                ..MessageMetadata::default()
            },
        ),
        usage,
        stop_reason: StopReason::Error,
    }
}

pub(super) async fn collect_stream_response(
    agent: &Agent,
    mut rx: mpsc::Receiver<ProviderStreamEvent>,
    mut accumulator: StreamAccumulator,
    context: StreamRequestContext<'_>,
) -> std::result::Result<CompletionResponse, ModelAttemptError> {
    let StreamRequestContext {
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        model,
    } = context;

    loop {
        if cancel::hard_cancelled(agent, run_cancel) {
            return Err(ModelAttemptError::Cancelled { graceful: false });
        }
        tokio::select! {
            event = rx.recv() => {
                let Some(event) = event else {
                    break;
                };

                process_stream_event(agent, event_tx, &event)
                    .await
                    .map_err(ModelAttemptError::Failed)?;
                accumulator.process_event(event);
            }
            () = agent.runtime.cancel_token.cancelled() => {
                return Err(ModelAttemptError::Cancelled { graceful: false });
            }
            () = run_cancel.cancelled() => {
                return Err(ModelAttemptError::Cancelled { graceful: false });
            }
            () = graceful_cancel.cancelled() => {
                if cancel::hard_cancelled(agent, run_cancel) {
                    return Err(ModelAttemptError::Cancelled { graceful: false });
                }
                return accumulator
                    .into_cancelled_response(model)
                    .map_err(ModelAttemptError::Failed);
            }
            control = control_rx.recv() => {
                if matches!(control, Some(AgentControl::Cancel)) {
                    graceful_cancel.cancel();
                    if cancel::hard_cancelled(agent, run_cancel) {
                        return Err(ModelAttemptError::Cancelled { graceful: false });
                    }
                    return accumulator
                        .into_cancelled_response(model)
                        .map_err(ModelAttemptError::Failed);
                }
                run_cancel.cancel();
                return Err(ModelAttemptError::Cancelled { graceful: false });
            }
        }
    }

    accumulator
        .into_response()
        .map_err(ModelAttemptError::Failed)
}

async fn process_stream_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    event: &ProviderStreamEvent,
) -> Result<()> {
    match event {
        ProviderStreamEvent::ContentBlockStart {
            index,
            block_type,
            id,
            name,
            provider_data,
        } => {
            let presentation = name
                .as_deref()
                .filter(|_| block_type == "tool_use")
                .map(|tool_name| tool_presentation(agent, tool_name));
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ContentBlockStart {
                    index: *index,
                    block_type: block_type.clone(),
                    id: id.clone(),
                    name: name.clone(),
                    presentation,
                    provider_data: provider_data.clone(),
                },
            )
            .await;
            Ok(())
        }
        ProviderStreamEvent::TextDelta { index, text } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::TextDelta {
                    index: *index,
                    text: text.clone(),
                },
            )
            .await;
            Ok(())
        }
        ProviderStreamEvent::ThinkingDelta {
            index,
            thinking,
            kind,
        } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ThinkingDelta {
                    index: *index,
                    thinking: thinking.clone(),
                    kind: *kind,
                },
            )
            .await;
            Ok(())
        }
        ProviderStreamEvent::InputJsonDelta {
            index,
            partial_json,
        } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::InputJsonDelta {
                    index: *index,
                    partial_json: partial_json.clone(),
                },
            )
            .await;
            Ok(())
        }
        ProviderStreamEvent::ContentBlockStop { index } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ContentBlockStop { index: *index },
            )
            .await;
            Ok(())
        }
        ProviderStreamEvent::Error { failure } => Err(CerseiError::ProviderStream {
            failure: failure.clone(),
        }),
        ProviderStreamEvent::MessageStart { .. }
        | ProviderStreamEvent::ThinkingSignatureDelta { .. }
        | ProviderStreamEvent::MessageDelta { .. }
        | ProviderStreamEvent::MessageStop
        | ProviderStreamEvent::Ping => Ok(()),
    }
}

async fn emit_session_stream_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    stream_event: crate::events::StreamEvent,
) {
    let event = SessionEvent::Stream(stream_event);
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

fn contract_options_for_turn(
    agent: &Agent,
    messages: &[Message],
    nudges: Vec<ContractNudge>,
    selection: &ModeSelection,

    runtime_context: Option<RuntimePromptContext>,
) -> AgentContractOptions {
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");

    AgentContractOptions {
        mode_selection: selection.clone(),
        provider: Some(agent.provider.name().to_string()),
        model: agent.model.model.clone(),
        working_directory: Some(agent.runtime.working_dir.display().to_string()),
        subordinate_guidelines: subordinate_guidelines(agent),

        memory_context: memory_context_snapshot(agent),

        status_update: status_update(agent, session_id),

        runtime_awareness: runtime_context
            .map(|context| runtime_awareness::snapshot(agent, context, messages)),
        plan_context: plan_prompt_context(agent, session_id),
        brainstorm_spec_path: Some(brainstorm_spec_path(agent, session_id)),
        nudges,
        has_auto_compact: agent.runtime.auto_compact,
        available_skills: agent.runtime.available_skills.clone(),
        ..Default::default()
    }
}

fn memory_context_snapshot(agent: &Agent) -> Option<String> {
    if !agent.runtime.project_trusted {
        return None;
    }
    let memory = agent.integrations.mimir_memory.as_ref()?;
    let project = cersei_memory::ProjectIdentity::for_cwd(&agent.runtime.working_dir);
    memory
        .stable_context_snapshot(Some(&project), agent.runtime.project_trusted)
        .ok()
        .flatten()
}

fn brainstorm_spec_path(agent: &Agent, session_id: &str) -> String {
    let slug = latest_user_slug(agent).unwrap_or_else(|| "request".to_string());
    agent
        .runtime
        .working_dir
        .join(".mimir")
        .join("specs")
        .join(format!("{session_id}-spec-{slug}.md"))
        .display()
        .to_string()
}

fn latest_user_slug(agent: &Agent) -> Option<String> {
    let messages = agent.conversation.messages.lock();
    messages.iter().rev().find_map(|message| match message {
        Message::User(_) => Some(slugify(&message.display_text())),
        Message::Assistant(_) | Message::System(_) | Message::ToolResult(_) => None,
    })
}

fn slugify(text: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in text.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "request".to_string()
    } else {
        slug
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
    selection: &ModeSelection,
    mut nudges: Vec<ContractNudge>,
) -> Vec<ContractNudge> {
    if let Some(nudge) = file_context_changed_nudge(agent) {
        nudges.push(nudge);
    }
    if let Some(nudge) = stale_status_nudge(agent, turn, selection) {
        nudges.push(nudge);
    }
    nudges
}

fn file_context_changed_nudge(agent: &Agent) -> Option<ContractNudge> {
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    let paths = agent
        .runtime
        .tool_runtime
        .stale_file_context_paths(session_id);
    if paths.is_empty() {
        return None;
    }
    Some(ContractNudge::FileContextChanged(
        paths
            .into_iter()
            .map(|path| runtime_awareness::display_path(&path, &agent.runtime.working_dir))
            .collect(),
    ))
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

fn stale_status_nudge(
    agent: &Agent,
    turn: u32,
    selection: &ModeSelection,
) -> Option<ContractNudge> {
    if turn <= 2 || !selection.allows_status_updates() {
        return None;
    }
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    let has_existing_plan = agent.runtime.tool_runtime.plan_file(session_id).is_some();
    let update_status_visible = agent.tools.iter().any(|tool| {
        tool.name() == cersei_tools::tool_names::UPDATE_STATUS
            && model_visible_tool(selection, tool.as_ref(), has_existing_plan)
    });
    if !update_status_visible {
        return None;
    }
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
                    cersei_tools::status_update::StatusItemStatus::Failed => {
                        StatusItemState::Failed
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

pub(super) fn can_retry_assistant(retry_count: u32) -> bool {
    retry_count < ASSISTANT_RETRY_MAX_RETRIES
}

#[expect(
    clippy::too_many_arguments,
    reason = "retry wait needs explicit event, cancellation, and failure context"
)]
pub(super) async fn wait_before_assistant_retry(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
    retry_count: u32,
    error: &CerseiError,
    removed_from_active_context: bool,
) -> std::result::Result<(), ModelAttemptError> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(ModelAttemptError::Cancelled { graceful: false });
    }
    if graceful_cancel.is_cancelled() {
        return Err(ModelAttemptError::Cancelled { graceful: true });
    }
    let delay = assistant_retry_wait_duration(error, retry_count);
    tracing::warn!(
        error = %error,
        retry_count,
        max_retries = ASSISTANT_RETRY_MAX_RETRIES,
        retry_delay_ms = delay.as_millis(),
        removed_from_active_context,
        "model attempt failed with retryable provider error; retrying assistant turn"
    );
    emit_agent_event(
        agent,
        event_tx,
        SessionEvent::Run(crate::events::RunEvent::ModelRetryScheduled(
            crate::events::ModelRetryScheduled {
                attempt: retry_count,
                max_attempts: ASSISTANT_RETRY_MAX_RETRIES,
                delay,
                retry_after: error.retry_after(),
                reason: error.to_string(),
                removed_from_active_context,
            },
        )),
    )
    .await;
    tokio::select! {
        () = tokio::time::sleep(delay) => Ok(()),
        () = agent.runtime.cancel_token.cancelled() => {
            Err(ModelAttemptError::Cancelled { graceful: false })
        }
        () = run_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled { graceful: false })
        }
        () = graceful_cancel.cancelled() => {
            Err(ModelAttemptError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),
            })
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            Err(ModelAttemptError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),
            })
        }
    }
}

fn assistant_retry_delay(retry_count: u32) -> Duration {
    let factor = 2u32.saturating_pow(retry_count.saturating_sub(1));
    ASSISTANT_RETRY_BASE_DELAY
        .saturating_mul(factor)
        .min(ASSISTANT_RETRY_MAX_DELAY)
}

fn assistant_retry_wait_duration(error: &CerseiError, retry_count: u32) -> Duration {
    error.retry_after().map_or_else(
        || assistant_retry_delay(retry_count),
        |delay| delay.min(ASSISTANT_RETRY_MAX_DELAY),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{
        CompletionStream, Provider, ProviderCacheHintPolicy, ProviderCapabilities,
    };

    struct NoopProvider;
    struct CacheProvider(&'static str);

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

    #[async_trait]
    impl Provider for CacheProvider {
        fn name(&self) -> &str {
            self.0
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
            ProviderCacheHintPolicy::openai_responses()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(cersei_types::CerseiError::Provider(
                "cache provider should not run".to_string(),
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
        Agent::builder()
            .provider(NoopProvider)
            .tools(tools)
            .auto_compact(false)
            .build_sync()
            .expect("coding planning agent should build")
    }

    fn cache_agent(
        provider_name: &'static str,
        model: &str,
        system_prompt: Option<&str>,
        tools: Vec<Box<dyn cersei_tools::Tool>>,
    ) -> Agent {
        let mut builder = Agent::builder()
            .provider(CacheProvider(provider_name))
            .model(model)
            .tools(tools)
            .working_dir("/repo")
            .auto_compact(false)
            .cache_environment_bit("project_trusted", "true");
        if let Some(system_prompt) = system_prompt {
            builder = builder.system_prompt(system_prompt);
        }
        builder.build_sync().expect("cache agent should build")
    }

    fn request_for(agent: &Agent) -> CompletionRequest {
        let mut guidance = GuidanceQueue::new();
        let turn_mode = match agent.mode() {
            crate::SessionMode::Build => TurnMode::Build(BuildSubmode::Code),
            crate::SessionMode::Plan => TurnMode::Plan,
        };
        let selection = selection_for(turn_mode);
        build_completion_request(agent, 0, Vec::new(), &mut guidance, &selection).request
    }

    fn selection_for(turn_mode: TurnMode) -> ModeSelection {
        ModeSelection::single(turn_mode)
    }

    fn runtime_context() -> RuntimePromptContext {
        RuntimePromptContext::new(1, None, Duration::ZERO)
    }

    fn has_tool(request: &CompletionRequest, name: &str) -> bool {
        request.tools.iter().any(|tool| tool.name == name)
    }

    fn cache_family_for(agent: &Agent, turn_mode: TurnMode) -> String {
        let mut guidance = GuidanceQueue::new();
        let selection = selection_for(turn_mode);
        build_completion_request(agent, 0, Vec::new(), &mut guidance, &selection)
            .request
            .options
            .cache_hints
            .cache_family
            .expect("cache family should be set")
    }

    fn cache_family_for_selection(agent: &Agent, selection: &ModeSelection) -> String {
        let mut guidance = GuidanceQueue::new();
        build_completion_request(agent, 0, Vec::new(), &mut guidance, selection)
            .request
            .options
            .cache_hints
            .cache_family
            .expect("cache family should be set")
    }

    #[test]
    fn runtime_awareness_is_request_local_context() {
        let agent = cache_agent(
            "cache-a",
            "model-a",
            Some("project rules"),
            cersei_tools::coding(),
        );
        let selection = selection_for(TurnMode::Build(BuildSubmode::Code));
        let bundle = build_completion_request_with_nudges(
            &agent,
            vec![Message::user("implement the fix")],
            Vec::new(),
            &selection,
            Some(RuntimePromptContext::new(
                3,
                Some(10),
                Duration::from_secs(42),
            )),
        );
        let system = bundle.request.system.as_deref().expect("system prompt");
        let runtime_context = bundle
            .request
            .request_context
            .as_deref()
            .expect("runtime context should be request-local");

        assert!(!system.contains("<runtime_awareness>"));
        assert_eq!(bundle.request.messages.len(), 1);
        assert!(runtime_context.contains("<runtime_awareness>"));
        assert!(runtime_context.contains("turn 3/10"));
        assert!(runtime_context.contains("elapsed 42s"));
        assert!(runtime_context.contains("turns_after_current 7"));
    }

    #[test]
    fn stable_memory_snapshot_is_injected_by_default() {
        let temp = tempfile::tempdir().expect("tempdir");
        let memory = cersei_memory::MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
        memory
            .write_memory(cersei_memory::MemoryWriteRequest::user(
                "user.preference.editor",
                "Prefers helix for Rust editing.",
                cersei_memory::MemoryScope::Global,
                None,
                None,
            ))
            .expect("memory write succeeds");
        memory
            .write_memory(cersei_memory::MemoryWriteRequest::user(
                "user.preference.formatter",
                "Uses prettier for web formatting.",
                cersei_memory::MemoryScope::Global,
                None,
                None,
            ))
            .expect("memory write succeeds");
        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .session_id("session-a")
            .mimir_memory(memory.clone())
            .auto_compact(false)
            .build_sync()
            .expect("agent builds");
        let selection = selection_for(TurnMode::Build(BuildSubmode::Code));

        let editor = build_completion_request_with_nudges(
            &agent,
            vec![Message::user(
                "which editor preference matters here: helix?",
            )],
            Vec::new(),
            &selection,
            Some(runtime_context()),
        );
        let formatter = build_completion_request_with_nudges(
            &agent,
            vec![Message::user(
                "which formatter preference matters here: prettier?",
            )],
            Vec::new(),
            &selection,
            Some(runtime_context()),
        );
        let editor_system = editor.request.system.as_deref().expect("system prompt");
        let formatter_system = formatter.request.system.as_deref().expect("system prompt");
        assert!(editor_system.contains("## Memory"));
        assert!(editor_system.contains("helix"));
        assert!(editor_system.contains("prettier"));
        assert!(formatter_system.contains("helix"));
        assert!(formatter_system.contains("prettier"));
        assert_eq!(
            editor.request.options.cache_hints.cache_family,
            formatter.request.options.cache_hints.cache_family,
            "stable memory snapshot must not change by prompt text"
        );

        memory
            .append_daily_log(
                cersei_memory::DailyLogRequest::user("Fresh daily note", None, None),
                true,
            )
            .expect("daily write succeeds");
        let after_daily = build_completion_request_with_nudges(
            &agent,
            vec![Message::user("daily")],
            Vec::new(),
            &selection,
            Some(runtime_context()),
        );
        assert!(
            !after_daily
                .request
                .system
                .as_deref()
                .unwrap_or_default()
                .contains("Fresh daily note"),
            "daily writes should not dirty the stable snapshot"
        );
    }

    #[test]
    fn cache_family_is_stable_for_repeated_same_mode_turns() {
        let agent = cache_agent(
            "cache-a",
            "model-a",
            Some("project rules"),
            cersei_tools::coding(),
        );
        let mode = TurnMode::Build(BuildSubmode::Code);

        let first = cache_family_for(&agent, mode);
        let second = cache_family_for(&agent, mode);

        assert_eq!(first, second);
    }

    #[test]
    fn openai_responses_cache_policy_sets_provider_session_id() {
        let agent = Agent::builder()
            .provider(CacheProvider("openai"))
            .model("gpt-5.5")
            .tools(cersei_tools::coding())
            .working_dir("/repo")
            .session_id("session-a")
            .auto_compact(false)
            .cache_environment_bit("project_trusted", "true")
            .build_sync()
            .expect("cache agent should build");

        let request = request_for(&agent);

        assert!(request.options.cache_hints.cache_family.is_some());
        assert!(
            request
                .options
                .cache_hints
                .provider_session_id
                .as_deref()
                .is_some_and(|session_id| session_id.starts_with("mimir-"))
        );
    }

    #[test]
    fn cache_family_changes_for_mode_tools_prompt_model_or_provider() {
        let base = cache_agent(
            "cache-a",
            "model-a",
            Some("project rules"),
            cersei_tools::coding(),
        );
        let base_family = cache_family_for(&base, TurnMode::Build(BuildSubmode::Code));

        let chat_family = cache_family_for(&base, TurnMode::Build(BuildSubmode::Chat));
        let tools_family = cache_family_for(
            &cache_agent(
                "cache-a",
                "model-a",
                Some("project rules"),
                cersei_tools::planning(),
            ),
            TurnMode::Build(BuildSubmode::Code),
        );
        let prompt_family = cache_family_for(
            &cache_agent(
                "cache-a",
                "model-a",
                Some("different project rules"),
                cersei_tools::coding(),
            ),
            TurnMode::Build(BuildSubmode::Code),
        );
        let model_family = cache_family_for(
            &cache_agent(
                "cache-a",
                "model-b",
                Some("project rules"),
                cersei_tools::coding(),
            ),
            TurnMode::Build(BuildSubmode::Code),
        );
        let provider_family = cache_family_for(
            &cache_agent(
                "cache-b",
                "model-a",
                Some("project rules"),
                cersei_tools::coding(),
            ),
            TurnMode::Build(BuildSubmode::Code),
        );

        assert_ne!(base_family, chat_family);
        assert_ne!(base_family, tools_family);
        assert_ne!(base_family, prompt_family);
        assert_ne!(base_family, model_family);
        assert_ne!(base_family, provider_family);
    }

    #[test]
    fn cache_family_changes_for_selected_mode_set() {
        let agent = cache_agent(
            "cache-a",
            "model-a",
            Some("project rules"),
            cersei_tools::coding(),
        );
        let selected = TurnMode::Build(BuildSubmode::Code);
        let single = selection_for(selected);
        let code_task = ModeSelection::code_task();

        assert_ne!(
            cache_family_for_selection(&agent, &single),
            cache_family_for_selection(&agent, &code_task)
        );
    }

    #[test]
    fn build_mode_request_excludes_plan_only_tools_and_plan_instructions() {
        let agent = planning_agent();

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(!has_tool(&request, "submit_plan"));
        assert!(!has_tool(&request, cersei_tools::tool_names::SUBMIT));
        assert!(!has_tool(
            &request,
            cersei_tools::tool_names::INTERMEDIATE_ANSWER
        ));
        assert!(!system.contains("Planning only"));
        assert!(!system.contains("call submit"));
        assert!(system.contains("### INTERACTION MODES & WORKFLOW"));
        assert!(!system.contains("<COMMAND>"));
        assert!(!system.contains("<UPDATE>"));
    }

    #[test]
    fn code_submode_request_allows_source_editing_tools() {
        let agent = coding_planning_agent();

        let request = request_for(&agent);

        assert!(has_tool(&request, cersei_tools::tool_names::CREATE));
        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
    }

    #[test]
    fn chat_submode_request_keeps_build_tools_but_prompts_chat_constraints() {
        let agent = coding_planning_agent();
        let mut guidance = GuidanceQueue::new();

        let request = build_completion_request(
            &agent,
            0,
            Vec::new(),
            &mut guidance,
            &selection_for(TurnMode::Build(BuildSubmode::Chat)),
        )
        .request;
        let system = request.system.as_deref().unwrap_or_default();

        assert!(has_tool(&request, cersei_tools::tool_names::WEB_FETCH));
        assert!(has_tool(&request, cersei_tools::tool_names::READ_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::SHELL));
        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("### TOOL USAGE RULES"));
        assert!(system.contains("Immediately answer in the final assistant response"));
        assert!(system.contains("[CHAT]"));
    }

    #[test]
    fn run_verify_submode_keeps_build_tools_but_prompts_no_edits() {
        let agent = coding_planning_agent();
        let mut guidance = GuidanceQueue::new();

        let request = build_completion_request(
            &agent,
            0,
            Vec::new(),
            &mut guidance,
            &selection_for(TurnMode::Build(BuildSubmode::RunVerify)),
        )
        .request;
        let system = request.system.as_deref().unwrap_or_default();

        assert!(has_tool(&request, cersei_tools::tool_names::SHELL));
        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("[RUN_VERIFY]"));
        assert!(system.contains("no project modifications"));
    }

    #[test]
    fn fast_code_submode_keeps_build_tools_but_prompts_fast_constraints() {
        let agent = coding_planning_agent();
        let mut guidance = GuidanceQueue::new();

        let request = build_completion_request(
            &agent,
            0,
            Vec::new(),
            &mut guidance,
            &selection_for(TurnMode::Build(BuildSubmode::FastCode)),
        )
        .request;
        let system = request.system.as_deref().unwrap_or_default();

        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("[FAST_CODE]"));
        assert!(system.contains("no status updates"));
    }

    #[test]
    fn plan_session_request_exposes_submit_and_intermediate_answer() {
        let agent = planning_agent();
        agent.set_mode(crate::SessionMode::Plan);

        let request = request_for(&agent);
        let system = request
            .system
            .as_deref()
            .expect("plan mode should add system instructions");

        assert!(!has_tool(&request, "submit_plan"));
        assert!(has_tool(&request, cersei_tools::tool_names::SUBMIT));
        assert!(has_tool(
            &request,
            cersei_tools::tool_names::INTERMEDIATE_ANSWER
        ));
        assert!(!has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("## Mode Contract"));
        assert!(!system.contains("<mode_contract>"));
        assert!(system.contains("You are operating in [PLAN] mode."));
        assert!(system.contains("Use the submit tool to submit the `name`"));
        assert!(!system.contains("submit_plan"));
    }

    #[test]
    fn existing_plan_request_uses_artifact_prompt_with_empty_submit_schema() {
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

        assert!(system.contains("## EXISTING PLAN"));
        assert!(system.contains("/repo/.mimir/plans/session-plan.md"));
        assert!(system.contains("call the submit tool **without any parameters**"));
        assert!(!system.contains("submit_plan"));
        assert!(!has_tool(&request, "submit_plan"));
        let submit = request
            .tools
            .iter()
            .find(|tool| tool.name == cersei_tools::tool_names::SUBMIT)
            .expect("existing plan request should expose submit");
        assert_eq!(
            submit.input_schema,
            cersei_tools::submit::existing_plan_submit_schema()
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
    fn request_warns_when_tracked_file_changed_outside_mimir() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("sample.txt");
        std::fs::write(&file, "old\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::file_read::ReadFileTool)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.runtime.tool_runtime.record_file_context(
            agent.session_id(),
            &file,
            "old\n",
            cersei_tools::FileContextSource::ReadTool,
        );
        std::fs::write(&file, "changed\n").expect("external edit should be written");

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(system.contains("[FILE_STATE_ALERT]"));
        assert!(system.contains("sample.txt"));
        assert!(system.contains("read_file with include_anchors=true"));
        assert!(system.contains("Cached file context"));
    }

    #[tokio::test]
    async fn request_warns_after_reload_when_persisted_file_context_changed() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let sessions = temp.path().join("sessions");
        let file = temp.path().join("sample.txt");
        std::fs::write(&file, "old\n").expect("fixture should be written");
        let memory = cersei_memory::JsonlSessionStore::with_cwd(&sessions, temp.path());
        memory
            .checkpoint(
                "session-a",
                &[Message::user("hello")],
                &[cersei_memory::SessionFileContextRecord {
                    path: file.to_string_lossy().into_owned(),
                    content_fingerprint: cersei_tools::file_context::sha256_hex(b"old\n"),
                    source: cersei_memory::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                }],
            )
            .await
            .expect("session context should be checkpointed");
        std::fs::write(&file, "changed\n").expect("external edit should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::file_read::ReadFileTool)
            .memory(cersei_memory::JsonlSessionStore::with_cwd(
                &sessions,
                temp.path(),
            ))
            .session_id("session-a")
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");

        super::super::history::load_session_history_silent(&agent)
            .await
            .expect("history should load");

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();
        let reloaded = cersei_memory::JsonlSessionStore::with_cwd(&sessions, temp.path())
            .load_transcript("session-a")
            .await
            .expect("transcript should load");

        assert!(system.contains("[FILE_STATE_ALERT]"));
        assert!(system.contains("sample.txt"));
        assert!(reloaded.entries.iter().any(|entry| {
            entry.file_context().is_some_and(|context| {
                context.source == cersei_memory::SessionFileContextSource::UserEdited
                    && context.requires_reread
            })
        }));
    }

    #[test]
    fn assistant_retry_wait_honors_and_caps_retry_after() {
        let retry_after = CerseiError::RateLimit {
            retry_after: Some(Duration::from_secs(2)),
        };
        assert_eq!(
            assistant_retry_wait_duration(&retry_after, 4),
            Duration::from_secs(2)
        );

        let excessive_retry_after = CerseiError::RateLimit {
            retry_after: Some(Duration::from_mins(2)),
        };
        assert_eq!(
            assistant_retry_wait_duration(&excessive_retry_after, 1),
            ASSISTANT_RETRY_MAX_DELAY
        );

        assert_eq!(
            assistant_retry_wait_duration(
                &CerseiError::Provider("HTTP 503: overloaded".to_string()),
                1
            ),
            Duration::from_secs(2)
        );
        assert_eq!(
            assistant_retry_wait_duration(
                &CerseiError::Provider("HTTP 503: overloaded".to_string()),
                2
            ),
            Duration::from_secs(4)
        );
    }
}
