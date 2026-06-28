use std::{
    fmt::Write as _,
    path::Path,
    time::{Duration, SystemTime},
};

use cersei_provider::{CompletionRequest, CompletionResponse, PromptCacheHints, StreamAccumulator};
use cersei_types::{
    CerseiError, ContentBlock, Message, MessageContent, MessageMetadata, StopReason, StreamEvent,
    Usage,
};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, SessionMode,
    contract::{
        AgentContractOptions, ContractBlock, ContractNudge, StatusItem, StatusItemState,
        StatusUpdate, render_agent_contract,
    },
    events::{AgentControl, SessionEvent},
    plan_worker::{PlanPromptContext, PlanWorker},
    turn_mode::{BuildSubmode, ModeSelection, TurnMode, tool_policy as turn_tool_policy},
};

#[cfg(test)]
use super::guidance::GuidanceQueue;
use super::{cancel, context_events::emit_agent_event};

const PROVIDER_MAX_RETRIES: u32 = 5;
const PROVIDER_MAX_RETRY_AFTER: Duration = Duration::from_mins(1);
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
pub(super) struct StreamCollectionError {
    pub(super) error: CerseiError,
    pub(super) replay_safe: bool,
}

#[derive(Debug)]
pub(super) enum StreamOpenError {
    Cancelled { graceful: bool },
    Error(CerseiError),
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
    build_completion_request_with_nudges(agent, messages, nudges, selection)
}

pub(super) fn build_completion_request_with_nudges(
    agent: &Agent,
    messages: Vec<Message>,
    nudges: Vec<ContractNudge>,
    selection: &ModeSelection,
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
        &contract_options_for_turn(agent, nudges, selection),
        tool_contracts,
    );
    let cache_hints = prompt_cache_hints(agent, &model, selection, &contract);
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
                cache_hints,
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

pub(super) async fn open_stream_with_retry(
    agent: &Agent,
    request: CompletionRequest,
    event_tx: &mpsc::Sender<SessionEvent>,
    control_rx: &mut mpsc::Receiver<AgentControl>,
    run_cancel: &CancellationToken,
    graceful_cancel: &CancellationToken,
) -> std::result::Result<(mpsc::Receiver<StreamEvent>, StreamAccumulator), StreamOpenError> {
    let mut retry_count = 0u32;

    loop {
        if cancel::hard_cancelled(agent, run_cancel) {
            return Err(StreamOpenError::Cancelled { graceful: false });
        }
        if graceful_cancel.is_cancelled() {
            return Err(StreamOpenError::Cancelled { graceful: true });
        }
        let complete_result = tokio::select! {
            result = agent.provider.complete(request.clone()) => result,
            () = agent.runtime.cancel_token.cancelled() => {
                return Err(StreamOpenError::Cancelled { graceful: false });
            }
            () = run_cancel.cancelled() => {
                return Err(StreamOpenError::Cancelled { graceful: false });
            }
            () = graceful_cancel.cancelled() => {
                return Err(StreamOpenError::Cancelled {
                    graceful: !cancel::hard_cancelled(agent, run_cancel),
                });
            }
            control = control_rx.recv() => {
                if matches!(control, Some(AgentControl::Cancel)) {
                    graceful_cancel.cancel();
                } else {
                    run_cancel.cancel();
                }
                return Err(StreamOpenError::Cancelled {
                    graceful: matches!(control, Some(AgentControl::Cancel))
                        && !cancel::hard_cancelled(agent, run_cancel),
                });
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
                    graceful_cancel,
                    retry_count,
                    &error,
                )
                .await?;
            }
            Err(error) => return Err(StreamOpenError::Error(error)),
        }
    }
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

pub(super) async fn collect_stream_response(
    agent: &Agent,
    mut rx: mpsc::Receiver<StreamEvent>,
    mut accumulator: StreamAccumulator,
    context: StreamRequestContext<'_>,
) -> std::result::Result<CompletionResponse, StreamCollectionError> {
    let StreamRequestContext {
        event_tx,
        control_rx,
        run_cancel,
        graceful_cancel,
        model,
    } = context;
    let mut saw_model_progress = false;

    loop {
        if cancel::hard_cancelled(agent, run_cancel) {
            return Err(StreamCollectionError {
                error: CerseiError::Cancelled,
                replay_safe: false,
            });
        }
        tokio::select! {
            event = rx.recv() => {
                let Some(event) = event else {
                    break;
                };

                let progress_before_event = saw_model_progress;
                saw_model_progress |= stream_event_has_model_progress(&event);
                process_stream_event(agent, event_tx, &event, progress_before_event).await?;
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
            () = graceful_cancel.cancelled() => {
                if cancel::hard_cancelled(agent, run_cancel) {
                    return Err(StreamCollectionError {
                        error: CerseiError::Cancelled,
                        replay_safe: false,
                    });
                }
                return accumulator
                    .into_cancelled_response(model)
                    .map_err(|error| StreamCollectionError {
                        error,
                        replay_safe: false,
                    });
            }
            control = control_rx.recv() => {
                if matches!(control, Some(AgentControl::Cancel)) {
                    graceful_cancel.cancel();
                    if cancel::hard_cancelled(agent, run_cancel) {
                        return Err(StreamCollectionError {
                            error: CerseiError::Cancelled,
                            replay_safe: false,
                        });
                    }
                    return accumulator
                        .into_cancelled_response(model)
                        .map_err(|error| StreamCollectionError {
                            error,
                            replay_safe: false,
                        });
                }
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

async fn process_stream_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    event: &StreamEvent,
    progress_before_event: bool,
) -> std::result::Result<(), StreamCollectionError> {
    match event {
        StreamEvent::TextDelta { text, .. } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::TextDelta(text.clone()),
            )
            .await;
            Ok(())
        }
        StreamEvent::ThinkingDelta { thinking, .. } => {
            emit_session_stream_event(
                agent,
                event_tx,
                crate::events::StreamEvent::ThinkingDelta(thinking.clone()),
            )
            .await;
            Ok(())
        }
        StreamEvent::Error {
            message,
            retryable,
            retry_after,
        } => Err(StreamCollectionError {
            error: CerseiError::ProviderStream {
                message: message.clone(),
                retryable: *retryable,
                retry_after: *retry_after,
            },
            replay_safe: *retryable && !progress_before_event,
        }),
        StreamEvent::MessageStart { .. }
        | StreamEvent::ContentBlockStart { .. }
        | StreamEvent::InputJsonDelta { .. }
        | StreamEvent::ThinkingSignatureDelta { .. }
        | StreamEvent::ContentBlockStop { .. }
        | StreamEvent::MessageDelta { .. }
        | StreamEvent::MessageStop
        | StreamEvent::Ping => Ok(()),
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
    selection: &ModeSelection,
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
        status_update: status_update(agent, session_id),
        plan_context: plan_prompt_context(agent, session_id),
        brainstorm_spec_path: Some(brainstorm_spec_path(agent, session_id)),
        nudges,
        has_auto_compact: agent.runtime.auto_compact,
        available_skills: agent.runtime.available_skills.clone(),
        ..Default::default()
    }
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
    if let Some(nudge) = investigation_progress_nudge(agent, selection) {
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
            .map(|path| display_context_path(&path, &agent.runtime.working_dir))
            .collect(),
    ))
}

fn display_context_path(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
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
    agent
        .runtime
        .tool_runtime
        .get_status_update(session_id)?
        .items
        .iter()
        .any(|item| !item.status.is_terminal())
        .then_some(ContractNudge::StaleStatus)
}

fn investigation_progress_nudge(agent: &Agent, selection: &ModeSelection) -> Option<ContractNudge> {
    const INVESTIGATION_WINDOW: usize = 5;

    let messages = agent.conversation.messages.lock();
    let tool_names = recent_completed_tool_result_names(&messages, INVESTIGATION_WINDOW);

    if tool_names.len() < INVESTIGATION_WINDOW
        || !tool_names.iter().all(|name| is_investigation_tool(name))
    {
        return None;
    }

    match selection.session_mode() {
        SessionMode::Plan => Some(ContractNudge::InvestigationProgressPlan),
        SessionMode::Build
            if selection.contains(TurnMode::Build(BuildSubmode::Brainstorm))
                || selection.contains(TurnMode::Build(BuildSubmode::Code))
                || selection.contains(TurnMode::Build(BuildSubmode::Setup))
                || selection.contains(TurnMode::Build(BuildSubmode::Niche)) =>
        {
            Some(ContractNudge::InvestigationProgressBuild)
        }
        SessionMode::Build => None,
    }
}

fn recent_completed_tool_result_names(messages: &[Message], limit: usize) -> Vec<&str> {
    let mut names = Vec::new();
    for (index, message) in messages.iter().enumerate().rev() {
        let Message::ToolResult(result) = message else {
            continue;
        };
        if result.is_error || !tool_result_has_tool_use(messages, index, &result.tool_call_id) {
            continue;
        }
        names.push(result.tool_name.as_str());
        if names.len() >= limit {
            break;
        }
    }
    names
}

fn tool_result_has_tool_use(messages: &[Message], result_index: usize, tool_call_id: &str) -> bool {
    let mut assistant_index = result_index;
    while assistant_index > 0
        && matches!(
            messages.get(assistant_index - 1),
            Some(Message::ToolResult(_))
        )
    {
        assistant_index -= 1;
    }
    assistant_index
        .checked_sub(1)
        .and_then(|index| messages.get(index))
        .and_then(Message::content)
        .is_some_and(|content| match content {
            MessageContent::Blocks(blocks) => blocks.iter().any(
                |block| matches!(block, ContentBlock::ToolCall { id, .. } if id == tool_call_id),
            ),
            MessageContent::Text(_) => false,
        })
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
    ]
    .contains(&name)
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
    graceful_cancel: &CancellationToken,
    retry_count: u32,
    error: &CerseiError,
) -> std::result::Result<(), StreamOpenError> {
    if cancel::hard_cancelled(agent, run_cancel) {
        return Err(StreamOpenError::Cancelled { graceful: false });
    }
    if graceful_cancel.is_cancelled() {
        return Err(StreamOpenError::Cancelled { graceful: true });
    }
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
        () = agent.runtime.cancel_token.cancelled() => {
            Err(StreamOpenError::Cancelled { graceful: false })
        }
        () = run_cancel.cancelled() => {
            Err(StreamOpenError::Cancelled { graceful: false })
        }
        () = graceful_cancel.cancelled() => {
            Err(StreamOpenError::Cancelled {
                graceful: !cancel::hard_cancelled(agent, run_cancel),
            })
        }
        control = control_rx.recv() => {
            if matches!(control, Some(AgentControl::Cancel)) {
                graceful_cancel.cancel();
            } else {
                run_cancel.cancel();
            }
            Err(StreamOpenError::Cancelled {
                graceful: matches!(control, Some(AgentControl::Cancel))
                    && !cancel::hard_cancelled(agent, run_cancel),
            })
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
    use cersei_memory::Memory as _;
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

    fn push_successful_tool_pair(agent: &Agent, id: &str, tool_name: &str) {
        let mut messages = agent.conversation.messages.lock();
        messages.push(Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: id.to_string(),
            name: tool_name.to_string(),
            arguments: serde_json::json!({}),
            provider_data: serde_json::Value::Null,
        }]));
        messages.push(Message::tool_result(id, tool_name, "ok", false));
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
        assert!(has_tool(&request, cersei_tools::tool_names::BASH));
        assert!(has_tool(&request, cersei_tools::tool_names::EDIT_FILE));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("## Tool Use"));
        assert!(system.contains("Use web lookup only"));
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

        assert!(has_tool(&request, cersei_tools::tool_names::BASH));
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
        assert!(has_tool(&request, cersei_tools::tool_names::REPLACE_SYMBOL));
        assert!(has_tool(&request, cersei_tools::tool_names::UPDATE_STATUS));
        assert!(system.contains("[FAST_CODE]"));
        assert!(system.contains("no status updates"));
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
            push_successful_tool_pair(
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
            push_successful_tool_pair(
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
        let memory = cersei_memory::JsonlMemory::with_cwd(&sessions, temp.path());
        memory
            .store("session-a", &[Message::user("hello")])
            .await
            .expect("session message should be stored");
        memory
            .append_file_context(
                "session-a",
                cersei_memory::SessionFileContextRecord {
                    path: file.to_string_lossy().into_owned(),
                    content_fingerprint: cersei_tools::file_context::sha256_hex(b"old\n"),
                    source: cersei_memory::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                    requires_reread: false,
                },
            )
            .await
            .expect("file context should be stored");
        std::fs::write(&file, "changed\n").expect("external edit should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::file_read::ReadFileTool)
            .memory(cersei_memory::JsonlMemory::with_cwd(&sessions, temp.path()))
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
        let reloaded = cersei_memory::JsonlMemory::with_cwd(&sessions, temp.path())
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
    fn request_does_not_nudge_when_status_update_interrupts_investigation_run() {
        let agent = planning_agent();
        for index in 0..4 {
            push_successful_tool_pair(
                &agent,
                &format!("read-{index}"),
                cersei_tools::tool_names::READ_FILE,
            );
        }
        push_successful_tool_pair(&agent, "status-1", cersei_tools::tool_names::UPDATE_STATUS);

        let request = request_for(&agent);
        let system = request.system.as_deref().unwrap_or_default();

        assert!(!system.contains("last five successful tool calls"));
    }

    #[test]
    fn request_does_not_nudge_from_orphan_investigation_results() {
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
