use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use cersei_hooks::{HookAction, HookContext, HookEvent, HookToolResult};
use cersei_tools::{
    RetrievalKind, ToolContext, ToolOutputProfile, ToolResult, ToolRetryPolicy,
    permissions::PermissionDecision,
};
use cersei_types::{ContentBlock, Message, PlanProposal, ToolResultContent};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, SessionMode, ToolCallRecord, compact, events::AgentEvent};

use super::tool_policy::{self, ToolInvocationOrigin};

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;
const MAX_HEAD_LINES: usize = 80;
const MAX_TAIL_LINES: usize = 80;
const MAX_SINGLE_RESULT_CHARS: usize = 20_000;
const STRUCTURED_BUDGET_ANCHORS: usize = 6;
const STRUCTURED_CAP_ANCHORS: usize = 8;
const RECENT_SOURCE_RESULT_KEEP: usize = 4;
const MIN_BUDGET_COMPACTION_CHARS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetCompactionTier {
    Generic,
    Retrieval,
    SourceUnprotected,
    SourceProtected,
}

#[derive(Debug, Clone)]
pub(super) struct ToolResultCompaction {
    pub(super) tool_name: String,
    pub(super) original_len: usize,
    pub(super) compacted_len: usize,
    pub(super) strategy: &'static str,
    pub(super) profile_kind: &'static str,
}

pub(super) struct ToolExecutionState {
    tool_ctx: ToolContext,
    files_read: HashSet<String>,
    tool_error_counts: HashMap<String, u32>,
    plan_submitted: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        let plan_submitted = has_prior_plan_submission(&agent.conversation.messages.lock());
        Self {
            tool_ctx: ToolContext {
                working_dir: agent.runtime.working_dir.clone(),
                session_id: agent
                    .conversation
                    .session_id
                    .clone()
                    .expect("agent session id is assigned during build"),
                permission_scope_id: agent.runtime.permission_scope_id.clone(),
                cancel_token,
                permissions: Arc::clone(&agent.runtime.permission_policy),
                permission_grants: agent.runtime.permission_grants.clone(),
                task_store: agent.runtime.task_store.clone(),
                tool_runtime: agent.runtime.tool_runtime.clone(),
                cost_tracker: Arc::clone(&agent.runtime.cost_tracker),
                mcp_manager: agent.integrations.mcp_manager.clone(),
                extensions: cersei_tools::Extensions::default(),
            },
            files_read: HashSet::new(),
            tool_error_counts: HashMap::new(),
            plan_submitted,
        }
    }
}

pub fn apply_tool_result_budget(messages: &mut [Message], budget_chars: usize) {
    let _ = apply_tool_result_budget_with_report(messages, budget_chars);
}

pub(super) fn apply_tool_result_budget_with_report(
    messages: &mut [Message],
    budget_chars: usize,
) -> Vec<ToolResultCompaction> {
    let total: usize = messages
        .iter()
        .map(|message| match message {
            Message::ToolResult(tool_result) => tool_result_content_len(&tool_result.content),
            Message::User(_) | Message::Assistant(_) | Message::System(_) => 0,
        })
        .sum();

    if total <= budget_chars {
        return Vec::new();
    }

    let truncatable_end = compact::recent_messages_start(messages, 6);
    let protected_source_results = protected_source_result_indices(messages, truncatable_end);
    let mut freed = 0usize;
    let target_free = total - budget_chars;
    let mut compacted_results = Vec::new();

    for tier in [
        BudgetCompactionTier::Generic,
        BudgetCompactionTier::Retrieval,
        BudgetCompactionTier::SourceUnprotected,
        BudgetCompactionTier::SourceProtected,
    ] {
        for (index, message) in messages[..truncatable_end].iter_mut().enumerate() {
            if freed >= target_free {
                break;
            }
            if let Message::ToolResult(tool_result) = message {
                let protected = protected_source_results.contains(&index);
                if let Some(compaction) =
                    compact_tool_result_for_budget(tool_result, tier, protected)
                {
                    freed = freed.saturating_add(
                        compaction
                            .original_len
                            .saturating_sub(compaction.compacted_len),
                    );
                    compacted_results.push(compaction);
                }
            }
        }
        if freed >= target_free {
            break;
        }
    }

    compacted_results
}

fn protected_source_result_indices(messages: &[Message], truncatable_end: usize) -> HashSet<usize> {
    messages[..truncatable_end]
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, message)| match message {
            Message::ToolResult(tool_result) => {
                let profile = tool_output_profile(&tool_result.details);
                is_source_bearing_profile(&profile).then_some(index)
            }
            Message::User(_) | Message::Assistant(_) | Message::System(_) => None,
        })
        .take(RECENT_SOURCE_RESULT_KEEP)
        .collect()
}

fn compact_tool_result_for_budget(
    tool_result: &mut cersei_types::ToolResultMessage,
    tier: BudgetCompactionTier,
    protected_source: bool,
) -> Option<ToolResultCompaction> {
    let size = tool_result_content_len(&tool_result.content);
    if size <= MIN_BUDGET_COMPACTION_CHARS {
        return None;
    }

    let profile = tool_output_profile(&tool_result.details);
    if !budget_tier_matches(tier, &profile, protected_source) {
        return None;
    }

    let profile_kind = profile.diagnostic_kind();
    let (replacement, strategy) = if let Some(replacement) =
        profile.compact_replacement(&tool_result.tool_name, STRUCTURED_BUDGET_ANCHORS)
    {
        if replacement.len() >= size {
            return None;
        }
        (replacement, "structured-budget-profile")
    } else {
        (
            "[truncated — re-read file if needed]".to_string(),
            "generic-marker",
        )
    };
    let replacement_len = replacement.len();
    log_tool_result_compaction(
        &tool_result.tool_name,
        size,
        replacement_len,
        strategy,
        profile_kind,
    );
    let compaction = ToolResultCompaction {
        tool_name: tool_result.tool_name.clone(),
        original_len: size,
        compacted_len: replacement_len,
        strategy,
        profile_kind,
    };
    tool_result.content = ToolResultContent::Text(replacement);
    Some(compaction)
}

fn budget_tier_matches(
    tier: BudgetCompactionTier,
    profile: &ToolOutputProfile,
    protected_source: bool,
) -> bool {
    match tier {
        BudgetCompactionTier::Generic => profile.is_generic(),
        BudgetCompactionTier::Retrieval => is_retrieval_profile(profile),
        BudgetCompactionTier::SourceUnprotected => {
            is_source_bearing_profile(profile) && !protected_source
        }
        BudgetCompactionTier::SourceProtected => is_source_bearing_profile(profile),
    }
}

fn is_retrieval_profile(profile: &ToolOutputProfile) -> bool {
    matches!(profile, ToolOutputProfile::Retrieval(_))
}

fn is_source_bearing_profile(profile: &ToolOutputProfile) -> bool {
    matches!(
        profile,
        ToolOutputProfile::FileRead { .. }
            | ToolOutputProfile::Retrieval(cersei_tools::RetrievalProfile {
                kind: RetrievalKind::Source,
                ..
            })
    )
}

pub(super) async fn execute_tool_calls(
    agent: &Agent,
    state: &mut ToolExecutionState,
    response_message: &Message,
    turn: u32,
    cumulative_cost_usd: f64,
    event_tx: &mpsc::Sender<AgentEvent>,
    tool_calls: &mut Vec<ToolCallRecord>,
) {
    let tool_use_blocks = tool_use_blocks(response_message);
    emit_tool_starts(agent, event_tx, &tool_use_blocks).await;

    let msg_count = agent.conversation.messages.lock().len();
    let results = run_tools_parallel(
        agent,
        &state.tool_ctx,
        &tool_use_blocks,
        turn,
        cumulative_cost_usd,
        msg_count,
        ToolInvocationOrigin::Model,
    )
    .await;
    run_post_tool_batch_hooks(agent, &results, turn, cumulative_cost_usd, msg_count).await;

    let mut result_blocks = Vec::new();
    for (tool_id, tool_name, tool_input, mut result, duration) in results {
        apply_read_before_edit_guard(state, &tool_name, &tool_input, &mut result);
        annotate_tool_error_counts(state, &tool_name, &tool_input, &mut result);
        emit_tool_end(
            agent, event_tx, state, &tool_name, &tool_id, &result, duration,
        )
        .await;

        let capped_content = capped_tool_result(agent, &tool_name, &tool_input, &result);
        let details = result.details();
        tool_calls.push(ToolCallRecord {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            result: result.content.clone(),
            is_error: result.is_error,
            duration,
        });
        result_blocks.push(Message::tool_result_with_details(
            tool_id,
            tool_name,
            ToolResultContent::Text(capped_content),
            result.is_error,
            details,
        ));
    }

    agent.conversation.messages.lock().extend(result_blocks);
}

fn tool_result_content_len(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } => text.len(),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => 0,
            })
            .sum(),
    }
}

#[cfg(test)]
fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn cap_tool_result(tool_name: &str, profile: &ToolOutputProfile, content: &str) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    if total_lines > MAX_HEAD_LINES + MAX_TAIL_LINES + 5 {
        if let Some(compacted) = profile.compact_replacement(tool_name, STRUCTURED_CAP_ANCHORS) {
            if compacted.len() < content.len() {
                log_tool_result_compaction(
                    tool_name,
                    content.len(),
                    compacted.len(),
                    "structured-cap-profile",
                    profile.diagnostic_kind(),
                );
                return compacted;
            }
            if !profile.is_generic() {
                return content.to_string();
            }
        }

        let head = lines[..MAX_HEAD_LINES].join("\n");
        let tail = lines[total_lines.saturating_sub(MAX_TAIL_LINES)..].join("\n");
        let omitted = total_lines - MAX_HEAD_LINES - MAX_TAIL_LINES;
        let capped = format!(
            "{head}\n\n[... {omitted} lines omitted ({total_lines} total). Pipe through `head` or `tail` for specific sections ...]\n\n{tail}"
        );
        log_tool_result_compaction(
            tool_name,
            content.len(),
            capped.len(),
            "generic-line-cap",
            profile.diagnostic_kind(),
        );
        return capped;
    }

    if content.len() > MAX_SINGLE_RESULT_CHARS {
        if let Some(compacted) = profile.compact_replacement(tool_name, STRUCTURED_CAP_ANCHORS) {
            if compacted.len() < content.len() {
                log_tool_result_compaction(
                    tool_name,
                    content.len(),
                    compacted.len(),
                    "structured-cap-profile",
                    profile.diagnostic_kind(),
                );
                return compacted;
            }
            if !profile.is_generic() {
                return content.to_string();
            }
        }

        let head_chars = MAX_SINGLE_RESULT_CHARS * 70 / 100;
        let tail_chars = MAX_SINGLE_RESULT_CHARS * 20 / 100;
        let head_end = char_boundary_at_or_before(content, head_chars);
        let tail_start =
            char_boundary_at_or_after(content, content.len().saturating_sub(tail_chars));
        let omitted = tail_start.saturating_sub(head_end);
        let capped = format!(
            "{}\n\n[... {omitted} chars omitted ...]\n\n{}",
            &content[..head_end],
            &content[tail_start..]
        );
        log_tool_result_compaction(
            tool_name,
            content.len(),
            capped.len(),
            "generic-char-cap",
            profile.diagnostic_kind(),
        );
        return capped;
    }

    content.to_string()
}

fn tool_output_profile(details: &serde_json::Value) -> ToolOutputProfile {
    ToolOutputProfile::from_details(details).unwrap_or_default()
}

fn log_tool_result_compaction(
    tool_name: &str,
    original_len: usize,
    compacted_len: usize,
    strategy: &'static str,
    profile_kind: &'static str,
) {
    tracing::debug!(
        target: "cersei_agent",
        tool = tool_name,
        original_len,
        compacted_len,
        strategy,
        profile_kind,
        "tool result compacted"
    );
}

fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_boundary_at_or_after(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index < content.len() && !content.is_char_boundary(index) {
        index += 1;
    }
    index
}

type ToolUseBlock = (String, String, serde_json::Value);
type ToolExecutionResult = (String, String, serde_json::Value, ToolResult, Duration);

pub(super) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
) -> ToolCallRecord {
    let state = ToolExecutionState::new(agent, agent.runtime.cancel_token.clone());
    let blocks = vec![(
        format!("user-{}", uuid::Uuid::new_v4()),
        tool_name,
        tool_input,
    )];
    let message_count = agent.conversation.messages.lock().len();
    let cumulative_cost_usd = agent
        .conversation
        .cumulative_usage
        .lock()
        .cost_usd
        .unwrap_or(0.0);
    let mut results = run_tools_parallel(
        agent,
        &state.tool_ctx,
        &blocks,
        0,
        cumulative_cost_usd,
        message_count,
        ToolInvocationOrigin::User,
    )
    .await;

    let Some((tool_id, tool_name, tool_input, result, duration)) = results.pop() else {
        return ToolCallRecord {
            name: String::new(),
            id: String::new(),
            input: serde_json::Value::Null,
            result: "Tool execution did not produce a result".to_string(),
            is_error: true,
            duration: Duration::default(),
        };
    };

    ToolCallRecord {
        name: tool_name,
        id: tool_id,
        input: tool_input,
        result: result.content,
        is_error: result.is_error,
        duration,
    }
}

fn tool_use_blocks(message: &Message) -> Vec<ToolUseBlock> {
    message
        .content_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => Some((id, name, arguments)),
            ContentBlock::Text { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}

async fn emit_tool_starts(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    tool_use_blocks: &[ToolUseBlock],
) {
    for (tool_id, tool_name, tool_input) in tool_use_blocks {
        let event = AgentEvent::ToolStart {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
        };
        emit_agent_event(agent, event_tx, event).await;
    }
}

async fn run_tools_parallel(
    agent: &Agent,
    tool_ctx: &ToolContext,
    tool_use_blocks: &[ToolUseBlock],
    turn: u32,
    cumulative_cost_usd: f64,
    message_count: usize,
    origin: ToolInvocationOrigin,
) -> Vec<ToolExecutionResult> {
    let futures = tool_use_blocks
        .iter()
        .map(|(tool_id, tool_name, tool_input)| {
            let request = ToolRunRequest {
                tool_id: tool_id.clone(),
                tool_name: tool_name.clone(),
                tool_input: tool_input.clone(),
                tool_ctx: tool_ctx.clone(),
                turn,
                cumulative_cost_usd,
                message_count,
                origin,
            };

            async move { run_single_tool(agent, request).await }
        })
        .collect::<Vec<_>>();

    futures::future::join_all(futures).await
}

struct ToolRunRequest {
    tool_id: String,
    tool_name: String,
    tool_input: serde_json::Value,
    tool_ctx: ToolContext,
    turn: u32,
    cumulative_cost_usd: f64,
    message_count: usize,
    origin: ToolInvocationOrigin,
}

async fn run_single_tool(agent: &Agent, request: ToolRunRequest) -> ToolExecutionResult {
    let start = Instant::now();
    let mut executed_input = request.tool_input.clone();
    let Some(tool) = lookup_tool(agent, &request.tool_name) else {
        let reason = format!("Unknown tool: {}", request.tool_name);
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::ContractRejected),
            start,
        );
    };

    if let Some(reason) = tool_policy::availability_denial(agent.mode(), tool, request.origin) {
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::PolicyDenied),
            start,
        );
    }

    if request.tool_ctx.cancel_token.is_cancelled() {
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error("Tool execution cancelled"),
            start,
        );
    }

    let pre_hook_request = tool_policy::permission_request(
        &request.tool_id,
        tool,
        &request.tool_name,
        request.tool_input.clone(),
        &request.tool_ctx,
    );
    if let Some(reason) =
        tool_policy::model_plan_mode_denial(request.origin, &request.tool_ctx, &pre_hook_request)
    {
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error(format!("Permission denied: {reason}"))
                .with_retry_policy(ToolRetryPolicy::PolicyDenied),
            start,
        );
    }

    let final_input = match run_pre_tool_hooks(agent, &request).await {
        Ok(final_input) => final_input,
        Err(result) => return finish_tool_execution(request, executed_input, result, start),
    };
    executed_input = final_input.clone();

    let result = invoke_permitted_tool(agent, &request, tool, final_input).await;
    run_post_tool_hooks(agent, &request, &executed_input, &result).await;
    finish_tool_execution(request, executed_input, result, start)
}

fn lookup_tool<'a>(agent: &'a Agent, tool_name: &str) -> Option<&'a dyn cersei_tools::Tool> {
    agent
        .tools
        .iter()
        .find(|tool| tool.name() == tool_name)
        .map(std::convert::AsRef::as_ref)
}

async fn run_pre_tool_hooks(
    agent: &Agent,
    request: &ToolRunRequest,
) -> std::result::Result<serde_json::Value, ToolResult> {
    let hook_ctx = HookContext {
        event: HookEvent::PreToolUse,
        tool_name: Some(request.tool_name.clone()),
        tool_input: Some(request.tool_input.clone()),
        tool_result: None,
        tool_is_error: None,
        tool_batch: Vec::new(),
        turn: request.turn,
        cumulative_cost_usd: request.cumulative_cost_usd,
        message_count: request.message_count,
    };

    match cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await {
        HookAction::Block(reason) => Err(ToolResult::error(format!("Blocked by hook: {reason}"))),
        HookAction::ModifyInput(new_input) => Ok(new_input),
        HookAction::Continue => Ok(request.tool_input.clone()),
    }
}

async fn run_post_tool_hooks(
    agent: &Agent,
    request: &ToolRunRequest,
    executed_input: &serde_json::Value,
    result: &ToolResult,
) {
    let hook_ctx = HookContext {
        event: HookEvent::PostToolUse,
        tool_name: Some(request.tool_name.clone()),
        tool_input: Some(executed_input.clone()),
        tool_result: Some(result.content.clone()),
        tool_is_error: Some(result.is_error),
        tool_batch: Vec::new(),
        turn: request.turn,
        cumulative_cost_usd: request.cumulative_cost_usd,
        message_count: request.message_count,
    };

    if let HookAction::Block(reason) =
        cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await
    {
        tracing::warn!(
            reason,
            "PostToolUse hook block ignored after tool execution"
        );
    }
}

async fn run_post_tool_batch_hooks(
    agent: &Agent,
    results: &[ToolExecutionResult],
    turn: u32,
    cumulative_cost_usd: f64,
    message_count: usize,
) {
    if results.is_empty() {
        return;
    }

    let hook_ctx = HookContext {
        event: HookEvent::PostToolBatch,
        tool_name: None,
        tool_input: None,
        tool_result: None,
        tool_is_error: None,
        tool_batch: results
            .iter()
            .map(|(_, tool_name, tool_input, result, _)| HookToolResult {
                tool_name: tool_name.clone(),
                tool_input: tool_input.clone(),
                tool_result: result.content.clone(),
                tool_is_error: result.is_error,
            })
            .collect(),
        turn,
        cumulative_cost_usd,
        message_count,
    };

    if let HookAction::Block(reason) =
        cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await
    {
        tracing::warn!(reason, "PostToolBatch hook block ignored after tool batch");
    }
}

async fn invoke_permitted_tool(
    agent: &Agent,
    request: &ToolRunRequest,
    tool: &dyn cersei_tools::Tool,
    final_input: serde_json::Value,
) -> ToolResult {
    let perm_req = tool_policy::permission_request(
        &request.tool_id,
        tool,
        &request.tool_name,
        final_input.clone(),
        &request.tool_ctx,
    );

    let decision = tool_policy::permission_decision(
        &perm_req,
        &agent.runtime.permission_grants,
        &agent.runtime.permission_policy,
    )
    .await;

    match decision {
        PermissionDecision::Allow => {
            execute_with_cancel(tool, final_input, &request.tool_ctx).await
        }
        PermissionDecision::AllowForSession => {
            agent.runtime.permission_grants.grant(&perm_req);
            execute_with_cancel(tool, final_input, &request.tool_ctx).await
        }
        PermissionDecision::Deny { reason } => {
            ToolResult::error(format!("Permission denied: {reason}"))
        }
    }
}

fn finish_tool_execution(
    request: ToolRunRequest,
    executed_input: serde_json::Value,
    result: ToolResult,
    start: Instant,
) -> ToolExecutionResult {
    (
        request.tool_id,
        request.tool_name,
        executed_input,
        result,
        start.elapsed(),
    )
}

async fn execute_with_cancel(
    tool: &dyn cersei_tools::Tool,
    input: serde_json::Value,
    ctx: &ToolContext,
) -> ToolResult {
    tokio::select! {
        result = tool.execute(input, ctx) => result,
        () = ctx.cancel_token.cancelled() => ToolResult::error("Tool execution cancelled"),
    }
}

fn apply_read_before_edit_guard(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    if result.is_error {
        return;
    }

    if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::READ) {
        if let Some(path) = tool_input
            .get("file_path")
            .and_then(serde_json::Value::as_str)
        {
            state
                .files_read
                .insert(tool_path_key(path, &state.tool_ctx.working_dir));
        }
        return;
    }

    if !tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT) {
        return;
    }

    let Some(path) = tool_input
        .get("file_path")
        .and_then(serde_json::Value::as_str)
    else {
        return;
    };
    let path_key = tool_path_key(path, &state.tool_ctx.working_dir);
    if state.files_read.contains(&path_key) {
        return;
    }

    let resolved_path = cersei_tools::permissions::resolve_path(path, &state.tool_ctx.working_dir);
    let file_exists = resolved_path.exists();
    if file_exists {
        *result = ToolResult::error(format!(
            "You must Read '{path}' before editing it. Read the file first to understand its current contents."
        ));
    }
}

fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if !result.is_error {
        state.tool_error_counts.remove(&key);
        return;
    }

    match result.retry_policy {
        ToolRetryPolicy::Retryable => {
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            let remaining = MAX_TOOL_ERRORS_PER_TOOL.saturating_sub(*count);
            result.content = format!(
                "{}\n\n[Tool '{}' failed {} time(s). {} attempts remaining. Analyze the error and try a different approach.]",
                result.content, tool_name, count, remaining
            );
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            result.content = format!(
                "{}\n\n[Tool '{}' rejected the arguments. Change the input; do not retry the same call.]",
                result.content, tool_name
            );
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            result.content = format!(
                "{}\n\n[Tool '{}' is unavailable in the current mode or policy. Use a visible allowed tool instead.]",
                result.content, tool_name
            );
        }
    }
}

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &std::path::Path,
) -> String {
    if let Some(path) = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(serde_json::Value::as_str)
    {
        return format!("{tool_name}:path:{}", tool_path_key(path, working_dir));
    }

    let input = serde_json::to_string(tool_input).unwrap_or_else(|_| tool_input.to_string());
    format!("{tool_name}:input:{input}")
}

fn tool_path_key(path: &str, working_dir: &std::path::Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}

async fn emit_tool_end(
    agent: &Agent,
    event_tx: &mpsc::Sender<AgentEvent>,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
    duration: Duration,
) {
    let event = AgentEvent::ToolEnd {
        name: tool_name.to_string(),
        id: tool_id.to_string(),
        result: result.content.clone(),
        is_error: result.is_error,
        details: result.details(),
        duration,
    };
    emit_agent_event(agent, event_tx, event).await;

    if let Some(event) = plan_event_after_tool_end(agent, state, tool_name, tool_id, result) {
        emit_agent_event(agent, event_tx, event).await;
    }
}

async fn emit_agent_event(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>, event: AgentEvent) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

fn plan_event_after_tool_end(
    agent: &Agent,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
) -> Option<AgentEvent> {
    if tool_name != cersei_tools::tool_names::SUBMIT_PLAN
        || result.is_error
        || agent.mode() != SessionMode::Plan
    {
        return None;
    }

    let plan = plan_from_tool_metadata(result.metadata.as_ref()?)?;
    let id = tool_id.to_string();
    let session_id = state.tool_ctx.session_id.clone();
    let event = if state.plan_submitted {
        AgentEvent::PlanUpdated {
            id,
            session_id,
            plan,
        }
    } else {
        state.plan_submitted = true;
        AgentEvent::PlanSubmitted {
            id,
            session_id,
            plan,
        }
    };
    Some(event)
}

fn plan_from_tool_metadata(metadata: &serde_json::Value) -> Option<PlanProposal> {
    serde_json::from_value(metadata.get("plan")?.clone()).ok()
}

fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == cersei_tools::tool_names::SUBMIT_PLAN
                && !result.is_error
                && plan_from_tool_metadata(&result.details).is_some()
        })
}

fn capped_tool_result(
    _agent: &Agent,
    tool_name: &str,
    _tool_input: &serde_json::Value,
    result: &ToolResult,
) -> String {
    if result.is_error {
        return result.content.clone();
    }

    cap_tool_result(tool_name, &result.output_profile, &result.content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookAction, HookContext, HookEvent};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{
        PermissionLevel, RetrievalAnchor, RetrievalKind, RetrievalProfile, Tool, ToolContext,
        ToolOutputProfile, ToolRetryPolicy,
    };
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    const PRE_TOOL_EVENTS: &[HookEvent] = &[HookEvent::PreToolUse];

    struct NoopProvider;

    struct TestWriteTool;

    struct TestReadTool;

    #[derive(Clone)]
    struct CountingHook {
        calls: Arc<AtomicUsize>,
        action: HookAction,
    }

    #[derive(Clone)]
    struct RecordingHook {
        events: Vec<HookEvent>,
        calls: Arc<AtomicUsize>,
        batch_items: Arc<AtomicUsize>,
    }

    fn tool_state(agent: &Agent) -> ToolExecutionState {
        ToolExecutionState::new(agent, CancellationToken::new())
    }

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
    impl Tool for TestWriteTool {
        fn name(&self) -> &'static str {
            "TestWrite"
        }

        fn description(&self) -> &'static str {
            "Write test tool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("write executed")
        }
    }

    #[async_trait]
    impl Tool for TestReadTool {
        fn name(&self) -> &'static str {
            "TestRead"
        }

        fn description(&self) -> &'static str {
            "Read test tool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success(
                input
                    .get("value")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("missing"),
            )
        }
    }

    #[async_trait]
    impl Hook for CountingHook {
        fn events(&self) -> &[HookEvent] {
            PRE_TOOL_EVENTS
        }

        async fn on_event(&self, _ctx: &HookContext) -> HookAction {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.action.clone()
        }

        fn name(&self) -> &'static str {
            "counting-hook"
        }
    }

    #[async_trait]
    impl Hook for RecordingHook {
        fn events(&self) -> &[HookEvent] {
            &self.events
        }

        async fn on_event(&self, ctx: &HookContext) -> HookAction {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.batch_items
                .fetch_add(ctx.tool_batch.len(), Ordering::SeqCst);
            HookAction::Continue
        }

        fn name(&self) -> &'static str {
            "recording-hook"
        }
    }

    #[test]
    fn tool_result_budget_preserves_trailing_tool_batch() {
        let mut messages = vec![Message::user("old results")];
        for i in 0..5 {
            messages.push(Message::tool_result(
                format!("old_{i}"),
                "Read",
                "old result ".repeat(150),
                false,
            ));
        }

        let tool_calls = (0..10)
            .map(|i| ContentBlock::ToolCall {
                id: format!("new_{i}"),
                name: "Read".to_string(),
                arguments: json!({ "file_path": format!("src/{i}.rs") }),
                provider_data: serde_json::Value::Null,
            })
            .collect();
        messages.push(Message::assistant_blocks(tool_calls));
        for i in 0..10 {
            messages.push(Message::tool_result(
                format!("new_{i}"),
                "Read",
                "new result ".repeat(150),
                false,
            ));
        }

        apply_tool_result_budget(&mut messages, 12_000);

        let old_truncated = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .filter(|result| result.tool_call_id.starts_with("old_"))
            .any(|result| {
                result.content
                    == ToolResultContent::Text("[truncated — re-read file if needed]".to_string())
            });
        let new_truncated = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .filter(|result| result.tool_call_id.starts_with("new_"))
            .any(|result| {
                result.content
                    == ToolResultContent::Text("[truncated — re-read file if needed]".to_string())
            });

        assert!(old_truncated);
        assert!(!new_truncated);
    }

    #[test]
    fn tool_result_budget_compacts_old_codebase_results_to_anchors() {
        let mut messages = vec![Message::user("old codebase results")];
        let codebase_output = format!(
            "CodebaseGraphSearch: query=\"provider\"; 30 total bm25 results; showing 10.\n{}\n{}",
            (1..=10)
                .map(|i| format!(
                    "{i}. Provider{i} [Struct] crates/provider/{i}.rs:{i}; read: crates/provider/{i}.rs:{i}; open: project.provider.Provider{i}"
                ))
                .collect::<Vec<_>>()
                .join("\n"),
            "source line\n".repeat(2_000)
        );
        let mut codebase_details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
            "arguments": {"query": "provider"},
            "total": 30,
            "shown": 10
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: "query=\"provider\"".to_string(),
            total: Some(30),
            shown: Some(10),
            anchors: (1..=10)
                .map(|i| RetrievalAnchor {
                    label: Some(format!("Provider{i} [Struct] crates/provider/{i}.rs:{i}")),
                    read_path: Some(format!("crates/provider/{i}.rs")),
                    start_line: Some(i),
                    end_line: None,
                    open_handle: Some(format!("project.provider.Provider{i}")),
                })
                .collect(),
        })
        .write_to_details(&mut codebase_details);
        messages.push(Message::tool_result_with_details(
            "old_codebase",
            cersei_tools::tool_names::CODEBASE_GRAPH_SEARCH,
            ToolResultContent::Text(codebase_output),
            false,
            codebase_details,
        ));
        let mut read_details = serde_json::Value::Null;
        ToolOutputProfile::FileRead {
            path: "crates/read.rs".to_string(),
            start_line: Some(10),
            end_line: Some(20),
        }
        .write_to_details(&mut read_details);
        messages.push(Message::tool_result_with_details(
            "old_read",
            "Read",
            ToolResultContent::Text("old result ".repeat(400)),
            false,
            read_details,
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 1_000);

        let codebase = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "old_codebase")
            .expect("codebase result should exist");
        let codebase_text = tool_result_content_text(&codebase.content);
        assert!(codebase_text.contains("CodebaseGraphSearch compacted"));
        assert!(codebase_text.contains("query=\"provider\""));
        assert!(codebase_text.contains("read: crates/provider/1.rs:1"));
        assert!(codebase_text.contains("open: project.provider.Provider1"));
        assert!(codebase_text.contains("Recovery: use Read"));
        assert!(!codebase_text.contains("[truncated"));

        let read = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "old_read")
            .expect("read result should exist");
        let read_text = tool_result_content_text(&read.content);
        assert!(read_text.contains("Read compacted: crates/read.rs:10-20"));
        assert!(read_text.contains("Recovery: use Read"));
    }

    #[test]
    fn tool_result_budget_compacts_search_before_recent_source_read() {
        let mut messages = vec![Message::user("old retrieval results")];
        let mut search_details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
            "arguments": {"query": "provider"},
            "total": 20,
            "shown": 10
        });
        ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: "query=\"provider\"".to_string(),
            total: Some(20),
            shown: Some(10),
            anchors: (1..=10)
                .map(|i| RetrievalAnchor {
                    label: Some(format!("Provider{i} [Struct] crates/provider/{i}.rs:{i}")),
                    read_path: Some(format!("crates/provider/{i}.rs")),
                    start_line: Some(i),
                    end_line: None,
                    open_handle: Some(format!("project.provider.Provider{i}")),
                })
                .collect(),
        })
        .write_to_details(&mut search_details);
        messages.push(Message::tool_result_with_details(
            "old_search",
            cersei_tools::tool_names::CODEBASE_GRAPH_SEARCH,
            ToolResultContent::Text(format!(
                "CodebaseGraphSearch: query=\"provider\"\n{}",
                "search result\n".repeat(2_000)
            )),
            false,
            search_details,
        ));

        let mut read_details = serde_json::Value::Null;
        ToolOutputProfile::FileRead {
            path: "crates/read.rs".to_string(),
            start_line: Some(1),
            end_line: Some(80),
        }
        .write_to_details(&mut read_details);
        let original_read = "exact source line\n".repeat(200);
        messages.push(Message::tool_result_with_details(
            "recent_read",
            "Read",
            ToolResultContent::Text(original_read.clone()),
            false,
            read_details,
        ));
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 7_000);

        let search = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "old_search")
            .expect("search result should exist");
        let search_text = tool_result_content_text(&search.content);
        assert!(search_text.contains("CodebaseGraphSearch compacted"));
        assert!(search_text.contains("Provider6"));
        assert!(!search_text.contains("Provider7"));

        let read = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "recent_read")
            .expect("read result should exist");
        assert_eq!(tool_result_content_text(&read.content), original_read);
    }

    #[test]
    fn tool_result_budget_does_not_degrade_structured_summaries_on_repeat_cleanup() {
        let profile = ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: "query=\"provider\"".to_string(),
            total: Some(50),
            shown: Some(10),
            anchors: (1..=10)
                .map(|i| RetrievalAnchor {
                    label: Some(format!("Provider{i} [Struct] crates/provider/{i}.rs:{i}")),
                    read_path: Some(format!("crates/provider/{i}.rs")),
                    start_line: Some(i),
                    end_line: None,
                    open_handle: Some(format!("project.provider.Provider{i}")),
                })
                .collect(),
        });
        let compacted = profile
            .compact_replacement(cersei_tools::tool_names::CODEBASE_GRAPH_SEARCH, 6)
            .expect("codebase profile should compact");
        assert!(compacted.len() > 200);

        let mut details = json!({
            "source": "codebase_memory",
            "format": "codebase_graph_search",
        });
        profile.write_to_details(&mut details);
        let mut messages = vec![
            Message::user("old codebase results"),
            Message::tool_result_with_details(
                "old_codebase",
                cersei_tools::tool_names::CODEBASE_GRAPH_SEARCH,
                ToolResultContent::Text(compacted.clone()),
                false,
                details,
            ),
            Message::tool_result("old_generic", "Bash", "generic output ".repeat(500), false),
        ];
        for i in 0..7 {
            messages.push(Message::assistant(format!("recent message {i}")));
        }

        apply_tool_result_budget(&mut messages, 1_000);
        apply_tool_result_budget(&mut messages, 1_000);

        let codebase = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "old_codebase")
            .expect("codebase result should exist");
        assert_eq!(tool_result_content_text(&codebase.content), compacted);

        let generic = messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == "old_generic")
            .expect("generic result should exist");
        assert_eq!(
            generic.content,
            ToolResultContent::Text("[truncated — re-read file if needed]".to_string())
        );
    }

    #[test]
    fn tool_error_counts_are_scoped_to_input_path() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/missing.rs" }),
            &mut first_path,
        );

        let mut second_path = ToolResult::error("File not found: src/other.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/other.rs" }),
            &mut second_path,
        );

        let mut repeated_first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/missing.rs" }),
            &mut repeated_first_path,
        );

        assert!(first_path.content.contains("failed 1 time(s)"));
        assert!(second_path.content.contains("failed 1 time(s)"));
        assert!(repeated_first_path.content.contains("failed 2 time(s)"));
    }

    #[test]
    fn tool_error_contract_and_policy_errors_do_not_get_retry_counters() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut contract_error = ToolResult::error("path is invalid")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::CODEBASE_GRAPH_SEARCH,
            &json!({ "query": "x", "path": [] }),
            &mut contract_error,
        );

        let mut policy_error = ToolResult::error("Tool 'Bash' is not visible in Plan mode")
            .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::BASH,
            &json!({ "command": "cat src/lib.rs" }),
            &mut policy_error,
        );

        assert!(contract_error.content.contains("rejected the arguments"));
        assert!(!contract_error.content.contains("failed 1 time(s)"));
        assert!(
            policy_error
                .content
                .contains("unavailable in the current mode")
        );
        assert!(!policy_error.content.contains("attempts remaining"));

        let mut retryable = ToolResult::error("temporary failure");
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::CODEBASE_GRAPH_SEARCH,
            &json!({ "query": "x", "path": [] }),
            &mut retryable,
        );
        assert!(retryable.content.contains("failed 1 time(s)"));
    }

    #[test]
    fn cap_tool_result_truncates_utf8_on_char_boundaries() {
        let content = "é".repeat(12_000);

        let capped = cap_tool_result("Read", &ToolOutputProfile::Generic, &content);

        assert!(capped.contains("chars omitted"));
        assert!(capped.is_char_boundary(capped.len()));
    }

    #[test]
    fn cap_tool_result_compacts_large_codebase_open_to_recovery_anchors() {
        let content = format!(
            "CodebaseOpen: Provider [Struct] crates/provider.rs:10-80\nread: crates/provider.rs:10-80\nopen: project.provider.Provider\n\n```rust\n{}\n```",
            "pub fn provider() {}\n".repeat(2_000)
        );
        let profile = ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            subject: "project.provider.Provider".to_string(),
            total: Some(1),
            shown: Some(1),
            anchors: vec![RetrievalAnchor {
                label: Some("Provider [Struct] crates/provider.rs:10-80".to_string()),
                read_path: Some("crates/provider.rs".to_string()),
                start_line: Some(10),
                end_line: Some(80),
                open_handle: Some("project.provider.Provider".to_string()),
            }],
        });

        let capped = cap_tool_result(cersei_tools::tool_names::CODEBASE_OPEN, &profile, &content);

        assert!(capped.contains("CodebaseOpen compacted"));
        assert!(capped.contains(
            "Provider [Struct] crates/provider.rs:10-80; read: crates/provider.rs:10-80; open: project.provider.Provider"
        ));
        assert!(capped.contains("Recovery: use Read"));
        assert!(!capped.contains("pub fn provider"));
    }

    #[test]
    fn read_before_edit_guard_matches_absolute_and_relative_paths() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut read_result = ToolResult::success("file contents");
        apply_read_before_edit_guard(
            &mut state,
            "Read",
            &json!({ "file_path": file.display().to_string() }),
            &mut read_result,
        );

        let mut edit_result = ToolResult::success("edit ok");
        apply_read_before_edit_guard(
            &mut state,
            "Edit",
            &json!({ "file_path": "src/lib.rs" }),
            &mut edit_result,
        );

        assert!(!edit_result.is_error);
        assert_eq!(edit_result.content, "edit ok");
    }

    #[tokio::test]
    async fn model_plan_mode_denial_skips_pre_tool_hooks() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestWriteTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::Continue,
            })
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![("tool-1".to_string(), "TestWrite".to_string(), json!({}))];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(results.len(), 1);
        assert!(results[0].3.is_error);
        assert!(results[0].3.content.contains("not visible in Plan mode"));
    }

    #[tokio::test]
    async fn model_plan_mode_allowed_tools_still_run_hooks_and_execute() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::ModifyInput(json!({ "value": "hooked" })),
            })
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            "TestRead".to_string(),
            json!({ "value": "original" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 1);
        assert!(!results[0].3.is_error);
        assert_eq!(results[0].2, json!({ "value": "hooked" }));
        assert_eq!(results[0].3.content, "hooked");
    }

    #[tokio::test]
    async fn post_tool_hooks_fire_for_each_result_and_batch() {
        let post_calls = Arc::new(AtomicUsize::new(0));
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let batch_items = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolUse],
                calls: Arc::clone(&post_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolBatch],
                calls: Arc::clone(&batch_calls),
                batch_items: Arc::clone(&batch_items),
            })
            .session_id("post-tool-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![
            (
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "one" }),
            ),
            (
                "tool-2".to_string(),
                "TestRead".to_string(),
                json!({ "value": "two" }),
            ),
        ];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;
        run_post_tool_batch_hooks(&agent, &results, 1, 0.0, 1).await;

        assert_eq!(post_calls.load(Ordering::SeqCst), 2);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_items.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn model_plan_mode_exit_plan_mode_is_denied_before_hooks() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::plan_mode::ExitPlanModeTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::Continue,
            })
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EXIT_PLAN_MODE.to_string(),
            json!({}),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            1,
            0.0,
            1,
            ToolInvocationOrigin::Model,
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(results.len(), 1);
        assert!(results[0].3.is_error);
        assert!(results[0].3.content.contains("not visible in Plan mode"));
        assert_eq!(agent.mode(), crate::SessionMode::Plan);
    }

    #[test]
    fn malformed_submit_plan_metadata_emits_no_plan_event() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let mut state = tool_state(&agent);
        let result = ToolResult::success("Plan submitted").with_metadata(json!({
            "tool": cersei_tools::tool_names::SUBMIT_PLAN,
            "plan": {
                "name": "Missing typed fields"
            }
        }));

        let event = plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        );

        assert!(event.is_none());
    }

    #[test]
    fn submit_plan_tool_error_emits_no_plan_event() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let mut state = tool_state(&agent);
        let result = ToolResult::error("invalid plan").with_metadata(json!({
            "tool": cersei_tools::tool_names::SUBMIT_PLAN,
            "plan": {
                "name": "Ignored",
                "tabs": [],
                "delivery_steps": []
            }
        }));

        let event = plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        );

        assert!(event.is_none());
    }
}
