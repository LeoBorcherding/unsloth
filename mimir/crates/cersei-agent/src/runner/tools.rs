use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use cersei_hooks::{HookAction, HookContext, HookEvent, HookToolResult};
use cersei_tools::{
    ToolContext, ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy,
    permissions::PermissionDecision,
};
use cersei_types::{ContentBlock, Message, PlanProposal, ToolResultContent};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{Agent, SessionMode, ToolCallRecord, events::SessionEvent};

use super::{
    tool_output,
    tool_policy::{self, ToolInvocationOrigin},
};

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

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

pub(super) async fn execute_tool_calls(
    agent: &Agent,
    state: &mut ToolExecutionState,
    response_message: &Message,
    turn: u32,
    cumulative_cost_usd: f64,
    event_tx: &mpsc::Sender<SessionEvent>,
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
        let capped =
            tool_output::cap_tool_result(agent, &tool_id, &tool_name, &tool_input, &result);
        if let Some(compaction) = capped.compaction.clone() {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::ToolResultCompacted(compaction),
            )
            .await;
        }
        let content = capped.content;
        let details = result.details();
        emit_tool_end(
            agent, event_tx, state, &tool_name, &tool_id, &content, &details, &result, duration,
        )
        .await;

        tool_calls.push(ToolCallRecord {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            result: content.clone(),
            is_error: result.is_error,
            details: details.clone(),
            presentation: result.presentation_or(ToolDisplayKind::Generic),
            duration,
        });
        result_blocks.push(Message::tool_result_with_details(
            tool_id,
            tool_name,
            ToolResultContent::Text(content),
            result.is_error,
            details,
        ));
    }

    agent.conversation.messages.lock().extend(result_blocks);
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
            details: serde_json::Value::Null,
            presentation: ToolPresentation::default(),
            duration: Duration::default(),
        };
    };

    let details = result.details();
    let presentation = result.presentation_or(ToolDisplayKind::Generic);
    ToolCallRecord {
        name: tool_name,
        id: tool_id,
        input: tool_input,
        result: result.content,
        is_error: result.is_error,
        details,
        presentation,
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
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_use_blocks: &[ToolUseBlock],
) {
    for (tool_id, tool_name, tool_input) in tool_use_blocks {
        let event = SessionEvent::ToolStarted {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            presentation: ToolPresentation::new(tool_display_kind(agent, tool_name)),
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
                display_kind: tool_display_kind(agent, tool_name),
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
    display_kind: ToolDisplayKind,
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
    if let Some(reason) = tool_policy::model_codebase_mode_denial(
        request.origin,
        &request.tool_ctx,
        &pre_hook_request,
    ) {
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

fn tool_display_kind(agent: &Agent, tool_name: &str) -> ToolDisplayKind {
    lookup_tool(agent, tool_name).map_or(ToolDisplayKind::Generic, cersei_tools::Tool::display_kind)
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
    if let Some(reason) =
        tool_policy::model_plan_mode_denial(request.origin, &request.tool_ctx, &perm_req)
    {
        return ToolResult::error(format!("Permission denied: {reason}"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied);
    }
    if let Some(reason) =
        tool_policy::model_codebase_mode_denial(request.origin, &request.tool_ctx, &perm_req)
    {
        return ToolResult::error(format!("Permission denied: {reason}"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied);
    }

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
    let result = result.with_default_presentation(request.display_kind);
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

#[expect(
    clippy::too_many_arguments,
    reason = "event emission keeps the tool execution fields explicit at the call site"
)]
async fn emit_tool_end(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result_content: &str,
    details: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) {
    let event = SessionEvent::ToolFinished {
        name: tool_name.to_string(),
        id: tool_id.to_string(),
        result: result_content.to_string(),
        is_error: result.is_error,
        details: details.clone(),
        presentation: result.presentation_or(ToolDisplayKind::Generic),
        duration,
    };
    emit_agent_event(agent, event_tx, event).await;

    if let Some(event) = plan_event_after_tool_end(agent, state, tool_name, tool_id, result) {
        emit_agent_event(agent, event_tx, event).await;
    }
}

async fn emit_agent_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    event: SessionEvent,
) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

fn plan_event_after_tool_end(
    agent: &Agent,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
) -> Option<SessionEvent> {
    if tool_name != cersei_tools::tool_names::SUBMIT_PLAN
        || result.is_error
        || agent.mode() != SessionMode::Plan
    {
        return None;
    }

    let plan = result.plan_submission()?.clone().normalized();
    if !plan.is_reviewable() {
        return None;
    }
    let id = tool_id.to_string();
    let session_id = state.tool_ctx.session_id.clone();
    let event = if state.plan_submitted {
        SessionEvent::PlanUpdated {
            id,
            session_id,
            plan,
        }
    } else {
        state.plan_submitted = true;
        SessionEvent::PlanSubmitted {
            id,
            session_id,
            plan,
        }
    };
    Some(event)
}

fn plan_from_tool_details(details: &serde_json::Value) -> Option<PlanProposal> {
    let plan = serde_json::from_value::<PlanProposal>(details.get("plan")?.clone())
        .ok()?
        .normalized();
    plan.is_reviewable().then_some(plan)
}

fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == cersei_tools::tool_names::SUBMIT_PLAN
                && !result.is_error
                && plan_from_tool_details(&result.details).is_some()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookAction, HookContext, HookEvent};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolRetryPolicy};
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

    fn plan_mode_agent() -> Agent {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent
    }

    fn submit_plan_event_from_plan(plan: PlanProposal) -> Option<SessionEvent> {
        let agent = plan_mode_agent();
        let mut state = tool_state(&agent);
        let result = ToolResult::success("Plan submitted")
            .with_signal(cersei_tools::ToolResultSignal::PlanSubmitted(plan));

        plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        )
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
            cersei_tools::tool_names::CODEBASE_FIND_CODE,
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
            cersei_tools::tool_names::CODEBASE_FIND_CODE,
            &json!({ "query": "x", "path": [] }),
            &mut retryable,
        );
        assert!(retryable.content.contains("failed 1 time(s)"));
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

    #[tokio::test]
    async fn model_codebase_mode_rechecks_bash_after_hook_input_modification() {
        let calls = Arc::new(AtomicUsize::new(0));
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_codebase_mode("codebase-session", true);
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::bash::BashTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::ModifyInput(json!({ "command": "rg \"save_directory\"" })),
            })
            .inherited_tool_runtime(tool_runtime)
            .session_id("codebase-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::BASH.to_string(),
            json!({ "command": "pwd" }),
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
        assert!(results[0].3.is_error);
        assert!(
            results[0]
                .3
                .content
                .contains("Codebase Mode blocks unbounded shell discovery")
        );
    }

    #[test]
    fn unreviewable_submit_plan_signal_emits_no_plan_event() {
        let event = submit_plan_event_from_plan(PlanProposal {
            name: "Unreviewable".to_string(),
            tabs: vec![cersei_types::PlanTab {
                title: "---".to_string(),
                body: "Need it.".to_string(),
            }],
            delivery_steps: vec![cersei_types::PlanDeliveryStage {
                title: "Verify".to_string(),
                body: "Run tests.".to_string(),
            }],
        });

        assert!(event.is_none());
    }

    #[test]
    fn submit_plan_signal_is_normalized_before_event() {
        let event = submit_plan_event_from_plan(PlanProposal {
            name: " Review plan ".to_string(),
            tabs: vec![cersei_types::PlanTab {
                title: "- [x] 1. Requirements".to_string(),
                body: " Need it. ".to_string(),
            }],
            delivery_steps: vec![cersei_types::PlanDeliveryStage {
                title: "(2) Verify".to_string(),
                body: " Run tests. ".to_string(),
            }],
        });

        let Some(SessionEvent::PlanSubmitted { plan, .. }) = event else {
            panic!("expected normalized PlanSubmitted event");
        };

        assert_eq!(plan.name, "Review plan");
        assert_eq!(plan.tabs[0].title, "Requirements");
        assert_eq!(plan.tabs[0].body, "Need it.");
        assert_eq!(plan.delivery_steps[0].title, "Verify");
        assert_eq!(plan.delivery_steps[0].body, "Run tests.");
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
        let result = ToolResult::error("invalid plan").with_signal(
            cersei_tools::ToolResultSignal::PlanSubmitted(PlanProposal {
                name: "Ignored".to_string(),
                tabs: Vec::new(),
                delivery_steps: Vec::new(),
            }),
        );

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
