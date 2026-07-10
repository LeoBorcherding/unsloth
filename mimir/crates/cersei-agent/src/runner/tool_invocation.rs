use std::time::{Duration, Instant};

use cersei_tools::{
    ToolContext, ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy,
    permissions::PermissionDecision,
};

use crate::{Agent, turn_mode::ModeSelection};

use super::{
    tool_hooks::{run_post_tool_hooks, run_pre_tool_hooks, with_hook_context},
    tool_policy::{self, ToolInvocationOrigin},
};

pub(super) type ToolUseBlock = (String, String, serde_json::Value);
pub(super) type ToolExecutionResult = (String, String, serde_json::Value, ToolResult, Duration);

#[derive(Debug, Clone)]
pub(super) struct ToolBatchMetadata {
    pub(super) turn: u32,
    pub(super) cumulative_cost_usd: f64,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode_selection: ModeSelection,
}

pub(super) async fn run_tools_parallel(
    agent: &Agent,
    tool_ctx: &ToolContext,
    tool_use_blocks: &[ToolUseBlock],
    metadata: ToolBatchMetadata,
) -> Vec<ToolExecutionResult> {
    let futures = tool_use_blocks
        .iter()
        .map(|(tool_id, tool_name, tool_input)| {
            let mut tool_ctx = tool_ctx.clone();
            tool_ctx.tool_call_id = Some(tool_id.clone());
            let request = ToolRunRequest {
                tool_id: tool_id.clone(),
                tool_name: tool_name.clone(),
                tool_input: tool_input.clone(),
                presentation: tool_presentation(agent, tool_name, tool_input),
                tool_ctx,
                turn: metadata.turn,
                cumulative_cost_usd: metadata.cumulative_cost_usd,
                message_count: metadata.message_count,
                origin: metadata.origin,
                mode_selection: metadata.mode_selection.clone(),
            };

            async move { run_single_tool(agent, request).await }
        })
        .collect::<Vec<_>>();

    futures::future::join_all(futures).await
}

pub(super) struct ToolRunRequest {
    pub(super) tool_id: String,
    pub(super) tool_name: String,
    pub(super) tool_input: serde_json::Value,
    presentation: ToolPresentation,
    pub(super) tool_ctx: ToolContext,
    pub(super) turn: u32,
    pub(super) cumulative_cost_usd: f64,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode_selection: ModeSelection,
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

    if let Some(reason) = tool_policy::availability_denial(
        &request.mode_selection,
        tool,
        request.origin,
        &request.tool_ctx,
    ) {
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

    if let Some(error) = tool_policy::model_plan_mode_input_error(
        request.origin,
        &request.tool_ctx,
        &request.tool_name,
        &request.tool_input,
    ) {
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error(error).with_retry_policy(ToolRetryPolicy::ContractRejected),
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
    let pre_hook_outcome = match run_pre_tool_hooks(agent, &request).await {
        Ok(outcome) => outcome,
        Err(result) => return finish_tool_execution(request, executed_input, result, start),
    };
    executed_input = pre_hook_outcome.tool_input.clone();

    let mut result = invoke_permitted_tool(
        agent,
        &request,
        tool,
        pre_hook_outcome.tool_input,
        pre_hook_outcome.permission_preapproved,
    )
    .await;
    let mut hook_context = pre_hook_outcome.context;
    hook_context.extend(run_post_tool_hooks(agent, &request, &executed_input, &result).await);
    result = with_hook_context(result, hook_context);
    finish_tool_execution(request, executed_input, result, start)
}

fn lookup_tool<'a>(agent: &'a Agent, tool_name: &str) -> Option<&'a dyn cersei_tools::Tool> {
    agent
        .tools
        .iter()
        .find(|tool| tool.name() == tool_name)
        .map(std::convert::AsRef::as_ref)
}

pub(super) fn tool_presentation(
    agent: &Agent,
    tool_name: &str,
    input: &serde_json::Value,
) -> ToolPresentation {
    lookup_tool(agent, tool_name).map_or_else(
        || ToolPresentation::new(ToolDisplayKind::Generic),
        |tool| tool.presentation(input),
    )
}

async fn invoke_permitted_tool(
    agent: &Agent,
    request: &ToolRunRequest,
    tool: &dyn cersei_tools::Tool,
    final_input: serde_json::Value,
    permission_preapproved: bool,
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

    if permission_preapproved {
        return execute_with_cancel(tool, final_input, &request.tool_ctx).await;
    }
    let decision =
        tool_policy::permission_decision(&perm_req, &agent.runtime.permission_policy).await;

    match decision {
        PermissionDecision::Allow => {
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
    let result = result.with_default_presentation(request.presentation);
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
        () = ctx.cancel_token.cancelled() => {
            ctx.tool_runtime
                .cancel_active_shell_executions(&ctx.session_id)
                .await;
            ToolResult::error("Tool execution cancelled")
        }
    }
}
