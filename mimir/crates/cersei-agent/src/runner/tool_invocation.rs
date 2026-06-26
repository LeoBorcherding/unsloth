use std::{
    collections::HashSet,
    path::PathBuf,
    time::{Duration, Instant},
};

use cersei_tools::{
    ToolContext, ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy,
    permissions::PermissionDecision,
};

use crate::{Agent, turn_mode::TurnMode};

use super::{
    tool_hooks::{run_post_tool_hooks, run_pre_tool_hooks},
    tool_policy::{self, ToolInvocationOrigin},
    tool_result_guards::read_before_edit_preflight,
    tool_state::VisibleAnchorWordsByPath,
};

pub(super) type ToolUseBlock = (String, String, serde_json::Value);
pub(super) type ToolExecutionResult = (String, String, serde_json::Value, ToolResult, Duration);

#[derive(Debug, Clone, Copy)]
pub(super) struct ToolBatchMetadata<'a> {
    pub(super) turn: u32,
    pub(super) cumulative_cost_usd: f64,
    pub(super) message_count: usize,
    pub(super) visible_anchor_words: &'a VisibleAnchorWordsByPath,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) turn_mode: TurnMode,
}

pub(super) async fn run_tools_parallel(
    agent: &Agent,
    tool_ctx: &ToolContext,
    tool_use_blocks: &[ToolUseBlock],
    metadata: ToolBatchMetadata<'_>,
) -> Vec<ToolExecutionResult> {
    let runtime_anchor_paths =
        runtime_anchor_paths_at_batch_start(tool_ctx, metadata.visible_anchor_words);
    let futures = tool_use_blocks
        .iter()
        .map(|(tool_id, tool_name, tool_input)| {
            let request = ToolRunRequest {
                tool_id: tool_id.clone(),
                tool_name: tool_name.clone(),
                tool_input: tool_input.clone(),
                presentation: tool_presentation(agent, tool_name),
                tool_ctx: tool_ctx.clone(),
                turn: metadata.turn,
                cumulative_cost_usd: metadata.cumulative_cost_usd,
                message_count: metadata.message_count,
                visible_anchor_words: metadata.visible_anchor_words.clone(),
                runtime_anchor_paths: runtime_anchor_paths.clone(),
                origin: metadata.origin,
                turn_mode: metadata.turn_mode,
            };

            async move { run_single_tool(agent, request).await }
        })
        .collect::<Vec<_>>();

    futures::future::join_all(futures).await
}

fn runtime_anchor_paths_at_batch_start(
    tool_ctx: &ToolContext,
    visible_anchor_words: &VisibleAnchorWordsByPath,
) -> HashSet<String> {
    visible_anchor_words
        .keys()
        .filter(|path| {
            tool_ctx
                .tool_runtime
                .has_line_anchor_state(&tool_ctx.session_id, &PathBuf::from(path))
        })
        .cloned()
        .collect()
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
    visible_anchor_words: VisibleAnchorWordsByPath,
    runtime_anchor_paths: HashSet<String>,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) turn_mode: TurnMode,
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

    if let Some(reason) =
        tool_policy::availability_denial(request.turn_mode, tool, request.origin, &request.tool_ctx)
    {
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
    let final_input = match run_pre_tool_hooks(agent, &request).await {
        Ok(final_input) => final_input,
        Err(result) => return finish_tool_execution(request, executed_input, result, start),
    };
    executed_input = final_input.clone();

    if let Some(result) = read_before_edit_preflight(
        &request.visible_anchor_words,
        &request.runtime_anchor_paths,
        &request.tool_ctx,
        &request.tool_name,
        &final_input,
    ) {
        return finish_tool_execution(request, executed_input, result, start);
    }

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

pub(super) fn tool_presentation(agent: &Agent, tool_name: &str) -> ToolPresentation {
    lookup_tool(agent, tool_name).map_or_else(
        || ToolPresentation::new(ToolDisplayKind::Generic),
        cersei_tools::Tool::presentation,
    )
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
        () = ctx.cancel_token.cancelled() => ToolResult::error("Tool execution cancelled"),
    }
}
