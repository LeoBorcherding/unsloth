use cersei_hooks::{HookAction, HookContext, HookEvent, HookToolResult};
use cersei_tools::ToolResult;

use crate::Agent;

use super::tool_invocation::{ToolExecutionResult, ToolRunRequest};

pub(super) async fn run_pre_tool_hooks(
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

pub(super) async fn run_post_tool_hooks(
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

pub(super) async fn run_post_tool_batch_hooks(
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
