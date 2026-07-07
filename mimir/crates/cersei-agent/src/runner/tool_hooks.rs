use cersei_hooks::{HookAction, HookContext, HookEvent, HookModelMetadata, HookToolResult};
use cersei_tools::ToolResult;

use crate::{Agent, context_analyzer::ContextAnalysis};
use cersei_types::{StopReason, Usage};

use super::tool_invocation::{ToolExecutionResult, ToolRunRequest};

pub(super) async fn run_turn_start_hooks(
    agent: &Agent,
    turn: u32,
    message_count: usize,
    cumulative_cost_usd: f64,
) {
    run_observe_only_hook(
        agent,
        HookContext::new(
            HookEvent::TurnStart,
            turn,
            cumulative_cost_usd,
            message_count,
        ),
    )
    .await;
}

pub(super) async fn run_before_model_request_hooks(
    agent: &Agent,
    turn: u32,
    model: &str,
    message_count: usize,
    cumulative_cost_usd: f64,
    analysis: &ContextAnalysis,
    request_local_guidance: Vec<String>,
) {
    let mut ctx = HookContext::new(
        HookEvent::BeforeModelRequest,
        turn,
        cumulative_cost_usd,
        message_count,
    );
    ctx.model = Some(HookModelMetadata {
        model: Some(model.to_string()),
        token_estimate: Some(analysis.total_tokens),
        system_prompt_tokens: Some(analysis.system_prompt_tokens),
        tool_definitions_tokens: Some(analysis.tool_definitions_tokens),
        conversation_history_tokens: Some(analysis.conversation_history_tokens),
        tool_results_tokens: Some(analysis.tool_results_tokens),
        attachments_tokens: Some(analysis.attachments_tokens),
        request_local_guidance,
        stop_reason: None,
        usage: None,
    });
    run_observe_only_hook(agent, ctx).await;
}

pub(super) async fn run_after_model_response_hooks(
    agent: &Agent,
    turn: u32,
    model: &str,
    message_count: usize,
    cumulative_cost_usd: f64,
    stop_reason: &StopReason,
    usage: &Usage,
) {
    let mut ctx = HookContext::new(
        HookEvent::AfterModelResponse,
        turn,
        cumulative_cost_usd,
        message_count,
    );
    ctx.model = Some(model_response_metadata(model, stop_reason, usage));
    run_observe_only_hook(agent, ctx).await;
}

pub(super) async fn run_turn_complete_hooks(
    agent: &Agent,
    turn: u32,
    model: &str,
    message_count: usize,
    cumulative_cost_usd: f64,
    stop_reason: &StopReason,
    usage: &Usage,
) {
    let mut ctx = HookContext::new(
        HookEvent::TurnComplete,
        turn,
        cumulative_cost_usd,
        message_count,
    );
    ctx.model = Some(model_response_metadata(model, stop_reason, usage));
    run_observe_only_hook(agent, ctx).await;
}

fn model_response_metadata(
    model: &str,
    stop_reason: &StopReason,
    usage: &Usage,
) -> HookModelMetadata {
    HookModelMetadata {
        model: Some(model.to_string()),
        stop_reason: Some(stop_reason.clone()),
        usage: Some(usage.clone()),
        ..HookModelMetadata::default()
    }
}

async fn run_observe_only_hook(agent: &Agent, ctx: HookContext) {
    for hook in &agent.integrations.hooks {
        if !hook.events().contains(&ctx.event) {
            continue;
        }
        match hook.on_event(&ctx).await {
            HookAction::Continue => {}
            HookAction::Block(reason) => {
                tracing::warn!(
                    hook = hook.name(),
                    reason,
                    event = ?ctx.event,
                    "Observe-only hook block ignored"
                );
            }
            HookAction::ModifyInput(_) => {
                tracing::warn!(
                    hook = hook.name(),
                    event = ?ctx.event,
                    "Observe-only hook input rewrite ignored"
                );
            }
        }
    }
}

pub(super) async fn run_pre_tool_hooks(
    agent: &Agent,
    request: &ToolRunRequest,
) -> std::result::Result<serde_json::Value, ToolResult> {
    let mut hook_ctx = HookContext::new(
        HookEvent::PreToolUse,
        request.turn,
        request.cumulative_cost_usd,
        request.message_count,
    );
    hook_ctx.tool_name = Some(request.tool_name.clone());
    hook_ctx.tool_input = Some(request.tool_input.clone());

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
    let mut hook_ctx = HookContext::new(
        HookEvent::PostToolUse,
        request.turn,
        request.cumulative_cost_usd,
        request.message_count,
    );
    hook_ctx.tool_name = Some(request.tool_name.clone());
    hook_ctx.tool_input = Some(executed_input.clone());
    hook_ctx.tool_result = Some(result.content.clone());
    hook_ctx.tool_is_error = Some(result.is_error);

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

    let mut hook_ctx = HookContext::new(
        HookEvent::PostToolBatch,
        turn,
        cumulative_cost_usd,
        message_count,
    );
    hook_ctx.tool_batch = results
        .iter()
        .map(|(_, tool_name, tool_input, result, _)| HookToolResult {
            tool_name: tool_name.clone(),
            tool_input: tool_input.clone(),
            tool_result: result.content.clone(),
            tool_is_error: result.is_error,
        })
        .collect();

    if let HookAction::Block(reason) =
        cersei_hooks::run_hooks(&agent.integrations.hooks, &hook_ctx).await
    {
        tracing::warn!(reason, "PostToolBatch hook block ignored after tool batch");
    }
}
