use cersei_hooks::{
    HookContext, HookDecision, HookEvent, HookModelMetadata, HookOutcome, HookToolResult,
    apply_input_update,
};
use cersei_tools::{InvocationDeadline, ToolResult};
use tokio_util::sync::CancellationToken;

use crate::{Agent, context_analyzer::ContextAnalysis};
use cersei_types::{StopReason, Usage};

use super::tool_invocation::{PostHookPath, ToolExecutionResult, ToolRunRequest};

pub(super) async fn run_turn_start_hooks(
    agent: &Agent,
    turn: u32,
    message_count: usize,
    cumulative_cost_usd: f64,
) {
    run_observe_only_hook(
        agent,
        agent_context(
            agent,
            HookContext::new(
                HookEvent::TurnStart,
                turn,
                cumulative_cost_usd,
                message_count,
            ),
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
    add_agent_context(agent, &mut ctx);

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
    add_agent_context(agent, &mut ctx);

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
    add_agent_context(agent, &mut ctx);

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
    let outcome = cersei_hooks::run_hooks(&agent.integrations.hooks, &ctx).await;
    warn_ignored_control("observe-only", ctx.event, &outcome);
}

fn agent_context(agent: &Agent, mut ctx: HookContext) -> HookContext {
    add_agent_context(agent, &mut ctx);
    ctx
}

fn add_agent_context(agent: &Agent, ctx: &mut HookContext) {
    ctx.session_id = Some(agent.session_id().to_string());
    ctx.cwd = Some(agent.runtime.working_dir.clone());
}

fn warn_ignored_control(surface: &str, event: HookEvent, outcome: &HookOutcome) {
    match &outcome.decision {
        HookDecision::NoOpinion => {}
        HookDecision::Allow => {
            tracing::warn!(surface, event = ?event, "Hook allow decision ignored on this surface");
        }
        HookDecision::Deny { reason } => {
            tracing::warn!(surface, reason, event = ?event, "Hook deny decision ignored on this surface");
        }
    }
    if outcome.updated_input.is_some() {
        tracing::warn!(surface, event = ?event, "Hook input rewrite ignored on this surface");
    }
}

pub(super) struct PreToolHookOutcome {
    pub(super) tool_input: serde_json::Value,
    pub(super) context: Vec<String>,
}

pub(super) async fn run_pre_tool_hooks(
    agent: &Agent,
    request: &ToolRunRequest,
) -> std::result::Result<PreToolHookOutcome, ToolResult> {
    let mut hook_ctx = HookContext::new(
        HookEvent::PreToolUse,
        request.turn,
        request.cumulative_cost_usd,
        request.message_count,
    );
    add_agent_context(agent, &mut hook_ctx);

    hook_ctx.tool_id = Some(request.tool_id.clone());
    hook_ctx.tool_name = Some(request.tool_name.clone());
    hook_ctx.tool_input = Some(request.tool_input.clone());

    let outcome = match run_bounded_tool_hooks(agent, &hook_ctx, request).await {
        HookRun::Completed(outcome) => outcome,
        HookRun::Cancelled => return Err(ToolResult::error("Tool execution cancelled")),
        HookRun::Deadline => {
            return Err(ToolResult::error(
                "Tool execution stopped at its run deadline before invocation",
            ));
        }
    };
    match outcome.decision {
        HookDecision::Deny { reason } => Err(with_hook_context(
            ToolResult::error(format!("Blocked by hook: {reason}"))
                .with_retry_policy(cersei_tools::ToolRetryPolicy::PolicyDenied),
            outcome.context,
        )),
        HookDecision::Allow | HookDecision::NoOpinion => {
            let tool_input = outcome.updated_input.map_or_else(
                || request.tool_input.clone(),
                |update| apply_input_update(&request.tool_input, update),
            );
            Ok(PreToolHookOutcome {
                tool_input,
                context: outcome.context,
            })
        }
    }
}

pub(super) async fn run_post_tool_hooks(
    agent: &Agent,
    request: &ToolRunRequest,
    executed_input: &serde_json::Value,
    result: &ToolResult,
    post_hook_path: PostHookPath,
) -> Vec<String> {
    let mut hook_ctx = HookContext::new(
        HookEvent::PostToolUse,
        request.turn,
        request.cumulative_cost_usd,
        request.message_count,
    );
    add_agent_context(agent, &mut hook_ctx);

    hook_ctx.tool_id = Some(request.tool_id.clone());
    hook_ctx.tool_name = Some(request.tool_name.clone());
    hook_ctx.tool_input = Some(executed_input.clone());
    hook_ctx.tool_result = Some(result.content.clone());
    hook_ctx.tool_is_error = Some(result.is_error);

    let hook_run = match post_hook_path {
        PostHookPath::Invocation => run_bounded_tool_hooks(agent, &hook_ctx, request).await,
        PostHookPath::ApprovalTerminal => {
            run_terminal_post_hooks(&agent.integrations.hooks, &hook_ctx).await
        }
    };
    let HookRun::Completed(outcome) = hook_run else {
        return Vec::new();
    };
    warn_ignored_control("post-tool", HookEvent::PostToolUse, &outcome);
    outcome.context
}

pub(super) fn with_hook_context(mut result: ToolResult, context: Vec<String>) -> ToolResult {
    let context = context
        .into_iter()
        .map(|item| item.trim().to_string())
        .filter(|item| !item.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if !context.is_empty() {
        result = result.with_model_guidance(context);
    }
    result
}

pub(super) async fn run_post_tool_batch_hooks(
    agent: &Agent,
    results: &[ToolExecutionResult],
    turn: u32,
    cumulative_cost_usd: f64,
    message_count: usize,
    deadline: Option<InvocationDeadline>,
    cancel: &CancellationToken,
) -> Vec<String> {
    if results.is_empty() {
        return Vec::new();
    }

    let mut hook_ctx = HookContext::new(
        HookEvent::PostToolBatch,
        turn,
        cumulative_cost_usd,
        message_count,
    );
    add_agent_context(agent, &mut hook_ctx);
    hook_ctx.tool_batch = results
        .iter()
        .map(|result| HookToolResult {
            tool_name: result.tool_name.clone(),
            tool_input: result.tool_input.clone(),
            tool_result: result.result.content.clone(),
            tool_is_error: result.result.is_error,
        })
        .collect();

    let hook_run = if results
        .iter()
        .any(|result| result.post_hook_path == PostHookPath::ApprovalTerminal)
    {
        run_terminal_post_hooks(&agent.integrations.hooks, &hook_ctx).await
    } else {
        run_bounded_hooks(&agent.integrations.hooks, &hook_ctx, deadline, cancel).await
    };
    let HookRun::Completed(outcome) = hook_run else {
        return Vec::new();
    };
    warn_ignored_control("post-tool-batch", HookEvent::PostToolBatch, &outcome);
    outcome.context
}

enum HookRun {
    Completed(HookOutcome),
    Cancelled,
    Deadline,
}

async fn run_bounded_tool_hooks(
    agent: &Agent,
    context: &HookContext,
    request: &ToolRunRequest,
) -> HookRun {
    run_bounded_hooks(
        &agent.integrations.hooks,
        context,
        request.tool_ctx.invocation_deadline,
        &request.tool_ctx.cancel_token,
    )
    .await
}

const TERMINAL_POST_HOOK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

async fn run_terminal_post_hooks(
    hooks: &[std::sync::Arc<dyn cersei_hooks::Hook>],
    context: &HookContext,
) -> HookRun {
    match tokio::time::timeout(
        TERMINAL_POST_HOOK_TIMEOUT,
        cersei_hooks::run_hooks(hooks, context),
    )
    .await
    {
        Ok(outcome) => HookRun::Completed(outcome),
        Err(_) => HookRun::Deadline,
    }
}

async fn run_bounded_hooks(
    hooks: &[std::sync::Arc<dyn cersei_hooks::Hook>],
    context: &HookContext,
    deadline: Option<InvocationDeadline>,
    cancel: &CancellationToken,
) -> HookRun {
    tokio::select! {
        biased;
        () = cancel.cancelled() => HookRun::Cancelled,
        () = wait_for_deadline(deadline) => HookRun::Deadline,
        outcome = cersei_hooks::run_hooks(hooks, context) => HookRun::Completed(outcome),
    }
}

async fn wait_for_deadline(deadline: Option<InvocationDeadline>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline.instant()).await,
        None => std::future::pending().await,
    }
}
