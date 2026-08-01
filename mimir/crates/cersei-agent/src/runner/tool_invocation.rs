use std::time::{Duration, Instant};

use cersei_tools::{ToolContext, ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy};
use futures::FutureExt;

use crate::{
    Agent,
    approval::{ApprovalOutcome, request_approval},
    turn_mode::{SelectedMode, tool_policy::ModelRequestKind},
};
use cersei_types::ApprovalRequest;

use super::{
    tool_hooks::{run_post_tool_hooks, run_pre_tool_hooks, with_hook_context},
    tool_policy::{self, ToolInvocationOrigin},
};

pub(super) type ToolUseBlock = (String, String, serde_json::Value);

pub(super) struct ToolExecutionResult {
    pub(super) tool_id: String,
    pub(super) tool_name: String,
    pub(super) tool_input: serde_json::Value,
    pub(super) result: ToolResult,
    pub(super) duration: Duration,
    pub(super) post_hook_path: PostHookPath,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PostHookPath {
    Invocation,
    ApprovalTerminal,
}

#[derive(Debug, Clone)]
pub(super) struct ToolBatchMetadata {
    pub(super) turn: u32,
    pub(super) cumulative_cost_usd: f64,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode_selection: SelectedMode,

    pub(super) request_kind: ModelRequestKind,

    pub(super) invocation_deadline: Option<cersei_tools::InvocationDeadline>,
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

            tool_ctx.invocation_deadline = metadata.invocation_deadline;
            tool_ctx.session_mode = metadata.mode_selection.session_mode();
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
                mode_selection: metadata.mode_selection,

                request_kind: metadata.request_kind,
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
    pub(super) mode_selection: SelectedMode,

    pub(super) request_kind: ModelRequestKind,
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
        request.mode_selection,
        tool,
        request.origin,
        request.request_kind,
        &request.tool_ctx,
    ) {
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::PolicyDenied),
            start,
        );
    }

    if let Some(result) = invocation_preflight_error(
        &request.tool_ctx,
        "Tool execution skipped because its run deadline was reached",
    ) {
        return finish_tool_execution(request, executed_input, result, start);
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

    if let Some(reason) = tool_policy::model_plan_mode_denial(
        request.origin,
        &request.tool_ctx,
        tool,
        &request.tool_input,
    ) {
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

    let (mut result, post_hook_path) =
        invoke_tool(agent, &request, tool, pre_hook_outcome.tool_input).await;
    let mut hook_context = pre_hook_outcome.context;
    hook_context.extend(
        run_post_tool_hooks(agent, &request, &executed_input, &result, post_hook_path).await,
    );
    result = with_hook_context(result, hook_context);
    finish_tool_execution_with_path(request, executed_input, result, start, post_hook_path)
}

fn invocation_preflight_error(
    tool_ctx: &ToolContext,
    deadline_message: &'static str,
) -> Option<ToolResult> {
    if tool_ctx
        .invocation_deadline
        .is_some_and(|deadline| deadline.remaining().is_zero())
    {
        return Some(ToolResult::error(deadline_message));
    }
    tool_ctx
        .cancel_token
        .is_cancelled()
        .then(|| ToolResult::error("Tool execution cancelled"))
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

async fn invoke_tool(
    agent: &Agent,
    request: &ToolRunRequest,
    tool: &dyn cersei_tools::Tool,
    final_input: serde_json::Value,
) -> (ToolResult, PostHookPath) {
    if let Some(reason) = tool_policy::model_execution_denial(
        request.mode_selection,
        tool,
        request.origin,
        &request.tool_ctx,
        &final_input,
        request.request_kind,
    ) {
        return (
            ToolResult::error(format!("Permission denied: {reason}"))
                .with_retry_policy(ToolRetryPolicy::PolicyDenied),
            PostHookPath::Invocation,
        );
    }

    if request.origin == ToolInvocationOrigin::Model
        && matches!(
            tool.permission_level(),
            cersei_tools::PermissionLevel::Write | cersei_tools::PermissionLevel::Execute
        )
    {
        let approval = request_approval(
            agent.integrations.approver.as_deref(),
            ApprovalRequest {
                session_id: request.tool_ctx.session_id.clone(),
                tool_call_id: request.tool_id.clone(),
                tool_name: request.tool_name.clone(),
                tool_input: final_input.clone(),
            },
            request.tool_ctx.invocation_deadline,
            &request.tool_ctx.cancel_token,
        )
        .await;
        let denial = match approval {
            ApprovalOutcome::Allowed => None,
            ApprovalOutcome::Denied(reason) if reason.trim().is_empty() => {
                Some("Approval rejected".to_string())
            }
            ApprovalOutcome::Denied(reason) => {
                Some(format!("Approval rejected: {}", reason.trim()))
            }
            ApprovalOutcome::Cancelled => Some("Approval cancelled".to_string()),
            ApprovalOutcome::Deadline => Some("Approval deadline reached".to_string()),
        };
        if let Some(reason) = denial {
            return (
                ToolResult::error(format!("Permission denied: {reason}"))
                    .with_retry_policy(ToolRetryPolicy::PolicyDenied),
                PostHookPath::ApprovalTerminal,
            );
        }
    }

    if let Some(result) = invocation_preflight_error(
        &request.tool_ctx,
        "Tool execution stopped at its run deadline before invocation",
    ) {
        return (result, PostHookPath::Invocation);
    }

    (
        execute_with_cancel(tool, final_input, &request.tool_ctx).await,
        PostHookPath::Invocation,
    )
}

fn finish_tool_execution(
    request: ToolRunRequest,
    executed_input: serde_json::Value,
    result: ToolResult,
    start: Instant,
) -> ToolExecutionResult {
    finish_tool_execution_with_path(
        request,
        executed_input,
        result,
        start,
        PostHookPath::Invocation,
    )
}

fn finish_tool_execution_with_path(
    request: ToolRunRequest,
    executed_input: serde_json::Value,
    result: ToolResult,
    start: Instant,
    post_hook_path: PostHookPath,
) -> ToolExecutionResult {
    let result = result.with_default_presentation(request.presentation);
    ToolExecutionResult {
        tool_id: request.tool_id,
        tool_name: request.tool_name,
        tool_input: executed_input,
        result,
        duration: start.elapsed(),
        post_hook_path,
    }
}

async fn execute_with_cancel(
    tool: &dyn cersei_tools::Tool,
    input: serde_json::Value,
    ctx: &ToolContext,
) -> ToolResult {
    let invocation_cancel = ctx.cancel_token.child_token();
    let mut invocation_ctx = ctx.clone();
    invocation_ctx.cancel_token = invocation_cancel.clone();
    let execution = tool.execute(input, &invocation_ctx);
    tokio::pin!(execution);

    // A submitted user answer is durable input and wins over a simultaneous interrupt.
    let prefer_completed_result = tool.name() == cersei_tools::tool_names::ASK_USER;

    // Shell consumes the typed work-cutoff deadline itself so its structured timeout result wins.
    if tool.name() == cersei_tools::tool_names::SHELL || ctx.invocation_deadline.is_none() {
        return tokio::select! {
            biased;
            () = ctx.cancel_token.cancelled() => {
                if prefer_completed_result
                    && let Some(result) = execution.as_mut().now_or_never()
                {
                    return result;
                }
                invocation_cancel.cancel();
                ctx.tool_runtime
                    .terminate_shell_processes()
                    .await;
                ToolResult::error("Tool execution cancelled")
            }
            result = &mut execution => result,
        };
    }

    let deadline = ctx
        .invocation_deadline
        .expect("bounded invocation has a deadline");
    tokio::select! {
        biased;
        () = ctx.cancel_token.cancelled() => {
            if prefer_completed_result
                && let Some(result) = execution.as_mut().now_or_never()
            {
                return result;
            }
            invocation_cancel.cancel();
            ctx.tool_runtime
                .terminate_shell_processes()
                .await;
            ToolResult::error("Tool execution cancelled")
        }
        result = &mut execution => result,
        () = tokio::time::sleep_until(deadline.instant()) => {
            if prefer_completed_result
                && let Some(result) = execution.as_mut().now_or_never()
            {
                return result;
            }
            invocation_cancel.cancel();
            ctx.tool_runtime
                .terminate_shell_processes()
                .await;
            ToolResult::error("Tool execution stopped at the run work cutoff")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use cersei_tools::{
        Extensions, ToolContext, ToolRuntimeState,
        ask_user::{AskUserAnswer, AskUserQuestionTool, AskUserResponse},
    };
    use tokio_util::sync::CancellationToken;

    use super::execute_with_cancel;

    #[tokio::test]
    async fn ready_ask_user_answer_wins_over_immediate_cancellation() {
        let cancel_token = CancellationToken::new();
        let ctx = ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "ask-user-cancel-test".to_string(),
            cancel_token: cancel_token.clone(),
            tool_call_id: Some("ask-1".to_string()),
            session_mode: cersei_types::SessionMode::Build,
            invocation_deadline: None,
            tool_runtime: ToolRuntimeState::default(),
            extensions: Extensions::default(),
        };
        let runtime = ctx.tool_runtime.clone();
        let task = tokio::spawn(async move {
            execute_with_cancel(
                &AskUserQuestionTool,
                serde_json::json!({
                    "questions": [{"id": "provider", "prompt": "Which provider?"}]
                }),
                &ctx,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while runtime.pending_ask_user_questions().is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("ask_user should become ready");
        let response = AskUserResponse {
            answers: vec![AskUserAnswer {
                question_id: "provider".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("Use both".to_string()),
                none_of_above: false,
            }],
        };

        assert!(runtime.answer_ask_user(response.clone()));
        cancel_token.cancel();
        let result = task.await.expect("ask_user execution should finish");

        assert!(!result.is_error);
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(AskUserResponse::from_details),
            Some(response)
        );
    }
}
