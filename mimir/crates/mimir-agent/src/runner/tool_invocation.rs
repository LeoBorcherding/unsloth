use std::time::{Duration, Instant};

use futures::{FutureExt, StreamExt, stream::FuturesUnordered};
use mimir_tools::{ToolContext, ToolDisplayKind, ToolPresentation, ToolResult, ToolRetryPolicy};

use super::{
    tool_hooks::{run_post_tool_hooks, run_pre_tool_hooks, with_hook_context},
    tool_policy::{self, ToolInvocationOrigin},
};
use crate::{Agent, turn_mode::SelectedMode};

pub(super) type ToolUseBlock = (String, String, serde_json::Value);

pub(super) struct ToolExecutionResult {
    pub(super) tool_id: String,
    pub(super) tool_name: String,
    pub(super) tool_input: serde_json::Value,
    pub(super) result: ToolResult,
    pub(super) duration: Duration,
}

#[derive(Debug, Clone)]
pub(super) struct ToolBatchMetadata {
    pub(super) turn: u32,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode_selection: SelectedMode,

    pub(super) invocation_deadline: Option<mimir_tools::InvocationDeadline>,
}

pub(super) async fn run_tools_parallel_pinned(
    agent: &Agent,
    tool_ctx: &ToolContext,
    snapshot: &mimir_tools::ToolCatalogSnapshot,
    tool_use_blocks: &[ToolUseBlock],
    metadata: ToolBatchMetadata,
) -> Vec<ToolExecutionResult> {
    let finish_goal_index = tool_use_blocks
        .iter()
        .position(|(_, name, _)| name == mimir_tools::tool_names::FINISH_GOAL);
    let mut pending = tool_use_blocks
        .iter()
        .enumerate()
        .map(|(index, (tool_id, tool_name, tool_input))| {
            let mut tool_ctx = tool_ctx.clone();
            tool_ctx.tool_call_id = Some(tool_id.clone());

            tool_ctx.invocation_deadline = metadata.invocation_deadline;
            tool_ctx.session_mode = metadata.mode_selection.session_mode();

            let tool = snapshot.get(tool_name).cloned();
            let request = ToolRunRequest {
                tool_id: tool_id.clone(),
                tool_name: tool_name.clone(),
                tool_input: tool_input.clone(),
                presentation: tool_presentation(snapshot, tool_name, tool_input),
                tool,
                tool_ctx,

                turn: metadata.turn,
                message_count: metadata.message_count,
                origin: metadata.origin,
                mode_selection: metadata.mode_selection,
            };

            async move {
                let result = if finish_goal_index.is_some_and(|finish| finish != index) {
                    finish_tool_execution(
                        request,
                        tool_input.clone(),
                        ToolResult::error(
                            "Tool execution skipped because finish_goal must be the only effective call in its batch",
                        )
                        .with_retry_policy(ToolRetryPolicy::ContractRejected),
                        Instant::now(),
                    )
                } else {
                    run_single_tool(agent, request).await
                };
                (index, result)
            }
        })
        .collect::<FuturesUnordered<_>>();
    let completion_events = tool_ctx
        .extensions
        .get::<tokio::sync::mpsc::Sender<crate::events::SessionEvent>>();
    let mut ordered = (0..tool_use_blocks.len()).map(|_| None).collect::<Vec<_>>();

    while let Some((index, result)) = pending.next().await {
        if let Some(event_tx) = &completion_events {
            super::context_events::emit_agent_event(
                agent,
                event_tx,
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::CompletionStatus {
                    id: result.tool_id.clone(),
                    is_error: result.result.is_error,
                }),
            )
            .await;
        }
        ordered[index] = Some(result);
    }

    ordered
        .into_iter()
        .map(|result| result.expect("every tool future produced one result"))
        .collect()
}
#[cfg(test)]
pub(super) async fn run_tools_parallel(
    agent: &Agent,
    tool_ctx: &ToolContext,
    tool_use_blocks: &[ToolUseBlock],
    metadata: ToolBatchMetadata,
) -> Vec<ToolExecutionResult> {
    let snapshot = agent.tools.snapshot();
    run_tools_parallel_pinned(agent, tool_ctx, &snapshot, tool_use_blocks, metadata).await
}

pub(super) struct ToolRunRequest {
    pub(super) tool_id: String,
    pub(super) tool_name: String,
    pub(super) tool_input: serde_json::Value,

    tool: Option<mimir_tools::PinnedTool>,
    presentation: ToolPresentation,
    pub(super) tool_ctx: ToolContext,
    pub(super) turn: u32,
    pub(super) message_count: usize,
    pub(super) origin: ToolInvocationOrigin,
    pub(super) mode_selection: SelectedMode,
}

async fn run_single_tool(agent: &Agent, request: ToolRunRequest) -> ToolExecutionResult {
    let start = Instant::now();
    let mut executed_input = request.tool_input.clone();
    let Some(pinned) = request.tool.clone() else {
        let reason = format!("Unknown or suppressed tool: {}", request.tool_name);
        return finish_tool_execution(
            request,
            executed_input,
            ToolResult::error(reason).with_retry_policy(ToolRetryPolicy::ContractRejected),
            start,
        );
    };
    let tool = pinned.tool();

    if let Some(reason) = tool_policy::availability_denial(
        request.mode_selection,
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

    let mut result = invoke_tool(&request, tool, pre_hook_outcome.tool_input).await;
    let mut hook_context = pre_hook_outcome.context;
    hook_context.extend(run_post_tool_hooks(agent, &request, &executed_input, &result).await);
    result = with_hook_context(result, hook_context);
    finish_tool_execution(request, executed_input, result, start)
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

pub(super) fn tool_presentation(
    snapshot: &mimir_tools::ToolCatalogSnapshot,
    tool_name: &str,
    input: &serde_json::Value,
) -> ToolPresentation {
    snapshot.get(tool_name).map_or_else(
        || ToolPresentation::new(ToolDisplayKind::Generic),
        |tool| tool.tool().presentation(input),
    )
}

async fn invoke_tool(
    request: &ToolRunRequest,
    tool: &dyn mimir_tools::Tool,
    final_input: serde_json::Value,
) -> ToolResult {
    if let Some(reason) = tool_policy::model_execution_denial(
        request.mode_selection,
        tool,
        request.origin,
        &request.tool_ctx,
        &final_input,
    ) {
        return ToolResult::error(format!("Permission denied: {reason}"))
            .with_retry_policy(ToolRetryPolicy::PolicyDenied);
    }

    if let Some(result) = invocation_preflight_error(
        &request.tool_ctx,
        "Tool execution stopped at its run deadline before invocation",
    ) {
        return result;
    }

    execute_with_cancel(tool, final_input, &request.tool_ctx).await
}

fn finish_tool_execution(
    request: ToolRunRequest,
    executed_input: serde_json::Value,
    result: ToolResult,
    start: Instant,
) -> ToolExecutionResult {
    let result = result.with_default_presentation(request.presentation);
    ToolExecutionResult {
        tool_id: request.tool_id,
        tool_name: request.tool_name,
        tool_input: executed_input,
        result,
        duration: start.elapsed(),
    }
}

async fn execute_with_cancel(
    tool: &dyn mimir_tools::Tool,
    input: serde_json::Value,
    ctx: &ToolContext,
) -> ToolResult {
    let invocation_cancel = ctx.cancel_token.child_token();
    let mut invocation_ctx = ctx.clone();
    invocation_ctx.cancel_token = invocation_cancel.clone();
    let execution = tool.execute(input, &invocation_ctx);
    tokio::pin!(execution);

    // A submitted user answer is durable input and wins over a simultaneous interrupt.
    let prefer_completed_result = tool.name() == mimir_tools::tool_names::ASK_USER;

    // Shell observes cancellation and deadlines internally so it can drain partial output,
    // persist terminal state, remove its private side channel, and return authoritative metadata.
    if tool.name() == mimir_tools::tool_names::SHELL {
        return execution.await;
    }

    if ctx.invocation_deadline.is_none() {
        return tokio::select! {
            biased;
            () = ctx.cancel_token.cancelled() => {
                if prefer_completed_result
                    && let Some(result) = execution.as_mut().now_or_never()
                {
                    return result;
                }
                invocation_cancel.cancel();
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
            ToolResult::error("Tool execution stopped at the run deadline")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use mimir_tools::{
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
            session_mode: mimir_types::SessionMode::Build,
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

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_cancellation_returns_partial_output_and_terminal_metadata() {
        let cancel_token = CancellationToken::new();
        let ctx = ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "shell-cancel-test".to_string(),
            cancel_token: cancel_token.clone(),
            tool_call_id: Some("shell-1".to_string()),
            session_mode: mimir_types::SessionMode::Build,
            invocation_deadline: None,
            tool_runtime: ToolRuntimeState::default(),
            extensions: Extensions::default(),
        };
        let task = tokio::spawn(async move {
            execute_with_cancel(
                &mimir_tools::shell::ShellTool,
                serde_json::json!({"command": "printf partial; sleep 10"}),
                &ctx,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel_token.cancel();

        let result = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("cancelled shell should drain promptly")
            .expect("shell task");
        assert!(result.content.contains("partial"), "{}", result.content);
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|details| details.get("terminationReason"))
                .and_then(serde_json::Value::as_str),
            Some("cancelled")
        );
    }
}
