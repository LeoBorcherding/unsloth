use std::time::Duration;

use crate::{
    Agent, ExecutionController, FinishedTool,
    events::SessionEvent,
    turn_mode::{ModeSelectionOrigin, SelectedMode},
};
use mimir_tools::{ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation};
use mimir_types::{Message, Result};

use super::{
    guidance::GuidanceQueue,
    tool_events::{emit_tool_starts, started_tool_input, tool_use_blocks},
    tool_hooks::run_post_tool_batch_hooks,
    tool_invocation::{ToolBatchMetadata, run_tools_parallel_pinned, tool_presentation},
    tool_policy::ToolInvocationOrigin,
    tool_results::record_tool_results,
    tool_state::ToolExecutionState,
};

pub(super) struct ToolExecutionRunContext<'a> {
    pub(super) turn: u32,
    pub(super) mode_selection: SelectedMode,
    pub(super) execution: &'a ExecutionController,
}

pub(super) async fn execute_tool_calls(
    agent: &Agent,
    state: &mut ToolExecutionState,
    response_message: &Message,
    event_tx: &crate::SessionEventEmitter,
    tool_calls: &mut Vec<FinishedTool>,
    run_context: ToolExecutionRunContext<'_>,
    guidance: &mut GuidanceQueue,
) -> Result<()> {
    let event_emitter = event_tx.clone();
    state.tool_ctx.extensions.insert(event_emitter.clone());
    state
        .tool_ctx
        .extensions
        .insert(mimir_tools::ShellOutputEmitter::new(move |delta| {
            event_emitter.emit(SessionEvent::Tool(crate::events::ToolEvent::OutputDelta(
                delta,
            )));
        }));
    state.tool_ctx.session_mode = run_context.mode_selection.session_mode();
    let tool_use_blocks = tool_use_blocks(response_message);
    emit_tool_starts(agent, event_tx, &state.tool_snapshot, &tool_use_blocks).await?;

    let msg_count = agent.conversation.messages.lock().len();
    let invocation_deadline = run_context
        .execution
        .grant()
        .map(|grant| mimir_tools::InvocationDeadline::new(grant.deadline));
    let results = run_tools_parallel_pinned(
        agent,
        &state.tool_ctx,
        &state.tool_snapshot,
        &tool_use_blocks,
        ToolBatchMetadata {
            turn: run_context.turn,
            message_count: msg_count,
            origin: ToolInvocationOrigin::Model,
            mode_selection: run_context.mode_selection,

            invocation_deadline,
        },
    )
    .await;
    run_context.execution.record_tool_calls(results.len());
    let hook_context = run_post_tool_batch_hooks(
        agent,
        &results,
        run_context.turn,
        msg_count,
        invocation_deadline,
        &state.tool_ctx.cancel_token,
    )
    .await;
    for context in hook_context {
        guidance.push_tool_outcome(context);
    }
    agent.flush_goal_changes().await?;

    record_tool_results(
        agent,
        run_context.execution,
        state,
        event_tx,
        tool_calls,
        results,
        guidance,
    )
    .await
}

pub(super) async fn execute_tool_once(
    agent: &Agent,
    tool_name: String,
    tool_input: serde_json::Value,
    cancel_token: tokio_util::sync::CancellationToken,
) -> FinishedTool {
    let state = ToolExecutionState::new(agent, cancel_token);
    let event_emitter = agent.event_emitter().new_activity();
    state.tool_ctx.extensions.insert(event_emitter.clone());
    let output_events = event_emitter.clone();
    state
        .tool_ctx
        .extensions
        .insert(mimir_tools::ShellOutputEmitter::new(move |delta| {
            output_events.emit(SessionEvent::Tool(crate::events::ToolEvent::OutputDelta(
                delta,
            )));
        }));
    let tool_id = format!("user-{}", uuid::Uuid::new_v4());
    let event_input = started_tool_input(agent, &tool_name, &tool_input);
    event_emitter.emit(SessionEvent::Tool(crate::events::ToolEvent::Started {
        name: tool_name.clone(),
        id: tool_id.clone(),
        input: event_input.clone(),
        presentation: tool_presentation(&state.tool_snapshot, &tool_name, &event_input),
    }));
    let blocks = vec![(tool_id.clone(), tool_name.clone(), tool_input.clone())];
    let message_count = agent.conversation.messages.lock().len();
    let mut results = run_tools_parallel_pinned(
        agent,
        &state.tool_ctx,
        &state.tool_snapshot,
        &blocks,
        ToolBatchMetadata {
            turn: 0,
            message_count,
            origin: ToolInvocationOrigin::User,
            mode_selection: SelectedMode::new(
                crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                ModeSelectionOrigin::Default,
            ),

            invocation_deadline: None,
        },
    )
    .await;

    let Some(result) = results.pop() else {
        let finished = FinishedTool {
            name: tool_name,
            id: tool_id,
            input: tool_input,
            result: "Tool execution did not produce a result".to_string(),
            model_result: "Tool execution did not produce a result".to_string(),
            is_error: true,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Generic)
                .with_labels(ToolDisplayLabels::new().error("Tool execution failed")),
            duration: Duration::default(),
        };
        event_emitter.emit(SessionEvent::Tool(
            crate::events::ToolEvent::CompletionStatus {
                id: finished.id.clone(),
                is_error: true,
            },
        ));
        event_emitter.emit(SessionEvent::Tool(crate::events::ToolEvent::Finished(
            finished.clone(),
        )));
        return finished;
    };
    let super::tool_invocation::ToolExecutionResult {
        tool_id,
        tool_name,
        tool_input,
        result,
        duration,
        ..
    } = result;

    let projection =
        super::tool_output::project_tool_output(agent, &tool_name, &tool_input, &result, duration)
            .await;
    for reduction in &projection.reductions {
        event_emitter.emit(SessionEvent::Tool(
            crate::events::ToolEvent::ResultCompacted(
                crate::events::ToolResultCompaction::from_reduction(
                    &tool_id,
                    &tool_name,
                    result.output_profile.diagnostic_kind(),
                    reduction,
                    projection.raw_artifact.as_ref(),
                ),
            ),
        ));
    }
    let mut details = result.details();

    if let Some(workspace_state) = super::tool_results::record_runtime_observation(
        agent,
        &tool_name,
        &tool_input,
        &result,
        duration,
    ) {
        workspace_state.write_to_details(&mut details);
    }
    projection.write_to_details(&mut details);

    let presentation =
        super::tool_results::write_completed_tool_presentation(&result, &mut details);
    let finished = FinishedTool {
        name: tool_name,
        id: tool_id,
        input: tool_input,
        result: projection.display.text,
        model_result: projection.model_text,
        is_error: result.is_error,
        details,
        output_profile: result.output_profile,
        presentation,
        duration,
    };
    event_emitter.emit(SessionEvent::Tool(crate::events::ToolEvent::Finished(
        finished.clone(),
    )));
    finished
}
