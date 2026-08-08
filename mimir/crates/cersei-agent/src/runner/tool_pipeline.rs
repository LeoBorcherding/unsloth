use std::time::Duration;

use cersei_tools::{ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation};
use cersei_types::{Message, Result};
use tokio::sync::mpsc;

use crate::{
    Agent, ExecutionController, FinishedTool,
    events::SessionEvent,
    turn_mode::{ModeSelectionOrigin, SelectedMode, tool_policy::ModelRequestKind},
};

use super::{
    guidance::GuidanceQueue,
    tool_events::{emit_tool_starts, tool_use_blocks},
    tool_hooks::run_post_tool_batch_hooks,
    tool_invocation::{ToolBatchMetadata, run_tools_parallel},
    tool_policy::ToolInvocationOrigin,
    tool_results::record_tool_results,
    tool_state::ToolExecutionState,
};

pub(super) struct ToolExecutionRunContext<'a> {
    pub(super) turn: u32,
    pub(super) cumulative_cost_usd: f64,
    pub(super) mode_selection: SelectedMode,
    pub(super) request_kind: ModelRequestKind,
    pub(super) execution: &'a ExecutionController,
}

pub(super) async fn execute_tool_calls(
    agent: &Agent,
    state: &mut ToolExecutionState,
    response_message: &Message,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_calls: &mut Vec<FinishedTool>,
    run_context: ToolExecutionRunContext<'_>,
    guidance: &mut GuidanceQueue,
) -> Result<()> {
    state.tool_ctx.extensions.insert(event_tx.clone());

    let output_events = event_tx.clone();
    state
        .tool_ctx
        .extensions
        .insert(cersei_tools::ShellOutputEmitter::new(move |delta| {
            let _ = output_events.try_send(SessionEvent::Tool(
                crate::events::ToolEvent::OutputDelta(delta),
            ));
        }));
    state.tool_ctx.session_mode = run_context.mode_selection.session_mode();
    let tool_use_blocks = tool_use_blocks(response_message);
    emit_tool_starts(agent, event_tx, &tool_use_blocks).await?;

    let msg_count = agent.conversation.messages.lock().len();
    let invocation_deadline = run_context
        .execution
        .tool_grant(run_context.request_kind == ModelRequestKind::Finalization)
        .map(|grant| cersei_tools::InvocationDeadline::new(grant.deadline));
    let results = run_tools_parallel(
        agent,
        &state.tool_ctx,
        &tool_use_blocks,
        ToolBatchMetadata {
            turn: run_context.turn,
            cumulative_cost_usd: run_context.cumulative_cost_usd,
            message_count: msg_count,
            origin: ToolInvocationOrigin::Model,
            mode_selection: run_context.mode_selection,

            request_kind: run_context.request_kind,

            invocation_deadline,
        },
    )
    .await;
    run_context.execution.record_tool_calls(results.len());
    let hook_context = run_post_tool_batch_hooks(
        agent,
        &results,
        run_context.turn,
        run_context.cumulative_cost_usd,
        msg_count,
        invocation_deadline,
        &state.tool_ctx.cancel_token,
    )
    .await;
    for context in hook_context {
        guidance.push_tool_outcome(context);
    }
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
    output_emitter: Option<cersei_tools::ShellOutputEmitter>,
) -> FinishedTool {
    let state = ToolExecutionState::new(agent, cancel_token);
    if let Some(output_emitter) = output_emitter {
        state.tool_ctx.extensions.insert(output_emitter);
    }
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
        ToolBatchMetadata {
            turn: 0,
            cumulative_cost_usd,
            message_count,
            origin: ToolInvocationOrigin::User,
            mode_selection: SelectedMode::new(
                crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                ModeSelectionOrigin::Default,
            ),
            request_kind: ModelRequestKind::Ordinary,

            invocation_deadline: None,
        },
    )
    .await;

    let Some(result) = results.pop() else {
        return FinishedTool {
            name: String::new(),
            id: String::new(),
            input: serde_json::Value::Null,
            result: "Tool execution did not produce a result".to_string(),

            model_result: "Tool execution did not produce a result".to_string(),

            is_error: true,
            details: serde_json::Value::Null,
            output_profile: ToolOutputProfile::default(),
            presentation: ToolPresentation::new(ToolDisplayKind::Generic)
                .with_labels(ToolDisplayLabels::new().error("Tool execution failed")),
            duration: Duration::default(),
        };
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
    FinishedTool {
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
    }
}
