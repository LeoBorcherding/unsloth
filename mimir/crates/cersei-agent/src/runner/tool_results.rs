use std::time::Duration;

use cersei_tools::{ToolPresentation, ToolResult};
use cersei_types::{Message, Result, ToolResultContent};
use tokio::sync::mpsc;

use crate::{
    Agent, ToolCallRecord,
    events::{SessionEvent, ToolEvent},
};

use super::{
    context::{write_canonical_tool_metadata, write_context_visibility_for_result},
    context_events::emit_agent_event,
    guidance::GuidanceQueue,
    history,
    tool_invocation::ToolExecutionResult,
    tool_output,
    tool_plan_events::plan_event_after_tool_end,
    tool_result_guards::{
        annotate_tool_error_counts, record_visible_anchor_observation, tool_outcome_guidance,
    },
    tool_state::ToolExecutionState,
};

pub(super) async fn record_tool_results(
    agent: &Agent,
    state: &mut ToolExecutionState,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_calls: &mut Vec<ToolCallRecord>,
    results: Vec<ToolExecutionResult>,
    guidance: &mut GuidanceQueue,
) -> Result<()> {
    let mut result_blocks = Vec::new();
    let transcript_group_id = transcript_group_id(agent);
    for (tool_id, tool_name, tool_input, mut result, duration) in results {
        annotate_tool_error_counts(state, &tool_name, &tool_input, &mut result);
        if let Some(outcome_guidance) = tool_outcome_guidance(&tool_name, &result) {
            guidance.push_tool_outcome(outcome_guidance);
        }
        let capped =
            tool_output::cap::cap_tool_result(agent, &tool_id, &tool_name, &tool_input, &result);
        let finalized = tool_output::finalize::finalize_model_visible_tool_result(
            agent, &tool_id, &tool_name, &result, capped,
        )
        .await;
        for compaction in finalized.compactions.clone() {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)),
            )
            .await;
        }
        let content = finalized.content;
        record_visible_anchor_observation(state, &tool_name, &result, &content);
        let mut details = result.details();
        if let Some(artifact) = finalized.raw_output_artifact.as_ref() {
            artifact.write_to_details(&mut details);
        }
        write_context_visibility_for_result(&mut details, &content);
        write_canonical_tool_metadata(
            &mut details,
            duration_millis(duration),
            &transcript_group_id,
        );
        emit_tool_end(
            agent, event_tx, &tool_name, &tool_id, &content, &details, &result, duration,
        )
        .await;
        if let Some(event) =
            plan_event_after_tool_end(agent, state, &tool_name, &tool_id, &result, &details)
        {
            emit_agent_event(agent, event_tx, event).await;
        }

        tool_calls.push(ToolCallRecord {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            result: content.clone(),
            is_error: result.is_error,
            details: details.clone(),
            output_profile: result.output_profile.clone(),
            presentation: result.presentation_or(ToolPresentation::default()),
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

    history::append_messages_and_pending_file_contexts(agent, result_blocks).await
}

fn transcript_group_id(agent: &Agent) -> String {
    let messages_len = agent.conversation.messages.lock().len();
    format!("tool-round-{messages_len}")
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[expect(
    clippy::too_many_arguments,
    reason = "event emission keeps the tool execution fields explicit at the call site"
)]
async fn emit_tool_end(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_name: &str,
    tool_id: &str,
    result_content: &str,
    details: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) {
    let event = SessionEvent::Tool(ToolEvent::Finished {
        name: tool_name.to_string(),
        id: tool_id.to_string(),
        result: result_content.to_string(),
        is_error: result.is_error,
        details: details.clone(),
        output_profile: result.output_profile.clone(),
        presentation: result.presentation_or(ToolPresentation::default()),
        duration,
    });
    emit_agent_event(agent, event_tx, event).await;
}
