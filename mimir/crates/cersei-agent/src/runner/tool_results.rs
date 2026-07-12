use std::time::Duration;

use cersei_tools::{ToolPresentation, ToolResult};
use cersei_types::{ContentBlock, Message, Result, ToolResultContent};
use tokio::sync::mpsc;

use crate::{
    Agent, ToolCallRecord,
    events::{SessionEvent, ToolEvent},
};

use super::{
    context::{write_canonical_tool_metadata, write_context_visibility_for_result},
    context_events::emit_agent_event,
    execution_state,
    guidance::GuidanceQueue,
    history,
    tool_invocation::ToolExecutionResult,
    tool_output,
    tool_plan_events::plan_event_after_tool_end,
    tool_result_guards::{annotate_tool_error_counts, tool_outcome_guidance},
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
        let projection =
            tool_output::project_tool_output(agent, &tool_name, &tool_input, &result, duration)
                .await;

        for reduction in &projection.reductions {
            emit_agent_event(
                agent,
                event_tx,
                SessionEvent::Tool(ToolEvent::ResultCompacted(
                    crate::events::ToolResultCompaction::from_reduction(
                        &tool_id,
                        &tool_name,
                        result.output_profile.diagnostic_kind(),
                        reduction,
                        projection.raw_artifact.as_ref(),
                    ),
                )),
            )
            .await;
        }
        let mut details = result.details();
        projection.write_to_details(&mut details);
        write_context_visibility_for_result(&mut details, &projection.model_text);
        write_canonical_tool_metadata(
            &mut details,
            duration_millis(duration),
            &transcript_group_id,
        );

        record_runtime_observation(agent, &tool_name, &tool_input, &result, duration);
        emit_tool_end(
            agent,
            event_tx,
            &tool_name,
            &tool_id,
            &projection,
            &details,
            &result,
            duration,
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
            result: projection.display.text.clone(),

            model_result: projection.model_text.clone(),
            is_error: result.is_error,
            details: details.clone(),
            output_profile: result.output_profile.clone(),
            presentation: completed_tool_presentation(&result),
            duration,
        });
        let model_content =
            model_visible_tool_result_content(agent, &result, &projection.model_text)?;
        result_blocks.push(Message::tool_result_with_details(
            tool_id,
            tool_name,
            model_content,
            result.is_error,
            details,
        ));
    }

    state
        .context_ledger
        .ingest_visible_tool_result_round(&result_blocks, &state.tool_ctx.working_dir);

    history::append_messages_and_pending_file_contexts(agent, result_blocks).await
}

fn model_visible_tool_result_content(
    agent: &Agent,
    result: &ToolResult,
    finalized_text: &str,
) -> Result<ToolResultContent> {
    let Some(blocks) = result.model_content() else {
        return Ok(ToolResultContent::Text(finalized_text.to_string()));
    };

    let mut model_blocks = vec![ContentBlock::Text {
        text: finalized_text.to_string(),
        provider_metadata: cersei_types::ProviderMetadata::default(),
    }];
    for block in blocks {
        match block {
            ContentBlock::Image { source } => {
                model_blocks.push(crate::images::prepare_image_block(agent, source)?);
            }
            ContentBlock::Text { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::ModelContext { .. } => {}
            other => model_blocks.push(other.clone()),
        }
    }
    Ok(ToolResultContent::Blocks(model_blocks))
}

fn transcript_group_id(agent: &Agent) -> String {
    let messages_len = agent.conversation.messages.lock().len();
    format!("tool-round-{messages_len}")
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn record_runtime_observation(
    agent: &Agent,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) {
    let session_id = agent.session_id();
    let duration_millis = duration_millis(duration);
    let command = tool_input
        .get("command")
        .and_then(serde_json::Value::as_str);
    let observation = execution_state::observation_from_tool_result(
        tool_name,
        command,
        result.shell_execution.as_ref(),
        &result.output_profile,
        result.is_error,
        Some(result.retry_policy.as_str()),
        Some(duration_millis),
    );
    agent
        .runtime
        .tool_runtime
        .record_runtime_observation(session_id, observation);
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
    projection: &crate::ToolOutputProjection,
    details: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) {
    let event = SessionEvent::Tool(ToolEvent::Finished {
        name: tool_name.to_string(),
        id: tool_id.to_string(),
        result: projection.display.text.clone(),

        model_result: projection.model_text.clone(),
        is_error: result.is_error,
        details: details.clone(),
        output_profile: result.output_profile.clone(),
        presentation: completed_tool_presentation(result),
        duration,
    });
    emit_agent_event(agent, event_tx, event).await;
}
fn completed_tool_presentation(result: &ToolResult) -> ToolPresentation {
    result
        .presentation
        .clone()
        .expect("completed tool results carry presentation metadata")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::{
        FileChangeFile, FileChangeProfile, FileChangeStatus, RuntimeObservationKind,
        ToolOutputProfile,
    };

    #[test]
    fn file_change_observation_uses_typed_profile() {
        let result = ToolResult::success("updated").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 2,
                deletions: 1,
                replacements: Some(1),
                hunks: Vec::new(),
            })),
        );

        let observation = execution_state::observation_from_tool_result(
            "edit_file",
            None,
            result.shell_execution.as_ref(),
            &result.output_profile,
            result.is_error,
            Some(result.retry_policy.as_str()),
            Some(42),
        );

        assert_eq!(observation.kind, RuntimeObservationKind::FileChange);
        assert_eq!(observation.duration_millis, Some(42));
        assert_eq!(observation.paths, vec!["src/lib.rs"]);
        assert!(observation.summary.contains("+2/-1"));
    }

    #[test]
    fn shell_observation_records_command_and_error_state() {
        let result = ToolResult::error("failed").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p cersei-tools",
            "exitCode": 101,
            "timedOut": false,
            "cwd": "/repo",
            "newCwd": "/repo",
            "duration_ms": 1000,
            "background": false
        }));

        let observation = execution_state::observation_from_tool_result(
            cersei_tools::tool_names::SHELL,
            Some("cargo test -p cersei-tools"),
            result.shell_execution.as_ref(),
            &result.output_profile,
            result.is_error,
            Some(result.retry_policy.as_str()),
            Some(1000),
        );

        assert_eq!(observation.kind, RuntimeObservationKind::Shell);
        assert!(observation.is_error);
        assert!(observation.summary.contains("shell exited 101: cargo test"));
    }
}
