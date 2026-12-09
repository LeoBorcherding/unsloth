use std::time::Duration;

use crate::{
    Agent, ExecutionController, FinishedTool,
    events::{SessionEvent, ToolEvent},
};
use mimir_tools::ToolResult;
use mimir_types::{ContentBlock, Message, Result, ToolResultContent};

use super::{
    context::{write_canonical_tool_metadata, write_context_visibility_for_result},
    context_events::{
        emit_agent_event, emit_projected_context_snapshot, record_auxiliary_usage_event,
    },
    execution_state, history,
    tool_invocation::ToolExecutionResult,
    tool_output,
    tool_result_guards::annotate_tool_error_counts,
    tool_state::ToolExecutionState,
};

pub(super) async fn record_tool_results(
    agent: &Agent,
    _execution: &ExecutionController,
    state: &mut ToolExecutionState,
    event_tx: &crate::SessionEventEmitter,
    tool_calls: &mut Vec<FinishedTool>,
    results: Vec<ToolExecutionResult>,
) -> Result<()> {
    if let Some(error) = results
        .iter()
        .find_map(|result| result.persistence_error.as_ref())
    {
        return Err(mimir_types::MimirError::Config(error.clone()));
    }
    let mut completion_events = Vec::new();
    let mut model_content_error = None;

    let mut result_blocks = Vec::new();
    let transcript_group_id = transcript_group_id(agent);
    for mut execution in results {
        if let Some(usage) = take_subagent_usage(&mut execution.result) {
            record_auxiliary_usage_event(agent, event_tx, &usage).await;
        }
        annotate_tool_error_counts(
            state,
            &execution.tool_name,
            &execution.tool_input,
            &mut execution.result,
        );
        let (mut finished, reductions) = finalize_tool_output(
            &agent.runtime.tools,
            &execution,
            Some(&transcript_group_id),
            true,
        )
        .await;
        for event in reductions {
            emit_completed_tool_event(agent, event_tx, event).await;
        }
        let model_content =
            match prepare_tool_result_content(agent, &mut execution.result, &finished.model_result)
            {
                Ok(content) => content,
                Err(error) => {
                    model_content_error.get_or_insert(error);
                    ToolResultContent::Text(finished.model_result.clone())
                }
            };
        // Image preparation can replace explicitly public pixels; model-only
        // images remain absent from the display projection.
        finished
            .display_content
            .clone_from(&execution.result.display_content);
        completion_events.push(SessionEvent::Tool(ToolEvent::Finished(finished.clone())));

        result_blocks.push(Message::ToolResult(mimir_types::ToolResultMessage {
            tool_call_id: finished.id.clone(),
            tool_name: finished.name.clone(),
            invocation_id: Some(finished.invocation_id.clone()),
            presentation: Some(finished.presentation.clone()),
            display_content: finished.display_content.clone(),
            content: model_content,
            is_error: finished.is_error,
            details: finished.details.clone(),
            outcome: Some(finished.outcome.clone()),
        }));
        tool_calls.push(finished);
    }

    {
        // Publish the exact durable result cut after its live observations, even
        // when the following provider request waits indefinitely. The projection
        // fence keeps another invocation from publishing across this boundary.
        let _commit = event_tx.projection_commit().await;
        let target =
            history::append_messages_and_pending_file_contexts(agent, result_blocks).await?;
        for event in completion_events {
            emit_completed_tool_event(agent, event_tx, event).await;
        }
        if let (Some(session_id), Some(target)) = (&agent.conversation.session_id, target) {
            event_tx.committed_projection(session_id, target);
        }
    }

    emit_projected_context_snapshot(agent, event_tx, 0).await;
    model_content_error.map_or(Ok(()), Err)
}

/// Project one effective invocation once. Callers retain ownership of transcript
/// commitment and publish the finished event only after their persistence succeeds.
/// Only `attributable` calls become recent evidence; workspace effects always apply.
pub(super) async fn finalize_tool_output(
    runtime: &crate::ToolExecutionRuntime,
    execution: &ToolExecutionResult,
    transcript_group: Option<&str>,
    attributable: bool,
) -> (FinishedTool, Vec<SessionEvent>) {
    let result = &execution.result;
    let projection = tool_output::project_tool_output_with_runtime(
        runtime,
        &execution.tool_name,
        &execution.tool_input,
        result,
        execution.duration,
    )
    .await;
    let reductions = projection
        .reductions
        .iter()
        .map(|reduction| {
            SessionEvent::Tool(ToolEvent::ResultCompacted(
                crate::events::ToolResultCompaction::from_reduction(
                    &execution.tool_id,
                    &execution.tool_name,
                    result.output_profile.diagnostic_kind(),
                    reduction,
                    projection.raw_artifact.as_ref(),
                ),
            ))
        })
        .collect();
    let mut details = result.details();
    projection.write_to_details(&mut details);
    if let Some(workspace_state) = record_runtime_observation_with(
        &runtime.tool_runtime,
        &execution.tool_name,
        &execution.tool_input,
        result,
        execution.duration,
        attributable,
    ) {
        workspace_state.write_to_details(&mut details);
    }
    if let Some(group) = transcript_group {
        write_context_visibility_for_result(&mut details, &projection.model_text);
        write_canonical_tool_metadata(
            &mut details,
            duration_millis(execution.duration),
            group,
            execution.outcome == mimir_types::ToolOutcome::Cancelled,
        );
    }
    (
        FinishedTool {
            invocation_id: execution.invocation_id.clone(),
            display_content: result.display_content.clone(),
            name: execution.tool_name.clone(),
            id: execution.tool_id.clone(),
            input: execution.tool_input.clone(),
            result: projection.display.text,
            model_result: projection.model_text,
            is_error: result.is_error,
            outcome: execution.outcome.clone(),
            details,
            output_profile: result.output_profile.clone(),
            presentation: execution.presentation.clone(),
            duration: execution.duration,
        },
        reductions,
    )
}

async fn emit_completed_tool_event(
    agent: &Agent,
    event_tx: &crate::SessionEventEmitter,
    event: SessionEvent,
) {
    emit_agent_event(agent, event_tx, event).await;
}

fn prepare_tool_result_content(
    agent: &Agent,
    result: &mut ToolResult,
    finalized_text: &str,
) -> Result<ToolResultContent> {
    let Some(blocks) = result.model_content() else {
        return Ok(ToolResultContent::Text(finalized_text.to_string()));
    };

    let mut display_content = result.display_content.clone();
    let mut model_blocks = vec![ContentBlock::Text {
        text: finalized_text.to_string(),
        provider_metadata: mimir_types::ProviderMetadata::default(),
    }];
    for block in blocks {
        match block {
            ContentBlock::Image { source } => {
                let prepared = crate::images::prepare_image(agent, source)?.source;
                // Only explicitly public images share prepared pixels; model-only
                // content must never become display content implicitly.
                for display in &mut display_content {
                    if let mimir_types::DisplayContent::Image { source: public } = display
                        && public == source
                    {
                        *public = prepared.clone();
                    }
                }
                model_blocks.push(ContentBlock::Image { source: prepared });
            }
            ContentBlock::Text { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::ModelContext { .. } => {}
            other => model_blocks.push(other.clone()),
        }
    }
    result.display_content = mimir_types::bounded_display_content(display_content);
    Ok(ToolResultContent::Blocks(model_blocks))
}

fn transcript_group_id(agent: &Agent) -> String {
    let messages_len = agent.conversation.messages.lock().len();
    format!("tool-round-{messages_len}")
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn is_terminal_validation_attempt(tool_name: &str, result: &ToolResult) -> bool {
    tool_name == mimir_tools::tool_names::SHELL
        && result.shell_execution.as_ref().is_some_and(|execution| {
            execution.status != Some(mimir_tools::RetainedTerminalStatus::Running)
                && execution_state::is_validation_command(&execution.command)
        })
}

pub(super) fn record_runtime_observation_with(
    tool_runtime: &mimir_tools::ToolRuntimeState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
    attributable: bool,
) -> Option<mimir_tools::WorkspaceRuntimeState> {
    let mut workspace_changed = false;
    if !result.is_error
        && let mimir_tools::ToolOutputProfile::FileChange(profile) = &result.output_profile
    {
        // A rewrite with identical content changes nothing, so validations stay current.
        let changed = profile
            .files
            .iter()
            .filter(|file| {
                file.status != mimir_tools::FileChangeStatus::Updated
                    || file.additions != Some(0)
                    || file.deletions != Some(0)
                    || file.binary
                    || file.partial
                    || file.truncated
                    || file.unavailable
            })
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        if !changed.is_empty() {
            tool_runtime.record_workspace_mutation(tool_name, changed);
            workspace_changed = true;
        }
    }

    let command = result
        .shell_execution
        .as_ref()
        .map(|execution| execution.command.as_str())
        .or_else(|| {
            tool_input
                .get("command")
                .and_then(serde_json::Value::as_str)
        });
    if is_terminal_validation_attempt(tool_name, result) {
        tool_runtime.record_validation(
            command.unwrap_or_default(),
            result.shell_execution.as_ref().is_some_and(|execution| {
                execution.status == Some(mimir_tools::RetainedTerminalStatus::Completed)
                    && execution.exit_code == Some(0)
                    && !result.is_error
            }),
        );
        workspace_changed = true;
    }

    if attributable {
        tool_runtime.record_runtime_observation(execution_state::observation_from_tool_result(
            tool_name,
            command,
            result.shell_execution.as_ref(),
            &result.output_profile,
            result.is_error,
            Some(result.retry_policy.as_str()),
            Some(duration_millis(duration)),
        ));
    }
    workspace_changed.then(|| tool_runtime.workspace_runtime_state())
}

fn take_subagent_usage(result: &mut ToolResult) -> Option<mimir_types::Usage> {
    let (value, metadata_empty) = {
        let metadata = result.metadata.as_mut()?.as_object_mut()?;
        let value = metadata.remove(mimir_types::SUBAGENT_USAGE_METADATA_KEY)?;
        (value, metadata.is_empty())
    };
    if metadata_empty {
        result.metadata = None;
    }
    serde_json::from_value(value).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subagent_usage_metadata_is_typed_and_removed_before_model_history() {
        let mut result = ToolResult::success("done").with_metadata(serde_json::json!({
            mimir_types::SUBAGENT_USAGE_METADATA_KEY: {
                "input_tokens": 20,
                "output_tokens": 5,
                "reasoning_tokens": 0,
                "cache_read_tokens": 16,
                "cache_write_tokens": 0,
                "total_tokens": 25
            },
            "kept": true
        }));

        let usage = take_subagent_usage(&mut result).expect("usage should decode");

        assert_eq!(usage.input_tokens, 20);
        assert_eq!(usage.cache_read_tokens, 16);
        let metadata = result.metadata.expect("unrelated metadata should remain");
        assert!(
            metadata
                .get(mimir_types::SUBAGENT_USAGE_METADATA_KEY)
                .is_none()
        );
        assert_eq!(metadata["kept"], true);
    }
    use mimir_memory::JsonlSessionStore;
    use mimir_tools::{
        FileChangeFile, FileChangeProfile, FileChangeStatus, RuntimeObservationKind,
        ToolDisplayKind, ToolOutputProfile,
    };
    use tokio_util::sync::CancellationToken;

    #[expect(
        clippy::too_many_lines,
        reason = "the image persistence regression keeps source replacement and replay assertions together"
    )]
    #[tokio::test]
    async fn native_image_display_persists_pixels_after_source_replacement() {
        use base64::Engine as _;
        use mimir_tools::Tool as _;
        use mimir_types::{DisplayContent, IMAGE_SOURCE_TYPE_BASE64};

        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("shot.png");
        image::RgbaImage::from_pixel(2, 3, image::Rgba([255, 0, 0, 255]))
            .save(&path)
            .expect("write png");
        let memory = JsonlSessionStore::temporary();
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .memory(memory.clone())
            .session_id("native-image-display")
            .build()
            .expect("agent");
        let mut state = ToolExecutionState::new(&agent, CancellationToken::new());
        state
            .tool_ctx
            .extensions
            .insert(mimir_tools::view_image::ImageInputSupport::new(true));
        let input = serde_json::json!({"path": path, "detail": "high"});
        let result = mimir_tools::view_image::ViewImageTool
            .execute(input.clone(), &state.tool_ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = observed.clone();
        let _registration = agent.observation_broker().observe(
            crate::ObservationOwner::native("native-image-display"),
            move |observation| {
                let sink = sink.clone();
                async move {
                    sink.lock().unwrap().push(observation.event);
                    Ok(())
                }
            },
        );
        let mut finished = Vec::new();
        record_tool_results(
            &agent,
            &ExecutionController::new(None),
            &mut state,
            &agent.event_emitter(),
            &mut finished,
            vec![ToolExecutionResult {
                tool_id: "image-1".into(),
                tool_name: mimir_tools::tool_names::VIEW_IMAGE.into(),
                tool_input: input.clone(),
                result,
                invocation_id: "image-invocation".into(),
                presentation: mimir_tools::view_image::ViewImageTool.presentation(&input),
                persistence_error: None,
                duration: Duration::ZERO,
                outcome: mimir_types::ToolOutcome::Completed,
            }],
        )
        .await
        .expect("record image result");
        agent.observation_broker().drain().await;
        std::fs::write(&path, "source replaced").expect("replace source");
        std::fs::remove_file(&path).expect("delete source");
        let persisted = memory
            .load("native-image-display")
            .await
            .expect("reload journal");
        let replay = persisted
            .iter()
            .find_map(Message::as_tool_result)
            .expect("result");
        assert_eq!(replay.display_content, finished[0].display_content);
        assert!(observed.lock().unwrap().iter().any(|event| matches!(event,
            SessionEvent::Tool(ToolEvent::Finished(tool)) if tool.display_content == replay.display_content
        )));
        let DisplayContent::Image { source } = &replay.display_content[0] else {
            panic!("image")
        };
        assert_eq!(source.source_type, IMAGE_SOURCE_TYPE_BASE64);
        assert_eq!(source.media_type.as_deref(), Some("image/png"));
        assert!(source.url.is_none());
        let pixels = base64::engine::general_purpose::STANDARD
            .decode(source.data.as_ref().expect("inline pixels"))
            .expect("base64");
        let decoded = image::load_from_memory(&pixels)
            .expect("replay pixels")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 3));
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert!(
            serde_json::to_vec(&replay.display_content).unwrap().len()
                <= mimir_types::MAX_DISPLAY_BYTES
        );
        let ToolResultContent::Blocks(blocks) = &replay.content else {
            panic!("model blocks")
        };
        assert!(blocks.iter().any(
            |block| matches!(block, ContentBlock::Image { source: model } if model == source)
        ));
    }

    #[tokio::test]
    async fn completed_tool_result_is_persisted_and_observed() {
        let memory = JsonlSessionStore::temporary();
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .memory(memory.clone())
            .session_id("tool-result-observation")
            .build()
            .expect("agent should build");
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&observed);
        let _registration = agent.observation_broker().observe(
            crate::ObservationOwner::native("tool-result-test"),
            move |observation| {
                let sink = std::sync::Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(observation.event);
                    Ok(())
                }
            },
        );
        let mut state = ToolExecutionState::new(&agent, CancellationToken::new());
        let event_tx = agent.event_emitter();
        let mut tool_calls = Vec::new();

        record_tool_results(
            &agent,
            &ExecutionController::new(None),
            &mut state,
            &event_tx,
            &mut tool_calls,
            vec![ToolExecutionResult {
                tool_id: "tool-1".to_string(),
                tool_name: "test_tool".to_string(),
                tool_input: serde_json::Value::Null,
                result: ToolResult::success("completed side effect"),
                invocation_id: "invocation-1".into(),
                presentation: mimir_types::ToolPresentation::new(
                    ToolDisplayKind::Generic,
                    "Test tool",
                ),
                persistence_error: None,
                duration: Duration::from_millis(5),
                outcome: mimir_types::ToolOutcome::Completed,
            }],
        )
        .await
        .expect("tool result recording should succeed");
        agent.observation_broker().drain().await;

        assert_eq!(tool_calls.len(), 1);
        assert!(observed.lock().unwrap().iter().any(|event| matches!(
            event,
            SessionEvent::Tool(crate::events::ToolEvent::Finished(tool)) if tool.id == "tool-1"
        )));
        let persisted = memory
            .load("tool-result-observation")
            .await
            .expect("completed tool result should be persisted");
        assert!(persisted.iter().any(|message| {
            message
                .as_tool_result()
                .is_some_and(|result| result.tool_call_id == "tool-1")
        }));
    }
    #[tokio::test]
    async fn model_content_failure_still_emits_finished_tool_event() {
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .build()
            .expect("agent should build");
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&observed);
        let _observation = agent.observation_broker().observe(
            crate::ObservationOwner::native("model-content-failure"),
            move |observation| {
                let sink = std::sync::Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(observation.event);
                    Ok(())
                }
            },
        );
        let mut state = ToolExecutionState::new(&agent, CancellationToken::new());
        let event_tx = agent.event_emitter();
        let mut tool_calls = Vec::new();
        let result = ToolResult::success("completed side effect").with_model_content(vec![
            ContentBlock::Image {
                source: mimir_types::ImageSource::local_path(
                    "/definitely/missing/mimir-regression-image.png",
                    None,
                ),
            },
        ]);

        record_tool_results(
            &agent,
            &ExecutionController::new(None),
            &mut state,
            &event_tx,
            &mut tool_calls,
            vec![ToolExecutionResult {
                invocation_id: "invocation-image".into(),
                presentation: mimir_types::ToolPresentation::new(
                    ToolDisplayKind::Generic,
                    "Image tool",
                ),
                persistence_error: None,
                tool_id: "tool-image".to_string(),
                tool_name: "image_tool".to_string(),
                tool_input: serde_json::Value::Null,
                result,
                duration: Duration::from_millis(5),
                outcome: mimir_types::ToolOutcome::Completed,
            }],
        )
        .await
        .expect_err("missing model image should fail result persistence");

        agent.observation_broker().drain().await;

        assert!(observed.lock().unwrap().iter().any(|event| {
            matches!(
                event,
                SessionEvent::Tool(ToolEvent::Finished(tool)) if tool.id == "tool-image"
            )
        }));
    }

    #[test]
    fn completed_inspection_records_validation() {
        let result = ToolResult::success("tests passed").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "sessionId": 1234,
            "exitCode": 0,
            "status": "completed"
        }));
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .build()
            .expect("agent should build");
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"action": "inspect", "session_id": 1234}),
            &result,
            Duration::from_millis(1),
            true,
        );
        let workspace = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.validations.len(), 1);
        assert_eq!(workspace.validations[0].command, "cargo test -p demo");
        assert!(workspace.validations[0].succeeded);
        let terminated = ToolResult::success("cancelled").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "sessionId": 1234,
            "status": "terminated"
        }));
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"action": "inspect", "session_id": 1234}),
            &terminated,
            Duration::from_millis(1),
            true,
        );
        let workspace = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.validations.len(), 2);
        assert!(!workspace.validations[1].succeeded);
    }

    #[test]
    fn file_change_observation_uses_typed_profile() {
        let result = ToolResult::success("updated").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                binary: false,
                partial: false,
                truncated: false,
                unavailable: false,
                complete: None,

                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: Some(2),
                deletions: Some(1),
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
            "command": "cargo test -p mimir-tools",
            "exitCode": 101,
            "timedOut": false,
            "cwd": "/repo",
            "newCwd": "/repo",
            "duration_ms": 1000,
            "status": "completed"
        }));

        let observation = execution_state::observation_from_tool_result(
            mimir_tools::tool_names::SHELL,
            Some("cargo test -p mimir-tools"),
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

    #[test]
    fn direct_changes_and_validation_outcomes_share_workspace_revision() {
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .build()
            .expect("agent should build");
        let change = ToolResult::success("updated").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                binary: false,
                partial: false,
                truncated: false,
                unavailable: false,
                complete: None,

                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: Some(1),
                deletions: Some(0),
                replacements: Some(1),
                hunks: Vec::new(),
            })),
        );
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            "edit_file",
            &serde_json::Value::Null,
            &change,
            Duration::from_millis(1),
            true,
        );
        let passed = ToolResult::success("ok").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "exitCode": 0,
            "status": "completed"
        }));
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &passed,
            Duration::from_millis(1),
            true,
        );
        let failed = ToolResult::error("failed").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "exitCode": 101,
            "status": "completed"
        }));
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &failed,
            Duration::from_millis(1),
            true,
        );

        let snapshot = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(snapshot.revision, 1);
        assert_eq!(snapshot.mutations[0].paths, ["src/lib.rs"]);
        assert_eq!(snapshot.validations.len(), 2);
        assert!(
            snapshot
                .validations
                .iter()
                .all(|validation| validation.revision == 1)
        );
        assert!(snapshot.validations[0].succeeded);
        assert!(!snapshot.validations[1].succeeded);
    }

    #[test]
    fn identical_rewrite_keeps_validation_current() {
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .build()
            .expect("agent should build");
        let passed = ToolResult::success("ok").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "exitCode": 0,
            "status": "completed"
        }));
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &passed,
            Duration::from_millis(1),
            true,
        );
        let rewrite = |additions, status| {
            ToolResult::success("updated").with_output_profile(ToolOutputProfile::FileChange(
                FileChangeProfile::single(FileChangeFile {
                    binary: false,
                    partial: false,
                    truncated: false,
                    unavailable: false,
                    complete: None,
                    path: "src/lib.rs".to_string(),
                    status,
                    additions: Some(additions),
                    deletions: Some(0),
                    replacements: None,
                    hunks: Vec::new(),
                }),
            ))
        };
        let before = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::WRITE_FILE,
            &serde_json::Value::Null,
            &rewrite(0, FileChangeStatus::Updated),
            Duration::from_millis(1),
            true,
        );
        let after = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(after.revision, before.revision);
        assert!(after.mutations.is_empty());
        assert_eq!(after.validations[0].revision, after.revision);

        // An empty new file is still a change.
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::WRITE_FILE,
            &serde_json::Value::Null,
            &rewrite(0, FileChangeStatus::Created),
            Duration::from_millis(1),
            true,
        );
        let created = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(created.revision, before.revision + 1);
    }

    #[test]
    fn shell_commands_without_declared_change_profiles_do_not_guess_mutations() {
        let agent = Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "the persistence regression does not call the provider",
                )
                .with_context_window(1_024),
            )
            .build()
            .expect("agent should build");
        let shell = ToolResult::success("generated").with_shell_metadata(serde_json::json!({
            "command": "printf generated > src/generated.rs",
            "exitCode": 0,
            "status": "completed"
        }));
        record_runtime_observation_with(
            &agent.runtime.tools.tool_runtime,
            mimir_tools::tool_names::SHELL,
            &serde_json::json!({"command": "printf generated > src/generated.rs"}),
            &shell,
            Duration::from_millis(1),
            true,
        );

        assert_eq!(agent.runtime.tools.tool_runtime.workspace_revision(), 0);
        assert!(
            agent
                .runtime
                .tools
                .tool_runtime
                .workspace_runtime_state()
                .mutations
                .is_empty()
        );
    }
}
