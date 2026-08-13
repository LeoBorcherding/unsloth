use std::time::Duration;

use cersei_tools::{ToolPresentation, ToolResult};
use cersei_types::{CerseiError, ContentBlock, Message, Result, ToolResultContent};
use tokio::sync::mpsc;

use crate::{
    Agent, ExecutionController, FinishedTool,
    events::{SessionEvent, ToolEvent},
};

use super::{
    context::{write_canonical_tool_metadata, write_context_visibility_for_result},
    context_events::{
        emit_agent_event, emit_projected_context_snapshot, emit_required_agent_event,
        record_auxiliary_usage_event,
    },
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
    execution: &ExecutionController,
    state: &mut ToolExecutionState,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_calls: &mut Vec<FinishedTool>,
    results: Vec<ToolExecutionResult>,
    guidance: &mut GuidanceQueue,
) -> Result<()> {
    let mut result_blocks = Vec::new();
    let mut event_delivery_error = None;
    let transcript_group_id = transcript_group_id(agent);
    for result in results {
        let ToolExecutionResult {
            tool_id,
            tool_name,
            tool_input,
            mut result,
            duration,
            ..
        } = result;
        if let Some(usage) = take_subagent_usage(&mut result) {
            record_auxiliary_usage_event(agent, event_tx, &usage).await;
        }
        annotate_tool_error_counts(state, &tool_name, &tool_input, &mut result);
        if let Some(outcome_guidance) = tool_outcome_guidance(&tool_name, &result) {
            guidance.push_tool_outcome(outcome_guidance);
        }
        let projection =
            tool_output::project_tool_output(agent, &tool_name, &tool_input, &result, duration)
                .await;

        for reduction in &projection.reductions {
            emit_completed_tool_event(
                agent,
                event_tx,
                &mut event_delivery_error,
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
        let workspace_state =
            record_runtime_observation(agent, &tool_name, &tool_input, &result, duration);
        promote_execution_phase(execution, &tool_name, &result);
        let mut details = result.details();

        if !result.is_error && agent.runtime.terminal_tool_names.contains(&tool_name) {
            state.terminal_tool_seen = true;
        }
        projection.write_to_details(&mut details);

        let presentation = write_completed_tool_presentation(&result, &mut details);
        if let Some(workspace_state) = workspace_state {
            workspace_state.write_to_details(&mut details);
        }
        write_context_visibility_for_result(&mut details, &projection.model_text);
        write_canonical_tool_metadata(
            &mut details,
            duration_millis(duration),
            &transcript_group_id,
        );

        let finished = FinishedTool {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            result: projection.display.text.clone(),
            model_result: projection.model_text.clone(),
            is_error: result.is_error,
            details: details.clone(),
            output_profile: result.output_profile.clone(),
            presentation,
            duration,
        };
        emit_completed_tool_event(
            agent,
            event_tx,
            &mut event_delivery_error,
            SessionEvent::Tool(ToolEvent::Finished(finished.clone())),
        )
        .await;
        if let Some(event) =
            plan_event_after_tool_end(state, &tool_name, &tool_id, &result, &details)
        {
            emit_completed_tool_event(agent, event_tx, &mut event_delivery_error, event).await;
        }

        let model_content =
            model_visible_tool_result_content(agent, &result, &projection.model_text)?;
        result_blocks.push(Message::tool_result_with_details(
            finished.id.clone(),
            finished.name.clone(),
            model_content,
            finished.is_error,
            finished.details.clone(),
        ));
        tool_calls.push(finished);
    }

    state
        .context_ledger
        .ingest_visible_tool_result_round(&result_blocks, &state.tool_ctx.working_dir);

    history::append_messages_and_pending_file_contexts(agent, result_blocks).await?;

    emit_projected_context_snapshot(agent, event_tx, 0).await;
    event_delivery_error.map_or(Ok(()), Err)
}

async fn emit_completed_tool_event(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    delivery_error: &mut Option<CerseiError>,
    event: SessionEvent,
) {
    if delivery_error.is_some() {
        emit_agent_event(agent, event_tx, event).await;
    } else if let Err(error) = emit_required_agent_event(agent, event_tx, event).await {
        *delivery_error = Some(error);
    }
}

pub(super) fn model_visible_tool_result_content(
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

fn promote_execution_phase(execution: &ExecutionController, tool_name: &str, result: &ToolResult) {
    if !result.is_error
        && matches!(
            result.output_profile,
            cersei_tools::ToolOutputProfile::FileChange(_)
        )
    {
        execution.promote_to_implement();
    }
    if is_terminal_validation_attempt(tool_name, result) {
        execution.promote_to_validate();
    }
}

fn is_terminal_validation_attempt(tool_name: &str, result: &ToolResult) -> bool {
    tool_name == cersei_tools::tool_names::SHELL
        && result.shell_execution.as_ref().is_some_and(|execution| {
            execution.status != Some(cersei_tools::RetainedTerminalStatus::Running)
                && execution_state::is_validation_command(&execution.command)
        })
}

pub(super) fn record_runtime_observation(
    agent: &Agent,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
    duration: Duration,
) -> Option<cersei_tools::WorkspaceRuntimeState> {
    let mut workspace_changed = false;
    if !result.is_error
        && let cersei_tools::ToolOutputProfile::FileChange(profile) = &result.output_profile
    {
        agent.runtime.tool_runtime.record_workspace_mutation(
            tool_name,
            profile.files.iter().map(|file| file.path.clone()),
        );
        workspace_changed = true;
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
        agent.runtime.tool_runtime.record_validation(
            command.unwrap_or_default(),
            result.shell_execution.as_ref().is_some_and(|execution| {
                execution.status == Some(cersei_tools::RetainedTerminalStatus::Completed)
                    && execution.exit_code == Some(0)
                    && !result.is_error
            }),
        );
        workspace_changed = true;
    }

    let observation = execution_state::observation_from_tool_result(
        tool_name,
        command,
        result.shell_execution.as_ref(),
        &result.output_profile,
        result.is_error,
        Some(result.retry_policy.as_str()),
        Some(duration_millis(duration)),
    );
    agent
        .runtime
        .tool_runtime
        .record_runtime_observation(observation);
    workspace_changed.then(|| agent.runtime.tool_runtime.workspace_runtime_state())
}

pub(super) fn write_completed_tool_presentation(
    result: &ToolResult,
    details: &mut serde_json::Value,
) -> ToolPresentation {
    let presentation = result
        .presentation
        .clone()
        .expect("completed tool results carry presentation metadata");
    presentation.write_to_details(details);
    presentation
}

fn take_subagent_usage(result: &mut ToolResult) -> Option<cersei_types::Usage> {
    let (value, metadata_empty) = {
        let metadata = result.metadata.as_mut()?.as_object_mut()?;
        let value = metadata.remove(cersei_types::SUBAGENT_USAGE_METADATA_KEY)?;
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
            cersei_types::SUBAGENT_USAGE_METADATA_KEY: {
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
                .get(cersei_types::SUBAGENT_USAGE_METADATA_KEY)
                .is_none()
        );
        assert_eq!(metadata["kept"], true);
    }
    use async_trait::async_trait;
    use cersei_memory::JsonlSessionStore;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{
        FileChangeFile, FileChangeProfile, FileChangeStatus, RuntimeObservationKind,
        ToolDisplayKind, ToolOutputProfile,
    };
    use tokio_util::sync::CancellationToken;

    #[derive(Clone)]
    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            1_024
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> Result<CompletionStream> {
            unreachable!("the persistence regression does not call the provider")
        }
    }

    #[tokio::test(start_paused = true)]
    async fn event_timeout_persists_completed_tool_result_before_failing_run() {
        let memory = JsonlSessionStore::temporary();
        let agent = Agent::builder()
            .provider(NoopProvider)
            .memory(memory.clone())
            .session_id("event-delivery-timeout")
            .build()
            .expect("agent should build");
        let mut state = ToolExecutionState::new(&agent, CancellationToken::new());
        let (event_tx, _event_rx) = mpsc::channel(1);
        event_tx
            .send(SessionEvent::Run(crate::events::RunEvent::Status(
                "queued".to_string(),
            )))
            .await
            .expect("event queue should fill");
        let mut tool_calls = Vec::new();
        let mut guidance = GuidanceQueue::new();
        let started = tokio::time::Instant::now();

        let error = record_tool_results(
            &agent,
            &ExecutionController::new(None),
            &mut state,
            &event_tx,
            &mut tool_calls,
            vec![ToolExecutionResult {
                tool_id: "tool-1".to_string(),
                tool_name: "test_tool".to_string(),
                tool_input: serde_json::Value::Null,
                result: ToolResult::success("completed side effect")
                    .with_presentation(ToolPresentation::new(ToolDisplayKind::Generic)),
                duration: Duration::from_millis(5),
            }],
            &mut guidance,
        )
        .await
        .expect_err("blocked required event delivery should fail the run");

        assert!(
            error
                .to_string()
                .contains("event delivery made no progress")
        );
        assert_eq!(
            started.elapsed(),
            super::super::context_events::EVENT_DELIVERY_TIMEOUT
        );
        assert_eq!(tool_calls.len(), 1);
        let persisted = memory
            .load("event-delivery-timeout")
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
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        let mut state = ToolExecutionState::new(&agent, CancellationToken::new());
        let (event_tx, mut event_rx) = mpsc::channel(8);
        let mut tool_calls = Vec::new();
        let mut guidance = GuidanceQueue::new();
        let result = ToolResult::success("completed side effect")
            .with_model_content(vec![ContentBlock::Image {
                source: cersei_types::ImageSource::local_path(
                    "/definitely/missing/mimir-regression-image.png",
                    None,
                ),
            }])
            .with_presentation(ToolPresentation::new(ToolDisplayKind::Generic));

        record_tool_results(
            &agent,
            &ExecutionController::new(None),
            &mut state,
            &event_tx,
            &mut tool_calls,
            vec![ToolExecutionResult {
                tool_id: "tool-image".to_string(),
                tool_name: "image_tool".to_string(),
                tool_input: serde_json::Value::Null,
                result,
                duration: Duration::from_millis(5),
            }],
            &mut guidance,
        )
        .await
        .expect_err("missing model image should fail result persistence");

        assert!(
            std::iter::from_fn(|| event_rx.try_recv().ok()).any(|event| {
                matches!(
                    event,
                    SessionEvent::Tool(ToolEvent::Finished(tool)) if tool.id == "tool-image"
                )
            })
        );
    }

    #[test]
    fn typed_tool_result_evidence_promotes_without_regression() {
        let window = crate::ExecutionWindow::new(
            Duration::from_secs(100),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        let change = ToolResult::success("updated").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                complete: None,

                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 1,
                deletions: 0,
                replacements: Some(1),
                hunks: Vec::new(),
            })),
        );
        let failed_change = ToolResult::error("failed").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                complete: None,

                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 0,
                deletions: 0,
                replacements: None,
                hunks: Vec::new(),
            })),
        );

        promote_execution_phase(
            &execution,
            cersei_tools::tool_names::EDIT_FILE,
            &failed_change,
        );
        assert_eq!(execution.snapshot().phase, crate::ExecutionPhase::Explore);

        promote_execution_phase(&execution, cersei_tools::tool_names::EDIT_FILE, &change);
        assert_eq!(execution.snapshot().phase, crate::ExecutionPhase::Implement);

        for result in [
            ToolResult::success("ok").with_shell_metadata(serde_json::json!({
                "command": "cargo test -p demo",
                "exitCode": 0,
                "status": "completed"
            })),
            ToolResult::error("failed").with_shell_metadata(serde_json::json!({
                "command": "cargo test -p demo",
                "exitCode": 101,
                "status": "completed"
            })),
        ] {
            let validation_window = crate::ExecutionWindow::new(
                Duration::from_secs(100),
                crate::ExecutionBudgetSource::ConfiguredRoot,
            );
            let validation_execution = ExecutionController::new(Some(&validation_window));
            promote_execution_phase(
                &validation_execution,
                cersei_tools::tool_names::SHELL,
                &result,
            );
            assert_eq!(
                validation_execution.snapshot().phase,
                crate::ExecutionPhase::Validate
            );
        }

        let failed_validation =
            ToolResult::error("failed").with_shell_metadata(serde_json::json!({
                "command": "cargo test -p demo",
                "exitCode": 101,
                "status": "completed"
            }));
        promote_execution_phase(
            &execution,
            cersei_tools::tool_names::SHELL,
            &failed_validation,
        );

        promote_execution_phase(&execution, cersei_tools::tool_names::EDIT_FILE, &change);
        assert_eq!(execution.snapshot().phase, crate::ExecutionPhase::Validate);
    }

    #[test]
    fn running_or_unrecognized_shell_results_do_not_promote_validation() {
        let window = crate::ExecutionWindow::new(
            Duration::from_secs(100),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        let running = ToolResult::success("started").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "sessionId": 1234,
            "status": "running"
        }));
        promote_execution_phase(&execution, cersei_tools::tool_names::SHELL, &running);
        let foreground_non_validation =
            ToolResult::success("ok").with_shell_metadata(serde_json::json!({
                "command": "cargo run",
                "exitCode": 0,
                "status": "completed"
            }));
        promote_execution_phase(
            &execution,
            cersei_tools::tool_names::SHELL,
            &foreground_non_validation,
        );

        let rejected = ToolResult::error("permission denied");
        promote_execution_phase(&execution, cersei_tools::tool_names::SHELL, &rejected);

        assert_eq!(execution.snapshot().phase, crate::ExecutionPhase::Explore);
    }

    #[test]
    fn completed_inspection_records_and_promotes_validation() {
        let window = crate::ExecutionWindow::new(
            Duration::from_secs(100),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        );
        let execution = ExecutionController::new(Some(&window));
        let result = ToolResult::success("tests passed").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "sessionId": 1234,
            "exitCode": 0,
            "status": "completed"
        }));
        promote_execution_phase(&execution, cersei_tools::tool_names::SHELL, &result);
        assert_eq!(execution.snapshot().phase, crate::ExecutionPhase::Validate);

        let agent = Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        record_runtime_observation(
            &agent,
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"action": "inspect", "session_id": 1234}),
            &result,
            Duration::from_millis(1),
        );
        let workspace = agent.runtime.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.validations.len(), 1);
        assert_eq!(workspace.validations[0].command, "cargo test -p demo");
        assert!(workspace.validations[0].succeeded);
        let terminated = ToolResult::success("cancelled").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "sessionId": 1234,
            "status": "terminated"
        }));
        record_runtime_observation(
            &agent,
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"action": "inspect", "session_id": 1234}),
            &terminated,
            Duration::from_millis(1),
        );
        let workspace = agent.runtime.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.validations.len(), 2);
        assert!(!workspace.validations[1].succeeded);
    }

    #[test]
    fn file_change_observation_uses_typed_profile() {
        let result = ToolResult::success("updated").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                complete: None,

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
            "status": "completed"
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

    #[test]
    fn direct_changes_and_validation_outcomes_share_workspace_revision() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        let change = ToolResult::success("updated").with_output_profile(
            ToolOutputProfile::FileChange(FileChangeProfile::single(FileChangeFile {
                complete: None,

                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 1,
                deletions: 0,
                replacements: Some(1),
                hunks: Vec::new(),
            })),
        );
        record_runtime_observation(
            &agent,
            "edit_file",
            &serde_json::Value::Null,
            &change,
            Duration::from_millis(1),
        );
        let passed = ToolResult::success("ok").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "exitCode": 0,
            "status": "completed"
        }));
        record_runtime_observation(
            &agent,
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &passed,
            Duration::from_millis(1),
        );
        let failed = ToolResult::error("failed").with_shell_metadata(serde_json::json!({
            "command": "cargo test -p demo",
            "exitCode": 101,
            "status": "completed"
        }));
        record_runtime_observation(
            &agent,
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"command": "cargo test -p demo"}),
            &failed,
            Duration::from_millis(1),
        );

        let snapshot = agent.runtime.tool_runtime.workspace_runtime_state();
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
    fn shell_commands_without_declared_change_profiles_do_not_guess_mutations() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        let shell = ToolResult::success("generated").with_shell_metadata(serde_json::json!({
            "command": "printf generated > src/generated.rs",
            "exitCode": 0,
            "status": "completed"
        }));
        record_runtime_observation(
            &agent,
            cersei_tools::tool_names::SHELL,
            &serde_json::json!({"command": "printf generated > src/generated.rs"}),
            &shell,
            Duration::from_millis(1),
        );

        assert_eq!(agent.runtime.tool_runtime.workspace_revision(), 0);
        assert!(
            agent
                .runtime
                .tool_runtime
                .workspace_runtime_state()
                .mutations
                .is_empty()
        );
    }
}
