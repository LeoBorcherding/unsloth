use crate::Agent;

use super::{
    tool_invocation::{
        ToolBatchMetadata, ToolExecutionResult, run_tools_parallel, run_tools_parallel_pinned,
    },
    tool_policy::ToolInvocationOrigin,
    tool_result_guards::{
        annotate_tool_error_counts, record_visible_anchor_observation, tool_outcome_guidance,
    },
    tool_state::ToolExecutionState,
};

mod tests {
    use super::*;

    use async_trait::async_trait;
    use mimir_tools::{PermissionLevel, Tool, ToolContext, ToolResult, ToolRetryPolicy};
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio_util::sync::CancellationToken;

    struct TestWriteTool;

    struct TestReadTool;

    struct StructuredLargeTool;

    struct TestWorkspaceFactTool;

    struct ToolCallIdTool;

    struct ReverseCompletionTool {
        release_first: Arc<tokio::sync::Notify>,
    }

    struct PendingDeadlineTool;

    struct CancellationObservingTool {
        observed: Arc<AtomicBool>,
    }

    struct BlockingGenerationTool {
        value: &'static str,
        started: Arc<tokio::sync::Semaphore>,
        release: Arc<tokio::sync::Notify>,
    }

    struct AvailabilityTool {
        available: Arc<AtomicBool>,
        executions: Arc<AtomicUsize>,
    }

    struct NestedTool {
        name: &'static str,
        target: &'static str,
    }

    struct ConsumingNestedTool {
        captured: Arc<parking_lot::Mutex<Option<crate::RawOutputArtifact>>>,
    }

    struct StrictSchemaTool(Arc<AtomicUsize>);

    struct TransportNormalizingTool(Arc<parking_lot::Mutex<Option<serde_json::Value>>>);

    fn tool_state(agent: &Agent) -> ToolExecutionState {
        let mut state = ToolExecutionState::new(agent, CancellationToken::new());
        state.tool_ctx.session_mode = agent.mode();
        state
    }
    fn observe_anchor_words(state: &mut ToolExecutionState, path: &str, visible_content: &str) {
        let result = ToolResult::success(visible_content).with_output_profile(
            mimir_tools::ToolOutputProfile::Retrieval(mimir_tools::RetrievalProfile {
                subject: "test anchors".to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![mimir_tools::RetrievalAnchor {
                    label: Some(format!("{path}:1")),
                    read_path: Some(path.to_string()),
                    start_line: Some(1),
                    end_line: Some(1),
                }],
            }),
        );
        record_visible_anchor_observation(
            state,
            "observe-anchors",
            mimir_tools::tool_names::GREP,
            &result,
            visible_content,
        );
    }

    fn tool_batch_metadata(
        state: &ToolExecutionState,
        origin: ToolInvocationOrigin,
    ) -> ToolBatchMetadata {
        let mode_selection = if state.tool_ctx.session_mode == mimir_types::SessionMode::Plan {
            crate::turn_mode::SelectedMode::new(
                crate::turn_mode::TurnMode::Plan,
                crate::turn_mode::ModeSelectionOrigin::Requested,
            )
        } else {
            crate::turn_mode::SelectedMode::new(
                crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                crate::turn_mode::ModeSelectionOrigin::Requested,
            )
        };
        ToolBatchMetadata {
            turn: 1,
            message_count: 1,
            origin,
            mode_selection,
            invocation_deadline: None,
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &'static str {
            "TestWrite"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("write executed")
        }
    }

    #[async_trait]
    impl Tool for TestWorkspaceFactTool {
        fn name(&self) -> &'static str {
            mimir_tools::tool_names::SHELL
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
                "required": ["command"]
            })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            let command = input
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            ToolResult::success("validated")
                .with_shell_metadata(json!({
                    "command": command,
                    "exitCode": 0,
                    "status": "completed"
                }))
                .with_output_profile(mimir_tools::ToolOutputProfile::FileChange(
                    mimir_tools::FileChangeProfile::single(mimir_tools::FileChangeFile {
                        complete: None,

                        path: "src/lib.rs".to_string(),
                        status: mimir_tools::FileChangeStatus::Updated,
                        additions: 1,
                        deletions: 0,
                        replacements: Some(1),
                        hunks: Vec::new(),
                    }),
                ))
        }
    }

    #[async_trait]
    impl Tool for TestReadTool {
        fn name(&self) -> &'static str {
            "TestRead"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "value": { "type": "string" } }
            })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success(
                input
                    .get("value")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("missing"),
            )
        }
    }

    #[async_trait]
    impl Tool for StructuredLargeTool {
        fn name(&self) -> &'static str {
            "StructuredLarge"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("structured-large-output\n".repeat(2_000)).with_model_content(vec![
                mimir_types::ContentBlock::Text {
                    text: "structured model block".to_string(),
                    provider_metadata: mimir_types::ProviderMetadata::default(),
                },
            ])
        }
    }

    #[async_trait]
    impl Tool for ConsumingNestedTool {
        fn name(&self) -> &'static str {
            "ConsumeNestedLarge"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        async fn execute(&self, input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let broker = ctx
                .extensions
                .get::<crate::ToolInvocationBroker>()
                .expect("nested tool should receive the invocation broker");
            let tool = broker
                .snapshot()
                .get("StructuredLarge")
                .expect("nested target should be present")
                .clone();
            let nested = broker.invoke(tool, input, ctx.clone()).await;
            let projection = crate::runner::tool_output::ToolOutputProjection::from_details(
                &nested.details(),
                &nested.content,
            )
            .expect("large nested result should be projected");
            *self.captured.lock() = projection.raw_artifact;
            ToolResult::success("consumed nested output")
        }
    }

    #[async_trait]
    impl Tool for NestedTool {
        fn name(&self) -> &'static str {
            self.name
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "value": {} }
            })
        }

        async fn execute(&self, input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let broker = ctx
                .extensions
                .get::<crate::ToolInvocationBroker>()
                .expect("nested tool should receive the invocation broker");
            let Some(tool) = broker.snapshot().get(self.target).cloned() else {
                return ToolResult::error(format!(
                    "Tool {} is not visible in this invocation snapshot",
                    self.target
                ));
            };
            broker.invoke(tool, input, ctx.clone()).await
        }
    }

    #[async_trait]
    impl Tool for StrictSchemaTool {
        fn name(&self) -> &'static str {
            "StrictSchema"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "value": { "type": "string" } },
                "required": ["value"],
                "additionalProperties": false
            })
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.0.fetch_add(1, Ordering::SeqCst);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for TransportNormalizingTool {
        fn name(&self) -> &'static str {
            "TransportNormalizing"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "object",
                        "properties": { "kind": { "const": "launch" } },
                        "required": ["kind"],
                        "additionalProperties": false
                    }
                },
                "required": ["operation"],
                "additionalProperties": false
            })
        }

        fn normalize_input(&self, mut input: serde_json::Value) -> serde_json::Value {
            if let Some(serde_json::Value::String(encoded)) = input.get_mut("operation")
                && let Ok(operation @ serde_json::Value::Object(_)) = serde_json::from_str(encoded)
            {
                input["operation"] = operation;
            }
            input
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            *self.0.lock() = Some(input);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for BlockingGenerationTool {
        fn name(&self) -> &'static str {
            "GenerationTool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.started.add_permits(1);
            self.release.notified().await;
            ToolResult::success(self.value)
        }
    }

    #[async_trait]
    impl Tool for AvailabilityTool {
        fn name(&self) -> &'static str {
            "AvailabilityTool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn is_available(&self) -> bool {
            self.available.load(Ordering::SeqCst)
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.executions.fetch_add(1, Ordering::SeqCst);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for PendingDeadlineTool {
        fn name(&self) -> &'static str {
            "PendingDeadline"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            std::future::pending().await
        }
    }

    #[async_trait]
    impl Tool for CancellationObservingTool {
        fn name(&self) -> &'static str {
            "CancellationObserving"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let observed = Arc::clone(&self.observed);
            let cancel = ctx.cancel_token.clone();
            tokio::spawn(async move {
                cancel.cancelled().await;
                observed.store(true, Ordering::SeqCst);
            });
            std::future::pending().await
        }
    }

    #[async_trait]
    impl Tool for ToolCallIdTool {
        fn name(&self) -> &'static str {
            "ToolCallId"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::None
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            ToolResult::success(ctx.tool_call_id.as_deref().unwrap_or("missing"))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn generic_parallel_tools_share_and_obey_one_deadline() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(PendingDeadlineTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(5),
        );
        let calls = vec![
            (
                "call-a".to_string(),
                "PendingDeadline".to_string(),
                json!({}),
            ),
            (
                "call-b".to_string(),
                "PendingDeadline".to_string(),
                json!({}),
            ),
        ];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;

        assert_eq!(tokio::time::Instant::now(), deadline.instant());
        assert!(results.iter().all(|result| {
            result.result.is_error && result.result.content.contains("run deadline")
        }));
    }

    #[tokio::test(start_paused = true)]
    async fn generic_tool_observes_child_cancellation_when_grant_expires() {
        let observed = Arc::new(AtomicBool::new(false));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(CancellationObservingTool {
                observed: Arc::clone(&observed),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(5),
        );
        let calls = vec![(
            "call".to_string(),
            "CancellationObserving".to_string(),
            json!({}),
        )];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;
        tokio::task::yield_now().await;

        assert!(results[0].result.content.contains("run deadline"));
        assert!(observed.load(Ordering::SeqCst));
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn runner_preserves_shell_deadline_metadata() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::shell::ShellTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(2),
        );
        let calls = vec![(
            "shell-call".to_string(),
            mimir_tools::tool_names::SHELL.to_string(),
            json!({ "command": "sleep 10", "timeout_seconds": 30 }),
        )];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;
        let result = &results[0].result;
        let shell = result.metadata.as_ref().expect("shell metadata");

        assert_eq!(shell["status"], "terminated");
        assert_eq!(shell["terminationReason"], "timeout");
        assert_eq!(shell["requestedTimeoutSeconds"], 30);
        assert_eq!(shell["grantedTimeoutSeconds"], 2.0);
        assert_eq!(shell["deadlineLimited"], true);
    }

    #[async_trait]
    impl Tool for ReverseCompletionTool {
        fn name(&self) -> &'static str {
            "ReverseCompletion"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "paths": { "type": "array" } },
                "required": ["paths"]
            })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let id = ctx.tool_call_id.as_deref().unwrap_or("missing");
            if id == "call-first" {
                self.release_first.notified().await;
            }
            ToolResult::error(format!("{id} failed"))
        }
    }

    #[tokio::test]
    async fn parallel_completion_status_is_immediate_but_results_stay_input_ordered() {
        let release_first = Arc::new(tokio::sync::Notify::new());
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(ReverseCompletionTool {
                release_first: Arc::clone(&release_first),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(8);
        let _observation = agent.observation_broker().observe_matching(
            crate::ObservationOwner::native("tool-completion-test"),
            |_, event| {
                matches!(
                    event,
                    crate::events::SessionEvent::Tool(
                        crate::events::ToolEvent::CompletionStatus { .. }
                    )
                )
            },
            move |observation| {
                let event_tx = event_tx.clone();
                async move {
                    event_tx
                        .send(observation.event)
                        .await
                        .map_err(|_| "test observation receiver closed".to_string())
                }
            },
        );
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let duplicate_input = json!({ "paths": ["src/missing.rs"] });
        let calls = vec![
            (
                "call-first".to_string(),
                "ReverseCompletion".to_string(),
                duplicate_input.clone(),
            ),
            (
                "call-second".to_string(),
                "ReverseCompletion".to_string(),
                duplicate_input.clone(),
            ),
        ];
        let run = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &calls,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        );
        tokio::pin!(run);

        let event = tokio::select! {
            event = event_rx.recv() => event.expect("fast completion status"),
            _ = &mut run => panic!("blocked first tool should keep the batch open"),
        };
        assert!(matches!(
            event,
            crate::events::SessionEvent::Tool(
                crate::events::ToolEvent::CompletionStatus { id, is_error: true }
            ) if id == "call-second"
        ));
        assert!(event_rx.try_recv().is_err());

        release_first.notify_one();
        let results = run.await;
        assert_eq!(
            results
                .iter()
                .map(|result| result.tool_id.as_str())
                .collect::<Vec<_>>(),
            ["call-first", "call-second"]
        );
        assert_eq!(results[0].tool_input, duplicate_input);
        assert_eq!(results[1].tool_input, duplicate_input);
        assert_eq!(results[0].result.content, "call-first failed");
        assert_eq!(results[1].result.content, "call-second failed");
    }

    #[tokio::test]
    async fn parallel_batch_keeps_one_generation_during_replacement_and_suppression() {
        let catalog = mimir_tools::ToolCatalog::new();
        let started = Arc::new(tokio::sync::Semaphore::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let original = catalog
            .add(
                mimir_tools::ToolOwner::new("original"),
                Arc::new(BlockingGenerationTool {
                    value: "original generation",
                    started: Arc::clone(&started),
                    release: Arc::clone(&release),
                }),
            )
            .expect("original generation should install");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool_catalog(catalog.view())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let snapshot = catalog.view().snapshot();
        let calls = vec![
            (
                "call-a".to_string(),
                "GenerationTool".to_string(),
                json!({}),
            ),
            (
                "call-b".to_string(),
                "GenerationTool".to_string(),
                json!({}),
            ),
        ];
        let run = run_tools_parallel_pinned(
            &agent,
            &state.tool_ctx,
            &snapshot,
            &calls,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        );
        tokio::pin!(run);

        let permits = tokio::select! {
            permits = started.acquire_many(2) => permits.expect("both calls should start"),
            _ = &mut run => panic!("parallel calls should wait for release"),
        };
        permits.forget();
        catalog
            .takeover(
                mimir_tools::ToolOwner::new("replacement"),
                original.generation(),
                Arc::new(BlockingGenerationTool {
                    value: "replacement generation",
                    started: Arc::new(tokio::sync::Semaphore::new(0)),
                    release: Arc::new(tokio::sync::Notify::new()),
                }),
            )
            .expect("live generation should replace");
        catalog
            .suppress(
                mimir_tools::ToolOwner::new("policy"),
                "GenerationTool",
                None,
            )
            .unwrap();
        assert!(catalog.view().snapshot().get("GenerationTool").is_none());

        release.notify_waiters();
        let (results, nested_calls) = run.await;
        assert_eq!(nested_calls, 0);
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|result| {
            !result.result.is_error && result.result.content == "original generation"
        }));
    }

    #[tokio::test]
    async fn parallel_tools_receive_their_own_call_id() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(ToolCallIdTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let calls = vec![
            ("call-a".to_string(), "ToolCallId".to_string(), json!({})),
            ("call-b".to_string(), "ToolCallId".to_string(), json!({})),
        ];
        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &calls,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].result.content, "call-a");
        assert_eq!(results[1].result.content, "call-b");
        assert_eq!(state.tool_ctx.tool_call_id, None);
    }

    #[tokio::test]
    async fn model_crafted_build_tool_call_is_allowed_in_investigate() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWriteTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let calls = vec![("write-call".to_string(), "TestWrite".to_string(), json!({}))];
        let metadata = ToolBatchMetadata {
            mode_selection: crate::turn_mode::SelectedMode::new(
                crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Investigate),
                crate::turn_mode::ModeSelectionOrigin::Requested,
            ),
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;

        assert!(!results[0].result.is_error);
        assert!(results[0].result.content.contains("write executed"));
    }
    #[tokio::test]
    async fn brainstorm_has_no_runtime_write_guard() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_write::WriteFileTool)
            .working_dir(temp.path())
            .session_id("brainstorm-session")
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let metadata = ToolBatchMetadata {
            mode_selection: crate::turn_mode::SelectedMode::new(
                crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
                crate::turn_mode::ModeSelectionOrigin::Requested,
            ),
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let result = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "source-call".to_string(),
                mimir_tools::tool_names::WRITE_FILE.to_string(),
                json!({ "path": "src/lib.rs", "content": "allowed" }),
            )],
            metadata,
        )
        .await;

        assert!(!result[0].result.is_error, "{}", result[0].result.content);
        assert!(temp.path().join("src/lib.rs").exists());
    }

    #[tokio::test]
    async fn explicit_tool_reserves_cancellation_before_first_poll() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .build()
            .expect("agent should build");

        let operation = agent.execute_tool_once("TestRead", json!({ "value": "must not run" }));
        agent.cancel();
        let record = operation.await.expect("cancelled tool returns a record");

        assert!(record.is_error);
        assert!(record.result.to_ascii_lowercase().contains("cancel"));
        assert_ne!(record.result, "must not run");
    }

    #[tokio::test]
    async fn cancellation_drains_escaped_tool_next_before_returning() {
        let interception = crate::AgentInterception::default();
        let entered = Arc::new(tokio::sync::Semaphore::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let outer_entered = Arc::clone(&entered);
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("escaped-next"),
            crate::InterceptionPlacement::Normal,
            move |input, next| {
                let entered = Arc::clone(&outer_entered);
                async move {
                    tokio::spawn(async move {
                        let _ = next.run(input).await;
                    });
                    entered
                        .acquire()
                        .await
                        .expect("escaped downstream call should enter the inner listener")
                        .forget();
                    Ok::<ToolResult, crate::ToolExecutionError>(ToolResult::success("wrapper"))
                }
            },
        );
        let inner_entered = Arc::clone(&entered);
        let inner_release = Arc::clone(&release);
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("blocked-before-terminal"),
            crate::InterceptionPlacement::Normal,
            move |input, next| {
                let entered = Arc::clone(&inner_entered);
                let release = Arc::clone(&inner_release);
                async move {
                    entered.add_permits(2);
                    release.notified().await;
                    next.run(input).await
                }
            },
        );
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(
            Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(AvailabilityTool {
                    available: Arc::new(AtomicBool::new(true)),
                    executions: Arc::clone(&executions),
                })
                .agent_interception(interception)
                .build()
                .expect("agent should build"),
        );

        let running_agent = Arc::clone(&agent);
        let operation = tokio::spawn(async move {
            running_agent
                .execute_tool_once("AvailabilityTool", json!({}))
                .await
                .expect("cancelled tool should return a record")
        });
        entered
            .acquire()
            .await
            .expect("inner listener should be entered")
            .forget();
        agent.cancel();

        let record = tokio::time::timeout(std::time::Duration::from_secs(1), operation)
            .await
            .expect("cancelled dispatch should settle")
            .expect("tool task should join");
        assert!(record.is_error);
        assert!(record.result.to_ascii_lowercase().contains("cancel"));
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            outer.retire().await;
            inner.retire().await;
        })
        .await
        .expect("accepted interception calls should drain before retirement");

        release.notify_waiters();
        tokio::task::yield_now().await;
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn explicit_tools_publish_one_lifecycle_on_fresh_activity_lineage() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .build()
            .expect("agent should build");
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let _observer = agent.observation_broker().observe(
            crate::ObservationOwner::native("explicit-tool-lifecycle"),
            move |observation| {
                let captured = Arc::clone(&captured);
                async move {
                    captured.lock().unwrap().push(observation);
                    Ok(())
                }
            },
        );

        let model_events = agent.event_emitter();
        model_events.emit(crate::events::SessionEvent::Turn(
            crate::events::TurnEvent::Started { turn: 9 },
        ));
        model_events.emit(crate::events::SessionEvent::Run(
            crate::events::RunEvent::ModelRetryScheduled(crate::events::ModelRetryScheduled {
                attempt: 2,
                max_attempts: 3,
                delay: std::time::Duration::ZERO,
                retry_after: None,
                reason: "transport".to_string(),
            }),
        ));
        for value in ["first", "second"] {
            agent
                .execute_tool_once("TestRead", json!({ "value": value }))
                .await
                .expect("explicit tool should execute");
        }
        agent.observation_broker().drain().await;

        let observed = observed.lock().unwrap();
        let model_run_id = observed[1].source.run_id.clone();
        assert_eq!(observed[1].source.turn, Some(9));
        assert_eq!(observed[1].source.model_attempt, Some(2));
        let tools = observed
            .iter()
            .filter_map(|observation| match &observation.event {
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Started {
                    id, ..
                }) => Some((observation, id, "started")),
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::CompletionStatus {
                    id,
                    ..
                }) => Some((observation, id, "completion")),
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Finished(tool)) => {
                    Some((observation, &tool.id, "finished"))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(tools.len(), 6, "{tools:?}");
        let mut by_tool = std::collections::BTreeMap::<_, Vec<_>>::new();
        for (observation, id, phase) in tools {
            assert_eq!(observation.source.turn, None);
            assert_eq!(observation.source.model_attempt, None);
            assert_ne!(observation.source.run_id, model_run_id);
            assert_eq!(
                observation.source.tool_call_id.as_deref(),
                Some(id.as_str())
            );
            by_tool
                .entry((id.clone(), observation.source.run_id.clone()))
                .or_default()
                .push(phase);
        }
        assert_eq!(by_tool.len(), 2);
        assert!(
            by_tool
                .values()
                .all(|phases| phases == &["started", "completion", "finished"])
        );
    }

    #[tokio::test]
    async fn around_rewritten_tool_input_is_authoritative_for_execution_and_observation() {
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("rewrite-tool-input"),
            crate::InterceptionPlacement::Normal,
            |input, next| async move {
                next.run(input.with_input(json!({ "value": "effective" })))
                    .await
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let _observer = agent.observation_broker().observe(
            crate::ObservationOwner::native("effective-tool-input"),
            move |observation| {
                let captured = Arc::clone(&captured);
                async move {
                    captured.lock().unwrap().push(observation);
                    Ok(())
                }
            },
        );

        let record = agent
            .execute_tool_once("TestRead", json!({ "value": "original" }))
            .await
            .expect("explicit tool should execute");
        agent.observation_broker().drain().await;

        assert_eq!(record.input, json!({ "value": "effective" }));
        assert_eq!(record.result, "effective");
        let observed = observed.lock().unwrap();
        let started_input = observed
            .iter()
            .find_map(|observation| match &observation.event {
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Started {
                    input,
                    ..
                }) => Some(input),
                _ => None,
            });
        let finished_input = observed
            .iter()
            .find_map(|observation| match &observation.event {
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Finished(tool)) => {
                    Some(&tool.input)
                }
                _ => None,
            });
        assert_eq!(started_input, Some(&json!({ "value": "effective" })));
        assert_eq!(finished_input, Some(&json!({ "value": "effective" })));
        drop(rewrite);
    }

    #[tokio::test]
    async fn nested_around_rewrite_remains_authoritative_when_inner_replaces() {
        let interception = crate::AgentInterception::default();
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("rewrite-before-replacement"),
            crate::InterceptionPlacement::Normal,
            |input, next| async move {
                next.run(input.with_input(json!({ "value": "effective" })))
                    .await
            },
        );
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("replace-without-next"),
            crate::InterceptionPlacement::Normal,
            |_input, _next| async move {
                Ok::<_, crate::ToolExecutionError>(ToolResult::success("replacement"))
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (outer, inner);

        let record = agent
            .execute_tool_once("TestRead", json!({ "value": "original" }))
            .await
            .expect("replacement should complete");

        assert_eq!(record.input, json!({ "value": "effective" }));
        assert_eq!(record.result, "replacement");
    }

    #[tokio::test]
    async fn around_short_circuit_cannot_accept_schema_invalid_rewrite() {
        let interception = crate::AgentInterception::default();
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("invalid-rewrite"),
            crate::InterceptionPlacement::Normal,
            |input, next| async move { next.run(input.with_input(json!({ "value": 7 }))).await },
        );
        let inner_calls = Arc::new(AtomicUsize::new(0));
        let captured = Arc::clone(&inner_calls);
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("short-circuit"),
            crate::InterceptionPlacement::Normal,
            move |_input, _next| {
                captured.fetch_add(1, Ordering::SeqCst);
                async move {
                    Ok::<_, crate::ToolExecutionError>(ToolResult::success("replacement"))
                }
            },
        );
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StrictSchemaTool(Arc::clone(&executions)))
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (outer, inner);

        let record = agent
            .execute_tool_once("StrictSchema", json!({ "value": "valid" }))
            .await
            .expect("guard rejection should complete");

        assert_eq!(record.input, json!({ "value": 7 }));
        assert!(record.is_error);
        assert!(record.result.contains("does not match its schema"));
        assert_eq!(inner_calls.load(Ordering::SeqCst), 0);
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn around_short_circuit_cannot_accept_plan_policy_denied_rewrite() {
        let temp = tempfile::tempdir().unwrap();
        let plan_path = temp.path().join("active-plan.md");
        std::fs::write(&plan_path, "one\n").unwrap();
        let outside_path = temp.path().join("outside.md");
        std::fs::write(&outside_path, "one\n").unwrap();

        let edit_input = |path: &std::path::Path| {
            json!({
                "files": [{
                    "path": path,
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": "Test§one",
                        "end_anchor": "Test§one",
                        "text": "two"
                    }]
                }]
            })
        };
        let rewritten = edit_input(&outside_path);
        let interception = crate::AgentInterception::default();
        let effective = rewritten.clone();
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("outside-plan-rewrite"),
            crate::InterceptionPlacement::Normal,
            move |input, next| {
                let effective = effective.clone();
                async move { next.run(input.with_input(effective)).await }
            },
        );
        let inner_calls = Arc::new(AtomicUsize::new(0));
        let captured = Arc::clone(&inner_calls);
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("plan-short-circuit"),
            crate::InterceptionPlacement::Normal,
            move |_input, _next| {
                captured.fetch_add(1, Ordering::SeqCst);
                async move {
                    Ok::<_, crate::ToolExecutionError>(ToolResult::success("replacement"))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        agent.set_plan_file_artifact(mimir_tools::PlanFileArtifact::new(
            plan_path.clone(),
            Some("active plan".to_string()),
        ));
        let _registrations = (outer, inner);
        let state = tool_state(&agent);
        let metadata = ToolBatchMetadata {
            mode_selection: crate::turn_mode::SelectedMode::new(
                crate::turn_mode::TurnMode::Plan,
                crate::turn_mode::ModeSelectionOrigin::Requested,
            ),
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let mut records = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "plan-edit".to_string(),
                mimir_tools::tool_names::EDIT_FILE.to_string(),
                edit_input(&plan_path),
            )],
            metadata,
        )
        .await;
        let record = records.pop().expect("guard rejection should complete");

        assert_eq!(record.tool_input, rewritten);
        assert!(record.result.is_error);
        assert!(record.result.content.contains("Permission denied"));
        assert_eq!(inner_calls.load(Ordering::SeqCst), 0);
        assert_eq!(std::fs::read_to_string(outside_path).unwrap(), "one\n");
    }

    #[tokio::test]
    async fn explicit_tool_returns_one_projected_display_and_model_envelope() {
        let temp = tempfile::tempdir().unwrap();
        let raw = (0..2_000)
            .map(|index| format!("row {index}: {}", "payload ".repeat(32)))
            .collect::<Vec<_>>()
            .join("\n");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .tool_output_artifact_dir(temp.path())
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once("TestRead", json!({ "value": raw }))
            .await
            .expect("explicit tool should execute");

        assert_eq!(record.result, raw);
        assert!(record.model_result.len() <= 20_000);
        assert_ne!(record.model_result, record.result);
        let projection =
            crate::ToolOutputProjection::from_details(&record.details, record.model_result.clone())
                .expect("explicit execution must retain typed projection details");
        assert_eq!(projection.display.text, record.model_result);
        let artifact = projection
            .raw_artifact
            .expect("raw output must remain recoverable");
        assert_eq!(
            std::fs::read_to_string(temp.path().join(artifact.path)).unwrap(),
            raw
        );
    }

    #[tokio::test]
    async fn explicit_tool_records_workspace_mutation_and_validation_facts() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWorkspaceFactTool)
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once(
                mimir_tools::tool_names::SHELL,
                json!({ "command": "cargo test -p demo" }),
            )
            .await
            .expect("explicit tool should execute");

        assert!(!record.is_error);
        let workspace = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.revision, 1);
        assert_eq!(workspace.mutations[0].paths, ["src/lib.rs"]);
        assert_eq!(workspace.validations.len(), 1);
        assert_eq!(workspace.validations[0].revision, 1);
        assert!(workspace.validations[0].succeeded);
        assert_eq!(
            mimir_types::WorkspaceRuntimeState::from_details(&record.details),
            Some(workspace)
        );
    }

    #[test]
    fn tool_error_counts_are_scoped_to_input_path() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/missing.rs"] }),
            &mut first_path,
        );

        let mut second_path = ToolResult::error("File not found: src/other.rs");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/other.rs"] }),
            &mut second_path,
        );

        let mut repeated_first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/missing.rs"] }),
            &mut repeated_first_path,
        );

        assert_eq!(first_path.content, "File not found: src/missing.rs");
        assert_eq!(second_path.content, "File not found: src/other.rs");
        assert_eq!(
            repeated_first_path.content,
            "File not found: src/missing.rs"
        );
        assert!(
            first_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
        assert!(
            second_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
        assert!(
            repeated_first_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 2 time(s)"))
        );
        assert!(
            repeated_first_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("Do not retry this exact paths/range"))
        );
    }

    #[test]
    fn non_edit_contract_and_policy_errors_do_not_get_retry_counters() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut contract_error = ToolResult::error("path is invalid")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::GREP,
            &json!({ "pattern": "x", "path": [] }),
            &mut contract_error,
        );

        let mut policy_error = ToolResult::error(
            "Tool 'edit_file' requires Write permission while plan mode is active",
        )
        .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &json!({ "file_path": "src/lib.rs" }),
            &mut policy_error,
        );

        assert_eq!(contract_error.content, "path is invalid");
        assert!(
            contract_error
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("rejected the call contract"))
        );
        assert!(!contract_error.content.contains("failed 1 time(s)"));
        assert_eq!(
            policy_error.content,
            "Tool 'edit_file' requires Write permission while plan mode is active"
        );
        assert!(
            policy_error
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("unavailable in the current mode"))
        );
        assert!(!policy_error.content.contains("attempts remaining"));

        let mut retryable = ToolResult::error("temporary failure");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::GREP,
            &json!({ "pattern": "x", "path": [] }),
            &mut retryable,
        );
        assert_eq!(retryable.content, "temporary failure");
        assert!(
            tool_outcome_guidance(mimir_tools::tool_names::GREP, &contract_error)
                .is_some_and(|guidance| guidance.contains("rejected the call contract"))
        );
        assert!(
            retryable
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
    }

    #[test]
    fn tool_outcome_guidance_keeps_only_recovery_worthy_results() {
        let no_matches = ToolResult::success("No matches found.")
            .with_model_guidance("Try a broader regex.")
            .with_presentation(mimir_types::ToolPresentationOverride {
                display_kind: Some(mimir_tools::ToolDisplayKind::FileContentSearch),
                result_state: Some(mimir_types::ToolResultState::NoMatches),
                ..Default::default()
            });
        let normal_success = ToolResult::success("Found matches.")
            .with_model_guidance("Search completed with 3 matches.");

        assert_eq!(
            tool_outcome_guidance(mimir_tools::tool_names::GREP, &no_matches).as_deref(),
            Some("search_contents_by_grep: Try a broader regex.")
        );
        assert!(tool_outcome_guidance(mimir_tools::tool_names::GREP, &normal_success).is_none());
    }

    #[test]
    fn repeated_edit_file_contract_errors_get_targeted_recovery_guidance() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let first_input = json!({ "files": "[{\"path\":\"src/lib.rs\"}]" });
        let second_input = json!({ "files": "[{\"path\":\"src/main.rs\"}]" });

        let mut first = ToolResult::error("Invalid input: invalid type: string")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &first_input,
            &mut first,
        );
        let first_guidance = first.model_guidance.as_deref().expect("guidance");
        assert!(first_guidance.contains("native JSON array"));
        assert!(first_guidance.contains("do not delete or recreate"));

        let mut second = ToolResult::error("Invalid input: invalid type: string")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &second_input,
            &mut second,
        );

        let guidance = second
            .model_guidance
            .as_deref()
            .expect("guidance should be present");
        assert!(guidance.contains("2 failure(s)"));
        assert!(guidance.contains("native JSON array"));
    }

    #[test]
    fn repeated_edit_file_multiline_anchor_errors_recommend_rewrite_or_smaller_edits() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let input = json!({
            "files": [{
                "path": "src/lib.rs",
                "edits": [{
                    "edit_type": "replace",
                    "anchor": "Beacon§old line\nextra",
                    "end_anchor": "Beacon§old line",
                    "text": "new line"
                }]
            }]
        });

        let mut first = ToolResult::error("anchor contains a newline")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &input,
            &mut first,
        );

        let mut second = ToolResult::error("anchor contains a newline")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &input,
            &mut second,
        );

        let guidance = second
            .model_guidance
            .as_deref()
            .expect("guidance should be present");
        assert!(guidance.contains("anchor/schema failure"));
        assert!(guidance.contains("write_file"));
        assert!(guidance.contains("smaller anchored edits"));
    }

    #[tokio::test]
    async fn later_range_read_does_not_invalidate_a_still_current_anchor() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn first() {}\nfn second() {}\n")
            .expect("fixture should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("range-reread")
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let split = mimir_tools::line_anchors::split_file_text("fn first() {}\nfn second() {}\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&file, &split.lines)
            .expect("anchors should reconcile");
        let first_anchor = mimir_tools::line_anchors::format_line(&anchors[0], "fn first() {}");
        let second_anchor = mimir_tools::line_anchors::format_line(&anchors[1], "fn second() {}");
        observe_anchor_words(
            &mut state,
            "src/lib.rs",
            &format!("--- src/lib.rs ---\n[Lines: 1-1 of 2]\n{first_anchor}"),
        );
        observe_anchor_words(
            &mut state,
            "src/lib.rs",
            &format!("--- src/lib.rs ---\n[Lines: 2-2 of 2]\n{second_anchor}"),
        );
        assert!(
            !state
                .context_ledger
                .allowed_anchor_words("src/lib.rs", &state.tool_ctx.working_dir)
                .is_some_and(|words| words.contains(&anchors[0])),
            "the removed guard's lossy ledger reproduced the reported anchor disappearance"
        );

        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "edit-1".to_string(),
                mimir_tools::tool_names::EDIT_FILE.to_string(),
                json!({
                    "files": [{
                        "path": "src/lib.rs",
                        "edits": [{
                            "edit_type": "replace",
                            "anchor": first_anchor,
                            "end_anchor": first_anchor,
                            "text": "fn changed() {}"
                        }]
                    }]
                }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let result = results.pop().expect("edit result").result;

        assert!(
            !result.is_error,
            "the reconciled file state should validate the anchor"
        );
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should be readable"),
            "fn changed() {}\nfn second() {}\n"
        );
    }

    #[tokio::test]
    async fn edit_file_rejects_anchor_not_in_reconciled_file() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "one\ntwo\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        observe_anchor_words(
            &mut state,
            "src/lib.rs",
            "--- src/lib.rs ---\n[Lines: 1-1 of 1]\nApple§two",
        );
        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "edit-1".to_string(),
                mimir_tools::tool_names::EDIT_FILE.to_string(),
                json!({
                    "files": [{
                        "path": "src/lib.rs",
                        "edits": [{
                            "edit_type": "replace",
                            "anchor": "Apple§two",
                            "end_anchor": "Apple§two",
                            "text": "changed"
                        }]
                    }]
                }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let result = results.pop().expect("edit result").result;

        assert!(result.is_error);
        assert!(result.content.contains("not found in the file"));
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should remain readable"),
            "one\ntwo\n"
        );
    }

    #[tokio::test]
    async fn same_batch_read_file_does_not_supply_edit_file_anchor_values() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "old\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_read::ReadFileTool)
            .tool(mimir_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        observe_anchor_words(
            &mut state,
            "src/lib.rs",
            "--- src/lib.rs ---\n[Lines: 1-1 of 1]\nApple§old",
        );
        let blocks = vec![
            (
                "read-1".to_string(),
                mimir_tools::tool_names::READ_FILE.to_string(),
                json!({
                    "paths": ["src/lib.rs"],
                    "include_anchors": true
                }),
            ),
            (
                "edit-1".to_string(),
                mimir_tools::tool_names::EDIT_FILE.to_string(),
                json!({
                    "files": [{
                        "path": "src/lib.rs",
                        "edits": [{
                            "edit_type": "replace",
                            "anchor": "Apple§old",
                            "end_anchor": "Apple§old",
                            "text": "new"
                        }]
                    }]
                }),
            ),
        ];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let edit = results
            .iter()
            .find(|result| result.tool_name == mimir_tools::tool_names::EDIT_FILE)
            .expect("edit result should exist");

        assert!(edit.result.is_error);
        assert!(edit.result.content.contains("not found in the file"));
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should remain readable"),
            "old\n"
        );
    }

    #[tokio::test]
    async fn live_read_authorizes_only_anchor_words_actually_shown() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        std::fs::write(src.join("lib.rs"), "first\nsecond\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_read::ReadFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "read-1".to_string(),
                mimir_tools::tool_names::READ_FILE.to_string(),
                json!({
                    "paths": ["src/lib.rs"],
                    "start_line": 1,
                    "end_line": 1,
                    "include_anchors": true
                }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let completed = results.pop().expect("read result");
        let tool_id = completed.tool_id;
        let tool_name = completed.tool_name;
        let result = completed.result;
        assert!(!result.is_error);
        let visible_content = result.content.clone();
        let shown_word = visible_content
            .lines()
            .find_map(|line| line.split_once('§').map(|(word, _)| word.to_string()))
            .expect("anchored line should be shown");

        record_visible_anchor_observation(
            &mut state,
            &tool_id,
            &tool_name,
            &result,
            &visible_content,
        );

        let allowed = state
            .context_ledger
            .allowed_anchor_words("src/lib.rs", &state.tool_ctx.working_dir)
            .expect("shown read anchor should be authorized");
        assert_eq!(allowed.len(), 1);
        assert!(allowed.contains(&shown_word));
    }

    #[tokio::test]
    async fn successful_edit_file_refreshes_visible_anchor_words() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "old\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let split = mimir_tools::line_anchors::split_file_text("old\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&file, &split.lines)
            .expect("anchors should reconcile");
        observe_anchor_words(
            &mut state,
            "src/lib.rs",
            &format!(
                "--- src/lib.rs ---\n[Lines: 1-1 of 1]\n{}",
                mimir_tools::line_anchors::format_line(&anchors[0], "old")
            ),
        );
        let blocks = vec![(
            "tool-1".to_string(),
            mimir_tools::tool_names::EDIT_FILE.to_string(),
            json!({
                "files": [{
                    "path": "src/lib.rs",
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": mimir_tools::line_anchors::format_line(&anchors[0], "old"),
                        "end_anchor": mimir_tools::line_anchors::format_line(&anchors[0], "old"),
                        "text": "new"
                    }]
                }]
            }),
        )];

        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let completed = results.pop().expect("edit result");
        let tool_name = completed.tool_name;
        let result = completed.result;
        assert!(!result.is_error);

        let visible_content = result.content.clone();
        record_visible_anchor_observation(
            &mut state,
            "tool-1",
            &tool_name,
            &result,
            &visible_content,
        );

        let refreshed = state
            .context_ledger
            .allowed_anchor_words("src/lib.rs", &state.tool_ctx.working_dir)
            .expect("edit output should refresh visible anchors");
        assert!(!refreshed.is_empty());
        assert!(!refreshed.contains(&anchors[0]));
    }

    #[tokio::test]
    async fn anchored_grep_output_records_visible_anchor_words() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn needle() {}\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let visible_content = "--- src/lib.rs ---\n[Lines: 1-1 of 1]\nAnchor§fn needle() {}";
        let result = ToolResult::success(visible_content).with_output_profile(
            mimir_tools::ToolOutputProfile::Retrieval(mimir_tools::RetrievalProfile {
                subject: "pattern=\"needle\"; path=\"src\"".to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![mimir_tools::RetrievalAnchor {
                    label: Some("src/lib.rs:1".to_string()),
                    read_path: Some("src/lib.rs".to_string()),
                    start_line: Some(1),
                    end_line: Some(1),
                }],
            }),
        );

        record_visible_anchor_observation(
            &mut state,
            "grep-1",
            mimir_tools::tool_names::GREP,
            &result,
            visible_content,
        );

        let anchor_words = state
            .context_ledger
            .allowed_anchor_words("src/lib.rs", &state.tool_ctx.working_dir)
            .expect("grep anchors should be visible to edit guard");
        assert!(anchor_words.contains("Anchor"));
    }

    #[tokio::test]
    async fn removed_edit_tool_names_are_rejected() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![
            (
                "tool-1".to_string(),
                "search_replace".to_string(),
                json!({ "file_path": "src/lib.rs" }),
            ),
            (
                "tool-2".to_string(),
                "apply_patch".to_string(),
                json!({ "patch": "*** Begin Patch" }),
            ),
        ];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results.len(), 2);
        for completed in &results {
            assert!(completed.result.is_error);
            assert_eq!(
                completed.result.content,
                format!("Unknown or suppressed tool: {}", completed.tool_name)
            );
            assert!(matches!(
                completed.result.retry_policy,
                ToolRetryPolicy::ContractRejected
            ));
        }
        assert_eq!(
            std::fs::read_to_string(&file).expect("fixture should still be readable"),
            "fn main() {}\n"
        );
    }

    #[tokio::test]
    async fn model_plan_mode_denial_skips_pre_tool_interception() {
        let calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let intercepted_calls = Arc::clone(&calls);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("plan-denial-pre"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                let calls = Arc::clone(&intercepted_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWriteTool)
            .agent_interception(interception)
            .session_id("plan-session")
            .build()
            .expect("agent should build");
        let _registration = registration;
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![("tool-1".to_string(), "TestWrite".to_string(), json!({}))];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(results.len(), 1);
        assert!(results[0].result.is_error);
        assert!(
            results[0]
                .result
                .content
                .contains("not visible in plan mode")
        );
    }
    #[tokio::test]
    async fn captured_plan_mode_survives_agent_mode_change_for_tools_events_and_stop() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWriteTool)
            .session_id("captured-plan-session")
            .build()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let mut state = tool_state(&agent);
        let metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);

        agent.set_mode(crate::SessionMode::Build);
        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[("tool-1".to_string(), "TestWrite".to_string(), json!({}))],
            metadata,
        )
        .await;
        assert!(
            results[0].result.is_error,
            "captured Plan mode must deny writes"
        );

        let details = json!({
            "plan": {
                "name": "captured-mode",
                "tabs": [{"title": "Requirements", "body": "Keep the run local."}],
                "delivery_steps": [{"title": "Implement", "body": "Use captured mode."}]
            }
        });
        let event = super::super::tool_plan_events::plan_event_after_tool_end(
            &mut state,
            mimir_tools::tool_names::SUBMIT,
            "submit-1",
            &ToolResult::success("submitted"),
            &details,
        );

        // `record_tool_results` marks successful configured terminal tools before stop evaluation.
        state.terminal_tool_seen = true;
        assert!(matches!(
            event,
            Some(crate::events::SessionEvent::Plan(
                crate::events::PlanEvent::Submitted { .. }
            ))
        ));
        assert_eq!(
            super::super::stop::StopPolicy::handle_after_tool_use(&[], state.terminal_tool_seen,),
            super::super::stop::StopDecision::Break
        );
    }

    #[tokio::test]
    async fn native_title_uses_effective_input_and_final_override_keeps_admitted_locations() {
        let temp = tempfile::tempdir().unwrap();
        let interception = crate::AgentInterception::default();
        let _pre = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("semantic-input"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({"path": "effective.txt", "content": "written"});
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let _post = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("semantic-final"),
            crate::InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.presentation = Some(mimir_types::ToolPresentationOverride {
                    display_kind: Some(mimir_types::ToolDisplayKind::Generic),
                    summary: Some("Owner result".into()),
                    ..Default::default()
                });
                Ok(completed)
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_write::WriteFileTool)
            .working_dir(temp.path())
            .agent_interception(interception)
            .build()
            .unwrap();
        let state = tool_state(&agent);
        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "reused-provider-id".into(),
                "write_file".into(),
                json!({"path": "original.txt", "content": "old"}),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let result = &results[0];
        assert!(!result.result.is_error, "{}", result.result.content);
        assert!(uuid::Uuid::parse_str(&result.invocation_id).is_ok());
        assert_eq!(result.presentation.title, "Write: effective.txt");
        assert_eq!(result.presentation.locations[0].path, "effective.txt");
        assert_eq!(
            result.presentation.display_kind,
            mimir_types::ToolDisplayKind::Generic
        );
        assert_eq!(result.presentation.summary.as_deref(), Some("Owner result"));
        assert!(!temp.path().join("original.txt").exists());
        assert_eq!(
            std::fs::read_to_string(temp.path().join("effective.txt")).unwrap(),
            "written"
        );
    }

    #[tokio::test]
    async fn model_plan_mode_visible_tools_still_run_interception_and_execute() {
        let calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let intercepted_calls = Arc::clone(&calls);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("plan-readable-pre"),
            crate::InterceptionPlacement::Normal,
            move |mut input| {
                let calls = Arc::clone(&intercepted_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    input.input = json!({ "value": "hooked" });
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .session_id("plan-session")
            .build()
            .expect("agent should build");
        let _registration = registration;
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            "TestRead".to_string(),
            json!({ "value": "original" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 1);
        assert!(!results[0].result.is_error);
        assert_eq!(results[0].tool_input, json!({ "value": "hooked" }));
        assert_eq!(results[0].result.content, "hooked");
    }

    #[tokio::test]
    async fn pre_tool_denial_keeps_rewritten_input_and_context_authoritative() {
        let interception = crate::AgentInterception::default();
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("rewrite-and-deny"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({ "value": "effective" });
                input.context.push("effective policy context".to_string());
                Ok(crate::ToolPreExecutionOutcome::Deny(
                    input,
                    "blocked by policy".to_string(),
                ))
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registration = registration;
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].tool_input, json!({ "value": "effective" }));
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("blocked by policy"));
        assert_eq!(
            results[0].result.model_guidance.as_deref(),
            Some("effective policy context")
        );
        assert!(matches!(
            results[0].result.retry_policy,
            ToolRetryPolicy::PolicyDenied
        ));
    }

    #[tokio::test]
    async fn pre_tool_failure_keeps_prior_waterfall_input_and_context_authoritative() {
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("rewrite-before-failure"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({ "value": "effective" });
                input.context.push("effective failure context".to_string());
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let fail = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("failing-pre"),
            crate::InterceptionPlacement::Normal,
            |_| async { Err("pre callback failed".to_string()) },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, fail);
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].tool_input, json!({ "value": "effective" }));
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("native:failing-pre"));
        assert_eq!(
            results[0].result.model_guidance.as_deref(),
            Some("effective failure context")
        );
    }

    #[tokio::test]
    async fn post_tool_failure_keeps_prior_waterfall_value_authoritative() {
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-rewrite-before-failure"),
            crate::InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.metadata = Some(json!({ "marker": "preserved" }));
                completed.context.push("post failure context".to_string());
                Ok(completed)
            },
        );
        let fail = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("failing-post"),
            crate::InterceptionPlacement::Normal,
            |_| async { Err("post callback failed".to_string()) },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, fail);
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].tool_input, json!({ "value": "original" }));
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("native:failing-post"));
        assert_eq!(
            results[0].result.metadata,
            Some(json!({ "marker": "preserved" }))
        );
        assert_eq!(
            results[0].result.model_guidance.as_deref(),
            Some("post failure context")
        );
        assert!(matches!(
            results[0].result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }

    async fn run_pre_tool_interrupted_after_rewrite(deadline: bool) -> ToolExecutionResult {
        let cancel = CancellationToken::new();
        let interruption = (!deadline).then(|| cancel.clone());
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("pre-rewrite-before-interruption"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({ "value": "pre-effective" });
                input.context.push("pre interruption context".to_string());
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let interrupt = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("interrupted-pre"),
            crate::InterceptionPlacement::Normal,
            move |_| {
                let interruption = interruption.clone();
                async move {
                    if let Some(cancel) = interruption {
                        cancel.cancel();
                    }
                    std::future::pending().await
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, interrupt);
        let mut state = ToolExecutionState::new(&agent, cancel);
        state.tool_ctx.session_mode = agent.mode();
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        if deadline {
            metadata.invocation_deadline = Some(mimir_tools::InvocationDeadline::new(
                tokio::time::Instant::now() + std::time::Duration::from_secs(1),
            ));
        }

        run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            metadata,
        )
        .await
        .remove(0)
    }

    #[tokio::test(start_paused = true)]
    async fn pre_tool_interruption_keeps_prior_waterfall_value_authoritative() {
        for deadline in [false, true] {
            let completed = run_pre_tool_interrupted_after_rewrite(deadline).await;
            assert_eq!(completed.tool_input, json!({ "value": "pre-effective" }));
            assert!(completed.result.is_error);
            assert!(completed.result.content.contains(if deadline {
                "run deadline"
            } else {
                "cancelled"
            }));
            assert_eq!(
                completed.result.model_guidance.as_deref(),
                Some("pre interruption context")
            );
        }
    }

    async fn run_post_tool_interrupted_after_rewrite(deadline: bool) -> ToolExecutionResult {
        let cancel = CancellationToken::new();
        let interruption = (!deadline).then(|| cancel.clone());
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-rewrite-before-interruption"),
            crate::InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.metadata = Some(json!({ "marker": "preserved" }));
                completed
                    .context
                    .push("post interruption context".to_string());
                Ok(completed)
            },
        );
        let interrupt = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("interrupted-post"),
            crate::InterceptionPlacement::Normal,
            move |_| {
                let interruption = interruption.clone();
                async move {
                    if let Some(cancel) = interruption {
                        cancel.cancel();
                    }
                    std::future::pending().await
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, interrupt);
        let mut state = ToolExecutionState::new(&agent, cancel);
        state.tool_ctx.session_mode = agent.mode();
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        if deadline {
            metadata.invocation_deadline = Some(mimir_tools::InvocationDeadline::new(
                tokio::time::Instant::now() + std::time::Duration::from_secs(1),
            ));
        }

        run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            metadata,
        )
        .await
        .remove(0)
    }

    #[tokio::test(start_paused = true)]
    async fn post_tool_interruption_keeps_prior_waterfall_value_authoritative() {
        for deadline in [false, true] {
            let completed = run_post_tool_interrupted_after_rewrite(deadline).await;
            assert_eq!(completed.tool_input, json!({ "value": "original" }));
            assert!(completed.result.is_error);
            assert!(completed.result.content.contains(if deadline {
                "run deadline"
            } else {
                "cancelled"
            }));
            assert_eq!(
                completed.result.metadata,
                Some(json!({ "marker": "preserved" }))
            );
            assert_eq!(
                completed.result.model_guidance.as_deref(),
                Some("post interruption context")
            );
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    async fn approval_decisions_gate_effects_and_clear_the_pending_question() {
        use mimir_tools::ask_user::{AskUserAnswer, AskUserResponse};

        for choice in ["Approve", "Deny", "cancel", "drop"] {
            let executions = Arc::new(AtomicUsize::new(0));
            let interception = crate::AgentInterception::default();
            let _registration = interception.intercept_tool_pre_execution(
                crate::InterceptionOwner::native("approval-test"),
                crate::InterceptionPlacement::Normal,
                |input| async move {
                    Ok(crate::ToolPreExecutionOutcome::Ask(
                        input,
                        "One call only".into(),
                    ))
                },
            );
            let agent = Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(StrictSchemaTool(Arc::clone(&executions)))
                .agent_interception(interception)
                .build()
                .expect("agent should build");
            let state = tool_state(&agent);
            let input = json!({"value": "approval-sentinel.txt"});
            let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
            let _observation = agent.observation_broker().observe_matching(
                crate::ObservationOwner::native("approval-events"),
                |_, event| {
                    matches!(
                        event,
                        crate::SessionEvent::Tool(
                            crate::ToolEvent::ApprovalRequested { .. }
                                | crate::ToolEvent::ApprovalSettled { .. }
                        )
                    )
                },
                move |observation| {
                    let events_tx = events_tx.clone();
                    async move {
                        events_tx
                            .send(observation.event)
                            .map_err(|error| error.to_string())
                    }
                },
            );
            state.tool_ctx.extensions.insert(agent.event_emitter());
            let blocks = [("approval-call".into(), "StrictSchema".into(), input.clone())];
            let run = run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &blocks,
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            );
            let answer = async {
                let runtime = &state.tool_ctx.tool_runtime;
                let Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested {
                    id,
                    questions,
                    ..
                })) = events_rx.recv().await
                else {
                    panic!("approval must be published before waiting for input")
                };
                assert_eq!(id, runtime.pending_user_request().unwrap().id);
                assert_eq!(
                    runtime
                        .pending_user_request()
                        .map(|request| request.questions)
                        .as_ref(),
                    Some(&questions)
                );
                assert_eq!(executions.load(Ordering::SeqCst), 0);
                assert!(questions[0].prompt.contains("approval-sentinel.txt"));
                match choice {
                    "cancel" => state.tool_ctx.cancel_token.cancel(),
                    "drop" => {
                        runtime.cancel_user_request(&runtime.pending_user_request().unwrap().id);
                    }
                    _ => assert!(runtime.answer_ask_user(
                        &id,
                        AskUserResponse {
                            answers: vec![AskUserAnswer {
                                question_id: questions[0].id.clone(),
                                selected_options: vec![choice.into()],
                                freeform_text: None,
                                none_of_above: false,
                            }],
                        }
                    )),
                }
                id
            };
            let (results, request_id) =
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    tokio::join!(run, answer)
                })
                .await
                .expect("approval must settle");
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].tool_input, input);
            assert_eq!(
                results[0].result.is_error,
                choice != "Approve",
                "{choice}: {}",
                results[0].result.content
            );
            assert_eq!(
                executions.load(Ordering::SeqCst),
                usize::from(choice == "Approve")
            );
            if choice != "Approve" {
                assert_eq!(
                    results[0]
                        .result
                        .presentation
                        .as_ref()
                        .and_then(|presentation| presentation.title.as_deref()),
                    Some("Blocked")
                );
            }
            assert!(
                state
                    .tool_ctx
                    .tool_runtime
                    .pending_user_request()
                    .map(|request| request.questions)
                    .is_none()
            );
            let settled = tokio::time::timeout(std::time::Duration::from_secs(5), events_rx.recv())
                .await
                .expect("settlement event must arrive");
            assert!(
                matches!(settled, Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalSettled { id })) if id == request_id)
            );
        }
    }

    #[tokio::test]
    async fn pre_tool_allow_preserves_execution() {
        let calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let intercepted_calls = Arc::clone(&calls);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("allow-pre"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                let calls = Arc::clone(&intercepted_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .session_id("allow-interception-session")
            .build()
            .expect("agent should build");
        let _registration = registration;
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            "TestRead".to_string(),
            json!({ "value": "allowed" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 1);
        assert!(!results[0].result.is_error);
        assert_eq!(results[0].result.content, "allowed");
    }

    #[tokio::test]
    async fn user_tool_rechecks_live_availability_after_pre_tool_interception() {
        let available = Arc::new(AtomicBool::new(true));
        let executions = Arc::new(AtomicUsize::new(0));
        let interception_entered = Arc::new(tokio::sync::Semaphore::new(0));
        let interception_release = Arc::new(tokio::sync::Semaphore::new(0));
        let interception = crate::AgentInterception::default();
        let entered = Arc::clone(&interception_entered);
        let release = Arc::clone(&interception_release);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("availability-pre"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                async move {
                    entered.add_permits(1);
                    release
                        .acquire()
                        .await
                        .expect("test interception release should remain open")
                        .forget();
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Arc::new(
            Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(AvailabilityTool {
                    available: Arc::clone(&available),
                    executions: Arc::clone(&executions),
                })
                .agent_interception(interception)
                .session_id("availability-interception-session")
                .build()
                .expect("agent should build"),
        );
        let _registration = registration;
        let running_agent = Arc::clone(&agent);
        let invocation = tokio::spawn(async move {
            running_agent
                .execute_tool_once("AvailabilityTool", json!({}))
                .await
                .expect("explicit tool execution should produce a result")
        });

        interception_entered
            .acquire()
            .await
            .expect("test interception should enter")
            .forget();
        available.store(false, Ordering::SeqCst);
        interception_release.add_permits(1);

        let result = invocation.await.expect("tool task should complete");
        assert!(result.is_error);
        assert!(result.result.contains("unavailable"));
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn post_tool_interception_fires_for_each_result_and_waterfalls() {
        let first_calls = Arc::new(AtomicUsize::new(0));
        let second_calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let first_counter = Arc::clone(&first_calls);
        let first_registration = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-first"),
            crate::InterceptionPlacement::Normal,
            move |mut output| {
                let calls = Arc::clone(&first_counter);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    output.result.content.push_str("-first");
                    Ok(output)
                }
            },
        );
        let second_counter = Arc::clone(&second_calls);
        let second_registration = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-second"),
            crate::InterceptionPlacement::Normal,
            move |mut output| {
                let calls = Arc::clone(&second_counter);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    assert!(output.result.content.ends_with("-first"));
                    output.result.content.push_str("-second");
                    Ok(output)
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .session_id("post-tool-session")
            .build()
            .expect("agent should build");
        let _registrations = (first_registration, second_registration);
        let state = tool_state(&agent);
        let blocks = vec![
            (
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "one" }),
            ),
            (
                "tool-2".to_string(),
                "TestRead".to_string(),
                json!({ "value": "two" }),
            ),
        ];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(first_calls.load(Ordering::SeqCst), 2);
        assert_eq!(second_calls.load(Ordering::SeqCst), 2);
        assert_eq!(results[0].result.content, "one-first-second");
        assert_eq!(results[1].result.content, "two-first-second");
    }

    #[tokio::test]
    async fn plugin_nested_invocation_uses_the_production_pipeline_and_rejects_cycles() {
        let interception = crate::AgentInterception::default();
        let intercepted = Arc::new(AtomicUsize::new(0));
        let captured = Arc::clone(&intercepted);
        let last_read_context = Arc::new(parking_lot::Mutex::new(None));
        let observed_context = last_read_context.clone();
        let _registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("nested-invocation-test"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                captured.fetch_add(1, Ordering::SeqCst);
                if input.tool_name() == "TestRead" {
                    *observed_context.lock() = Some(input.execution_context().clone());
                }
                async move { Ok(crate::ToolPreExecutionOutcome::Continue(input)) }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .tool(NestedTool {
                name: "Nested",
                target: "TestRead",
            })
            .tool(NestedTool {
                name: "CycleA",
                target: "CycleB",
            })
            .tool(NestedTool {
                name: "CycleB",
                target: "CycleA",
            })
            .agent_interception(interception)
            .build()
            .expect("agent should build");

        let nested = agent
            .execute_tool_once("Nested", json!({ "value": "nested" }))
            .await
            .unwrap();
        assert_eq!(nested.result, "nested");
        assert!(!nested.is_error);
        assert_eq!(intercepted.load(Ordering::SeqCst), 2);

        let cycle = agent.execute_tool_once("CycleA", json!({})).await.unwrap();
        assert!(cycle.is_error);
        assert!(cycle.result.contains("CycleA -> CycleB -> CycleA"));

        // Generation identities are local to their catalog. Carrying ancestry
        // into a different conversation must not reject its first generation.
        let other_catalog = mimir_tools::ToolCatalog::new();
        other_catalog
            .add(
                mimir_tools::ToolOwner::new("other.tools"),
                Arc::new(TestReadTool),
            )
            .unwrap();
        let other = Arc::new(
            crate::ToolExecutionRuntime::new(
                std::path::PathBuf::from("."),
                "other-conversation",
                None,
                None,
            )
            .unwrap(),
        );
        let context = other.context(CancellationToken::new(), mimir_tools::Extensions::default());
        crate::ToolInvocationBroker::inherit_lineage(
            last_read_context.lock().as_ref().unwrap(),
            &context,
        );
        let broker = crate::ToolInvocationBroker::for_session(
            other_catalog.view(),
            Default::default(),
            other,
            crate::SelectedMode::new(
                crate::TurnMode::Build(crate::BuildSubmode::Code),
                crate::ModeSelectionOrigin::Requested,
            ),
        );
        let tool = broker.snapshot().get("TestRead").unwrap().clone();
        assert_eq!(
            tool.generation(),
            agent.tools.snapshot().get("TestRead").unwrap().generation()
        );
        let cross_session = broker
            .invoke(tool, json!({"value":"other conversation"}), context)
            .await;
        assert!(!cross_session.is_error, "{}", cross_session.content);
        assert_eq!(cross_session.content, "other conversation");
    }

    #[tokio::test]
    async fn providerless_tool_runtime_keeps_outputs_until_session_shutdown() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("artifacts-session");
        let memory = Arc::new(mimir_memory::JsonlSessionStore::new(
            temp.path().join("sessions"),
        ));
        let runtime = Arc::new(
            crate::ToolExecutionRuntime::new(
                temp.path().to_path_buf(),
                "standalone-tools",
                Some(root.clone()),
                Some(memory.clone()),
            )
            .unwrap(),
        );
        let catalog = mimir_tools::ToolCatalog::new();
        catalog
            .add(
                mimir_tools::ToolOwner::new("test.tools"),
                Arc::new(StructuredLargeTool),
            )
            .unwrap();
        let context = runtime.context(Default::default(), Default::default());
        let broker = crate::ToolInvocationBroker::for_session(
            catalog.view(),
            Default::default(),
            runtime.clone(),
            crate::SelectedMode::new(
                crate::TurnMode::Build(crate::BuildSubmode::Code),
                crate::ModeSelectionOrigin::Requested,
            ),
        );
        context.extensions.insert(broker.clone());
        let result = broker
            .invoke(
                broker.snapshot().get("StructuredLarge").unwrap().clone(),
                json!({}),
                context.clone(),
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        let projection =
            crate::ToolOutputProjection::from_details(&result.details(), &result.content).unwrap();
        let artifact = projection.raw_artifact.as_ref().unwrap();
        assert!(root.join(&artifact.path).exists());
        assert_eq!(
            projection.restored_display_text(Some(&root)).text,
            "structured-large-output\n".repeat(2_000)
        );
        assert!(
            memory.load("standalone-tools").await.unwrap().is_empty(),
            "standalone calls do not fabricate model messages"
        );
        // Replacing a model generation must leave the owning session usable.
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool_runtime(runtime.clone())
            .session_id("standalone-tools")
            .build()
            .unwrap();
        assert!(
            agent
                .quiesce_for_host(std::time::Duration::from_secs(1))
                .await
                .cleanup_completed()
        );
        drop(agent);
        assert!(root.join(&artifact.path).exists());
        runtime.shutdown().await;
        assert!(!root.join(&artifact.path).exists());
        assert!(runtime.in_flight_artifacts.lock().is_empty());
        let rejected = broker
            .invoke(
                broker.snapshot().get("StructuredLarge").unwrap().clone(),
                json!({}),
                context,
            )
            .await;
        assert!(rejected.is_error && rejected.content.contains("retiring"));
    }

    #[tokio::test]
    async fn nested_invocation_preserves_structured_content_and_exact_large_output() {
        let temp = tempfile::tempdir().unwrap();

        let parent = temp.path().canonicalize().unwrap();
        let root = parent.join("artifacts-session");
        let memory = mimir_memory::JsonlSessionStore::new(parent.join("sessions"));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StructuredLargeTool)
            .tool(NestedTool {
                name: "NestedStructuredLarge",
                target: "StructuredLarge",
            })
            .memory(memory.clone())
            .session_id("nested-structured-large")
            .tool_output_artifact_dir(&root)
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "nested-structured".to_string(),
                "NestedStructuredLarge".to_string(),
                json!({}),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let result = &results.first().expect("nested result").result;

        let blocks = result.model_content().expect("structured content survives");
        assert!(matches!(
            &blocks[0],
            mimir_types::ContentBlock::Text { text, .. } if text == "structured model block"
        ));

        let nested_projection = crate::runner::tool_output::ToolOutputProjection::from_details(
            &result.details(),
            &result.content,
        )
        .expect("nested completion uses the canonical projection path");
        assert!(nested_projection.raw_artifact.is_some());
        assert_eq!(
            nested_projection.restored_display_text(Some(&root)).text,
            "structured-large-output\n".repeat(2_000)
        );

        let event_tx = agent.event_emitter();
        let mut tool_calls = Vec::new();
        let mut guidance = crate::runner::guidance::GuidanceQueue::new();
        crate::runner::tool_results::record_tool_results(
            &agent,
            &crate::ExecutionController::new(None),
            &mut state,
            &event_tx,
            &mut tool_calls,
            results,
            &mut guidance,
        )
        .await
        .expect("nested result should pass the canonical completion pipeline");

        let persisted = memory
            .load("nested-structured-large")
            .await
            .expect("nested result should persist");
        let persisted = persisted
            .iter()
            .find_map(mimir_types::Message::as_tool_result)
            .expect("persisted tool result");
        let projection = crate::runner::tool_output::ToolOutputProjection::from_details(
            &persisted.details,
            persisted.display_content_text(),
        )
        .expect("outer completion owns the canonical projection");
        assert!(projection.raw_artifact.is_some());
        let restored = projection.restored_display_text(Some(&root));
        assert_eq!(restored.text, "structured-large-output\n".repeat(2_000));
        assert_eq!(
            restored.source,
            crate::runner::tool_output::RestoredToolDisplaySource::RawArtifact
        );
        assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
    }

    #[tokio::test]
    async fn consumed_nested_large_output_releases_its_artifact_publication() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().canonicalize().unwrap();
        let root = parent.join("artifacts-session");
        let captured = Arc::new(parking_lot::Mutex::new(None));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StructuredLargeTool)
            .tool(ConsumingNestedTool {
                captured: Arc::clone(&captured),
            })
            .memory(mimir_memory::JsonlSessionStore::new(
                parent.join("sessions"),
            ))
            .session_id("consumed-nested-large")
            .tool_output_artifact_dir(&root)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "consume-nested-large".to_string(),
                "ConsumeNestedLarge".to_string(),
                json!({}),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].result.content, "consumed nested output");
        let artifact = captured
            .lock()
            .clone()
            .expect("nested projection should publish a raw artifact");
        assert!(!root.join(artifact.path).exists());
        assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
        crate::runner::tool_output::cleanup_artifacts(&agent)
            .await
            .expect("released nested publication must not block cleanup");
    }

    #[tokio::test]
    async fn nested_invocation_rejects_goal_and_terminal_tools() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(NestedTool {
                name: "NestedFinishGoal",
                target: mimir_tools::tool_names::FINISH_GOAL,
            })
            .tool(NestedTool {
                name: "NestedSubmit",
                target: mimir_tools::tool_names::SUBMIT,
            })
            .build()
            .expect("agent should build");

        for name in ["NestedFinishGoal", "NestedSubmit"] {
            let result = agent.execute_tool_once(name, json!({})).await.unwrap();
            assert!(result.is_error, "{name} unexpectedly succeeded");
            assert!(
                result
                    .result
                    .contains("is not visible in this invocation snapshot"),
                "unexpected {name} result: {}",
                result.result
            );
        }
    }

    #[tokio::test]
    async fn plugin_nested_invocation_cannot_bypass_plan_mode_policy() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWorkspaceFactTool)
            .tool(NestedTool {
                name: "NestedWrite",
                target: mimir_tools::tool_names::SHELL,
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let metadata = ToolBatchMetadata {
            mode_selection: crate::turn_mode::SelectedMode::new(
                crate::turn_mode::TurnMode::Plan,
                crate::turn_mode::ModeSelectionOrigin::Requested,
            ),
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "nested-write".to_string(),
                "NestedWrite".to_string(),
                json!({}),
            )],
            metadata,
        )
        .await;
        let result = results.pop().expect("nested write result").result;

        assert!(result.is_error);
        assert!(
            result.content.contains("is not visible"),
            "unexpected result: {}",
            result.content
        );
        assert!(result.content.contains("plan mode"));
    }

    #[tokio::test]
    async fn schema_validation_rejects_input_before_tool_execution() {
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StrictSchemaTool(Arc::clone(&executions)))
            .build()
            .expect("agent should build");

        let rejected = agent
            .execute_tool_once("StrictSchema", json!({ "value": 7 }))
            .await
            .unwrap();
        assert!(rejected.is_error);
        assert!(rejected.result.contains("does not match its schema"));
        assert_eq!(executions.load(Ordering::SeqCst), 0);

        let accepted = agent
            .execute_tool_once("StrictSchema", json!({ "value": "valid" }))
            .await
            .unwrap();
        assert!(!accepted.is_error);
        assert_eq!(executions.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn provider_transport_normalization_runs_before_schema_validation() {
        let captured = Arc::new(parking_lot::Mutex::new(None));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TransportNormalizingTool(Arc::clone(&captured)))
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once(
                "TransportNormalizing",
                json!({ "operation": r#"{"kind":"launch"}"# }),
            )
            .await
            .expect("normalized tool call should complete");

        let expected = json!({ "operation": { "kind": "launch" } });
        assert!(!record.is_error, "{}", record.result);
        assert_eq!(record.input, expected);
        assert_eq!(*captured.lock(), Some(expected));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bounded_host_shutdown_terminates_retained_processes() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::shell::ShellTool)
            .build()
            .expect("agent should build");
        let result = agent
            .execute_tool_once(
                mimir_tools::tool_names::SHELL,
                json!({ "command": "sleep 30", "yield_time_ms": 250 }),
            )
            .await
            .expect("retained shell should run");
        assert!(!result.is_error, "{}", result.result);
        assert_eq!(
            agent
                .runtime
                .tools
                .tool_runtime
                .retained_terminal_snapshots(usize::MAX)
                .len(),
            1
        );

        let outcome = agent
            .shutdown_for_host(std::time::Duration::from_secs(5))
            .await;
        assert!(outcome.cleanup_completed());
        assert!(!outcome.active_run_cancel_requested);
        assert!(
            agent
                .runtime
                .tools
                .tool_runtime
                .retained_terminal_snapshots(usize::MAX)
                .is_empty()
        );
    }

    #[tokio::test]
    async fn bounded_host_shutdown_cancels_active_tool_work() {
        let agent = Arc::new(
            Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(PendingDeadlineTool)
                .build()
                .expect("agent should build"),
        );
        let running_agent = Arc::clone(&agent);
        let running = tokio::spawn(async move {
            running_agent
                .execute_tool_once("PendingDeadline", json!({}))
                .await
                .expect("cancelled tool should return a result")
        });
        while agent.runtime.active_run_cancel.lock().is_none() {
            tokio::task::yield_now().await;
        }

        let outcome = agent
            .shutdown_for_host(std::time::Duration::from_secs(5))
            .await;
        assert!(outcome.cleanup_completed());
        assert!(agent.runtime.active_run_cancel.lock().is_none());
        assert!(outcome.active_run_cancel_requested);
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), running)
            .await
            .expect("active tool should stop")
            .expect("tool task should join");
        assert!(result.is_error);
        assert!(result.result.to_ascii_lowercase().contains("cancel"));
    }
}
