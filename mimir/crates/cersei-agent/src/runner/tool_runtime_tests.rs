use crate::Agent;

use super::{
    tool_hooks::run_post_tool_batch_hooks,
    tool_invocation::{ToolBatchMetadata, run_tools_parallel},
    tool_policy::ToolInvocationOrigin,
    tool_result_guards::{
        annotate_tool_error_counts, record_visible_anchor_observation, tool_outcome_guidance,
    },
    tool_state::ToolExecutionState,
};

mod tests {
    use super::*;

    use crate::approval::Approver;
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookContext, HookEvent, HookOutcome};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolResult, ToolRetryPolicy};
    use cersei_types::{ApprovalDecision, ApprovalRequest};
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio_util::sync::CancellationToken;

    const PRE_TOOL_EVENTS: &[HookEvent] = &[HookEvent::PreToolUse];

    const TERMINAL_POST_EVENTS: &[HookEvent] = &[HookEvent::PostToolUse, HookEvent::PostToolBatch];

    struct ApprovalTool {
        name: &'static str,
        permission: PermissionLevel,
        executions: Arc<AtomicUsize>,
    }

    #[derive(Clone)]
    struct RecordingApprover {
        requests: Arc<parking_lot::Mutex<Vec<ApprovalRequest>>>,
        decision: ApprovalDecision,
    }

    struct OverlappingApprover {
        requests: Arc<parking_lot::Mutex<Vec<ApprovalRequest>>>,
        barrier: Arc<tokio::sync::Barrier>,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
    }

    struct PendingApprover {
        calls: Arc<AtomicUsize>,
    }

    struct NoopProvider;

    struct TestWriteTool;

    struct TestReadTool;

    struct TestWorkspaceFactTool;

    struct ToolCallIdTool;

    struct PendingDeadlineTool;

    struct CancellationObservingTool {
        observed: Arc<AtomicBool>,
    }

    #[derive(Clone)]
    struct CountingHook {
        calls: Arc<AtomicUsize>,
        outcome: HookOutcome,
    }

    #[derive(Clone)]
    struct RecordingHook {
        events: Vec<HookEvent>,
        calls: Arc<AtomicUsize>,
        batch_items: Arc<AtomicUsize>,
    }
    struct PendingPostHook {
        calls: Arc<AtomicUsize>,
    }

    fn tool_state(agent: &Agent) -> ToolExecutionState {
        let mut state = ToolExecutionState::new(agent, CancellationToken::new());
        state.tool_ctx.session_mode = agent.mode();
        state
    }
    fn observe_anchor_words(state: &mut ToolExecutionState, path: &str, visible_content: &str) {
        let result = ToolResult::success(visible_content).with_output_profile(
            cersei_tools::ToolOutputProfile::Retrieval(cersei_tools::RetrievalProfile {
                subject: "test anchors".to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![cersei_tools::RetrievalAnchor {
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
            cersei_tools::tool_names::GREP,
            &result,
            visible_content,
        );
    }

    fn tool_batch_metadata(
        state: &ToolExecutionState,
        origin: ToolInvocationOrigin,
    ) -> ToolBatchMetadata {
        let mode_selection = if state.tool_ctx.session_mode == cersei_types::SessionMode::Plan {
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
            cumulative_cost_usd: 0.0,
            message_count: 1,
            origin,
            mode_selection,

            request_kind: crate::turn_mode::tool_policy::ModelRequestKind::Ordinary,

            invocation_deadline: None,
        }
    }

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(cersei_types::CerseiError::Provider(
                "noop provider should not run".to_string(),
            ))
        }
    }

    #[async_trait]
    impl Approver for RecordingApprover {
        async fn approve(&self, request: ApprovalRequest) -> ApprovalDecision {
            self.requests.lock().push(request);
            self.decision.clone()
        }
    }

    #[async_trait]
    impl Approver for OverlappingApprover {
        async fn approve(&self, request: ApprovalRequest) -> ApprovalDecision {
            self.requests.lock().push(request);
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(active, Ordering::SeqCst);
            self.barrier.wait().await;
            self.active.fetch_sub(1, Ordering::SeqCst);
            ApprovalDecision::Allow
        }
    }

    #[async_trait]
    impl Approver for PendingApprover {
        async fn approve(&self, _request: ApprovalRequest) -> ApprovalDecision {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending().await
        }
    }

    #[async_trait]
    impl Tool for ApprovalTool {
        fn name(&self) -> &'static str {
            self.name
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.executions.fetch_add(1, Ordering::SeqCst);
            ToolResult::success(
                input
                    .get("value")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("executed"),
            )
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &'static str {
            "TestWrite"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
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
            cersei_tools::tool_names::SHELL
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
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
                    "background": false
                }))
                .with_output_profile(cersei_tools::ToolOutputProfile::FileChange(
                    cersei_tools::FileChangeProfile::single(cersei_tools::FileChangeFile {
                        complete: None,

                        path: "src/lib.rs".to_string(),
                        status: cersei_tools::FileChangeStatus::Updated,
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

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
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
    impl Tool for PendingDeadlineTool {
        fn name(&self) -> &'static str {
            "PendingDeadline"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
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

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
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

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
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
            .provider(NoopProvider)
            .tool(PendingDeadlineTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = cersei_tools::InvocationDeadline::new(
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
            result.result.is_error && result.result.content.contains("work cutoff")
        }));
    }

    #[tokio::test(start_paused = true)]
    async fn generic_tool_observes_child_cancellation_when_grant_expires() {
        let observed = Arc::new(AtomicBool::new(false));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(CancellationObservingTool {
                observed: Arc::clone(&observed),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = cersei_tools::InvocationDeadline::new(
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

        assert!(results[0].result.content.contains("work cutoff"));
        assert!(observed.load(Ordering::SeqCst));
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn runner_preserves_shell_cutoff_metadata() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::shell::ShellTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = cersei_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(2),
        );
        let calls = vec![(
            "shell-call".to_string(),
            cersei_tools::tool_names::SHELL.to_string(),
            json!({ "command": "sleep 10", "timeout_seconds": 30 }),
        )];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;
        let result = &results[0].result;
        let shell = result.metadata.as_ref().expect("shell metadata");

        assert!(result.content.contains("timed out"));
        assert_eq!(shell["requestedTimeoutSeconds"], 30);
        assert_eq!(shell["grantedTimeoutSeconds"], 2.0);
        assert_eq!(shell["deadlineLimited"], true);
        assert_eq!(shell["terminationReason"], "work_cutoff");
    }

    #[tokio::test]
    async fn parallel_tools_receive_their_own_call_id() {
        let agent = Agent::builder()
            .provider(NoopProvider)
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
            .provider(NoopProvider)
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
            .provider(NoopProvider)
            .tool(cersei_tools::file_create::CreateFileTool)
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
                cersei_tools::tool_names::CREATE.to_string(),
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
            .provider(NoopProvider)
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
    async fn explicit_tool_returns_one_projected_display_and_model_envelope() {
        let temp = tempfile::tempdir().unwrap();
        let raw = (0..2_000)
            .map(|index| format!("row {index}: {}", "payload ".repeat(32)))
            .collect::<Vec<_>>()
            .join("\n");
        let agent = Agent::builder()
            .provider(NoopProvider)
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
            .provider(NoopProvider)
            .tool(TestWorkspaceFactTool)
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once(
                cersei_tools::tool_names::SHELL,
                json!({ "command": "cargo test -p demo" }),
            )
            .await
            .expect("explicit tool should execute");

        assert!(!record.is_error);
        let workspace = agent.runtime.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.revision, 1);
        assert_eq!(workspace.mutations[0].paths, ["src/lib.rs"]);
        assert_eq!(workspace.validations.len(), 1);
        assert_eq!(workspace.validations[0].revision, 1);
        assert!(workspace.validations[0].succeeded);
        assert_eq!(
            cersei_types::WorkspaceRuntimeState::from_details(&record.details),
            Some(workspace)
        );
    }

    #[async_trait]
    impl Hook for CountingHook {
        fn events(&self) -> &[HookEvent] {
            PRE_TOOL_EVENTS
        }

        async fn on_event(&self, _ctx: &HookContext) -> HookOutcome {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.outcome.clone()
        }

        fn name(&self) -> &'static str {
            "counting-hook"
        }
    }

    #[async_trait]
    impl Hook for RecordingHook {
        fn events(&self) -> &[HookEvent] {
            &self.events
        }

        async fn on_event(&self, ctx: &HookContext) -> HookOutcome {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.batch_items
                .fetch_add(ctx.tool_batch.len(), Ordering::SeqCst);
            HookOutcome::no_op()
        }

        fn name(&self) -> &'static str {
            "recording-hook"
        }
    }
    #[async_trait]
    impl Hook for PendingPostHook {
        fn events(&self) -> &[HookEvent] {
            TERMINAL_POST_EVENTS
        }

        async fn on_event(&self, _ctx: &HookContext) -> HookOutcome {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending().await
        }

        fn name(&self) -> &'static str {
            "pending-post-hook"
        }
    }

    #[test]
    fn tool_error_counts_are_scoped_to_input_path() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/missing.rs"] }),
            &mut first_path,
        );

        let mut second_path = ToolResult::error("File not found: src/other.rs");
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/other.rs"] }),
            &mut second_path,
        );

        let mut repeated_first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::READ_FILE,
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
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut contract_error = ToolResult::error("path is invalid")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::GREP,
            &json!({ "pattern": "x", "path": [] }),
            &mut contract_error,
        );

        let mut policy_error = ToolResult::error(
            "Tool 'edit_file' requires Write permission while plan mode is active",
        )
        .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::EDIT_FILE,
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
            cersei_tools::tool_names::GREP,
            &json!({ "pattern": "x", "path": [] }),
            &mut retryable,
        );
        assert_eq!(retryable.content, "temporary failure");
        assert!(
            tool_outcome_guidance(cersei_tools::tool_names::GREP, &contract_error)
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
            .with_presentation(cersei_tools::ToolPresentation::no_matches(
                cersei_tools::ToolDisplayKind::FileContentSearch,
            ));
        let normal_success = ToolResult::success("Found matches.")
            .with_model_guidance("Search completed with 3 matches.");

        assert_eq!(
            tool_outcome_guidance(cersei_tools::tool_names::GREP, &no_matches).as_deref(),
            Some("search_contents_by_grep: Try a broader regex.")
        );
        assert!(tool_outcome_guidance(cersei_tools::tool_names::GREP, &normal_success).is_none());
    }

    #[test]
    fn repeated_edit_file_contract_errors_get_targeted_recovery_guidance() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let input = json!({ "files": "src/lib.rs" });

        let mut first = ToolResult::error("Invalid input: invalid type: string")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::EDIT_FILE,
            &input,
            &mut first,
        );

        let mut second = ToolResult::error("Invalid input: invalid type: string")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::EDIT_FILE,
            &input,
            &mut second,
        );

        let guidance = second
            .model_guidance
            .as_deref()
            .expect("guidance should be present");
        assert!(guidance.contains("rejected the call contract 2 time(s)"));
        assert!(guidance.contains("Required JSON shape"));
        assert!(guidance.contains(r#""files":[{"path":"src/lib.rs""#));
    }

    #[test]
    fn repeated_edit_file_multiline_anchor_errors_recommend_rewrite_or_smaller_edits() {
        let agent = Agent::builder()
            .provider(NoopProvider)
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
            cersei_tools::tool_names::EDIT_FILE,
            &input,
            &mut first,
        );

        let mut second = ToolResult::error("anchor contains a newline")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::EDIT_FILE,
            &input,
            &mut second,
        );

        let guidance = second
            .model_guidance
            .as_deref()
            .expect("guidance should be present");
        assert!(guidance.contains("anchor/schema failure"));
        assert!(guidance.contains("create"));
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
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("range-reread")
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let split = cersei_tools::line_anchors::split_file_text("fn first() {}\nfn second() {}\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&file, &split.lines)
            .expect("anchors should reconcile");
        let first_anchor = cersei_tools::line_anchors::format_line(&anchors[0], "fn first() {}");
        let second_anchor = cersei_tools::line_anchors::format_line(&anchors[1], "fn second() {}");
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
                cersei_tools::tool_names::EDIT_FILE.to_string(),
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
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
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
                cersei_tools::tool_names::EDIT_FILE.to_string(),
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
            .provider(NoopProvider)
            .tool(cersei_tools::file_read::ReadFileTool)
            .tool(cersei_tools::anchor_edit::EditFileTool)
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
                cersei_tools::tool_names::READ_FILE.to_string(),
                json!({
                    "paths": ["src/lib.rs"],
                    "include_anchors": true
                }),
            ),
            (
                "edit-1".to_string(),
                cersei_tools::tool_names::EDIT_FILE.to_string(),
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
            .find(|result| result.tool_name == cersei_tools::tool_names::EDIT_FILE)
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
            .provider(NoopProvider)
            .tool(cersei_tools::file_read::ReadFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "read-1".to_string(),
                cersei_tools::tool_names::READ_FILE.to_string(),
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
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let split = cersei_tools::line_anchors::split_file_text("old\n");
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
                cersei_tools::line_anchors::format_line(&anchors[0], "old")
            ),
        );
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT_FILE.to_string(),
            json!({
                "files": [{
                    "path": "src/lib.rs",
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": cersei_tools::line_anchors::format_line(&anchors[0], "old"),
                        "end_anchor": cersei_tools::line_anchors::format_line(&anchors[0], "old"),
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
            .provider(NoopProvider)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let visible_content = "--- src/lib.rs ---\n[Lines: 1-1 of 1]\nAnchor§fn needle() {}";
        let result = ToolResult::success(visible_content).with_output_profile(
            cersei_tools::ToolOutputProfile::Retrieval(cersei_tools::RetrievalProfile {
                subject: "pattern=\"needle\"; path=\"src\"".to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![cersei_tools::RetrievalAnchor {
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
            cersei_tools::tool_names::GREP,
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
            .provider(NoopProvider)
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
                format!("Unknown tool: {}", completed.tool_name)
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
    async fn model_plan_mode_denial_skips_pre_tool_hooks() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestWriteTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                outcome: HookOutcome::no_op(),
            })
            .session_id("plan-session")
            .build()
            .expect("agent should build");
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
            .provider(NoopProvider)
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
            cersei_tools::tool_names::SUBMIT,
            "submit-1",
            &ToolResult::success("submitted"),
            &details,
        );
        assert!(matches!(
            event,
            Some(crate::events::SessionEvent::Plan(
                crate::events::PlanEvent::Submitted { .. }
            ))
        ));
        assert_eq!(
            super::super::stop::StopPolicy::handle_after_tool_use(
                state.tool_ctx.session_mode,
                &[],
                state.plan_terminal_tool_seen,
            ),
            super::super::stop::StopDecision::Break
        );
    }

    #[tokio::test]
    async fn model_plan_mode_visible_tools_still_run_hooks_and_execute() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                outcome: HookOutcome::no_op().with_updated_input(json!({ "value": "hooked" })),
            })
            .session_id("plan-session")
            .build()
            .expect("agent should build");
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
    async fn pre_tool_allow_preserves_execution() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                outcome: HookOutcome::allow(),
            })
            .session_id("allow-hook-session")
            .build()
            .expect("agent should build");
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
    async fn post_tool_hooks_fire_for_each_result_and_batch() {
        let post_calls = Arc::new(AtomicUsize::new(0));
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let batch_items = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolUse],
                calls: Arc::clone(&post_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolBatch],
                calls: Arc::clone(&batch_calls),
                batch_items: Arc::clone(&batch_items),
            })
            .session_id("post-tool-session")
            .build()
            .expect("agent should build");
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
        run_post_tool_batch_hooks(
            &agent,
            &results,
            1,
            0.0,
            1,
            None,
            &state.tool_ctx.cancel_token,
        )
        .await;

        assert_eq!(post_calls.load(Ordering::SeqCst), 2);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_items.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn approval_futures_overlap_and_see_pre_hook_input_for_write_and_execute() {
        let executions = Arc::new(AtomicUsize::new(0));
        let requests = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(ApprovalTool {
                name: "ApprovalWrite",
                permission: PermissionLevel::Write,
                executions: Arc::clone(&executions),
            })
            .tool(ApprovalTool {
                name: "ApprovalExecute",
                permission: PermissionLevel::Execute,
                executions: Arc::clone(&executions),
            })
            .hook(CountingHook {
                calls: Arc::new(AtomicUsize::new(0)),
                outcome: HookOutcome::no_op().with_updated_input(json!({ "value": "hooked" })),
            })
            .approver(OverlappingApprover {
                requests: Arc::clone(&requests),
                barrier: Arc::new(tokio::sync::Barrier::new(2)),
                active: Arc::clone(&active),
                max_active: Arc::clone(&max_active),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let calls = [
            (
                "write".to_string(),
                "ApprovalWrite".to_string(),
                json!({ "value": "original" }),
            ),
            (
                "execute".to_string(),
                "ApprovalExecute".to_string(),
                json!({ "value": "original" }),
            ),
        ];
        let results = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &calls,
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            ),
        )
        .await
        .expect("both approval futures must be polled concurrently");

        assert!(results.iter().all(|result| !result.result.is_error));
        assert!(
            results
                .iter()
                .all(|result| result.result.content == "hooked")
        );
        assert_eq!(executions.load(Ordering::SeqCst), 2);

        assert_eq!(max_active.load(Ordering::SeqCst), 2);
        let requests = requests.lock();
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|request| request.tool_input == json!({ "value": "hooked" }))
        );
        assert!(
            requests
                .iter()
                .any(|request| request.tool_name == "ApprovalWrite")
        );
        assert!(
            requests
                .iter()
                .any(|request| request.tool_name == "ApprovalExecute")
        );
    }

    #[tokio::test]
    async fn approval_denial_runs_post_tool_and_batch_hooks_without_execution() {
        let executions = Arc::new(AtomicUsize::new(0));
        let post_calls = Arc::new(AtomicUsize::new(0));
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(ApprovalTool {
                name: "ApprovalWrite",
                permission: PermissionLevel::Write,
                executions: Arc::clone(&executions),
            })
            .approver(RecordingApprover {
                requests: Arc::new(parking_lot::Mutex::new(Vec::new())),
                decision: ApprovalDecision::deny("host rejected it"),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolUse],
                calls: Arc::clone(&post_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolBatch],
                calls: Arc::clone(&batch_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[("write".to_string(), "ApprovalWrite".to_string(), json!({}))],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        run_post_tool_batch_hooks(
            &agent,
            &results,
            1,
            0.0,
            1,
            None,
            &state.tool_ctx.cancel_token,
        )
        .await;

        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert_eq!(post_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
        assert!(results[0].result.is_error);
        assert!(
            results[0]
                .result
                .content
                .contains("Approval rejected: host rejected it")
        );
        assert_eq!(
            results[0].result.retry_policy,
            ToolRetryPolicy::PolicyDenied
        );
    }

    #[tokio::test]
    async fn approval_cancellation_runs_post_tool_and_batch_hooks_without_execution() {
        let calls = Arc::new(AtomicUsize::new(0));
        let executions = Arc::new(AtomicUsize::new(0));
        let post_calls = Arc::new(AtomicUsize::new(0));
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(ApprovalTool {
                name: "ApprovalWrite",
                permission: PermissionLevel::Write,
                executions: Arc::clone(&executions),
            })
            .approver(PendingApprover {
                calls: Arc::clone(&calls),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolUse],
                calls: Arc::clone(&post_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolBatch],
                calls: Arc::clone(&batch_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let cancel = state.tool_ctx.cancel_token.clone();
        let cancel_after_request = async {
            while calls.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
            cancel.cancel();
        };

        let calls_to_run = vec![("write".to_string(), "ApprovalWrite".to_string(), json!({}))];
        let (results, ()) = tokio::join!(
            run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &calls_to_run,
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            ),
            cancel_after_request,
        );
        run_post_tool_batch_hooks(
            &agent,
            &results,
            1,
            0.0,
            1,
            None,
            &state.tool_ctx.cancel_token,
        )
        .await;

        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert_eq!(post_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
        assert!(results[0].result.content.contains("Approval cancelled"));
        assert_eq!(
            results[0].result.retry_policy,
            ToolRetryPolicy::PolicyDenied
        );
    }

    #[tokio::test(start_paused = true)]
    async fn approval_deadline_runs_post_tool_and_batch_hooks_without_execution() {
        let executions = Arc::new(AtomicUsize::new(0));
        let post_calls = Arc::new(AtomicUsize::new(0));
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(ApprovalTool {
                name: "ApprovalWrite",
                permission: PermissionLevel::Write,
                executions: Arc::clone(&executions),
            })
            .approver(PendingApprover {
                calls: Arc::new(AtomicUsize::new(0)),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolUse],
                calls: Arc::clone(&post_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .hook(RecordingHook {
                events: vec![HookEvent::PostToolBatch],
                calls: Arc::clone(&batch_calls),
                batch_items: Arc::new(AtomicUsize::new(0)),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = cersei_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(5),
        );
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[("write".to_string(), "ApprovalWrite".to_string(), json!({}))],
            metadata,
        )
        .await;
        run_post_tool_batch_hooks(
            &agent,
            &results,
            1,
            0.0,
            1,
            Some(deadline),
            &state.tool_ctx.cancel_token,
        )
        .await;

        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert_eq!(post_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
        assert!(
            results[0]
                .result
                .content
                .contains("Approval deadline reached")
        );
        assert_eq!(
            results[0].result.retry_policy,
            ToolRetryPolicy::PolicyDenied
        );
    }

    #[tokio::test(start_paused = true)]
    async fn approval_terminal_post_hooks_have_a_fresh_finite_budget() {
        let executions = Arc::new(AtomicUsize::new(0));
        let hook_calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(ApprovalTool {
                name: "ApprovalWrite",
                permission: PermissionLevel::Write,
                executions: Arc::clone(&executions),
            })
            .approver(RecordingApprover {
                requests: Arc::new(parking_lot::Mutex::new(Vec::new())),
                decision: ApprovalDecision::deny("bounded"),
            })
            .hook(PendingPostHook {
                calls: Arc::clone(&hook_calls),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let started = tokio::time::Instant::now();

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[("write".to_string(), "ApprovalWrite".to_string(), json!({}))],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        run_post_tool_batch_hooks(
            &agent,
            &results,
            1,
            0.0,
            1,
            None,
            &state.tool_ctx.cancel_token,
        )
        .await;

        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert_eq!(hook_calls.load(Ordering::SeqCst), 2);
        assert_eq!(started.elapsed(), std::time::Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bounded_host_shutdown_terminates_tracked_background_processes() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::shell::ShellTool)
            .build()
            .expect("agent should build");
        let result = agent
            .execute_tool_once(
                cersei_tools::tool_names::SHELL,
                json!({ "command": "sleep 30", "background": true }),
            )
            .await
            .expect("background shell should run");
        assert!(!result.is_error, "{}", result.result);
        assert_eq!(agent.runtime.tool_runtime.background_processes().len(), 1);

        let outcome = agent
            .shutdown_for_host(std::time::Duration::from_secs(5))
            .await;
        assert!(outcome.cleanup_completed());
        assert!(!outcome.active_run_cancel_requested);
        assert!(agent.runtime.tool_runtime.background_processes().is_empty());
    }

    #[tokio::test]
    async fn bounded_host_shutdown_cancels_active_tool_work() {
        let agent = Arc::new(
            Agent::builder()
                .provider(NoopProvider)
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
