use crate::Agent;

use super::{
    tool_hooks::run_post_tool_batch_hooks,
    tool_invocation::{ToolBatchMetadata, run_tools_parallel},
    tool_policy::ToolInvocationOrigin,
    tool_result_guards::{
        annotate_tool_error_counts, record_visible_anchor_observation, tool_outcome_guidance,
        tool_path_key,
    },
    tool_state::ToolExecutionState,
};

mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookContext, HookEvent, HookOutcome};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{
        PermissionLevel, Tool, ToolContext, ToolResult, ToolRetryPolicy,
        permissions::{PermissionDecision, PermissionPolicy, PermissionRequest},
    };
    use serde_json::json;
    use std::{
        collections::HashSet,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    use tokio_util::sync::CancellationToken;

    const PRE_TOOL_EVENTS: &[HookEvent] = &[HookEvent::PreToolUse];

    struct NoopProvider;

    struct TestWriteTool;

    struct TestReadTool;

    struct ToolCallIdTool;

    struct DenyAllPermissions;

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

    fn tool_state(agent: &Agent) -> ToolExecutionState {
        ToolExecutionState::new(agent, CancellationToken::new())
    }

    fn tool_batch_metadata(
        state: &ToolExecutionState,
        origin: ToolInvocationOrigin,
    ) -> ToolBatchMetadata {
        let mode_selection = if state
            .tool_ctx
            .tool_runtime
            .is_plan_mode(&state.tool_ctx.session_id)
        {
            crate::turn_mode::ModeSelection::single(crate::turn_mode::TurnMode::Plan)
        } else {
            crate::turn_mode::ModeSelection::code_task()
        };
        ToolBatchMetadata {
            turn: 1,
            cumulative_cost_usd: 0.0,
            message_count: 1,
            origin,
            mode_selection,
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
    impl Tool for TestWriteTool {
        fn name(&self) -> &'static str {
            "TestWrite"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &'static str {
            "Write test tool"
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
    impl Tool for TestReadTool {
        fn name(&self) -> &'static str {
            "TestRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &'static str {
            "Read test tool"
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
    impl Tool for ToolCallIdTool {
        fn name(&self) -> &'static str {
            "ToolCallId"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &'static str {
            "Return this invocation's tool-call identifier"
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

    #[async_trait]
    impl PermissionPolicy for DenyAllPermissions {
        async fn check(&self, _: &PermissionRequest) -> PermissionDecision {
            PermissionDecision::Deny {
                reason: "denied by test policy".to_string(),
            }
        }
    }

    #[tokio::test]
    async fn parallel_tools_receive_their_own_call_id() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(ToolCallIdTool)
            .auto_compact(false)
            .build_sync()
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

        assert_eq!(results[0].3.content, "call-a");
        assert_eq!(results[1].3.content, "call-b");
        assert_eq!(state.tool_ctx.tool_call_id, None);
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

    #[test]
    fn tool_error_counts_are_scoped_to_input_path() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .auto_compact(false)
            .build_sync()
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
            .auto_compact(false)
            .build_sync()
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
            .auto_compact(false)
            .build_sync()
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
            .auto_compact(false)
            .build_sync()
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
    async fn edit_file_reconciles_without_current_request_visibility() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("fresh-reconcile")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);

        let split = cersei_tools::line_anchors::split_file_text("fn main() {}\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&state.tool_ctx.session_id, &file, &split.lines)
            .expect("anchors should reconcile");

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
                            "anchor": cersei_tools::line_anchors::format_line(&anchors[0], "fn main() {}"),
                            "end_anchor": cersei_tools::line_anchors::format_line(&anchors[0], "fn main() {}"),
                            "text": "fn changed() {}"
                        }]
                    }]
                }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let (_, _, _, result, _) = results.pop().expect("edit result");

        assert!(!result.is_error);
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should be readable"),
            "fn changed() {}\n"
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
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);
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
        let (_, _, _, result, _) = results.pop().expect("edit result");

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
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let key = tool_path_key(file.to_string_lossy().as_ref(), &state.tool_ctx.working_dir);
        state
            .visible_anchor_words
            .insert(key, HashSet::from(["Apple".to_string()]));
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
            .find(|(_, tool_name, _, _, _)| tool_name == cersei_tools::tool_names::EDIT_FILE)
            .expect("edit result should exist");

        assert!(edit.3.is_error);
        assert!(edit.3.content.contains("not found in the file"));
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should remain readable"),
            "old\n"
        );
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
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let split = cersei_tools::line_anchors::split_file_text("old\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&state.tool_ctx.session_id, &file, &split.lines)
            .expect("anchors should reconcile");
        let key = tool_path_key(file.to_string_lossy().as_ref(), &state.tool_ctx.working_dir);
        state.visible_anchor_words.insert(
            key.clone(),
            std::collections::HashSet::from([anchors[0].clone()]),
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
        let (_, tool_name, _, result, _) = results.pop().expect("edit result");
        assert!(!result.is_error);

        let visible_content = result.content.clone();
        record_visible_anchor_observation(&mut state, &tool_name, &result, &visible_content);

        let refreshed = state
            .visible_anchor_words
            .get(&key)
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
            .build_sync()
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
            cersei_tools::tool_names::GREP,
            &result,
            visible_content,
        );

        let key = tool_path_key(file.to_string_lossy().as_ref(), &state.tool_ctx.working_dir);
        let anchor_words = state
            .visible_anchor_words
            .get(&key)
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
            .auto_compact(false)
            .build_sync()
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
        for (_, tool_name, _, result, _) in &results {
            assert!(result.is_error);
            assert_eq!(result.content, format!("Unknown tool: {tool_name}"));
            assert!(matches!(
                result.retry_policy,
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
            .auto_compact(false)
            .build_sync()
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
        assert!(results[0].3.is_error);
        assert!(results[0].3.content.contains("not visible in plan mode"));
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
            .auto_compact(false)
            .build_sync()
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
        assert!(!results[0].3.is_error);
        assert_eq!(results[0].2, json!({ "value": "hooked" }));
        assert_eq!(results[0].3.content, "hooked");
    }

    #[tokio::test]
    async fn pre_tool_allow_preapproves_permission_policy() {
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(TestReadTool)
            .permission_policy(DenyAllPermissions)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                outcome: HookOutcome::allow(),
            })
            .session_id("allow-hook-session")
            .auto_compact(false)
            .build_sync()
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
        assert!(!results[0].3.is_error);
        assert_eq!(results[0].3.content, "allowed");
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
            .auto_compact(false)
            .build_sync()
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
        run_post_tool_batch_hooks(&agent, &results, 1, 0.0, 1).await;

        assert_eq!(post_calls.load(Ordering::SeqCst), 2);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_items.load(Ordering::SeqCst), 2);
    }
}
