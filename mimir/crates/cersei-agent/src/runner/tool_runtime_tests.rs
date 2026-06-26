use crate::{
    Agent,
    events::{PlanEvent, SessionEvent},
};

use super::{
    tool_hooks::run_post_tool_batch_hooks,
    tool_invocation::{ToolBatchMetadata, run_tools_parallel},
    tool_plan_events::plan_event_after_tool_end,
    tool_policy::ToolInvocationOrigin,
    tool_result_guards::{
        annotate_tool_error_counts, read_before_edit_preflight, record_visible_anchor_observation,
        tool_path_key,
    },
    tool_state::ToolExecutionState,
};

mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookAction, HookContext, HookEvent};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolResult, ToolRetryPolicy};
    use cersei_types::PlanProposal;
    use serde_json::json;
    use std::{
        collections::HashSet,
        path::Path,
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

    #[derive(Clone)]
    struct CountingHook {
        calls: Arc<AtomicUsize>,
        action: HookAction,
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
    ) -> ToolBatchMetadata<'_> {
        let turn_mode = if state
            .tool_ctx
            .tool_runtime
            .is_plan_mode(&state.tool_ctx.session_id)
        {
            crate::turn_mode::TurnMode::Plan
        } else {
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code)
        };
        ToolBatchMetadata {
            turn: 1,
            cumulative_cost_usd: 0.0,
            message_count: 1,
            visible_anchor_words: &state.visible_anchor_words,
            origin,
            turn_mode,
        }
    }

    fn runtime_anchor_paths(state: &ToolExecutionState, paths: &[&Path]) -> HashSet<String> {
        paths
            .iter()
            .filter(|path| {
                state
                    .tool_ctx
                    .tool_runtime
                    .has_line_anchor_state(&state.tool_ctx.session_id, path)
            })
            .map(|path| tool_path_key(path.to_string_lossy().as_ref(), &state.tool_ctx.working_dir))
            .collect()
    }

    fn plan_mode_agent() -> Agent {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent
    }

    fn submit_plan_event_from_plan(plan: PlanProposal) -> Option<SessionEvent> {
        let agent = plan_mode_agent();
        let mut state = tool_state(&agent);
        let result = ToolResult::success("Plan submitted")
            .with_signal(cersei_tools::ToolResultSignal::PlanSubmitted(plan));

        plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        )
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
    impl Hook for CountingHook {
        fn events(&self) -> &[HookEvent] {
            PRE_TOOL_EVENTS
        }

        async fn on_event(&self, _ctx: &HookContext) -> HookAction {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.action.clone()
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

        async fn on_event(&self, ctx: &HookContext) -> HookAction {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.batch_items
                .fetch_add(ctx.tool_batch.len(), Ordering::SeqCst);
            HookAction::Continue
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
            retryable
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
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
        assert!(guidance.contains("write_to_file"));
        assert!(guidance.contains("smaller anchored edits"));
    }

    #[test]
    fn edit_file_guard_requires_visible_anchored_read_and_runtime_state() {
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
        let mut state = tool_state(&agent);
        let input = json!({
            "files": [{
                "path": "src/lib.rs",
                "edits": [{
                    "edit_type": "replace",
                    "anchor": "Apple§fn main() {}",
                    "end_anchor": "Apple§fn main() {}",
                    "text": "fn changed() {}"
                }]
            }]
        });

        let missing = read_before_edit_preflight(
            &state.visible_anchor_words,
            &HashSet::new(),
            &state.tool_ctx,
            cersei_tools::tool_names::EDIT_FILE,
            &input,
        )
        .expect("missing anchored state should reject");

        assert!(missing.is_error);
        assert_eq!(
            missing.content,
            "read_file src/lib.rs with include_anchors=true before using edit_file."
        );
        assert!(matches!(
            missing.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
        assert!(
            missing
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("include_anchors=true"))
        );
        assert!(
            missing
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("independent non-overlapping edits"))
        );

        let split = cersei_tools::line_anchors::split_file_text("fn main() {}\n");
        state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&state.tool_ctx.session_id, &file, &split.lines)
            .expect("anchors should reconcile");
        let runtime_only = read_before_edit_preflight(
            &state.visible_anchor_words,
            &runtime_anchor_paths(&state, &[&file]),
            &state.tool_ctx,
            cersei_tools::tool_names::EDIT_FILE,
            &input,
        );

        assert!(runtime_only.is_some());

        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&state.tool_ctx.session_id, &file, &split.lines)
            .expect("anchors should reconcile");
        let anchored_input = json!({
            "files": [{
                "path": "src/lib.rs",
                "edits": [{
                    "edit_type": "replace",
                    "anchor": cersei_tools::line_anchors::format_line(&anchors[0], "fn main() {}"),
                    "end_anchor": cersei_tools::line_anchors::format_line(&anchors[0], "fn main() {}"),
                    "text": "fn changed() {}"
                }]
            }]
        });
        state.visible_anchor_words.insert(
            tool_path_key(file.to_string_lossy().as_ref(), &state.tool_ctx.working_dir),
            std::collections::HashSet::from([anchors[0].clone()]),
        );
        let present = read_before_edit_preflight(
            &state.visible_anchor_words,
            &runtime_anchor_paths(&state, &[&file]),
            &state.tool_ctx,
            cersei_tools::tool_names::EDIT_FILE,
            &anchored_input,
        );

        assert!(present.is_none());
    }

    #[test]
    fn edit_file_guard_rejects_anchor_not_visible_in_current_request() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "one\ntwo\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let split = cersei_tools::line_anchors::split_file_text("one\ntwo\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&state.tool_ctx.session_id, &file, &split.lines)
            .expect("anchors should reconcile");
        state.visible_anchor_words.insert(
            tool_path_key(file.to_string_lossy().as_ref(), &state.tool_ctx.working_dir),
            std::collections::HashSet::from([anchors[0].clone()]),
        );
        let input = json!({
            "files": [{
                "path": "src/lib.rs",
                "edits": [{
                    "edit_type": "replace",
                    "anchor": cersei_tools::line_anchors::format_line(&anchors[1], "two"),
                    "end_anchor": cersei_tools::line_anchors::format_line(&anchors[1], "two"),
                    "text": "changed"
                }]
            }]
        });

        let result = read_before_edit_preflight(
            &state.visible_anchor_words,
            &runtime_anchor_paths(&state, &[&file]),
            &state.tool_ctx,
            cersei_tools::tool_names::EDIT_FILE,
            &input,
        )
        .expect("hidden anchor should reject");

        assert!(result.is_error);
        assert!(result.content.contains("not visible"));
        assert!(matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }

    #[tokio::test]
    async fn same_batch_read_file_does_not_satisfy_edit_file_runtime_state() {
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
        assert_eq!(
            edit.3.content,
            "read_file src/lib.rs with include_anchors=true before using edit_file."
        );
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should remain readable"),
            "old\n"
        );
    }

    #[tokio::test]
    async fn plan_mode_edit_file_allows_active_plan_artifact() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let plan_dir = temp.path().join(".mimir/plans");
        std::fs::create_dir_all(&plan_dir).expect("plan dir should be created");
        let plan_path = plan_dir.join("session-plan.md");
        std::fs::write(&plan_path, "# Requirements\nOld\n").expect("plan should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent.set_plan_file_artifact(cersei_tools::PlanFileArtifact::new(
            plan_path.clone(),
            Some("session-plan".into()),
        ));
        let mut state = tool_state(&agent);
        let split = cersei_tools::line_anchors::split_file_text("# Requirements\nOld\n");
        let anchors = state
            .tool_ctx
            .tool_runtime
            .reconcile_line_anchors(&state.tool_ctx.session_id, &plan_path, &split.lines)
            .expect("anchors should reconcile");
        state.visible_anchor_words.insert(
            tool_path_key(
                plan_path.to_string_lossy().as_ref(),
                &state.tool_ctx.working_dir,
            ),
            std::collections::HashSet::from([anchors[1].clone()]),
        );
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT_FILE.to_string(),
            json!({
                "files": [{
                    "path": ".mimir/plans/session-plan.md",
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": cersei_tools::line_anchors::format_line(&anchors[1], "Old"),
                        "end_anchor": cersei_tools::line_anchors::format_line(&anchors[1], "Old"),
                        "text": "New"
                    }]
                }]
            }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results.len(), 1);
        assert!(!results[0].3.is_error);
        assert_eq!(
            std::fs::read_to_string(&plan_path).expect("plan should be readable"),
            "# Requirements\nNew\n"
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
    async fn malformed_plan_mode_edit_file_reports_input_shape_error() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let plan_path = temp.path().join(".mimir/plans/session-plan.md");
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent.set_plan_file_artifact(cersei_tools::PlanFileArtifact::new(
            plan_path,
            Some("session-plan".into()),
        ));
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT_FILE.to_string(),
            json!({ "files": ".mimir/plans/session-plan.md" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        let result = &results[0].3;
        assert!(result.is_error);
        assert!(result.content.contains("Invalid input"));
        assert!(result.content.contains("invalid type: string"));
        assert!(!result.content.contains("requires Write permission"));
        assert!(matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }

    #[tokio::test]
    async fn plan_mode_edit_file_blocks_project_source_paths() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let source_path = src.join("lib.rs");
        std::fs::write(&source_path, "fn main() {}\n").expect("source should be written");
        let plan_path = temp.path().join(".mimir/plans/session-plan.md");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::anchor_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent.set_plan_file_artifact(cersei_tools::PlanFileArtifact::new(
            plan_path,
            Some("session-plan".into()),
        ));
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT_FILE.to_string(),
            json!({
                "files": [{
                    "path": "src/lib.rs",
                    "edits": [{
                        "edit_type": "replace",
                        "anchor": "Apple§fn main() {}",
                        "end_anchor": "Apple§fn main() {}",
                        "text": "fn changed() {}"
                    }]
                }]
            }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        let result = &results[0].3;
        assert!(result.is_error);
        assert!(result.content.contains("requires Write permission"));
        assert_eq!(
            std::fs::read_to_string(&source_path).expect("source should be readable"),
            "fn main() {}\n"
        );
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
                action: HookAction::Continue,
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
                action: HookAction::ModifyInput(json!({ "value": "hooked" })),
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

    #[test]
    fn unreviewable_submit_plan_signal_emits_no_plan_event() {
        let event = submit_plan_event_from_plan(PlanProposal {
            name: "Unreviewable".to_string(),
            tabs: vec![cersei_types::PlanTab {
                title: "---".to_string(),
                body: "Need it.".to_string(),
            }],
            delivery_steps: vec![cersei_types::PlanDeliveryStage {
                title: "Verify".to_string(),
                body: "Run tests.".to_string(),
            }],
        });

        assert!(event.is_none());
    }

    #[test]
    fn submit_plan_signal_is_normalized_before_event() {
        let event = submit_plan_event_from_plan(PlanProposal {
            name: " Review plan ".to_string(),
            tabs: vec![cersei_types::PlanTab {
                title: "- [x] 1. Requirements".to_string(),
                body: " Need it. ".to_string(),
            }],
            delivery_steps: vec![cersei_types::PlanDeliveryStage {
                title: "(2) Verify".to_string(),
                body: " Run tests. ".to_string(),
            }],
        });

        let Some(SessionEvent::Plan(PlanEvent::Submitted { plan, .. })) = event else {
            panic!("expected normalized Plan(Submitted) event");
        };

        assert_eq!(plan.name, "Review plan");
        assert_eq!(plan.tabs[0].title, "Requirements");
        assert_eq!(plan.tabs[0].body, "Need it.");
        assert_eq!(plan.delivery_steps[0].title, "Verify");
        assert_eq!(plan.delivery_steps[0].body, "Run tests.");
    }

    #[test]
    fn submit_plan_tool_error_emits_no_plan_event() {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let mut state = tool_state(&agent);
        let result = ToolResult::error("invalid plan").with_signal(
            cersei_tools::ToolResultSignal::PlanSubmitted(PlanProposal {
                name: "Ignored".to_string(),
                tabs: Vec::new(),
                delivery_steps: Vec::new(),
            }),
        );

        let event = plan_event_after_tool_end(
            &agent,
            &mut state,
            cersei_tools::tool_names::SUBMIT_PLAN,
            "plan-1",
            &result,
        );

        assert!(event.is_none());
    }
}
