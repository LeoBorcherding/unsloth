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
        annotate_tool_error_counts, read_before_edit_preflight, record_read_before_edit_observation,
    },
    tool_state::ToolExecutionState,
};

mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_hooks::{Hook, HookAction, HookContext, HookEvent};
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolResult, ToolRetryPolicy};
    use cersei_types::{ContentBlock, Message, PlanProposal};
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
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
        ToolBatchMetadata {
            turn: 1,
            cumulative_cost_usd: 0.0,
            message_count: 1,
            files_read: &state.files_read,
            origin,
        }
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
            "Read",
            &json!({ "file_path": "src/missing.rs" }),
            &mut first_path,
        );

        let mut second_path = ToolResult::error("File not found: src/other.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/other.rs" }),
            &mut second_path,
        );

        let mut repeated_first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            "Read",
            &json!({ "file_path": "src/missing.rs" }),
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
    }

    #[test]
    fn tool_error_contract_and_policy_errors_do_not_get_retry_counters() {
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
            cersei_tools::tool_names::GRAPH_FIND_CODE,
            &json!({ "query": "x", "path": [] }),
            &mut contract_error,
        );

        let mut policy_error = ToolResult::error("Tool 'Bash' is not visible in Plan mode")
            .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        annotate_tool_error_counts(
            &mut state,
            cersei_tools::tool_names::BASH,
            &json!({ "command": "cat src/lib.rs" }),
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
            "Tool 'Bash' is not visible in Plan mode"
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
            cersei_tools::tool_names::GRAPH_FIND_CODE,
            &json!({ "query": "x", "path": [] }),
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
    fn read_before_edit_guard_matches_absolute_and_relative_paths() {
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

        let read_result = ToolResult::success("file contents");
        record_read_before_edit_observation(
            &mut state,
            cersei_tools::tool_names::READ,
            &json!({ "file_path": file.display().to_string() }),
            &read_result,
        );

        let edit_preflight = read_before_edit_preflight(
            &state.files_read,
            &state.tool_ctx.working_dir,
            cersei_tools::tool_names::EDIT,
            &json!({ "file_path": "src/lib.rs" }),
        );

        assert!(edit_preflight.is_none());
    }

    #[test]
    fn read_before_edit_guard_uses_successful_read_from_history() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        std::fs::write(src.join("lib.rs"), "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent
            .conversation
            .messages
            .lock()
            .extend(prior_read_messages("read-1", "src/lib.rs", false));

        let state = tool_state(&agent);
        let edit_preflight = read_before_edit_preflight(
            &state.files_read,
            &state.tool_ctx.working_dir,
            cersei_tools::tool_names::EDIT,
            &json!({ "file_path": src.join("lib.rs").display().to_string() }),
        );

        assert!(edit_preflight.is_none());
    }

    #[test]
    fn read_before_edit_guard_ignores_failed_read_from_history() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        std::fs::write(src.join("lib.rs"), "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent
            .conversation
            .messages
            .lock()
            .extend(prior_read_messages("read-1", "src/lib.rs", true));

        let state = tool_state(&agent);
        let edit_preflight = read_before_edit_preflight(
            &state.files_read,
            &state.tool_ctx.working_dir,
            cersei_tools::tool_names::EDIT,
            &json!({ "file_path": "src/lib.rs" }),
        );

        assert!(edit_preflight.is_some());
    }

    fn prior_read_messages(tool_call_id: &str, path: &str, is_error: bool) -> Vec<Message> {
        vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: tool_call_id.to_string(),
                name: cersei_tools::tool_names::READ.to_string(),
                arguments: json!({ "file_path": path }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result(
                tool_call_id,
                cersei_tools::tool_names::READ,
                "file contents",
                is_error,
            ),
        ]
    }

    #[tokio::test]
    async fn unread_edit_guard_rejects_before_file_mutation() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::file_edit::FileEditTool)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT.to_string(),
            json!({
                "file_path": "src/lib.rs",
                "old_string": "fn main() {}",
                "new_string": "fn changed() {}",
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
        assert!(results[0].3.is_error);
        assert_eq!(
            results[0].3.content,
            "read_file src/lib.rs before editing it."
        );
        assert_eq!(
            results[0]
                .3
                .presentation
                .as_ref()
                .and_then(|presentation| { presentation.labels.error.as_deref() }),
            Some("search_replace needs a read first")
        );
        assert!(
            results[0]
                .3
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("Call read_file on `src/lib.rs`"))
        );
        assert!(matches!(
            results[0].3.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
        assert_eq!(
            std::fs::read_to_string(&file).expect("fixture should still be readable"),
            "fn main() {}\n"
        );
    }

    #[tokio::test]
    async fn plan_graph_stale_edit_call_is_denied_before_read_guard() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(NoopProvider)
            .session_id("plan-graph-session")
            .tool(cersei_tools::file_edit::FileEditTool)
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent
            .runtime
            .tool_runtime
            .set_graph_mode("plan-graph-session", true);

        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT.to_string(),
            json!({
                "file_path": "src/lib.rs",
                "old_string": "fn main() {}",
                "new_string": "fn changed() {}",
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
        assert!(results[0].3.is_error);
        assert!(results[0].3.content.contains("is not visible in Plan mode"));
        assert!(!results[0].3.content.contains("read_file"));
        assert!(matches!(
            results[0].3.retry_policy,
            ToolRetryPolicy::PolicyDenied
        ));
        assert_eq!(
            std::fs::read_to_string(&file).expect("fixture should still be readable"),
            "fn main() {}\n"
        );
    }

    #[tokio::test]
    async fn unread_edit_guard_rechecks_hook_modified_input() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let calls = Arc::new(AtomicUsize::new(0));
        let modified_input = json!({
            "file_path": "src/lib.rs",
            "old_string": "fn main() {}",
            "new_string": "fn changed() {}",
        });
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::file_edit::FileEditTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::ModifyInput(modified_input.clone()),
            })
            .working_dir(temp.path())
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::EDIT.to_string(),
            json!({
                "file_path": "missing.rs",
                "old_string": "missing",
                "new_string": "still missing",
            }),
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
        assert_eq!(results[0].2, modified_input);
        assert!(results[0].3.is_error);
        assert_eq!(
            results[0].3.content,
            "read_file src/lib.rs before editing it."
        );
        assert!(
            results[0]
                .3
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("Call read_file on `src/lib.rs`"))
        );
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
        assert!(results[0].3.content.contains("not visible in Plan mode"));
    }

    #[tokio::test]
    async fn model_plan_mode_allowed_tools_still_run_hooks_and_execute() {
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

    #[tokio::test]
    async fn model_graph_mode_rechecks_bash_after_hook_input_modification() {
        let calls = Arc::new(AtomicUsize::new(0));
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_graph_mode("graph-session", true);
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::bash::BashTool)
            .hook(CountingHook {
                calls: Arc::clone(&calls),
                action: HookAction::ModifyInput(json!({ "command": "rg \"save_directory\"" })),
            })
            .inherited_tool_runtime(tool_runtime)
            .session_id("graph-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            cersei_tools::tool_names::BASH.to_string(),
            json!({ "command": "pwd" }),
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
        assert!(results[0].3.is_error);
        assert!(
            results[0]
                .3
                .content
                .contains("Graph Mode blocks unbounded shell discovery")
        );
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
