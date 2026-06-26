//! Owns the Mimir runtime plan-mode contract.
//!
//! Plan mode is intentionally opinionated: the model may investigate with
//! read-only tools, maintain structured planning status, and must finish by
//! invoking `submit_plan`, except for side questions answered with
//! `intermediate_answer`.

#[cfg(test)]
mod tests {
    #![allow(clippy::unnecessary_literal_bound)]

    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::permissions::{
        AllowAll, PermissionGrantStore, PermissionRequest, PermissionTarget,
    };
    use cersei_tools::{Extensions, PermissionLevel, Tool, ToolCategory, ToolContext, ToolResult};
    use serde_json::json;
    use std::sync::Arc;
    use std::time::Duration;

    use crate::plan_worker::{PlanModeStopAction, PlanWorker};
    use crate::{Agent, SessionMode, ToolCallRecord};

    struct NoopProvider;
    struct TestReadTool;
    struct TestWriteTool;
    struct TestDefaultOnlyTool;
    struct TestPlanOnlyTool;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &str {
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
    impl Tool for TestReadTool {
        fn name(&self) -> &str {
            "TestRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "read"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &str {
            "TestWrite"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "write"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestDefaultOnlyTool {
        fn name(&self) -> &str {
            "DefaultOnlyRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "default only"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn use_scope(&self) -> cersei_tools::ToolUseScope {
            cersei_tools::ToolUseScope::DefaultModeOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestPlanOnlyTool {
        fn name(&self) -> &str {
            "PlanOnlyRead"
        }

        fn display_kind(&self) -> cersei_tools::ToolDisplayKind {
            cersei_tools::ToolDisplayKind::Generic
        }

        fn description(&self) -> &str {
            "plan only"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn use_scope(&self) -> cersei_tools::ToolUseScope {
            cersei_tools::ToolUseScope::PlanOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    fn plan_agent() -> Agent {
        plan_agent_in(std::env::temp_dir())
    }

    fn plan_agent_in(cwd: impl Into<std::path::PathBuf>) -> Agent {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .working_dir(cwd)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(SessionMode::Plan);
        agent
    }

    fn tool_call(name: &str, is_error: bool) -> ToolCallRecord {
        ToolCallRecord {
            name: name.to_string(),
            id: format!("{name}-1"),
            input: serde_json::Value::Null,
            result: String::new(),
            is_error,
            details: serde_json::Value::Null,
            output_profile: cersei_tools::ToolOutputProfile::default(),
            presentation: cersei_tools::ToolPresentation::new(
                cersei_tools::ToolDisplayKind::Generic,
            ),
            duration: Duration::ZERO,
        }
    }

    fn plan_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_plan_mode("plan-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            permissions: Arc::new(AllowAll),
            permission_grants: PermissionGrantStore::new(),
            task_store: cersei_tools::tasks::TaskStore::new(),
            tool_runtime,
            mcp_manager: None,
            extensions: Extensions::default(),
        }
    }

    fn permission_request_for(tool_name: &str, level: PermissionLevel) -> PermissionRequest {
        PermissionRequest {
            id: format!("req-{tool_name}"),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            working_dir: std::env::temp_dir(),
            tool_name: tool_name.into(),
            tool_category: ToolCategory::Custom,
            permission_level: level,
            tool_input: serde_json::Value::Null,
            targets: vec![PermissionTarget::tool(tool_name)],
            preview: None,
            description: tool_name.into(),
        }
    }

    #[test]
    fn plan_contract_filters_visible_tools_by_mode() {
        let bash = cersei_tools::bash::BashTool;
        let intermediate_answer = cersei_tools::intermediate_answer::IntermediateAnswerTool;

        assert!(PlanWorker::tool_visible(
            SessionMode::Build,
            &TestReadTool,
            false
        ));
        assert!(PlanWorker::tool_visible(
            SessionMode::Build,
            &TestDefaultOnlyTool,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            SessionMode::Build,
            &TestPlanOnlyTool,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            SessionMode::Build,
            &intermediate_answer,
            false
        ));
        assert!(PlanWorker::tool_visible(
            SessionMode::Plan,
            &TestReadTool,
            false
        ));
        assert!(PlanWorker::tool_visible(
            SessionMode::Plan,
            &TestPlanOnlyTool,
            false
        ));
        assert!(PlanWorker::tool_visible(
            SessionMode::Plan,
            &intermediate_answer,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            SessionMode::Plan,
            &TestDefaultOnlyTool,
            false
        ));
        assert!(PlanWorker::tool_visible(SessionMode::Plan, &bash, false));
        assert!(!PlanWorker::tool_visible(
            SessionMode::Plan,
            &TestWriteTool,
            false
        ));

        let edit = cersei_tools::anchor_edit::EditFileTool;
        assert!(!PlanWorker::tool_visible(SessionMode::Plan, &edit, false));
        assert!(PlanWorker::tool_visible(SessionMode::Plan, &edit, true));
    }

    #[test]
    fn plan_contract_denies_model_write_but_allows_internal_state_tools() {
        let ctx = plan_mode_ctx();

        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::SUBMIT_PLAN,
                    PermissionLevel::None,
                ),
            )
            .is_none()
        );
        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::UPDATE_STATUS,
                    PermissionLevel::None,
                ),
            )
            .is_none()
        );
        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for("TestWrite", PermissionLevel::Write),
            )
            .is_some()
        );
    }

    #[test]
    fn plan_contract_allows_execute_permissions() {
        let ctx = plan_mode_ctx();

        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for(cersei_tools::tool_names::BASH, PermissionLevel::Execute),
            )
            .is_none()
        );
    }

    #[test]
    fn plan_contract_nudges_submit_on_model_stop_without_submit_plan() {
        let agent = plan_agent();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::READ_FILE, false)];

        let action = PlanWorker::stop_action(&agent, &tool_calls);
        assert_eq!(action, Some(PlanModeStopAction::Continue));

        let action = PlanWorker::stop_action(&agent, &tool_calls);
        assert_eq!(action, Some(PlanModeStopAction::Continue));
    }

    #[test]
    fn plan_contract_continues_after_tool_activity() {
        let agent = plan_agent();
        let tool_calls = (0..30)
            .map(|_| tool_call(cersei_tools::tool_names::READ_FILE, false))
            .collect::<Vec<_>>();

        let action = PlanWorker::after_tool_use_action(&agent, &tool_calls);
        assert_eq!(action, Some(PlanModeStopAction::Continue));
    }

    #[test]
    fn plan_contract_breaks_after_successful_submit_plan() {
        let agent = plan_agent();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];

        let action = PlanWorker::stop_action(&agent, &tool_calls);

        assert_eq!(action, Some(PlanModeStopAction::Break));
    }

    #[test]
    fn plan_contract_breaks_after_successful_submit_plan_tool_use() {
        let agent = plan_agent();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];

        let action = PlanWorker::after_tool_use_action(&agent, &tool_calls);

        assert_eq!(action, Some(PlanModeStopAction::Break));
    }

    #[test]
    fn plan_contract_breaks_after_successful_intermediate_answer() {
        let agent = plan_agent();
        let tool_calls = vec![tool_call(
            cersei_tools::tool_names::INTERMEDIATE_ANSWER,
            false,
        )];

        let action = PlanWorker::after_tool_use_action(&agent, &tool_calls);

        assert_eq!(action, Some(PlanModeStopAction::Break));
    }
}
