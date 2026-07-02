//! Owns the Mimir runtime plan-mode contract.
//!
//! Plan mode is intentionally opinionated: the model may investigate with
//! read-only tools and must finish with a plan terminal tool call.

#[cfg(test)]
mod tests {
    #![allow(clippy::unnecessary_literal_bound)]

    use async_trait::async_trait;
    use cersei_tools::permissions::{AllowAll, PermissionRequest, PermissionTarget};
    use cersei_tools::{Extensions, PermissionLevel, Tool, ToolCategory, ToolContext, ToolResult};
    use serde_json::json;
    use std::sync::Arc;

    use crate::plan_worker::PlanWorker;

    struct TestReadTool;
    struct TestWriteTool;
    struct TestDefaultOnlyTool;
    struct TestPlanOnlyTool;
    use crate::SessionMode;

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

    fn plan_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_plan_mode("plan-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            permissions: Arc::new(AllowAll),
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
            description: tool_name.into(),
        }
    }

    #[test]
    fn plan_contract_filters_visible_tools_by_mode() {
        let shell = cersei_tools::shell::ShellTool;
        let status_update = cersei_tools::status_update::StatusUpdateTool;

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
        assert!(!PlanWorker::tool_visible(
            SessionMode::Plan,
            &status_update,
            false
        ));
        assert!(!PlanWorker::tool_visible(
            SessionMode::Plan,
            &TestDefaultOnlyTool,
            false
        ));
        assert!(PlanWorker::tool_visible(SessionMode::Plan, &shell, false));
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
    fn plan_contract_denies_model_write_and_status_tool() {
        let ctx = plan_mode_ctx();

        assert!(
            PlanWorker::model_tool_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::UPDATE_STATUS,
                    PermissionLevel::None,
                ),
            )
            .is_some()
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
                &permission_request_for(cersei_tools::tool_names::SHELL, PermissionLevel::Execute),
            )
            .is_none()
        );
    }
}
