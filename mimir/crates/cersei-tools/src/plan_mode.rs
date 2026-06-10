//! Plan mode tools: enter/exit read-only planning mode.

use super::*;

/// Check if plan mode is currently active for a session.
pub fn is_plan_mode(runtime: &ToolRuntimeState, session_id: &str) -> bool {
    runtime.is_plan_mode(session_id)
}

/// Set plan mode state programmatically for a session.
pub fn set_plan_mode(runtime: &ToolRuntimeState, session_id: &str, active: bool) {
    runtime.set_plan_mode(session_id, active);
}

pub struct EnterPlanModeTool;

#[async_trait]
impl Tool for EnterPlanModeTool {
    fn name(&self) -> &str {
        crate::tool_names::ENTER_PLAN_MODE
    }
    fn description(&self) -> &str {
        "Enter plan mode: restricts to read-only tools for safe exploration and planning."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {},
            "required": []
        })
    }

    async fn execute(&self, _input: Value, ctx: &ToolContext) -> ToolResult {
        ctx.tool_runtime.set_plan_mode(&ctx.session_id, true);
        ToolResult::success("Plan mode activated. Only read-only tools are available.")
    }
}

pub struct ExitPlanModeTool;

#[async_trait]
impl Tool for ExitPlanModeTool {
    fn name(&self) -> &str {
        crate::tool_names::EXIT_PLAN_MODE
    }
    fn description(&self) -> &str {
        "Exit plan mode and return to full tool access."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {},
            "required": []
        })
    }

    async fn execute(&self, _input: Value, ctx: &ToolContext) -> ToolResult {
        ctx.tool_runtime.set_plan_mode(&ctx.session_id, false);
        ToolResult::success("Plan mode deactivated. Full tool access restored.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permissions::AllowAll;
    use std::sync::Arc;

    fn test_ctx() -> ToolContext {
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "test".into(),
            permission_scope_id: "test-scope".into(),
            permission_grants: crate::permissions::PermissionGrantStore::new(),
            task_store: crate::tasks::TaskStore::new(),
            tool_runtime: crate::ToolRuntimeState::new(),
            permissions: Arc::new(AllowAll),
            cost_tracker: Arc::new(CostTracker::new()),
            mcp_manager: None,
            extensions: Extensions::default(),
        }
    }

    #[tokio::test]
    async fn test_plan_mode_toggle() {
        let ctx = test_ctx();
        set_plan_mode(&ctx.tool_runtime, &ctx.session_id, false);
        assert!(!is_plan_mode(&ctx.tool_runtime, &ctx.session_id));

        let enter = EnterPlanModeTool;
        enter.execute(serde_json::json!({}), &ctx).await;
        assert!(is_plan_mode(&ctx.tool_runtime, &ctx.session_id));

        let exit = ExitPlanModeTool;
        exit.execute(serde_json::json!({}), &ctx).await;
        assert!(!is_plan_mode(&ctx.tool_runtime, &ctx.session_id));
    }
}
