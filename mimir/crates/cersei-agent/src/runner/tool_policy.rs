use std::sync::Arc;

use cersei_tools::{
    PermissionLevel, Tool, ToolContext,
    permissions::{PermissionDecision, PermissionGrantStore, PermissionPolicy, PermissionRequest},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolInvocationOrigin {
    Model,
    User,
}

pub(super) fn permission_request(
    id: &str,
    tool: &dyn Tool,
    tool_name: &str,
    tool_input: serde_json::Value,
    tool_ctx: &ToolContext,
) -> PermissionRequest {
    PermissionRequest {
        id: id.to_string(),
        session_id: tool_ctx.session_id.clone(),
        permission_scope_id: tool_ctx.permission_scope_id.clone(),
        working_dir: tool_ctx.working_dir.clone(),
        tool_name: tool_name.to_string(),
        tool_category: tool.category(),
        permission_level: tool.permission_level(),
        targets: tool.permission_targets(&tool_input, tool_ctx),
        tool_input,
        description: format!("Execute tool '{tool_name}'"),
    }
    .with_normalized_targets()
}

pub(super) fn model_plan_mode_denial(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    request: &PermissionRequest,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model {
        return None;
    }
    plan_mode_denial(ctx, request)
}

pub(super) async fn permission_decision(
    request: &PermissionRequest,
    permission_grants: &PermissionGrantStore,
    permission_policy: &Arc<dyn PermissionPolicy>,
) -> PermissionDecision {
    if permission_grants.allows(request) {
        PermissionDecision::Allow
    } else {
        permission_policy.check(request).await
    }
}

fn plan_mode_denial(ctx: &ToolContext, request: &PermissionRequest) -> Option<String> {
    if !ctx.tool_runtime.is_plan_mode(&ctx.session_id) {
        return None;
    }

    if matches!(
        request.tool_name.as_str(),
        cersei_tools::tool_names::ENTER_PLAN_MODE
            | cersei_tools::tool_names::EXIT_PLAN_MODE
            | cersei_tools::tool_names::TODO_WRITE
            | cersei_tools::tool_names::SUBMIT_PLAN
    ) {
        return None;
    }

    match request.permission_level {
        PermissionLevel::None | PermissionLevel::ReadOnly => None,
        PermissionLevel::Write
        | PermissionLevel::Execute
        | PermissionLevel::Dangerous
        | PermissionLevel::Forbidden => Some(format!(
            "Tool '{}' requires {:?} permission while plan mode is active",
            request.tool_name, request.permission_level
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::{
        CostTracker, Extensions, ToolCategory,
        permissions::{AllowAll, PermissionTarget},
    };
    use std::sync::Arc;

    fn plan_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_plan_mode("plan-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            permissions: Arc::new(AllowAll),
            permission_grants: PermissionGrantStore::new(),
            task_store: cersei_tools::tasks::TaskStore::new(),
            tool_runtime,
            cost_tracker: Arc::new(CostTracker::new()),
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
    fn plan_mode_allows_todo_but_blocks_cross_session_message() {
        let ctx = plan_mode_ctx();

        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::TODO_WRITE,
                    PermissionLevel::Execute,
                )
            )
            .is_none()
        );
        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::SUBMIT_PLAN,
                    PermissionLevel::Execute,
                )
            )
            .is_none()
        );
        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::SEND_MESSAGE,
                    PermissionLevel::Execute,
                )
            )
            .is_some()
        );
    }
}
