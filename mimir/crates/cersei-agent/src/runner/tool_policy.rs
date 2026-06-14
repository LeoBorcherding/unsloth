use std::sync::Arc;

use cersei_tools::{
    Tool, ToolContext,
    permissions::{PermissionDecision, PermissionGrantStore, PermissionPolicy, PermissionRequest},
};

use crate::SessionMode;
use crate::plan_mode::PlanModeContract;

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
    let permission_level = permission_level_for_invocation(tool, tool_name, &tool_input);
    PermissionRequest {
        id: id.to_string(),
        session_id: tool_ctx.session_id.clone(),
        permission_scope_id: tool_ctx.permission_scope_id.clone(),
        working_dir: tool_ctx.working_dir.clone(),
        tool_name: tool_name.to_string(),
        tool_category: tool.category(),
        permission_level,
        targets: tool.permission_targets(&tool_input, tool_ctx),
        tool_input,
        description: format!("Execute tool '{tool_name}'"),
    }
    .with_normalized_targets()
}

pub(super) fn availability_denial(
    mode: SessionMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
) -> Option<String> {
    match origin {
        ToolInvocationOrigin::Model => {
            if PlanModeContract::new().tool_visible(mode, tool) {
                None
            } else if !tool.is_available() {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            } else {
                Some(format!(
                    "Tool '{}' is not visible in {:?} mode",
                    tool.name(),
                    mode
                ))
            }
        }
        ToolInvocationOrigin::User => {
            if tool.is_available() {
                None
            } else {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            }
        }
    }
}

fn permission_level_for_invocation(
    tool: &dyn Tool,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> cersei_tools::PermissionLevel {
    if tool_name == cersei_tools::tool_names::BASH
        && let Some(command) = tool_input
            .get("command")
            .and_then(serde_json::Value::as_str)
    {
        return cersei_tools::bash_classifier::classify_bash_command(command).to_permission_level();
    }

    tool.permission_level()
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
    PlanModeContract::new().model_tool_denial(ctx, request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_tools::{
        CostTracker, Extensions, PermissionLevel, ToolCategory,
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
            cancel_token: tokio_util::sync::CancellationToken::new(),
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
    fn bash_permission_request_uses_command_risk() {
        let ctx = plan_mode_ctx();
        let bash = cersei_tools::bash::BashTool;

        let safe = permission_request(
            "safe",
            &bash,
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": "pwd" }),
            &ctx,
        );
        let high = permission_request(
            "high",
            &bash,
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": "git reset --hard HEAD~1" }),
            &ctx,
        );
        let critical = permission_request(
            "critical",
            &bash,
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": "rm -rf /" }),
            &ctx,
        );

        assert_eq!(safe.permission_level, PermissionLevel::ReadOnly);
        assert_eq!(high.permission_level, PermissionLevel::Dangerous);
        assert_eq!(critical.permission_level, PermissionLevel::Forbidden);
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

    #[test]
    fn plan_mode_allows_read_only_bash_but_blocks_mutating_bash() {
        let ctx = plan_mode_ctx();
        let bash = cersei_tools::bash::BashTool;

        let read_only = permission_request(
            "pwd",
            &bash,
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": "pwd" }),
            &ctx,
        );
        let mutating = permission_request(
            "test",
            &bash,
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": "cargo test" }),
            &ctx,
        );

        assert!(plan_mode_denial(&ctx, &read_only).is_none());
        assert!(plan_mode_denial(&ctx, &mutating).is_some());
    }
}
