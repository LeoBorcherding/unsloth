use std::sync::Arc;

use cersei_tools::{
    Tool, ToolContext,
    permissions::{PermissionDecision, PermissionGrantStore, PermissionPolicy, PermissionRequest},
    tool_primitives::bash_safety::analyze_command,
};

use crate::plan_mode::PlanModeContract;
use crate::turn_mode::{TurnMode, tool_policy as turn_tool_policy};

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
    let preview = tool.permission_preview(&tool_input, tool_ctx);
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
        preview,
        description: format!("Execute tool '{tool_name}'"),
    }
    .with_normalized_targets()
}

pub(super) fn availability_denial(
    mode: TurnMode,
    tool: &dyn Tool,
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
) -> Option<String> {
    match origin {
        ToolInvocationOrigin::Model => {
            let has_existing_plan = ctx.tool_runtime.plan_file(&ctx.session_id).is_some();
            if turn_tool_policy::model_visible_tool(mode, tool, has_existing_plan) {
                None
            } else if !tool.is_available() {
                Some(format!("Tool '{}' is unavailable", tool.name()))
            } else {
                Some(format!(
                    "Tool '{}' is not visible in {} mode",
                    tool.name(),
                    mode.as_str()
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
        return analyze_command(command).risk.permission_level();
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

pub(super) fn model_plan_mode_input_error(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model
        || !ctx.tool_runtime.is_plan_mode(&ctx.session_id)
        || tool_name != cersei_tools::tool_names::EDIT_FILE
        || ctx.tool_runtime.plan_file(&ctx.session_id).is_none()
    {
        return None;
    }

    cersei_tools::anchor_edit::input_error(tool_input)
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
        Extensions, PermissionLevel, ToolCategory,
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

    fn bash_request(ctx: &ToolContext, id: &str, command: &str) -> PermissionRequest {
        let bash = cersei_tools::bash::BashTool;
        permission_request(
            id,
            &bash,
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": command }),
            ctx,
        )
    }

    #[test]
    fn bash_permission_request_uses_command_risk() {
        let ctx = plan_mode_ctx();
        let safe = bash_request(&ctx, "safe", "pwd");
        let high = bash_request(&ctx, "high", "git reset --hard HEAD~1");
        let critical = bash_request(&ctx, "critical", "rm -rf /");

        assert_eq!(safe.permission_level, PermissionLevel::ReadOnly);
        assert_eq!(high.permission_level, PermissionLevel::Dangerous);
        assert_eq!(critical.permission_level, PermissionLevel::Forbidden);
    }

    #[test]
    fn permission_request_includes_tool_preview() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.rs"), "fn sample() -> i32 { 1 }\n")
            .expect("fixture should be written");
        let mut ctx = plan_mode_ctx();
        ctx.working_dir = temp.path().to_path_buf();
        let tool = cersei_tools::replace_symbol::ReplaceSymbolTool;

        let request = permission_request(
            "edit-1",
            &tool,
            cersei_tools::tool_names::REPLACE_SYMBOL,
            serde_json::json!({
                "replacements": [{
                    "path": "sample.rs",
                    "symbol": "sample",
                    "type": "function",
                    "text": "fn sample() -> i32 { 2 }\n"
                }]
            }),
            &ctx,
        );

        assert!(matches!(
            request.preview,
            Some(cersei_tools::PermissionPreview::FileChange(_))
        ));
    }

    #[test]
    fn plan_mode_allows_status_update_but_blocks_cross_session_message() {
        let ctx = plan_mode_ctx();

        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::UPDATE_STATUS,
                    PermissionLevel::None,
                )
            )
            .is_none()
        );
        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::SUBMIT_PLAN,
                    PermissionLevel::None,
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
    fn plan_mode_hides_bash_from_model_requests() {
        let ctx = plan_mode_ctx();
        let bash = cersei_tools::bash::BashTool;

        assert!(
            availability_denial(
                crate::turn_mode::TurnMode::Plan,
                &bash,
                ToolInvocationOrigin::Model,
                &ctx,
            )
            .is_some()
        );
        assert!(
            availability_denial(
                crate::turn_mode::TurnMode::Plan,
                &bash,
                ToolInvocationOrigin::User,
                &ctx,
            )
            .is_none()
        );
        assert!(plan_mode_denial(&ctx, &bash_request(&ctx, "test", "cargo test")).is_some());
    }

    #[test]
    fn plan_mode_allows_edit_file_only_for_current_plan_file() {
        let ctx = plan_mode_ctx();
        let plan_path = ctx.working_dir.join(".mimir/plans/session-plan.md");
        ctx.tool_runtime.set_plan_file(
            &ctx.session_id,
            cersei_tools::PlanFileArtifact::new(plan_path.clone(), Some("session-plan".into())),
        );
        let edit = cersei_tools::anchor_edit::EditFileTool;

        assert!(
            availability_denial(
                crate::turn_mode::TurnMode::Plan,
                &edit,
                ToolInvocationOrigin::Model,
                &ctx,
            )
            .is_none()
        );

        let allowed =
            permission_request_for(cersei_tools::tool_names::EDIT_FILE, PermissionLevel::Write)
                .with_normalized_targets();
        let mut allowed = allowed;
        allowed.targets = vec![PermissionTarget::path_in_workdir(
            plan_path.display().to_string(),
            cersei_tools::permissions::PathAccess::Write,
            &ctx.working_dir,
        )];
        allowed.normalize_targets();
        assert!(plan_mode_denial(&ctx, &allowed).is_none());

        let mut denied = allowed;
        denied.targets = vec![PermissionTarget::path_in_workdir(
            "src/lib.rs",
            cersei_tools::permissions::PathAccess::Write,
            &ctx.working_dir,
        )];
        denied.normalize_targets();
        assert!(plan_mode_denial(&ctx, &denied).is_some());
    }

    #[test]
    fn run_verify_denies_model_origin_source_edits() {
        let ctx = plan_mode_ctx();
        let edit = cersei_tools::anchor_edit::EditFileTool;

        assert!(
            availability_denial(
                crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::RunVerify),
                &edit,
                ToolInvocationOrigin::Model,
                &ctx,
            )
            .is_some()
        );
    }
}
