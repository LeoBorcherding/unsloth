use std::sync::Arc;

use cersei_tools::{
    Tool, ToolContext,
    permissions::{PermissionDecision, PermissionGrantStore, PermissionPolicy, PermissionRequest},
    tool_primitives::bash_safety::analyze_command,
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

pub(super) fn model_codebase_mode_denial(
    origin: ToolInvocationOrigin,
    ctx: &ToolContext,
    request: &PermissionRequest,
) -> Option<String> {
    if origin != ToolInvocationOrigin::Model || !ctx.tool_runtime.is_codebase_mode(&ctx.session_id)
    {
        return None;
    }

    codebase_mode_denial(request)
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

fn codebase_mode_denial(request: &PermissionRequest) -> Option<String> {
    if request.tool_name != cersei_tools::tool_names::BASH {
        return None;
    }

    let command = request
        .tool_input
        .get("command")
        .and_then(serde_json::Value::as_str)?;

    codebase_shell_fallback_decision(command).denial_message()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShellFallbackDecision {
    Allow,
    DenyUnboundedDiscovery,
}

impl ShellFallbackDecision {
    fn denial_message(self) -> Option<String> {
        match self {
            Self::Allow => None,
            Self::DenyUnboundedDiscovery => Some(
                "Codebase Mode blocks unbounded shell discovery. Use find_code for symbols/flows, search_text for exact strings, trace_symbol for callers/callees, or make the shell fallback both path-scoped and output-bounded."
                    .to_string(),
            ),
        }
    }
}

fn codebase_shell_fallback_decision(command: &str) -> ShellFallbackDecision {
    let analysis = analyze_command(command);
    let mut discovery_count = 0;
    let mut all_discoveries_scoped = true;
    let mut all_discoveries_self_bounded = true;

    for invocation in &analysis.invocations {
        if invocation.performs_discovery() {
            discovery_count += 1;
            all_discoveries_scoped &= invocation.has_specific_read_scope();
            all_discoveries_self_bounded &= invocation.output_bound;
        }
    }

    if discovery_count == 0
        || all_discoveries_scoped
            && (all_discoveries_self_bounded || discovery_count == 1 && analysis.has_output_bound())
    {
        ShellFallbackDecision::Allow
    } else {
        ShellFallbackDecision::DenyUnboundedDiscovery
    }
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

    fn codebase_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_codebase_mode("codebase-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "codebase-session".into(),
            permission_scope_id: "codebase-scope".into(),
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
        std::fs::write(temp.path().join("sample.txt"), "old\n").expect("fixture should be written");
        let mut ctx = plan_mode_ctx();
        ctx.working_dir = temp.path().to_path_buf();
        let tool = cersei_tools::file_edit::FileEditTool;

        let request = permission_request(
            "edit-1",
            &tool,
            cersei_tools::tool_names::EDIT,
            serde_json::json!({
                "file_path": "sample.txt",
                "old_string": "old",
                "new_string": "new"
            }),
            &ctx,
        );

        assert!(matches!(
            request.preview,
            Some(cersei_tools::PermissionPreview::FileChange(_))
        ));
    }

    #[test]
    fn plan_mode_allows_todo_but_blocks_cross_session_message() {
        let ctx = plan_mode_ctx();

        assert!(
            plan_mode_denial(
                &ctx,
                &permission_request_for(
                    cersei_tools::tool_names::TODO_WRITE,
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
    fn plan_mode_allows_read_only_bash_but_blocks_mutating_bash() {
        let ctx = plan_mode_ctx();
        let read_only = bash_request(&ctx, "pwd", "pwd");
        let mutating = bash_request(&ctx, "test", "cargo test");

        assert!(plan_mode_denial(&ctx, &read_only).is_none());
        assert!(plan_mode_denial(&ctx, &mutating).is_some());
    }

    #[test]
    fn codebase_mode_blocks_unscoped_shell_discovery() {
        let ctx = codebase_mode_ctx();
        let broad = bash_request(&ctx, "rg", "rg \"save_directory\"");

        assert!(model_codebase_mode_denial(ToolInvocationOrigin::Model, &ctx, &broad).is_some());
        assert!(model_codebase_mode_denial(ToolInvocationOrigin::User, &ctx, &broad).is_none());
    }

    #[test]
    fn codebase_mode_requires_bounded_and_path_scoped_shell_discovery() {
        let ctx = codebase_mode_ctx();
        for (command, denied) in [
            (
                "grep -n \"save_directory\" studio/backend/routes/export.py | head -40",
                false,
            ),
            ("grep -m 20 \"save_directory\" studio/backend", false),
            (
                "git grep --files-with-matches \"save_directory\" -- studio/backend",
                false,
            ),
            (
                "grep -m 1 \"save_directory\" studio/backend; rg \"other\" studio/backend",
                true,
            ),
            ("grep -rn \"save_directory\" studio/backend", true),
            ("git grep \"save_directory\" -- studio/backend", true),
            ("grep -rn \"save_directory\" . | head -40", true),
            (
                "head -40 studio/backend/routes/export.py; rg \"save_directory\"",
                true,
            ),
            (
                "ls /home/alice/code/unsloth/studio/backend/core/training/",
                true,
            ),
            ("sed -n '260,320p' studio/backend/routes/export.py", false),
        ] {
            let request = bash_request(&ctx, "bash", command);
            assert_eq!(
                model_codebase_mode_denial(ToolInvocationOrigin::Model, &ctx, &request).is_some(),
                denied,
                "{command}"
            );
        }
    }
}
