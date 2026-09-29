//! Mode policy for model-originated tool calls.
//!
//! Every mode and goal state sees the same tool definitions, so switching
//! never changes the cached request prefix. The active mode is enforced here,
//! when a call is made, before approval or command hooks run.

use mimir_tools::{PermissionLevel, Tool, tool_names};
use mimir_types::SessionMode;

/// Returns why the active mode refuses a model-originated call, if it does.
#[must_use]
pub(crate) fn model_denial(
    mode: SessionMode,
    goal_running: bool,
    tool: &dyn Tool,
) -> Option<String> {
    if mode == SessionMode::Plan {
        if tool.name() == tool_names::UPDATE_STATUS {
            return Some(
                "Plan mode tracks no work status; the accepted plan's stages become the task list."
                    .to_string(),
            );
        }
        if tool.permission_level() == PermissionLevel::Write {
            return Some(format!(
                "Plan mode is read-only: '{}' cannot change files until the user approves the plan.",
                tool.name()
            ));
        }
    }
    if goal_running && tool.name() == tool_names::ASK_USER {
        return Some(
            "The goal runs unattended: choose the most reasonable option, record it as an assumption for your final report, and continue."
                .to_string(),
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use mimir_tools::{ToolContext, ToolResult};
    use serde_json::Value;

    use super::*;

    struct NamedTool {
        name: &'static str,
        permission: PermissionLevel,
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }
        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }
        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }
        async fn execute(&self, _input: Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    fn tool(name: &'static str, permission: PermissionLevel) -> NamedTool {
        NamedTool { name, permission }
    }

    #[test]
    fn plan_refuses_writes_and_status_but_keeps_investigation() {
        for (candidate, refused) in [
            (
                tool(tool_names::READ_FILE, PermissionLevel::ReadOnly),
                false,
            ),
            (tool(tool_names::SHELL, PermissionLevel::Execute), false),
            (tool(tool_names::ASK_USER, PermissionLevel::None), false),
            (tool(tool_names::EDIT_FILE, PermissionLevel::Write), true),
            (tool(tool_names::WRITE_FILE, PermissionLevel::Write), true),
            (tool(tool_names::UPDATE_STATUS, PermissionLevel::None), true),
        ] {
            assert_eq!(
                model_denial(SessionMode::Plan, false, &candidate).is_some(),
                refused,
                "{}",
                candidate.name
            );
            assert!(model_denial(SessionMode::Build, false, &candidate).is_none());
        }
    }

    #[test]
    fn a_running_goal_refuses_only_questions_to_the_user() {
        let ask = tool(tool_names::ASK_USER, PermissionLevel::None);
        let reason = model_denial(SessionMode::Build, true, &ask).unwrap();
        assert!(reason.contains("record it as an assumption"));
        let status = tool(tool_names::UPDATE_STATUS, PermissionLevel::None);
        assert!(model_denial(SessionMode::Build, true, &status).is_none());
    }
}
