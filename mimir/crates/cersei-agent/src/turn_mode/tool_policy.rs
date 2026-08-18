use cersei_tools::Tool;

use crate::{SessionMode, plan_worker::PlanWorker};
use cersei_types::SelectedMode;

/// Returns whether the selected execution policy permits a model tool.
#[must_use]
pub fn model_visible_tool(
    selection: &SelectedMode,
    tool: &dyn Tool,
    has_existing_plan: bool,
    active_goal: bool,
) -> bool {
    if !tool.is_available() {
        return false;
    }

    let session_mode = selection.session_mode();
    let scope = tool.use_scope();
    if active_goal {
        return session_mode == SessionMode::Build
            && matches!(
                tool.name(),
                cersei_tools::tool_names::AGENT
                    | cersei_tools::tool_names::GET_SUBAGENT_RESULT
                    | cersei_tools::tool_names::SEND_SUBAGENT_MESSAGE
                    | cersei_tools::tool_names::UPDATE_STATUS
                    | cersei_tools::tool_names::FINISH_GOAL
            );
    }
    if scope == cersei_tools::ToolUseScope::GoalOnly {
        return false;
    }
    if session_mode == SessionMode::Build {
        return scope.visible_in_build_mode();
    }
    if session_mode == SessionMode::Plan {
        return PlanWorker::tool_visible(tool, has_existing_plan);
    }
    false
}

/// Returns whether a model-originated invocation is allowed for this request.
#[must_use]
pub fn model_tool_invocation_allowed(
    selection: &SelectedMode,
    tool: &dyn Tool,
    has_existing_plan: bool,
    active_goal: bool,
) -> bool {
    model_visible_tool(selection, tool, has_existing_plan, active_goal)
}

#[cfg(test)]
mod tests {
    use crate::turn_mode::{BuildSubmode, ModeSelectionOrigin, TurnMode};
    use async_trait::async_trait;
    use cersei_tools::{
        PermissionLevel, ToolContext, ToolDisplayKind, ToolResult, ToolUseScope, tool_names,
    };
    use serde_json::Value;

    use super::*;

    fn selected(mode: TurnMode) -> SelectedMode {
        SelectedMode::new(mode, ModeSelectionOrigin::Requested)
    }

    struct NamedTool {
        name: &'static str,
        available: bool,
        scope: ToolUseScope,
        permission: PermissionLevel,
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }
        fn display_kind(&self) -> ToolDisplayKind {
            ToolDisplayKind::Generic
        }
        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }
        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }
        fn use_scope(&self) -> ToolUseScope {
            self.scope
        }
        fn is_available(&self) -> bool {
            self.available
        }
        async fn execute(&self, _input: Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[test]
    fn visibility_matrix_covers_modes_availability_and_scope() {
        for mode in [
            TurnMode::Build(BuildSubmode::Chat),
            TurnMode::Build(BuildSubmode::Code),
            TurnMode::Plan,
        ] {
            for available in [false, true] {
                for scope in [ToolUseScope::AllModes, ToolUseScope::PlanOnly] {
                    let tool = NamedTool {
                        name: tool_names::READ_FILE,
                        permission: PermissionLevel::ReadOnly,
                        available,
                        scope,
                    };
                    let expected = available
                        && match mode {
                            TurnMode::Build(_) => scope == ToolUseScope::AllModes,
                            TurnMode::Plan => true,
                        };
                    assert_eq!(
                        model_visible_tool(&selected(mode), &tool, false, false),
                        expected,
                        "mode={mode:?}, available={available}, scope={scope:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn goal_only_tool_is_visible_only_in_active_build_goal() {
        let tool = NamedTool {
            name: tool_names::FINISH_GOAL,
            available: true,
            scope: ToolUseScope::GoalOnly,
            permission: PermissionLevel::ReadOnly,
        };
        assert!(model_visible_tool(
            &selected(TurnMode::Build(BuildSubmode::Code)),
            &tool,
            false,
            true,
        ));
        assert!(!model_visible_tool(
            &selected(TurnMode::Build(BuildSubmode::Code)),
            &tool,
            false,
            false,
        ));
        assert!(!model_visible_tool(
            &selected(TurnMode::Plan),
            &tool,
            false,
            true,
        ));
    }

    #[test]
    fn active_goal_exposes_only_coordination_tools() {
        let selection = selected(TurnMode::Build(BuildSubmode::Code));
        for name in [
            tool_names::AGENT,
            tool_names::GET_SUBAGENT_RESULT,
            tool_names::SEND_SUBAGENT_MESSAGE,
            tool_names::UPDATE_STATUS,
            tool_names::FINISH_GOAL,
        ] {
            let tool = NamedTool {
                name,
                available: true,
                scope: if name == tool_names::FINISH_GOAL {
                    ToolUseScope::GoalOnly
                } else {
                    ToolUseScope::AllModes
                },
                permission: PermissionLevel::ReadOnly,
            };
            assert!(model_visible_tool(&selection, &tool, false, true), "{name}");
        }

        let read = NamedTool {
            name: tool_names::READ_FILE,
            available: true,
            scope: ToolUseScope::AllModes,
            permission: PermissionLevel::ReadOnly,
        };
        assert!(!model_visible_tool(&selection, &read, false, true));
        assert!(model_visible_tool(&selection, &read, false, false));
    }
}
