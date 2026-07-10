use cersei_tools::{PermissionLevel, Tool, tool_names};

use crate::{SessionMode, plan_worker::PlanWorker};

use super::types::{BuildSubmode, ModeSelection, TurnMode};

/// Returns whether the selected execution policy permits a model tool.
#[must_use]
pub fn model_visible_tool(
    selection: &ModeSelection,
    tool: &dyn Tool,
    has_existing_plan: bool,
) -> bool {
    if !tool.is_available() {
        return false;
    }

    if selection.session_mode() == SessionMode::Plan {
        return PlanWorker::tool_visible(tool, has_existing_plan);
    }

    match selection.single_mode() {
        Some(TurnMode::Build(submode)) => build_mode_tool_visible(submode, tool),
        Some(TurnMode::Plan) | None => false,
    }
}

fn build_mode_tool_visible(submode: BuildSubmode, tool: &dyn Tool) -> bool {
    if !tool.use_scope().visible_in_build_mode() {
        return false;
    }

    let read_only = tool.permission_level() == PermissionLevel::ReadOnly;
    match submode {
        BuildSubmode::Chat => false,
        BuildSubmode::AdvancedChat => read_only,
        BuildSubmode::Brainstorm => {
            read_only
                || matches!(
                    tool.name(),
                    tool_names::ASK_USER
                        | tool_names::UPDATE_STATUS
                        | tool_names::CREATE
                        | tool_names::EDIT_FILE
                )
        }
        BuildSubmode::RunVerify => read_only || tool.name() == tool_names::SHELL,
        BuildSubmode::FastCode => tool.name() != tool_names::UPDATE_STATUS,
        BuildSubmode::Code | BuildSubmode::Setup | BuildSubmode::Niche => true,
    }
}

#[cfg(test)]
mod tests {
    use crate::turn_mode::{BuildSubmode, TurnMode};
    use async_trait::async_trait;
    use cersei_tools::PermissionLevel;
    use cersei_tools::{ToolContext, ToolDisplayKind, ToolResult, ToolUseScope};
    use serde_json::Value;

    use super::*;

    struct NamedTool {
        name: &'static str,
        permission: PermissionLevel,
    }

    impl NamedTool {
        fn read(name: &'static str) -> Self {
            Self {
                name,
                permission: PermissionLevel::ReadOnly,
            }
        }

        fn write(name: &'static str) -> Self {
            Self {
                name,
                permission: PermissionLevel::Write,
            }
        }
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }

        fn display_kind(&self) -> ToolDisplayKind {
            ToolDisplayKind::Generic
        }

        fn description(&self) -> &'static str {
            "test tool"
        }

        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }

        fn permission_level(&self) -> PermissionLevel {
            self.permission
        }

        fn use_scope(&self) -> ToolUseScope {
            ToolUseScope::AllModes
        }

        async fn execute(&self, _input: Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[test]
    fn build_submodes_expose_only_contract_permitted_tools() {
        let create = NamedTool::write(tool_names::CREATE);
        let read = NamedTool::read(tool_names::WEB_SEARCH);
        let shell = NamedTool::write(tool_names::SHELL);

        let selection = ModeSelection::single(TurnMode::Build(BuildSubmode::Chat));
        assert!(!model_visible_tool(&selection, &create, false));
        assert!(!model_visible_tool(&selection, &read, false));
        assert!(!model_visible_tool(&selection, &shell, false));

        for submode in [BuildSubmode::AdvancedChat, BuildSubmode::Brainstorm] {
            let selection = ModeSelection::single(TurnMode::Build(submode));
            assert!(!model_visible_tool(&selection, &shell, false));
            assert!(model_visible_tool(&selection, &read, false));
        }

        let run_verify = ModeSelection::single(TurnMode::Build(BuildSubmode::RunVerify));
        assert!(!model_visible_tool(&run_verify, &create, false));
        assert!(model_visible_tool(&run_verify, &read, false));
        assert!(model_visible_tool(&run_verify, &shell, false));

        for submode in [
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            let selection = ModeSelection::single(TurnMode::Build(submode));
            assert!(model_visible_tool(&selection, &create, false));
            assert!(model_visible_tool(&selection, &read, false));
            assert!(model_visible_tool(&selection, &shell, false));
        }
    }
}
