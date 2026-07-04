use cersei_tools::{Tool, tool_names};

use crate::{SessionMode, plan_worker::PlanWorker};

use super::types::ModeSelection;

/// Returns whether a tool is visible to the model for the selected request modes.
#[must_use]
pub fn model_visible_tool(
    selection: &ModeSelection,
    tool: &dyn Tool,
    has_existing_plan: bool,
) -> bool {
    if !tool.is_available() {
        return false;
    }
    if tool.name() == tool_names::NOTEBOOK_EDIT {
        return false;
    }

    if selection.session_mode() == SessionMode::Plan {
        return PlanWorker::tool_visible(SessionMode::Plan, tool, has_existing_plan);
    }

    build_tool_visible(tool)
}

fn build_tool_visible(tool: &dyn Tool) -> bool {
    tool.use_scope().visible_in_build_mode()
}

#[cfg(test)]
mod tests {
    use crate::turn_mode::{BuildSubmode, TurnMode};
    use async_trait::async_trait;
    use cersei_tools::PermissionLevel;
    use cersei_tools::notebook_edit::NotebookEditTool;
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
    fn notebook_edit_is_hidden_in_every_turn_mode() {
        let tool = NotebookEditTool;
        assert!(!model_visible_tool(
            &ModeSelection::single(TurnMode::Plan),
            &tool,
            true
        ));

        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::AdvancedChat,
            BuildSubmode::Brainstorm,
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::RunVerify,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            assert!(!model_visible_tool(
                &ModeSelection::single(TurnMode::Build(submode)),
                &tool,
                true
            ));
        }
    }

    #[test]
    fn normal_build_submodes_do_not_filter_tools_by_submode() {
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::AdvancedChat,
            BuildSubmode::Brainstorm,
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::RunVerify,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            let selection = ModeSelection::single(TurnMode::Build(submode));
            assert!(model_visible_tool(
                &selection,
                &NamedTool::write(tool_names::CREATE),
                false
            ));
            assert!(model_visible_tool(
                &selection,
                &NamedTool::read(tool_names::WEB_SEARCH),
                false
            ));
            assert!(model_visible_tool(
                &selection,
                &NamedTool::write(tool_names::SHELL),
                false
            ));
        }
    }
}
