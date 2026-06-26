use cersei_tools::{PermissionLevel, Tool, tool_names};

use crate::{SessionMode, plan_worker::PlanWorker};

use super::{
    SWITCH_MODE_TOOL,
    types::{BuildSubmode, TurnMode},
};

/// Returns whether a tool is visible to the model for the selected request mode.
#[must_use]
pub fn model_visible_tool(mode: TurnMode, tool: &dyn Tool, has_existing_plan: bool) -> bool {
    if !tool.is_available() {
        return false;
    }
    if tool.name() == tool_names::NOTEBOOK_EDIT {
        return false;
    }
    if tool.name() == SWITCH_MODE_TOOL {
        return matches!(mode, TurnMode::Build(_));
    }

    match mode {
        TurnMode::Plan => PlanWorker::tool_visible(SessionMode::Plan, tool, has_existing_plan),
        TurnMode::Build(submode) => build_tool_visible(submode, tool),
    }
}

fn build_tool_visible(submode: BuildSubmode, tool: &dyn Tool) -> bool {
    if !tool.use_scope().visible_in_build_mode() {
        return false;
    }
    if is_web_lookup_tool(tool) {
        return true;
    }

    match submode {
        BuildSubmode::Chat => false,
        BuildSubmode::Analyze => is_read_or_search_tool(tool),
        BuildSubmode::FastCode => !matches!(
            tool.name(),
            tool_names::UPDATE_STATUS | tool_names::ASK_USER | tool_names::SUBMIT_PLAN
        ),
        BuildSubmode::Code => true,
        BuildSubmode::RunVerify => {
            is_read_or_search_tool(tool)
                || matches!(tool.name(), tool_names::BASH | tool_names::POWERSHELL)
        }
        BuildSubmode::Setup => {
            is_read_or_search_tool(tool)
                || matches!(
                    tool.name(),
                    tool_names::BASH
                        | tool_names::POWERSHELL
                        | tool_names::CONFIG
                        | tool_names::UPDATE_STATUS
                )
        }
        BuildSubmode::Niche => {
            is_read_or_search_tool(tool)
                || matches!(
                    tool.name(),
                    tool_names::BASH | tool_names::POWERSHELL | tool_names::UPDATE_STATUS
                )
        }
    }
}

fn is_web_lookup_tool(tool: &dyn Tool) -> bool {
    matches!(
        tool.name(),
        tool_names::WEB_FETCH | tool_names::WEB_SEARCH | tool_names::EXA_SEARCH
    )
}

fn is_read_or_search_tool(tool: &dyn Tool) -> bool {
    tool.permission_level() == PermissionLevel::ReadOnly
        || matches!(
            tool.name(),
            tool_names::READ_FILE
                | tool_names::GLOB
                | tool_names::GREP
                | tool_names::CODE_SEARCH
                | tool_names::LSP
                | tool_names::SKILL
                | tool_names::WEB_FETCH
                | tool_names::WEB_SEARCH
                | tool_names::EXA_SEARCH
        )
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use cersei_tools::notebook_edit::NotebookEditTool;
    use cersei_tools::{ToolContext, ToolDisplayKind, ToolResult, ToolUseScope};
    use serde_json::Value;

    use super::*;

    struct NamedTool {
        name: &'static str,
    }

    #[async_trait]
    impl Tool for NamedTool {
        fn name(&self) -> &str {
            self.name
        }

        fn display_kind(&self) -> ToolDisplayKind {
            ToolDisplayKind::Web
        }

        fn description(&self) -> &str {
            "test tool"
        }

        fn input_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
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
        assert!(!model_visible_tool(TurnMode::Plan, &tool, true));

        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Analyze,
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::RunVerify,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            assert!(!model_visible_tool(TurnMode::Build(submode), &tool, true));
        }
    }

    #[test]
    fn switch_mode_is_visible_only_in_build_modes() {
        let tool = NamedTool {
            name: SWITCH_MODE_TOOL,
        };

        assert!(!model_visible_tool(TurnMode::Plan, &tool, true));
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Analyze,
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::RunVerify,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            assert!(model_visible_tool(TurnMode::Build(submode), &tool, true));
        }
    }

    #[test]
    fn web_lookup_tools_are_visible_in_every_turn_mode() {
        for tool in [
            NamedTool {
                name: tool_names::WEB_FETCH,
            },
            NamedTool {
                name: tool_names::WEB_SEARCH,
            },
            NamedTool {
                name: tool_names::EXA_SEARCH,
            },
        ] {
            assert!(model_visible_tool(TurnMode::Plan, &tool, false));

            for submode in [
                BuildSubmode::Chat,
                BuildSubmode::Analyze,
                BuildSubmode::FastCode,
                BuildSubmode::Code,
                BuildSubmode::RunVerify,
                BuildSubmode::Setup,
                BuildSubmode::Niche,
            ] {
                assert!(model_visible_tool(TurnMode::Build(submode), &tool, false));
            }
        }
    }
}
