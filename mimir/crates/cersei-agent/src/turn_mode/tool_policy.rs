use cersei_tools::{PermissionLevel, Tool, tool_names};

use crate::{SessionMode, plan_worker::PlanWorker};

use super::{
    ESCALATE_TO_CODE_TOOL,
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
    if tool.name() == ESCALATE_TO_CODE_TOOL && mode == TurnMode::Plan {
        return false;
    }

    match mode {
        TurnMode::Plan => PlanWorker::tool_visible(SessionMode::Plan, tool, has_existing_plan),
        TurnMode::Build(submode) => build_tool_visible(submode, tool),
    }
}

fn build_tool_visible(submode: BuildSubmode, tool: &dyn Tool) -> bool {
    if tool.name() == ESCALATE_TO_CODE_TOOL {
        return submode.can_escalate_to_code();
    }
    if !tool.use_scope().visible_in_build_mode() {
        return false;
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

fn is_read_or_search_tool(tool: &dyn Tool) -> bool {
    tool.permission_level() == PermissionLevel::ReadOnly
        || matches!(
            tool.name(),
            tool_names::OPEN
                | tool_names::OPEN_ENTIRE_FILE
                | tool_names::SCROLL_DOWN
                | tool_names::SCROLL_UP
                | tool_names::GLOB
                | tool_names::GREP
                | tool_names::CODE_SEARCH
                | tool_names::LSP
                | tool_names::TOOL_SEARCH
                | tool_names::SKILL
                | tool_names::WEB_FETCH
                | tool_names::WEB_SEARCH
                | tool_names::EXA_SEARCH
        )
}

#[cfg(test)]
mod tests {
    use cersei_tools::notebook_edit::NotebookEditTool;

    use super::*;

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
}
