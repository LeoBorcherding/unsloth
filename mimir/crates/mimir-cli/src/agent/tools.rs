use cersei_agent::SessionMode;

use crate::session::SessionConfig;

pub(crate) struct MimirToolset {
    pub tools: Vec<Box<dyn cersei_tools::Tool>>,
    pub installed_tool_names: Vec<String>,
}

pub(crate) fn mimir_toolset(session: &SessionConfig, interactive: bool) -> MimirToolset {
    let mut tools = vec![
        Box::new(cersei_tools::file_read::ReadFileTool) as Box<dyn cersei_tools::Tool>,
        Box::new(cersei_tools::file_write::FileWriteTool),
        Box::new(cersei_tools::anchor_edit::EditFileTool),
        Box::new(cersei_tools::replace_symbol::ReplaceSymbolTool),
        Box::new(cersei_tools::glob_tool::GlobTool),
        Box::new(cersei_tools::grep_tool::GrepTool),
        Box::new(cersei_tools::code_search::CodeSearchTool::new()),
        Box::new(cersei_tools::bash::BashTool),
        Box::new(cersei_tools::powershell::PowerShellTool),
        Box::new(cersei_tools::web_fetch::WebFetchTool),
        Box::new(cersei_tools::web_search::WebSearchTool),
        Box::new(cersei_tools::exa_search::ExaSearchTool),
        Box::new(cersei_tools::status_update::StatusUpdateTool),
        Box::new(cersei_tools::submit_plan::SubmitPlanTool),
        Box::new(cersei_tools::intermediate_answer::IntermediateAnswerTool),
    ];
    if interactive {
        tools.push(Box::new(cersei_tools::ask_user::AskUserQuestionTool));
    }
    tools.push(Box::new(cersei_agent::turn_mode::SwitchModeTool));
    let skill_tool = cersei_tools::skill_tool::SkillTool::new();
    let skill_tool = if session.project_trusted {
        skill_tool.with_project_root(session.cwd.clone())
    } else {
        skill_tool
    };
    tools.push(Box::new(skill_tool));
    let installed_tool_names = installed_tool_names(&tools);
    MimirToolset {
        tools,
        installed_tool_names,
    }
}

pub(crate) fn installed_tool_names(tools: &[Box<dyn cersei_tools::Tool>]) -> Vec<String> {
    tools
        .iter()
        .filter(|tool| tool.is_available())
        .map(|tool| tool.name().to_string())
        .collect()
}

pub(crate) fn model_visible_tool_names(
    mode: SessionMode,
    tools: &[Box<dyn cersei_tools::Tool>],
) -> Vec<String> {
    let turn_mode = match mode {
        SessionMode::Build => {
            cersei_agent::turn_mode::TurnMode::Build(cersei_agent::turn_mode::BuildSubmode::Code)
        }
        SessionMode::Plan => cersei_agent::turn_mode::TurnMode::Plan,
    };
    tools
        .iter()
        .filter(|tool| {
            cersei_agent::turn_mode::tool_policy::model_visible_tool(
                turn_mode,
                tool.as_ref(),
                false,
            )
        })
        .map(|tool| tool.name().to_string())
        .collect()
}
