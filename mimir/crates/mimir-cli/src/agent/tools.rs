use cersei_agent::{
    SessionMode,
    turn_mode::{BuildSubmode, TurnMode},
};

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
    let turn_mode = default_turn_mode(mode);
    tools
        .iter()
        .filter(|tool| mimir_tool_visible(turn_mode, tool.as_ref()))
        .map(|tool| tool.name().to_string())
        .collect()
}

pub(crate) fn mimir_tool_visible(turn_mode: TurnMode, tool: &dyn cersei_tools::Tool) -> bool {
    cersei_agent::turn_mode::tool_policy::model_visible_tool(turn_mode, tool, false)
}

fn default_turn_mode(mode: SessionMode) -> TurnMode {
    match mode {
        SessionMode::Build => TurnMode::Build(BuildSubmode::Code),
        SessionMode::Plan => TurnMode::Plan,
    }
}
