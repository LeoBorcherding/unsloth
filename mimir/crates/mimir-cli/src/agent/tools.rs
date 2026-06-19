use crate::session::{SessionConfig, ToolProfile};

pub(crate) struct MimirToolset {
    pub profile: ToolProfile,
    pub tools: Vec<Box<dyn cersei::tools::Tool>>,
    pub active_names: Vec<String>,
}

pub(crate) fn mimir_toolset(session: &SessionConfig, interactive: bool) -> MimirToolset {
    let profile = session.tool_profile;
    let mut tools = match profile {
        ToolProfile::Default => cersei::tools::coding(),
        ToolProfile::Graph => cersei::tools::graph_coding(),
    };
    tools.push(Box::new(cersei::tools::status_update::StatusUpdateTool));
    tools.push(Box::new(cersei::tools::submit_plan::SubmitPlanTool));
    if interactive {
        tools.push(Box::new(cersei::tools::ask_user::AskUserQuestionTool));
    }
    tools.push(Box::new(
        cersei::tools::skill_tool::SkillTool::new().with_project_root(session.cwd.clone()),
    ));
    let active_names = available_tool_names(&tools);
    MimirToolset {
        profile,
        tools,
        active_names,
    }
}

pub(crate) fn available_tool_names(tools: &[Box<dyn cersei::tools::Tool>]) -> Vec<String> {
    tools
        .iter()
        .filter(|tool| tool.is_available())
        .map(|tool| tool.name().to_string())
        .collect()
}
