use crate::session::{SessionConfig, ToolProfile};

pub(super) struct MimirToolset {
    pub profile: ToolProfile,
    pub tools: Vec<Box<dyn cersei::tools::Tool>>,
    pub active_names: Vec<String>,
}

pub(super) fn mimir_toolset(session: &SessionConfig) -> MimirToolset {
    let profile = session.tool_profile;
    let mut tools = match profile {
        ToolProfile::Default => cersei::tools::coding(),
        ToolProfile::Graph => cersei::tools::graph_coding(),
    };
    tools.push(Box::new(cersei::tools::todo_write::TodoWriteTool));
    tools.push(Box::new(cersei::tools::submit_plan::SubmitPlanTool));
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

pub(super) fn available_tool_names(tools: &[Box<dyn cersei::tools::Tool>]) -> Vec<String> {
    tools
        .iter()
        .filter(|tool| tool.is_available())
        .map(|tool| tool.name().to_string())
        .collect()
}
