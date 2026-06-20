use cersei::SessionMode;

use crate::session::{SessionConfig, ToolProfile};

pub(crate) struct MimirToolset {
    pub profile: ToolProfile,
    pub tools: Vec<Box<dyn cersei::tools::Tool>>,
    pub active_names: Vec<String>,
}

pub(crate) fn mimir_toolset(
    session: &SessionConfig,
    mode: SessionMode,
    interactive: bool,
) -> MimirToolset {
    let profile = session.tool_profile;
    let mut tools = match (profile, mode) {
        (ToolProfile::Default, _) => cersei::tools::coding(),
        (ToolProfile::Graph, SessionMode::Plan) => cersei::tools::graph_plan_coding(),
        (ToolProfile::Graph, _) => cersei::tools::graph_coding(),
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

pub(crate) fn model_visible_tool_names(
    mode: SessionMode,
    tools: &[Box<dyn cersei::tools::Tool>],
) -> Vec<String> {
    let contract = cersei::plan_mode::PlanModeContract::new();
    tools
        .iter()
        .filter(|tool| contract.tool_visible(mode, tool.as_ref()))
        .map(|tool| tool.name().to_string())
        .collect()
}
