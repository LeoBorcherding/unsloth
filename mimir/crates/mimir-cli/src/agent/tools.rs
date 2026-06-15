use crate::session::SessionConfig;

pub(super) fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei::tools::Tool>> {
    let mut tools = if session.codebase.enabled {
        codebase_mode_tools()
    } else {
        cersei::tools::coding()
    };
    tools.push(Box::new(cersei::tools::todo_write::TodoWriteTool));
    tools.push(Box::new(cersei::tools::submit_plan::SubmitPlanTool));
    tools.push(Box::new(
        cersei::tools::skill_tool::SkillTool::new().with_project_root(session.cwd.clone()),
    ));
    tools
}

pub(super) fn available_tool_names(tools: &[Box<dyn cersei::tools::Tool>]) -> Vec<String> {
    tools
        .iter()
        .filter(|tool| tool.is_available())
        .map(|tool| tool.name().to_string())
        .collect()
}

fn codebase_mode_tools() -> Vec<Box<dyn cersei::tools::Tool>> {
    let mut tools = cersei::tools::codebase_memory::tools();
    tools.extend(
        cersei::tools::filesystem()
            .into_iter()
            .filter(|tool| !cersei::tools::tool_names::is_broad_code_discovery_tool(tool.name())),
    );
    tools.extend(cersei::tools::shell());
    tools.extend(cersei::tools::web());
    tools
}
