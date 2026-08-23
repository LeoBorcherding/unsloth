use crate::mcp::McpTool;
use crate::session::SessionConfig;
use crate::subagents::{definition::ToolPolicy, runs::SubagentRuns, tools as subagent_tools};
use mimir_agent::{
    SessionMode,
    turn_mode::{ModeSelectionOrigin, SelectedMode, default_selection_for_session_mode},
};

pub(crate) struct MimirToolset {
    pub tools: Vec<Box<dyn mimir_tools::Tool>>,
    pub installed_tool_names: Vec<String>,
}

pub(crate) fn mimir_toolset(
    session: &SessionConfig,
    interactive: bool,
    model_supports_images: bool,
    subagents: Option<SubagentRuns>,
    tool_policy: Option<&ToolPolicy>,
    mcp_tool: Option<McpTool>,
) -> MimirToolset {
    let mut tools = vec![
        Box::new(mimir_tools::file_read::ReadFileTool) as Box<dyn mimir_tools::Tool>,
        Box::new(mimir_tools::file_create::CreateFileTool),
        Box::new(mimir_tools::anchor_edit::EditFileTool),
        Box::new(mimir_tools::glob_tool::GlobTool),
        Box::new(mimir_tools::grep_tool::GrepTool),
        Box::new(mimir_tools::shell::ShellTool),
        Box::new(mimir_tools::web_fetch::WebFetchTool),
        Box::new(mimir_tools::web_search::WebSearchTool::with_provider(
            session.web_search_provider,
        )),
        Box::new(mimir_tools::status_update::StatusUpdateTool),
        Box::new(mimir_tools::goal::SetGoalPlanTool),
        Box::new(mimir_tools::goal::UpdateGoalTool),
        Box::new(mimir_tools::goal::FinishGoalTool::new({
            let runs = subagents.clone();
            move |goal_id| {
                runs.as_ref()
                    .map_or_else(Vec::new, |runs| runs.incomplete_goal_runs(goal_id))
            }
        })),
        Box::new(mimir_tools::submit::SubmitTool),
        Box::new(mimir_tools::intermediate_answer::IntermediateAnswerTool),
    ];
    if model_supports_images {
        tools.push(Box::new(mimir_tools::view_image::ViewImageTool));
    }

    if interactive {
        tools.push(Box::new(mimir_tools::ask_user::AskUserQuestionTool));
    }
    let skill_tool = mimir_tools::skill_tool::SkillTool::new();
    let skill_tool = if session.project_trusted {
        skill_tool.with_project_root(session.cwd.clone())
    } else {
        skill_tool
    };
    tools.push(Box::new(skill_tool));
    if let Some(runs) = subagents {
        tools.extend([
            Box::new(subagent_tools::AgentTool::new(runs.clone())) as Box<dyn mimir_tools::Tool>,
            Box::new(subagent_tools::GetSubagentResultTool::new(runs.clone())),
            Box::new(subagent_tools::SendSubagentMessageTool::new(runs)),
        ]);
    }
    if let Some(tool) = mcp_tool {
        tools.push(Box::new(tool));
    }

    if let Some(policy) = tool_policy {
        tools.retain(|tool| policy.allows(tool.name()));
    }
    let installed_tool_names = installed_tool_names(&tools);
    MimirToolset {
        tools,
        installed_tool_names,
    }
}

pub(crate) fn installed_tool_names(tools: &[Box<dyn mimir_tools::Tool>]) -> Vec<String> {
    tools
        .iter()
        .filter(|tool| tool.is_available())
        .map(|tool| tool.name().to_string())
        .collect()
}

pub(crate) fn model_visible_tool_names(
    mode: SessionMode,
    tools: &[Box<dyn mimir_tools::Tool>],
) -> Vec<String> {
    let selection = default_selection_for_session_mode(mode)
        .resolve(ModeSelectionOrigin::Default)
        .expect("default mode candidates should resolve");
    tools
        .iter()
        .filter(|tool| mimir_tool_visible(selection, tool.as_ref()))
        .map(|tool| tool.name().to_string())
        .collect()
}

pub(crate) fn mimir_tool_visible(selection: SelectedMode, tool: &dyn mimir_tools::Tool) -> bool {
    mimir_agent::turn_mode::tool_policy::model_visible_tool(&selection, tool, false, false)
}
