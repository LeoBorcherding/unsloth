use crate::mcp::McpTool;
use crate::session::SessionConfig;
use crate::subagents::{definition::ToolPolicy, runs::SubagentRuns, tools as subagent_tools};
use mimir_agent::{
    SessionMode,
    turn_mode::{ModeSelectionOrigin, SelectedMode, default_selection_for_session_mode},
};

pub(crate) struct SessionToolCatalog {
    pub(crate) catalog: mimir_tools::ToolCatalog,
    pub(crate) web_search: mimir_tools::ToolContribution,
}

pub(crate) fn session_tool_catalog(
    session: &SessionConfig,
    subagents: SubagentRuns,
    mcp: crate::mcp::McpRuntime,
) -> SessionToolCatalog {
    let catalog = mimir_tools::ToolCatalog::new();
    let native = mimir_tools::ToolOwner::new("mimir.native");
    let add_native = |tool: std::sync::Arc<dyn mimir_tools::Tool>| {
        catalog
            .add(native.clone(), tool)
            .expect("native tool names are unique and have valid contracts");
    };

    add_native(std::sync::Arc::new(mimir_tools::file_read::ReadFileTool));
    add_native(std::sync::Arc::new(
        mimir_tools::file_create::CreateFileTool,
    ));
    add_native(std::sync::Arc::new(mimir_tools::anchor_edit::EditFileTool));
    add_native(std::sync::Arc::new(mimir_tools::glob_tool::GlobTool));
    add_native(std::sync::Arc::new(mimir_tools::grep_tool::GrepTool));
    add_native(std::sync::Arc::new(mimir_tools::shell::ShellTool));
    add_native(std::sync::Arc::new(mimir_tools::web_fetch::WebFetchTool));
    let web_search = catalog
        .add(
            native.clone(),
            std::sync::Arc::new(mimir_tools::web_search::WebSearchTool::with_provider(
                session.web_search_provider,
            )),
        )
        .expect("the native web-search contribution has a valid unique contract");
    add_native(std::sync::Arc::new(
        mimir_tools::status_update::StatusUpdateTool,
    ));
    add_native(std::sync::Arc::new(mimir_tools::goal::UpdateGoalTool));
    add_native(std::sync::Arc::new(mimir_tools::goal::FinishGoalTool::new(
        {
            let runs = subagents.clone();
            move |goal_id| runs.incomplete_goal_runs(goal_id)
        },
    )));
    add_native(std::sync::Arc::new(mimir_tools::submit::SubmitTool));
    add_native(std::sync::Arc::new(
        mimir_tools::intermediate_answer::IntermediateAnswerTool,
    ));
    add_native(std::sync::Arc::new(mimir_tools::view_image::ViewImageTool));
    add_native(std::sync::Arc::new(
        mimir_tools::ask_user::AskUserQuestionTool,
    ));
    add_native(std::sync::Arc::new(
        mimir_tools::skill_tool::SkillTool::new(),
    ));
    add_native(std::sync::Arc::new(subagent_tools::AgentTool::new(
        subagents.clone(),
    )));
    add_native(std::sync::Arc::new(
        subagent_tools::GetSubagentResultTool::new(subagents.clone()),
    ));
    add_native(std::sync::Arc::new(
        subagent_tools::SendSubagentMessageTool::new(subagents),
    ));
    add_native(std::sync::Arc::new(
        mimir_tools::subagent_report::ReportSubagentResultTool::new(),
    ));
    catalog
        .add(
            mimir_tools::ToolOwner::new("mimir.mcp"),
            std::sync::Arc::new(McpTool::new(mcp)),
        )
        .expect("the MCP contribution has a valid unique contract");
    SessionToolCatalog {
        catalog,
        web_search,
    }
}

#[expect(
    clippy::fn_params_excessive_bools,
    reason = "these flags represent independent capabilities or concurrent state, not mutually exclusive alternatives"
)]
pub(crate) fn tool_view_for_agent(
    catalog: &mimir_tools::ToolCatalog,
    interactive: bool,
    model_supports_images: bool,
    has_subagents: bool,
    tool_policy: Option<&ToolPolicy>,
    report_enabled: bool,
    mcp_enabled: bool,
) -> mimir_tools::ToolCatalogView {
    let policy = tool_policy.cloned();
    catalog
        .view()
        .filtered(mimir_tools::ToolFilter::new(move |descriptor| {
            let name = descriptor.name();
            (interactive || name != mimir_tools::tool_names::ASK_USER)
                && (model_supports_images || name != mimir_tools::tool_names::VIEW_IMAGE)
                && (report_enabled || name != mimir_tools::tool_names::REPORT_SUBAGENT_RESULT)
                && (mcp_enabled || name != crate::mcp::TOOL_NAME)
                && (has_subagents
                    || !matches!(
                        name,
                        crate::subagents::definition::AGENT_TOOL_NAME
                            | crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME
                            | crate::subagents::definition::SEND_SUBAGENT_MESSAGE_TOOL_NAME
                    ))
                && ((report_enabled && name == mimir_tools::tool_names::REPORT_SUBAGENT_RESULT)
                    || policy.as_ref().is_none_or(|policy| policy.allows(name)))
        }))
}

pub(crate) fn catalog_installed_tool_names(tools: &mimir_tools::ToolCatalogView) -> Vec<String> {
    tools.snapshot().names()
}

pub(crate) fn catalog_model_visible_tool_names(
    mode: SessionMode,
    tools: &mimir_tools::ToolCatalogView,
) -> Vec<String> {
    let selection = default_selection_for_session_mode(mode)
        .resolve(ModeSelectionOrigin::Default)
        .expect("default mode candidates should resolve");
    tools
        .snapshot_where(|tool| mimir_tool_visible(selection, tool))
        .names()
}

pub(crate) fn mimir_tool_visible(selection: SelectedMode, tool: &dyn mimir_tools::Tool) -> bool {
    mimir_agent::turn_mode::tool_policy::model_visible_tool(&selection, tool, false, false)
}
