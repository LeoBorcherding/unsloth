use crate::{
    Tool, anchor_edit, ask_user, bash, code_search, config_tool, cron, file_read, file_write,
    glob_tool, grep_tool, intermediate_answer, notebook_edit, powershell, remote_trigger,
    replace_symbol, send_message, sleep, status_update, submit_plan, synthetic_output, tasks,
    web_fetch, web_search, worktree,
};

// ─── Built-in tool sets ──────────────────────────────────────────────────────

/// All built-in tools.
#[must_use]
pub fn all() -> Vec<Box<dyn Tool>> {
    let mut tools: Vec<Box<dyn Tool>> = Vec::new();
    tools.extend(filesystem());
    tools.extend(shell());
    tools.extend(web());
    tools.extend(planning());
    tools.extend(scheduling());
    tools.extend(orchestration());
    tools.push(Box::new(ask_user::AskUserQuestionTool));
    tools.push(Box::new(synthetic_output::SyntheticOutputTool));
    tools.push(Box::new(config_tool::ConfigTool));
    tools
}

/// Default coding-oriented tools (filesystem + shell + web).
#[must_use]
pub fn coding() -> Vec<Box<dyn Tool>> {
    let mut tools: Vec<Box<dyn Tool>> = Vec::new();
    tools.extend(filesystem());
    tools.extend(shell());
    tools.extend(web());
    tools
        .into_iter()
        .filter(|tool| tool.use_scope().visible_in_default_mode())
        .collect()
}

/// File system tools: `read_file`, `write_to_file`, `edit_file`,
/// `replace_symbol`, `search_paths_by_glob`, `search_contents_by_grep`,
/// `search_code`, `edit_notebook`.
#[must_use]
pub fn filesystem() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(file_read::ReadFileTool),
        Box::new(file_write::FileWriteTool),
        Box::new(anchor_edit::EditFileTool),
        Box::new(replace_symbol::ReplaceSymbolTool),
        Box::new(glob_tool::GlobTool),
        Box::new(grep_tool::GrepTool),
        Box::new(code_search::CodeSearchTool::new()),
        Box::new(notebook_edit::NotebookEditTool),
    ]
}

/// Shell tools: `bash`, and Windows-only `powershell`.
#[must_use]
pub fn shell() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(bash::BashTool),
        Box::new(powershell::PowerShellTool),
    ]
}

/// Web tools: `fetch_url`, `web_search`.
#[must_use]
pub fn web() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(web_fetch::WebFetchTool),
        Box::new(web_search::WebSearchTool),
    ]
}

/// Planning tools: `update_status`, `submit_plan`, `intermediate_answer`.
#[must_use]
pub fn planning() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(status_update::StatusUpdateTool),
        Box::new(submit_plan::SubmitPlanTool),
        Box::new(intermediate_answer::IntermediateAnswerTool),
    ]
}

/// Scheduling tools: cron create/list/delete, `Sleep`, `RemoteTrigger`.
#[must_use]
pub fn scheduling() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(cron::CronCreateTool),
        Box::new(cron::CronListTool),
        Box::new(cron::CronDeleteTool),
        Box::new(sleep::SleepTool),
        Box::new(remote_trigger::RemoteTriggerTool),
    ]
}

/// Orchestration tools: `send_message`, task tools, worktree tools.
#[must_use]
pub fn orchestration() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(send_message::SendMessageTool),
        Box::new(tasks::TaskCreateTool),
        Box::new(tasks::TaskGetTool),
        Box::new(tasks::TaskUpdateTool),
        Box::new(tasks::TaskListTool),
        Box::new(tasks::TaskStopTool),
        Box::new(tasks::TaskOutputTool),
        Box::new(worktree::EnterWorktreeTool),
        Box::new(worktree::ExitWorktreeTool),
    ]
}

/// No tools (for pure chat agents).
#[must_use]
pub fn none() -> Vec<Box<dyn Tool>> {
    vec![]
}
