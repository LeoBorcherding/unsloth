use crate::llm::openai_compatible;
use crate::session::SessionConfig;

use cersei::system_prompt::{GitSnapshot, SystemPromptOptions, SystemPromptPrefix};
use cersei::tools::tool_primitives::git;

pub async fn build_agent(
    credentials: &openai_compatible::Credentials,
    model: &str,
    session: &SessionConfig,
) -> color_eyre::Result<cersei::Agent> {
    let provider = cersei::OpenAi::builder()
        .openai_compatible_base_url(&credentials.base_url)?
        .api_key(credentials.api_key.clone())
        .model(model)
        .build()?;
    let memory = cersei::memory::JsonlMemory::with_cwd(session.dir.clone(), &session.cwd);
    let tools = mimir_tools(session);
    let system_prompt = build_system_prompt(model, session, &tools).await;

    Ok(cersei::Agent::builder()
        .provider(provider)
        .tools(tools)
        .system_prompt(system_prompt)
        .permission_policy(mimir_permission_policy())
        .working_dir(session.cwd.clone())
        .memory(memory)
        .session_id(session.id.clone())
        .build()
        .await?)
}

fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei::tools::Tool>> {
    let mut tools = cersei::tools::coding();
    tools.push(Box::new(cersei::tools::todo_write::TodoWriteTool));
    tools.push(Box::new(cersei::tools::submit_plan::SubmitPlanTool));
    tools.push(Box::new(
        cersei::tools::skill_tool::SkillTool::new().with_project_root(session.cwd.clone()),
    ));
    tools
}

async fn build_system_prompt(
    model: &str,
    session: &SessionConfig,
    tools: &[Box<dyn cersei::tools::Tool>],
) -> String {
    let memory = cersei::memory::MemoryStack::new(&session.cwd);
    let memory_content = memory.build_context();
    let tools_available = tools
        .iter()
        .filter(|tool| {
            tool.is_available() && tool.use_scope() == cersei::tools::ToolUseScope::AllModes
        })
        .map(|tool| tool.name().to_string())
        .collect::<Vec<_>>();
    let git_status = git_snapshot(&session.cwd).await;
    let has_memory = !memory_content.trim().is_empty();

    cersei::system_prompt::build_system_prompt(&SystemPromptOptions {
        prefix: Some(SystemPromptPrefix::Interactive),
        working_directory: Some(session.cwd.display().to_string()),
        memory_content,
        has_memory,
        has_auto_compact: true,
        tools_available,
        git_status,
        extra_dynamic_sections: vec![("environment".into(), environment_section(model))],
        ..Default::default()
    })
}

async fn git_snapshot(cwd: &std::path::Path) -> Option<GitSnapshot> {
    if !git::is_repo(cwd).await {
        return None;
    }

    let status = git::status(cwd).await.ok()?;
    let recent_commits = git::log(cwd, 5)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|entry| format!("{} {}", entry.hash, entry.message))
        .collect();
    let status_lines = status
        .files
        .into_iter()
        .map(|file| format!("{} {}", file.status, file.path))
        .collect();

    Some(GitSnapshot {
        branch: status.branch.unwrap_or_else(|| "detached".into()),
        recent_commits,
        status_lines,
        user: None,
    })
}

fn environment_section(model: &str) -> String {
    format!(
        "Model: {model}\nPlatform: {} {}\nShell: {}\nDate: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::env::var("SHELL").unwrap_or_else(|_| "unknown".into()),
        chrono::Local::now().format("%Y-%m-%d %H:%M %Z"),
    )
}

const fn mimir_permission_policy() -> cersei::tools::permissions::AllowAll {
    cersei::tools::permissions::AllowAll
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_include_skill_todo_submit_plan_without_plan_delegate() {
        let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
        let tools = mimir_tools(&session);

        assert!(tools.iter().any(|tool| tool.name() == "Skill"));
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::TODO_WRITE)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::SUBMIT_PLAN)
        );
        assert!(
            !tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::ENTER_PLAN_MODE)
        );
        assert!(
            !tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::EXIT_PLAN_MODE)
        );
    }

    #[test]
    fn plan_delegate_is_not_in_mimir_toolset() {
        let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
        let tools = mimir_tools(&session);
        let visible = tools
            .iter()
            .filter(|tool| {
                tool.is_available() && tool.use_scope() == cersei::tools::ToolUseScope::AllModes
            })
            .map(|tool| tool.name())
            .collect::<Vec<_>>();

        assert!(!visible.contains(&"PlanDelegate"));
        assert!(!tools.iter().any(|tool| tool.name() == "PlanDelegate"));
    }

    #[tokio::test]
    async fn system_prompt_uses_mimir_context() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("AGENTS.md"), "Use focused tests.").unwrap();
        let session = SessionConfig::with_id(tmp.path(), "session-a");
        let tools = mimir_tools(&session);

        let prompt = build_system_prompt("llama3.1", &session, &tools).await;

        assert!(prompt.contains("Mimir"));
        assert!(prompt.contains("Use focused tests."));
        assert!(prompt.contains("/<skill-name>"));
        assert!(!prompt.contains("GUIDES.md"));
        assert!(!prompt.contains(".other"));
    }
}
