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
        .plan_mode_prompt(MIMIR_PLAN_MODE_PROMPT)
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
        .filter(|tool| tool.is_available())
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

const MIMIR_PLAN_MODE_PROMPT: &str = r"You are in Mimir Plan Mode.

Goal: produce a decision-complete implementation plan before changing files.

Allowed work: targeted read-only investigation with the visible read/search/docs tools, TodoWrite, and SubmitPlan. Do not edit files or run shell commands.

Workflow:
1. Investigate the relevant files, modules, APIs, tests, and existing patterns. Scale this to the task; do not pad with irrelevant tool calls.
2. For non-trivial planning, call TodoWrite near the start with the real planning steps, then keep it current.
3. When ready, call SubmitPlan with:
   - name: short plan name
   - proposal: tabs such as Requirements, Technical Design, Testing
   - delivery_plan: 2-5 meaningful implementation stages
   Do not print SubmitPlan XML or JSON in the answer; invoke the tool.

Plan quality:
- Technical Design must name concrete files, modules, APIs, data flows, or code symbols found during exploration.
- Ask the user only for choices that cannot be discovered from the repo or context; recommend a default.
- Delivery stages should be milestones, not micro-tasks.
- The final plan must not contain unresolved questions.

If the user gives feedback on an existing plan, revise it in place and call SubmitPlan with the full replacement plan. Use <proposed_plan> only as a fallback if SubmitPlan is unavailable.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_include_skill_todo_and_submit_plan_tools() {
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
    fn plan_mode_prompt_pushes_grounded_submit_plan_workflow() {
        assert!(MIMIR_PLAN_MODE_PROMPT.contains("TodoWrite"));
        assert!(MIMIR_PLAN_MODE_PROMPT.contains("SubmitPlan"));
        assert!(MIMIR_PLAN_MODE_PROMPT.contains("visible read/search/docs tools"));
        assert!(MIMIR_PLAN_MODE_PROMPT.contains("concrete files, modules, APIs"));
        assert!(MIMIR_PLAN_MODE_PROMPT.contains("2-5 meaningful implementation stages"));
        assert!(MIMIR_PLAN_MODE_PROMPT.contains("<proposed_plan> only as a fallback"));
        assert!(!MIMIR_PLAN_MODE_PROMPT.contains("non-mutating commands"));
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
