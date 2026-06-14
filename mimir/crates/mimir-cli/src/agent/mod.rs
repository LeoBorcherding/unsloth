use crate::llm::connection::Connection;
use crate::observability::AgentTraceRecorder;
use crate::session::SessionConfig;

use cersei::provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei::system_prompt::{GitSnapshot, SystemPromptOptions, SystemPromptPrefix};
use cersei::tools::tool_primitives::git;
use std::sync::Arc;

pub async fn build_agent(
    connection: &Connection,
    session: &SessionConfig,
    codebase_mcp_manager: Option<Arc<cersei::mcp::McpManager>>,
    trace_recorder: Option<AgentTraceRecorder>,
) -> color_eyre::Result<cersei::Agent> {
    let provider = provider_for_session(connection, session)?;
    let model = connection.model();
    let memory = cersei::memory::JsonlMemory::with_cwd(session.dir.clone(), &session.cwd);
    let tool_runtime = cersei::tools::ToolRuntimeState::new();
    tool_runtime.set_codebase_mode(&session.id, session.codebase.enabled);
    let tools = mimir_tools(session);
    let system_prompt = build_system_prompt(model, session, &tools).await;
    let runtime_options = mimir_runtime_options(session);
    let available_tools = available_tool_names(&tools);

    let mut builder = cersei::Agent::builder()
        .provider_boxed(provider)
        .model(model)
        .tools(tools)
        .system_prompt(system_prompt)
        .permission_policy(mimir_permission_policy())
        .working_dir(session.cwd.clone())
        .memory(memory)
        .inherited_tool_runtime(tool_runtime)
        .session_id(session.id.clone());

    builder = runtime_options.apply_to(builder);

    if let Some(manager) = codebase_mcp_manager {
        builder = builder.mcp_manager(manager);
    }

    if let Some(trace) = &trace_recorder {
        let compression_level = "off".to_string();
        trace.record_agent_rebuilt(
            session.codebase.enabled,
            runtime_options.effective_tool_result_budget(),
            &compression_level,
            &available_tools,
        );
    }

    if let Some(trace) = trace_recorder {
        builder = builder.on_event(move |event| trace.record(event));
    }

    Ok(builder.build().await?)
}

fn provider_for_session(
    connection: &Connection,
    session: &SessionConfig,
) -> cersei::types::Result<Box<dyn Provider>> {
    let provider = connection.build_provider()?;
    Ok(match session.model.context_window_tokens {
        Some(context_window) => Box::new(ContextWindowOverrideProvider {
            inner: provider,
            context_window,
        }),
        None => provider,
    })
}

struct ContextWindowOverrideProvider {
    inner: Box<dyn Provider>,
    context_window: u64,
}

#[cersei::prelude::async_trait]
impl Provider for ContextWindowOverrideProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, model: &str) -> ProviderCapabilities {
        self.inner.capabilities(model)
    }

    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> cersei::types::Result<CompletionStream> {
        self.inner.complete(request).await
    }

    async fn list_models(&self) -> cersei::types::Result<Vec<String>> {
        self.inner.list_models().await
    }

    async fn count_tokens(
        &self,
        messages: &[cersei::types::Message],
        model: &str,
    ) -> cersei::types::Result<u64> {
        self.inner.count_tokens(messages, model).await
    }
}

const SDK_DEFAULT_TOOL_RESULT_BUDGET: usize = 50_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MimirRuntimeOptions {
    tool_result_budget: Option<usize>,
}

impl MimirRuntimeOptions {
    fn for_session(_session: &SessionConfig) -> Self {
        Self {
            tool_result_budget: None,
        }
    }

    fn apply_to(self, mut builder: cersei::AgentBuilder) -> cersei::AgentBuilder {
        if let Some(tool_result_budget) = self.tool_result_budget {
            builder = builder.tool_result_budget(tool_result_budget);
        }
        builder
    }

    pub(crate) fn effective_tool_result_budget(self) -> usize {
        self.tool_result_budget
            .unwrap_or(SDK_DEFAULT_TOOL_RESULT_BUDGET)
    }

}

pub(crate) fn mimir_runtime_options(session: &SessionConfig) -> MimirRuntimeOptions {
    MimirRuntimeOptions::for_session(session)
}

fn mimir_tools(session: &SessionConfig) -> Vec<Box<dyn cersei::tools::Tool>> {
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

fn available_tool_names(tools: &[Box<dyn cersei::tools::Tool>]) -> Vec<String> {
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

    let mut extra_dynamic_sections = vec![("environment".into(), environment_section(model))];
    if session.codebase.enabled {
        extra_dynamic_sections.push(("codebase mode".into(), codebase_mode_section()));
    }

    cersei::system_prompt::build_system_prompt(&SystemPromptOptions {
        prefix: Some(SystemPromptPrefix::Interactive),
        working_directory: Some(session.cwd.display().to_string()),
        memory_content,
        has_memory,
        has_auto_compact: true,
        tools_available,
        git_status,
        extra_dynamic_sections,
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

fn codebase_mode_section() -> String {
    concat!(
        "# Codebase Knowledge Graph (codebase-memory-mcp)\n\n",
        "Codebase Mode is enabled. This project uses codebase-memory-mcp to maintain an indexed code graph. ",
        "Always prefer Codebase Mode tools over grep/glob/file-search for code discovery.\n\n",
        "## Priority Order\n",
        "1. `find_code` - find functions, classes, methods, routes, variables, symbols, concepts, and feature flows.\n",
        "2. `trace_symbol` - trace callers, callees, data flow, and cross-service paths after search/open gives an exact qualified name or open handle.\n",
        "3. `open_symbol` - read source for an exact `open:` handle or qualified symbol returned by search/trace.\n",
        "4. `search_text` - search exact strings, error messages, config values, docs, and path-scoped text when symbol search is insufficient.\n\n",
        "## When To Fall Back\n",
        "- Use `search_text` instead of Bash for string literals, error messages, config values, docs, and path-scoped text.\n",
        "- Use `Read` for exact file/module paths, before editing, or when broader exact file context is required.\n",
        "- Grep, Glob, and CodeSearch are unavailable in this mode.\n",
        "- Use Bash only for exact path-scoped inspection, bounded output, or verification commands; unscoped shell discovery is blocked.\n",
        "- In Plan Mode, Bash is available only for read-only file/path inspection commands.\n\n",
        "## Recovery Rules\n",
        "- If `trace_symbol` says a function is not found, run `find_code` with the recovery `name_pattern`, then retry with a returned exact qualified name/open handle.\n",
        "- After broad indexed or text search, open or read a high-confidence anchor before broadening again when practical.\n",
        "- Copy returned `open:` or `read:` hints exactly; do not invent file paths or qualified names.\n\n",
        "## Examples\n",
        "- Find a handler: `find_code(name_pattern=\".*OrderHandler.*\")`\n",
        "- Who calls it: `trace_symbol(function_name=\"OrderHandler\", direction=\"inbound\")`\n",
        "- Read source: `open_symbol(qualified_name=\"pkg.orders.OrderHandler\")`\n",
        "- Search exact text: `search_text(pattern=\"connection refused\", path=\"crates/mimir-cli\")`\n\n",
        "Final answers and plans must be grounded in observed code evidence; cite file paths, symbols, or source excerpts from tool output and mark uncertainty instead of inferring unobserved signatures. ",
        "Answer directly; do not narrate that you are about to use tools or submit a plan."
    )
    .into()
}

const fn mimir_permission_policy() -> cersei::tools::permissions::AllowAll {
    cersei::tools::permissions::AllowAll
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestProvider;

    #[cersei::prelude::async_trait]
    impl Provider for TestProvider {
        #[expect(
            clippy::unnecessary_literal_bound,
            reason = "the provider trait fixes this lifetime in its signature"
        )]
        fn name(&self) -> &str {
            "test"
        }

        fn context_window(&self, _model: &str) -> u64 {
            128_000
        }

        fn capabilities(&self, _model: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(
            &self,
            _request: CompletionRequest,
        ) -> cersei::types::Result<CompletionStream> {
            let (_tx, rx) = tokio::sync::mpsc::channel(1);
            Ok(CompletionStream::new(rx))
        }
    }

    #[test]
    fn context_window_override_provider_returns_configured_window() {
        let provider = ContextWindowOverrideProvider {
            inner: Box::new(TestProvider),
            context_window: 200_000,
        };

        assert_eq!(provider.name(), "test");
        assert_eq!(provider.context_window("any-model"), 200_000);
        assert!(!provider.capabilities("any-model").streaming);
    }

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
    fn normal_mode_keeps_broad_code_discovery_tools() {
        let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
        let tools = mimir_tools(&session);

        assert!(tools.iter().any(|tool| tool.name() == "Grep"));
        assert!(tools.iter().any(|tool| tool.name() == "Glob"));
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::CODE_SEARCH)
        );
    }

    #[test]
    fn codebase_mode_uses_graph_tools_for_discovery() {
        let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
        session.codebase.enabled = true;

        let tools = mimir_tools(&session);

        assert!(
            !tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::GREP)
        );
        assert!(
            !tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::GLOB)
        );
        assert!(
            !tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::CODE_SEARCH)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::CODEBASE_FIND_CODE)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::CODEBASE_SEARCH_TEXT)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::CODEBASE_TRACE_SYMBOL)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::CODEBASE_OPEN_SYMBOL)
        );
        assert_eq!(
            tools
                .iter()
                .filter(|tool| cersei::tools::tool_names::is_codebase_tool(tool.name()))
                .count(),
            4
        );
        assert_eq!(
            tools[0].name(),
            cersei::tools::tool_names::CODEBASE_FIND_CODE
        );
        assert_eq!(
            tools[1].name(),
            cersei::tools::tool_names::CODEBASE_TRACE_SYMBOL
        );
    }

    #[test]
    fn codebase_mode_keeps_exact_file_and_edit_tools() {
        let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
        session.codebase.enabled = true;

        let tools = mimir_tools(&session);

        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::READ)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::EDIT)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::APPLY_PATCH)
        );
        assert!(
            tools
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::BASH)
        );
    }

    #[test]
    fn normal_mode_uses_sdk_runtime_defaults() {
        let session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");

        let options = mimir_runtime_options(&session);

        assert_eq!(options.tool_result_budget, None);
        assert_eq!(options.effective_tool_result_budget(), 50_000);
    }

    #[test]
    fn codebase_mode_uses_sdk_runtime_defaults() {
        let mut session = SessionConfig::with_id(tempfile::tempdir().unwrap().path(), "session-a");
        session.codebase.enabled = true;

        let options = mimir_runtime_options(&session);

        assert_eq!(options.tool_result_budget, None);
        assert_eq!(options.effective_tool_result_budget(), 50_000);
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
        assert!(!prompt.contains("Codebase Mode is enabled"));
    }

    #[tokio::test]
    async fn system_prompt_includes_codebase_guidance_only_when_enabled() {
        let tmp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tmp.path(), "session-a");
        let normal_tools = mimir_tools(&session);

        let normal_prompt = build_system_prompt("llama3.1", &session, &normal_tools).await;

        assert!(!normal_prompt.contains("Codebase Mode is enabled"));

        session.codebase.enabled = true;
        let codebase_tools = mimir_tools(&session);
        let codebase_prompt = build_system_prompt("llama3.1", &session, &codebase_tools).await;

        assert!(codebase_prompt.contains("Codebase Mode is enabled"));
        assert!(codebase_prompt.contains("# Codebase Knowledge Graph (codebase-memory-mcp)"));
        assert!(codebase_prompt.contains("## Priority Order"));
        assert!(codebase_prompt.contains("find_code"));
        assert!(codebase_prompt.contains("trace_symbol"));
        assert!(codebase_prompt.contains("open_symbol"));
        assert!(codebase_prompt.contains("search_text"));
        assert!(codebase_prompt.contains("functions, classes, methods, routes"));
        assert!(codebase_prompt.contains("error messages, config values"));
        assert!(codebase_prompt.contains("do not invent file paths or qualified names"));
        assert!(codebase_prompt.contains("`open:` or `read:`"));
        assert!(codebase_prompt.contains("Grep, Glob, and CodeSearch are unavailable"));
        assert!(codebase_prompt.contains("trace callers, callees"));
        assert!(codebase_prompt.contains("recovery `name_pattern`"));
        assert!(codebase_prompt.contains("observed code evidence"));
        assert!(codebase_prompt.contains("Use Bash only for exact path-scoped inspection"));
        assert!(codebase_prompt.contains("unscoped shell discovery is blocked"));
        assert!(codebase_prompt.contains("Bash is available only for read-only"));
        assert!(codebase_prompt.contains("Use `Read` for exact file/module paths"));
        assert!(codebase_prompt.contains("find_code(name_pattern=\".*OrderHandler.*\")"));
        assert!(
            codebase_prompt
                .contains("trace_symbol(function_name=\"OrderHandler\", direction=\"inbound\")")
        );
        assert!(
            codebase_prompt.contains("open_symbol(qualified_name=\"pkg.orders.OrderHandler\")")
        );
        assert!(!codebase_prompt.contains("Cypher"));
        assert!(!codebase_prompt.contains("architecture overview"));
        assert!(codebase_prompt.contains("Answer directly"));
    }
}
