use cersei::system_prompt::{GitSnapshot, SystemPromptOptions, SystemPromptPrefix};
use cersei::tools::tool_primitives::git;

use crate::session::SessionConfig;

pub(super) async fn build_system_prompt(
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
