//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use cersei_tools::ToolContract;
use cersei_types::ToolDefinition;
use serde::{Deserialize, Serialize};

use crate::SessionMode;

/// Mimir tool inventory profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AgentToolProfile {
    #[default]
    Default,
    Graph,
}

impl AgentToolProfile {
    /// Returns whether graph-specific discovery tools are active.
    #[must_use]
    pub const fn is_graph(self) -> bool {
        matches!(self, Self::Graph)
    }
}

/// Pre-computed git repository information for the contract.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitSnapshot {
    pub branch: String,
    pub recent_commits: Vec<String>,
    pub status_lines: Vec<String>,
    pub user: Option<String>,
}

/// A named prompt block rendered into the contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractBlock {
    pub name: String,
    pub content: String,
}

impl ContractBlock {
    /// Creates a non-empty named block.
    #[must_use]
    pub fn new(name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            content: content.into(),
        }
    }
}

/// Request-local runtime guidance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractNudge {
    StaleStatus,
    MissingPlanSubmission,
    RepeatedToolErrors,
    GraphRecovery,
    MaxTokenContinuation,
    PreCompactionStatusRefresh,
    BenchmarkVerification,
    CompletionVerification,
    PlanIntent(String),
    Custom(String),
}

impl ContractNudge {
    /// Renders the nudge as a request-local system block.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::StaleStatus => {
                "Refresh update_status if it is stale, keeping exactly one active item."
                    .to_string()
            }
            Self::MissingPlanSubmission => {
                "Plan Mode requires submit_plan now. Do not answer with a prose-only plan."
                    .to_string()
            }
            Self::RepeatedToolErrors => {
                "Recent tool calls repeated a failing pattern. Use the error evidence to choose a different approach, different arguments, or a different tool."
                    .to_string()
            }
            Self::GraphRecovery => {
                "Graph recovery: use find_code for symbols/concepts, trace_symbol only with exact returned handles, open_symbol for indexed source, and search_text for exact strings/config/docs."
                    .to_string()
            }
            Self::MaxTokenContinuation => "Continue from exactly where you stopped.".to_string(),
            Self::PreCompactionStatusRefresh => {
                "Before context compaction, record any important current state with update_status or concise text."
                    .to_string()
            }
            Self::BenchmarkVerification => {
                "The task instruction mentions a verification command. Run that exact command now and use the result."
                    .to_string()
            }
            Self::CompletionVerification => {
                "Before finishing, verify the solution when feasible and re-check the user request."
                    .to_string()
            }
            Self::PlanIntent(text) | Self::Custom(text) => text.clone(),
        }
    }
}

/// Runtime status exposed to the contract.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusUpdate {
    pub analysis: Option<String>,
    pub items: Vec<StatusItem>,
    pub next_step: Option<String>,
}

/// One status item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusItem {
    pub step: String,
    pub status: StatusItemState,
}

/// Status item state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusItemState {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

/// Options for rendering the complete agent contract.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentContractOptions {
    pub mode: SessionMode,
    pub tool_profile: AgentToolProfile,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub working_directory: Option<String>,
    pub effective_request: Option<String>,
    pub subordinate_guidelines: Vec<ContractBlock>,
    pub dynamic_context: Vec<ContractBlock>,
    pub memory_content: Option<String>,
    pub git_status: Option<GitSnapshot>,
    pub mcp_instructions: Vec<ContractBlock>,
    pub status_update: Option<StatusUpdate>,
    pub nudges: Vec<ContractNudge>,
    pub has_auto_compact: bool,
    pub graph_available: bool,
    pub graph_setup_failure: Option<String>,
    pub available_skills: Vec<SkillSummary>,
}

/// Skill metadata rendered in the skills block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillSummary {
    pub name: String,
    pub description: String,
    pub path: Option<String>,
}

/// Rendered contract and provider tool definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentContract {
    pub system_prompt: String,
    pub tools: Vec<ToolDefinition>,
    pub tool_contracts: Vec<ToolContract>,
}

/// Renders the exact model-facing contract.
#[must_use]
pub fn render_agent_contract(
    opts: &AgentContractOptions,
    tool_contracts: Vec<ToolContract>,
) -> AgentContract {
    let system_prompt = render_system_prompt(opts, &tool_contracts);
    let tools = tool_contracts
        .iter()
        .map(ToolContract::to_definition)
        .collect();
    AgentContract {
        system_prompt,
        tools,
        tool_contracts,
    }
}

fn render_system_prompt(opts: &AgentContractOptions, tools: &[ToolContract]) -> String {
    let mut blocks = Vec::new();
    push_block(&mut blocks, "role", role_block(opts.mode));
    push_block(
        &mut blocks,
        "effective_request",
        effective_request_block(opts.effective_request.as_deref()),
    );
    push_block(&mut blocks, "environment", environment_block(opts));
    push_block(&mut blocks, "mode_contract", mode_contract(opts));
    push_block(&mut blocks, "tool_contract", tool_contract_block(tools));
    if opts.tool_profile.is_graph() || opts.graph_setup_failure.is_some() {
        push_block(&mut blocks, "graph_contract", graph_contract(opts));
    }
    push_block(&mut blocks, "skills", skills_block(opts));
    push_block(&mut blocks, "git_cleanup", git_cleanup_block(opts));
    push_block(&mut blocks, "status_updates", status_updates_block(opts));
    push_block(&mut blocks, "response_format", response_format_block(opts));
    push_block(&mut blocks, "dynamic_context", dynamic_context_block(opts));
    if !opts.nudges.is_empty() {
        push_block(&mut blocks, "request_local_guidance", nudges_block(opts));
    }
    blocks.join("\n\n")
}

fn push_block(blocks: &mut Vec<String>, name: &str, content: String) {
    if content.trim().is_empty() {
        return;
    }
    blocks.push(format!("<{name}>\n{}\n</{name}>", content.trim()));
}

fn role_block(mode: SessionMode) -> String {
    match mode {
        SessionMode::Build => {
            "You are Mimir, an autonomous programmer running in the user's workspace.\n\
             Your job is to solve the programming task end to end while preserving user changes, project conventions, and runtime contracts."
                .to_string()
        }
        SessionMode::Plan => {
            "You are Mimir, an autonomous planning assistant running in the user's workspace.\n\
             Your job is to produce a Plan for the programming task. The Plan consists of multiple proposal tabs and a separate Delivery Steps list."
                .to_string()
        }
    }
}

fn effective_request_block(request: Option<&str>) -> String {
    let mut text = String::from(
        "- Treat the latest user message as the controlling request.\n\
         - Earlier messages are supporting context unless they conflict with the latest request.\n\
         - On conflict, the newest explicit user instruction wins within harness limits.",
    );
    if let Some(request) = request.filter(|request| !request.trim().is_empty()) {
        let _ = write!(text, "\n\nCurrent request:\n{request}");
    }
    text
}

fn environment_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    if let Some(provider) = &opts.provider {
        let _ = writeln!(text, "- Provider: {provider}");
    }
    if let Some(model) = &opts.model {
        let _ = writeln!(text, "- Model: {model}");
    }
    if let Some(cwd) = &opts.working_directory {
        let _ = writeln!(text, "- Working directory: {cwd}");
    }
    let _ = writeln!(text, "- Mode: {:?}", opts.mode);
    let _ = writeln!(text, "- Tool profile: {:?}", opts.tool_profile);
    if opts.has_auto_compact {
        text.push_str("- Context compaction may summarize old tool output; preserve important facts in concise text.\n");
    }
    text
}

fn mode_contract(opts: &AgentContractOptions) -> String {
    match opts.mode {
        SessionMode::Build => BUILD_MODE_CONTRACT.to_string(),
        SessionMode::Plan => {
            let mut text = PLAN_MODE_CONTRACT.to_string();
            if opts.tool_profile.is_graph() {
                text.push_str(
                    "\n- In Plan+Graph mode, use graph-backed investigation for codebase changes before submit_plan unless the user explicitly forbids project inspection.",
                );
            }
            text
        }
    }
}

fn tool_contract_block(tools: &[ToolContract]) -> String {
    let mut text = String::from(
        "- Use the available tools according to their schemas and contracts.\n\
         - Built-in tools use lower_snake_case names only; do not call legacy PascalCase names.\n\
         - Use the narrowest tool that matches the operation.",
    );
    let has_create = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::WRITE);
    let has_edit = tools.iter().any(|tool| {
        tool.name == cersei_tools::tool_names::EDIT
            || tool.name == cersei_tools::tool_names::APPLY_PATCH
    });
    if has_create && has_edit {
        text.push_str(
            "\n- create_file is only for new files; use search_replace or apply_patch for existing files.",
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::BASH)
    {
        text.push_str(
            "\n- bash follows the active mode contract; use dedicated tools for file reads, writes, and code discovery.",
        );
    }
    text.push_str("\n\nVisible tools:");
    for tool in tools {
        let _ = write!(
            text,
            "\n- {} [{:?}/{:?}]: {}",
            tool.name, tool.permission_level, tool.mode_scope, tool.summary
        );
    }
    text
}

fn graph_contract(opts: &AgentContractOptions) -> String {
    if let Some(error) = &opts.graph_setup_failure {
        return format!("Graph setup failed before the turn:\n{error}");
    }
    if !opts.tool_profile.is_graph() {
        return String::new();
    }
    GRAPH_CONTRACT.to_string()
}

fn skills_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "- If a relevant skill is available or requested, call agent_skill_read_doc and read its instructions before applying it.\n\
         - Do not treat skills as executable templates; they are documentation to follow.",
    );
    if !opts.available_skills.is_empty() {
        text.push_str("\n\nAvailable skills:");
        for skill in &opts.available_skills {
            let _ = write!(text, "\n- {}: {}", skill.name, skill.description);
            if let Some(path) = &skill.path {
                let _ = write!(text, " ({path})");
            }
        }
    }
    text
}

fn git_cleanup_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "- Preserve user changes. Never revert edits you did not make unless explicitly asked.\n\
         - Do not run destructive cleanup or reset commands without explicit approval.\n\
         - Do not commit unless the user explicitly asks.",
    );
    if let Some(git) = &opts.git_status {
        let _ = write!(text, "\n\nGit branch: {}", git.branch);
        if let Some(user) = &git.user {
            let _ = write!(text, "\nGit user: {user}");
        }
        if !git.status_lines.is_empty() {
            text.push_str("\nStatus:");
            for line in &git.status_lines {
                let _ = write!(text, "\n- {line}");
            }
        }
        if !git.recent_commits.is_empty() {
            text.push_str("\nRecent commits:");
            for commit in &git.recent_commits {
                let _ = write!(text, "\n- {commit}");
            }
        }
    }
    text
}

fn status_updates_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "- Use update_status for non-trivial multi-step work.\n\
         - Keep updates concise: current analysis, structured items, statuses, and next step.\n\
         - At most one item may be in_progress.",
    );
    if let Some(status) = &opts.status_update {
        if let Some(analysis) = &status.analysis {
            let _ = write!(text, "\n\nCurrent analysis: {analysis}");
        }
        if !status.items.is_empty() {
            text.push_str("\nCurrent items:");
            for item in &status.items {
                let _ = write!(text, "\n- [{:?}] {}", item.status, item.step);
            }
        }
        if let Some(next) = &status.next_step {
            let _ = write!(text, "\nNext step: {next}");
        }
    }
    text
}

fn response_format_block(opts: &AgentContractOptions) -> String {
    match opts.mode {
        SessionMode::Build => {
            "Final responses should be concise. Include what changed and what verification ran. If verification was not run, say so.".to_string()
        }
        SessionMode::Plan => {
            "Do not finish Plan Mode with prose-only plans. Use submit_plan with proposal tabs and delivery_plan.".to_string()
        }
    }
}

fn dynamic_context_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    for block in &opts.subordinate_guidelines {
        push_markdown_block(&mut text, &block.name, &block.content);
    }
    if let Some(memory) = opts
        .memory_content
        .as_deref()
        .filter(|memory| !memory.trim().is_empty())
    {
        push_markdown_block(&mut text, "memory", memory);
    }
    for block in &opts.mcp_instructions {
        push_markdown_block(&mut text, &format!("mcp: {}", block.name), &block.content);
    }
    for block in &opts.dynamic_context {
        push_markdown_block(&mut text, &block.name, &block.content);
    }
    text
}

fn push_markdown_block(target: &mut String, name: &str, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    if !target.is_empty() {
        target.push_str("\n\n");
    }
    let _ = write!(target, "## {name}\n{}", content.trim());
}

fn nudges_block(opts: &AgentContractOptions) -> String {
    opts.nudges
        .iter()
        .map(ContractNudge::render)
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

const BUILD_MODE_CONTRACT: &str = r"- Inspect relevant code before editing.
- Use the narrowest file/tool operation that can complete the task.
- Keep edits scoped to the request and existing project patterns.
- Preserve user changes and avoid unrelated refactors.
- Verify with focused checks when feasible.
- Continue through implementation and verification unless blocked.";

pub const PLAN_MODE_CONTRACT: &str = r"## Objective
- Understand the user's task.
- Thoroughly investigate the project before creating a plan unless the user explicitly forbids it.
- Find and study similar existing implementations and architecture patterns.
- Create a Plan as proposal tabs appropriate for the task, plus separate Delivery Steps via delivery_plan.
- Adjust the Plan according to user feedback.

## Planning only rules
- You MUST NEVER create, edit, or delete project source files in Plan Mode.
- Use bash only for read-only inspection commands. Mutating commands, builds, tests, installs, servers, and execution-style commands are not allowed in Plan Mode.
- Do not finish with a prose-only plan. When ready, call submit_plan.

## Project investigation
- Inspect project structure: module layout, key directories, and organization.
- Inspect relevant existing code: files that the task will modify or extend, and their immediate context.
- Search for similar implementations and study them as references.
- Identify architecture patterns, dependencies, interfaces, and data flow.
- Scale investigation depth: target files for simple tasks; module structure and similar features for medium tasks; overall structure and key architecture decisions for complex tasks.
- Technical Design must reference concrete files, symbols, classes, APIs, and patterns discovered during investigation.

## Proposal requirements
- proposal is a list of tabs; each tab has a short name and Markdown content.
- Prefer compact tabs such as Requirements, Technical Design, and Testing when applicable.
- Requirements should cover goals, scope, user stories, functional requirements, and non-functional requirements when relevant.
- Technical Design should cover current implementation, key decisions, proposed changes, data models/contracts, affected components, file structure, architecture diagrams when useful, and risks when relevant.
- Testing should include only validation scenarios an AI agent can check.
- Prefer concrete file paths and signatures over abstract descriptions.

## Delivery plan requirements
- delivery_plan is required and separate from proposal; do not include a Delivery Steps proposal tab.
- Keep it short: at least 2 stages, aim for 2-5, never exceed 7.
- Each stage is a concrete implementation milestone with a name and description.
- The first line of each stage description must state the concrete outcome.
- Use bullets or numbered lists for stage details; do not write one long paragraph.
- Each stage must name affected files/components/modules and key implementation details.
- Avoid stages like Create new file, Add imports, Update tests, Refactor code, Fix formatting, or Create the complete app.
- Testing belongs inside relevant implementation stages, not as a standalone final stage unless the user explicitly asks.
- The plan must contain no unresolved questions.

## Clarification strategy
- Before asking any question, inspect the project unless forbidden.
- Do not ask about framework, language, or technology choices already determined by the existing code.
- If task and codebase provide enough information, skip questions and submit the plan.
- For large or complex tasks, ask Round 1 questions about vision, requirements, scope, and user stories after initial investigation.
- For new pipelines, new multi-component subsystems, or cross-module architecture changes, ask Round 2 architecture questions after deeper investigation.
- Architecture questions MUST use ask_user with 2-4 concrete options. Each architecture option description must include a compact Mermaid diagram showing that option's structure or flow.
- The first option must be the recommended default. Do not append '(recommended)'.
- Never add Other/Something else/I'll specify myself/You tell options; free-form input is already available.";

const GRAPH_CONTRACT: &str = r"- Graph Mode is active and graph discovery is first-class.
- For codebase discovery, use only graph tools.
- Use find_code first for symbols, concepts, routes, and feature flows.
- Use trace_symbol only with exact handles or qualified names returned by graph tools.
- Use open_symbol for indexed source after graph search or trace returns an exact symbol.
- Use search_text for exact strings, error messages, config values, docs, and path-scoped text.
- Use read_file only for exact paths.
- If graph recovery is needed, run find_code with a narrower query or returned name_pattern, then retry with an exact handle.";

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str) -> ToolContract {
        ToolContract {
            name: name.to_string(),
            summary: format!("{name} summary"),
            usage: format!("{name} usage"),
            schema: serde_json::json!({"type": "object"}),
            permission_level: cersei_tools::PermissionLevel::ReadOnly,
            mode_scope: cersei_tools::ToolUseScope::AllModes,
            examples: Vec::new(),
            recovery: String::new(),
        }
    }

    #[test]
    fn build_contract_uses_named_blocks_and_tool_definitions() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            tool_profile: AgentToolProfile::Default,
            working_directory: Some("/repo".to_string()),
            ..Default::default()
        };
        let contract = render_agent_contract(&opts, vec![tool("read_file")]);

        assert!(contract.system_prompt.contains("<role>"));
        assert!(contract.system_prompt.contains("<mode_contract>"));
        assert!(contract.system_prompt.contains("read_file"));
        assert!(!contract.system_prompt.contains("CORE_CAPABILITIES"));
        assert_eq!(contract.tools[0].name, "read_file");
    }

    #[test]
    fn graph_plan_contract_requires_graph_investigation() {
        let opts = AgentContractOptions {
            mode: SessionMode::Plan,
            tool_profile: AgentToolProfile::Graph,
            graph_available: true,
            ..Default::default()
        };
        let contract = render_agent_contract(&opts, vec![tool("find_code")]);

        assert!(contract.system_prompt.contains("<graph_contract>"));
        assert!(
            contract
                .system_prompt
                .contains("In Plan+Graph mode, use graph-backed investigation")
        );
        assert!(
            contract
                .system_prompt
                .contains("For codebase discovery, use only graph tools")
        );
        assert!(!contract.system_prompt.contains("fallback tools are hidden"));
        assert!(
            contract
                .system_prompt
                .contains("bash only for read-only inspection")
        );
    }
}
