//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use cersei_tools::ToolContract;
use cersei_types::ToolDefinition;
use serde::{Deserialize, Serialize};

use crate::SessionMode;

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
    MaxTokenContinuation,
    PreCompactionStatusRefresh,
    BenchmarkVerification,
    CompletionVerification,
    InvestigationProgressBuild,
    InvestigationProgressPlan,
    PlanIntent(String),
    Custom(String),
}

impl ContractNudge {
    /// Stable name for traces and metrics; avoids recording full custom text.
    #[must_use]
    pub fn trace_name(&self) -> &'static str {
        match self {
            Self::StaleStatus => "stale_status",
            Self::MissingPlanSubmission => "missing_plan_submission",
            Self::RepeatedToolErrors => "repeated_tool_errors",
            Self::MaxTokenContinuation => "max_token_continuation",
            Self::PreCompactionStatusRefresh => "pre_compaction_status_refresh",
            Self::BenchmarkVerification => "benchmark_verification",
            Self::CompletionVerification => "completion_verification",
            Self::InvestigationProgressBuild => "investigation_progress_build",
            Self::InvestigationProgressPlan => "investigation_progress_plan",
            Self::PlanIntent(_) => "plan_intent",
            Self::Custom(_) => "custom",
        }
    }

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
            Self::InvestigationProgressBuild => {
                "The last five successful tool calls were investigation-only. Consolidate findings now and either proceed to edit/answer, or record update_status before one more targeted open/search."
                    .to_string()
            }
            Self::InvestigationProgressPlan => {
                "The last five successful tool calls were investigation-only. Consolidate findings now and call submit_plan if enough context exists; otherwise run one targeted remaining open/search."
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
    push_markdown_section(&mut blocks, "Role", &role_block(opts.mode));
    push_xml_block(
        &mut blocks,
        "effective_request",
        &effective_request_block(opts.effective_request.as_deref()),
    );
    push_markdown_section(&mut blocks, "Environment", &environment_block(opts));
    push_markdown_section(&mut blocks, "Mode Contract", &mode_contract(opts));
    push_markdown_section(&mut blocks, "Tool Docs", &tool_contract_block(tools));
    push_markdown_section(&mut blocks, "Skills", &skills_block(opts));
    push_markdown_section(&mut blocks, "Git Cleanup", &git_cleanup_block(opts));
    push_markdown_section(&mut blocks, "Status Updates", &status_updates_block());
    push_xml_block(&mut blocks, "current_status", &current_status_block(opts));
    push_markdown_section(&mut blocks, "Response Format", &response_format_block(opts));
    push_xml_block(&mut blocks, "dynamic_context", &dynamic_context_block(opts));
    if !opts.nudges.is_empty() {
        push_xml_block(&mut blocks, "request_local_guidance", &nudges_block(opts));
    }
    blocks.join("\n\n")
}

fn push_xml_block(blocks: &mut Vec<String>, name: &str, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    blocks.push(format!("<{name}>\n{}\n</{name}>", content.trim()));
}

fn push_markdown_section(blocks: &mut Vec<String>, name: &str, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    blocks.push(format!("## {name}\n{}", content.trim()));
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
    if opts.has_auto_compact {
        text.push_str("- Context compaction may summarize old tool output; preserve important facts in concise text.\n");
    }
    text
}

fn mode_contract(opts: &AgentContractOptions) -> String {
    match opts.mode {
        SessionMode::Build => BUILD_MODE_CONTRACT.to_string(),
        SessionMode::Plan => PLAN_MODE_CONTRACT.to_string(),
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
        tool.name == cersei_tools::tool_names::EDIT_FILE
            || tool.name == cersei_tools::tool_names::REPLACE_SYMBOL
    });
    if has_create && has_edit {
        text.push_str(
            "\n- create_file is only for new files; use edit_file for anchored edits or replace_symbol for whole-symbol replacements in existing files.",
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::BASH)
    {
        text.push_str(
            "\n- bash follows the active mode contract; use dedicated tools for file viewing, writes, and code discovery.",
        );
    }
    text.push_str("\n\nAvailable tool contracts:");
    for tool in tools {
        text.push_str("\n\n");
        text.push_str(&tool.render_documentation());
    }
    text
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

fn status_updates_block() -> String {
    String::from(
        "- Use update_status for non-trivial multi-step work.\n\
         - Keep updates concise: critical findings, decisions, blockers, verified outcomes, structured items, and next step.\n\
         - Do not use update_status as a transcript of obvious actions.\n\
         - At most one item may be in_progress.",
    )
}

fn current_status_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    if let Some(status) = &opts.status_update {
        if let Some(analysis) = &status.analysis {
            let _ = write!(text, "Current analysis: {analysis}");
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

const BUILD_MODE_CONTRACT: &str = r"## Interaction Router
- [CHAT] Answer directly without project inspection when the user is asking a general question, social question, or clarification that does not depend on local files.
- [ANALYZE] Use read-only context and no edits when the user asks for explanation, diagnosis, review, or investigation without asking for implementation.
- [CODE] Default for implementation requests: inspect relevant code, edit, and verify.
- [RUN_VERIFY] Run the requested checks and report results when the user asks only to test, lint, build, benchmark, or verify.

## Build Rules
- Inspect relevant code before editing.
- For explanation or analysis requests, gather targeted read-only context and answer without modifying files.
- Avoid heavy full-repo scans when a symbol, path, endpoint, or focused text search can answer the question.
- Use the narrowest file/tool operation that can complete the task.
- Keep edits scoped to the request and existing project patterns.
- Preserve user changes and avoid unrelated refactors.
- Verify with focused checks when feasible.
- Continue through implementation and verification unless blocked.";

pub const PLAN_MODE_CONTRACT: &str = r"## Objective
- Understand the user's task.
- Thoroughly investigate the project before creating a plan unless the user explicitly forbids it.
- Find and study similar existing implementations and architecture patterns.
- Create a Plan as proposal tabs appropriate for the task, plus separate delivery_plan stages.
- Adjust the Plan according to user feedback.

## Planning only rules
- You MUST NEVER create, edit, or delete project source files in Plan Mode.
- Use only visible read-only investigation tools and the dedicated planning tools.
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
- If investigation shows requested functionality already exists, say so explicitly and make delivery_plan cover only the real remaining delta such as gaps, tests, docs, hardening, or no-op validation. Do not propose adding files, constants, functions, routes, or dependencies that opened source already proved exist.
- Requirements should cover goals, scope, user stories, functional requirements, and non-functional requirements when relevant.
- Technical Design should cover current implementation, key decisions, proposed changes, data models/contracts, affected components, file structure, architecture diagrams when useful, and risks when relevant.
- Testing should include only validation scenarios an AI agent can check.
- Prefer concrete file paths and signatures over abstract descriptions.

## Delivery plan requirements
- delivery_plan is required and separate from proposal; do not include a Delivery Plan or Delivery Steps proposal tab.
- Each delivery stage must describe a change relative to the verified current state. Never include a stage to implement code that the Technical Design says already exists.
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
    fn build_contract_uses_markdown_sections_and_tool_definitions() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            working_directory: Some("/repo".to_string()),
            ..Default::default()
        };
        let contract = render_agent_contract(&opts, vec![tool("open")]);

        assert!(contract.system_prompt.contains("## Role"));
        assert!(contract.system_prompt.contains("## Mode Contract"));
        assert!(!contract.system_prompt.contains("<role>"));
        assert!(!contract.system_prompt.contains("<mode_contract>"));
        assert!(!contract.system_prompt.contains("<tool_contract>"));
        assert!(
            contract
                .system_prompt
                .contains("gather targeted read-only context")
        );
        assert!(contract.system_prompt.contains("[CHAT]"));
        assert!(contract.system_prompt.contains("[ANALYZE]"));
        assert!(contract.system_prompt.contains("[CODE]"));
        assert!(contract.system_prompt.contains("[RUN_VERIFY]"));
        assert!(
            contract
                .system_prompt
                .contains("Avoid heavy full-repo scans")
        );
        assert!(contract.system_prompt.contains("### open"));
        assert!(contract.system_prompt.contains("Signature: `open("));
        assert!(!contract.system_prompt.contains("Visible tools:"));
        assert!(!contract.system_prompt.contains("CORE_CAPABILITIES"));
        assert_eq!(contract.tools[0].name, "open");
        assert!(contract.tools[0].description.contains("open summary"));
        assert!(!contract.tools[0].description.contains("Signature: `open("));
    }
}
