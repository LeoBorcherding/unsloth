//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use cersei_tools::ToolContract;
use cersei_types::ToolDefinition;
use serde::{Deserialize, Serialize};

use crate::{
    SessionMode,
    plan_worker::PlanPromptContext,
    turn_mode::{BuildSubmode, TurnMode, prompts as turn_mode_prompts},
};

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
    PlanPartialRefresh,
    PlanFullRefresh,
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
            Self::PlanPartialRefresh => "plan_partial_refresh",
            Self::PlanFullRefresh => "plan_full_refresh",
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
                "Plan Mode requires a tool result now: call submit_plan for plan content, or intermediate_answer for a side question that does not require plan changes. Do not answer with prose only."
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
            Self::PlanPartialRefresh => {
                "Refresh the plan before the next response. Briefly consolidate the latest findings and update the affected proposal sections or current delivery stage. If enough context exists, finalize with submit_plan."
                    .to_string()
            }
            Self::PlanFullRefresh => {
                "Fully consolidate the plan before the next response. Incorporate all discovered evidence and user feedback, update the saved plan file if one exists, and finalize with submit_plan. Do not continue exploratory work unless a concrete blocker remains."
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
    pub turn_mode: Option<TurnMode>,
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
    pub plan_context: PlanPromptContext,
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
    let turn_mode = selected_turn_mode(opts);
    push_markdown_section(&mut blocks, "Role", &role_block(turn_mode));
    push_xml_block(
        &mut blocks,
        "effective_request",
        &effective_request_block(opts.effective_request.as_deref()),
    );
    push_markdown_section(&mut blocks, "Environment", &environment_block(opts));
    push_markdown_section(
        &mut blocks,
        "Mode Contract",
        &mode_contract(opts, turn_mode),
    );
    if !tools.is_empty() {
        push_markdown_section(&mut blocks, "Tool Docs", &tool_contract_block(tools));
    }
    if tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::SKILL)
    {
        push_markdown_section(&mut blocks, "Skills", &skills_block(opts));
    }
    push_markdown_section(&mut blocks, "Git Cleanup", &git_cleanup_block(opts));
    if turn_mode.allows_status_updates() {
        push_markdown_section(&mut blocks, "Status Updates", &status_updates_block());
        push_xml_block(&mut blocks, "current_status", &current_status_block(opts));
    }
    push_markdown_section(
        &mut blocks,
        "Response Format",
        &response_format_block(opts, turn_mode),
    );
    push_xml_block(&mut blocks, "dynamic_context", &dynamic_context_block(opts));
    if !opts.nudges.is_empty() {
        push_xml_block(&mut blocks, "request_local_guidance", &nudges_block(opts));
    }
    blocks.join("\n\n")
}

fn selected_turn_mode(opts: &AgentContractOptions) -> TurnMode {
    opts.turn_mode.unwrap_or(match opts.mode {
        SessionMode::Build => TurnMode::Build(BuildSubmode::Code),
        SessionMode::Plan => TurnMode::Plan,
    })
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

fn role_block(mode: TurnMode) -> String {
    match mode {
        TurnMode::Build(_) => {
            "You are Mimir, an autonomous programmer running in the user's workspace.\n\
             Your job is to solve the programming task end to end while preserving user changes, project conventions, and runtime contracts."
                .to_string()
        }
        TurnMode::Plan => {
            "You are Mimir, an autonomous planning assistant running in the user's workspace.\n\
             Your job is to produce a Plan for the programming task. The Plan consists of multiple proposal tabs and a separate Delivery Steps list."
                .to_string()
        }
    }
}

fn effective_request_block(request: Option<&str>) -> String {
    let mut text = String::from(
        "Latest-first rules:\n\
         1. Ordering: process user updates from newest to oldest.\n\
         2. Priority: on any conflict, the newest explicit user instruction wins within harness limits.\n\
         3. Context folding: use older messages only to clarify the latest request when they do not contradict it; otherwise ignore them.\n\n\
         Your obligations:\n\
         - Base analysis, plans, tool calls, and outputs on the effective request.\n\
         - Ensure final answers address the effective request, not only the initial message.",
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
    let _ = writeln!(
        text,
        "- Selected request mode: {}",
        selected_turn_mode(opts).as_str()
    );
    if opts.has_auto_compact {
        text.push_str("- Context compaction may summarize old tool output; preserve important facts in concise text.\n");
    }
    text
}

fn mode_contract(opts: &AgentContractOptions, turn_mode: TurnMode) -> String {
    match turn_mode {
        TurnMode::Build(submode) => turn_mode_prompts::build_mode_contract(submode).to_string(),
        TurnMode::Plan => crate::plan_worker::PlanWorker::system_instructions(&opts.plan_context),
    }
}

fn tool_contract_block(tools: &[ToolContract]) -> String {
    let mut text = String::from(
        "- Use the available tools according to their schemas and contracts.\n\
         - Built-in tools use lower_snake_case names only; do not call legacy PascalCase names.\n\
         - Use specialized tools instead of general ones whenever possible.\n\
         - Use the narrowest tool that matches the operation.\n\
         - Do not create new files outside the project directory unless the user request explicitly requires it.",
    );
    let has_write = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::WRITE);
    let has_edit = tools.iter().any(|tool| {
        tool.name == cersei_tools::tool_names::EDIT_FILE
            || tool.name == cersei_tools::tool_names::REPLACE_SYMBOL
    });
    if has_write && has_edit {
        text.push_str(
            "\n- Use write_to_file for full-file creation or overwrite, edit_file for anchored targeted edits, and replace_symbol for whole-symbol replacements.",
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::BASH)
    {
        text.push_str(
            "\n- bash follows the active mode contract; use dedicated tools for file viewing, writes, and code discovery.\n- Do not combine special tool work or MCP operations inside terminal commands.",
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
        "- If a skill is already provided in <skill> context, follow it directly; do not call agent_skill_read_doc for that selected skill.\n\
         - For other relevant or requested skills, call agent_skill_read_doc and read its instructions before applying it.\n\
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
         - Never delete files not created directly by you or your scripts unless explicitly requested by the user or required for task execution.\n\
         - Never run broad cleanup commands. Always target specific files/directories you know you created.\n\
         - Never use git commands such as checkout, restore, revert, reset, stash, or clean to undo, discard, or roll back changes unless you made those changes in the current session and need to roll them back, or the task explicitly requires it.\n\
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

fn response_format_block(_opts: &AgentContractOptions, turn_mode: TurnMode) -> String {
    match turn_mode {
        TurnMode::Build(submode) => turn_mode_prompts::build_response_format(submode).to_string(),
        TurnMode::Plan => {
            "Do not finish Plan Mode with prose-only plans. Use submit_plan with proposal tabs and delivery_plan, or intermediate_answer for side questions that do not require plan changes.".to_string()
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
            turn_mode: Some(TurnMode::Build(BuildSubmode::Code)),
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
                .contains("Review the project codebase")
        );
        assert!(contract.system_prompt.contains("Define Test Strategy"));
        assert!(contract.system_prompt.contains("[CODE]"));
        assert!(
            contract
                .system_prompt
                .contains("Selected request mode: code")
        );
        assert!(contract.system_prompt.contains("### open"));
        assert!(contract.system_prompt.contains("Signature: `open("));
        assert!(!contract.system_prompt.contains("Visible tools:"));
        assert!(!contract.system_prompt.contains("CORE_CAPABILITIES"));
        assert_eq!(contract.tools[0].name, "open");
        assert!(contract.tools[0].description.contains("open summary"));
        assert!(!contract.tools[0].description.contains("Signature: `open("));
    }

    #[test]
    fn chat_contract_omits_tool_docs_and_status_updates_when_no_tools() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            turn_mode: Some(TurnMode::Build(BuildSubmode::Chat)),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(contract.system_prompt.contains("[CHAT]"));
        assert!(!contract.system_prompt.contains("## Tool Docs"));
        assert!(!contract.system_prompt.contains("## Skills"));
        assert!(
            !contract
                .system_prompt
                .contains(cersei_tools::tool_names::SKILL)
        );
        assert!(!contract.system_prompt.contains("## Status Updates"));
        assert!(contract.tools.is_empty());
    }
}
