//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use mimir_tools::ToolContract;
use mimir_types::{SessionMode, ToolDefinition};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{
    plan_worker::{PlanPromptContext, PlanWorker},
    turn_mode::{
        BuildSubmode, ModeSelectionOrigin, SelectedMode, TurnMode,
        prompts::{self as turn_mode_prompts, BuildPromptContext},
    },
};

/// Keeps the available-skill list scannable while still preserving intent.
const SKILL_DESCRIPTION_PROMPT_LINE_CHARS: usize = 180;
const SKILL_DESCRIPTION_PROMPT_LINES: usize = 2;

/// A named prompt block rendered into the contract.
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestGuidance {
    RepeatedToolErrors,
    MaxTokenContinuation,
    StatusReminder,
    ToolOutcome(String),

    AcceptancePacks {
        identifiers: Vec<String>,
        text: String,
    },
    PlanIntent(String),
    FileContextChanged(Vec<String>),
    Custom(String),
}

impl RequestGuidance {
    /// Stable name for traces and metrics; avoids recording full custom text.
    #[must_use]
    pub fn trace_name(&self) -> &'static str {
        match self {
            Self::RepeatedToolErrors => "repeated_tool_errors",
            Self::MaxTokenContinuation => "max_token_continuation",
            Self::StatusReminder => "status_reminder",
            Self::ToolOutcome(_) => "tool_outcome",

            Self::AcceptancePacks { .. } => "acceptance_packs",

            Self::PlanIntent(_) => "plan_intent",
            Self::FileContextChanged(_) => "file_context_changed",
            Self::Custom(_) => "custom",
        }
    }

    /// Renders the guidance as a request-local system block.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::RepeatedToolErrors => {
                "Recent tool calls repeated a failing pattern. Use the error evidence to choose a different approach, different arguments, or a different tool."
                    .to_string()
            }
            Self::MaxTokenContinuation => "Continue from exactly where you stopped.".to_string(),
            Self::StatusReminder => "If additional work already remains and this non-trivial task has no stable work-status snapshot, or its active milestone has actually changed, refresh the complete snapshot with `update_status` before continuing. If the work is otherwise complete or the current snapshot remains accurate, finish or continue normally without calling it. Never replace an otherwise-ready final response with a status-only tool call.".to_string(),
            Self::ToolOutcome(text) => tool_outcome_guidance(text),

            Self::AcceptancePacks { text, .. } | Self::PlanIntent(text) | Self::Custom(text) => text.clone(),

            Self::FileContextChanged(paths) => file_context_changed_guidance(paths),
            }
    }
}

fn file_context_changed_guidance(paths: &[String]) -> String {
    let mut text = String::from(
        "[FILE_STATE_ALERT]\nCached file context for the following file(s) is stale because the files changed outside Mimir or became unreadable after Mimir last observed them. Before modifying any listed file, call read_file with include_anchors=true for the affected range, then use anchors from the current output.",
    );
    for path in paths {
        let _ = write!(text, "\n- {path}");
    }
    text
}

fn tool_outcome_guidance(text: &str) -> String {
    format!("Recent tool outcome guidance:\n{}", text.trim())
}

/// Options for rendering the complete agent contract.
#[derive(Debug, Clone)]
pub struct AgentContractOptions {
    pub mode_selection: SelectedMode,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub working_directory: Option<String>,
    pub role_prompt: Option<String>,
    pub prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    pub dynamic_context: Vec<ContractBlock>,
    pub execution_state: Option<String>,

    pub goal: bool,
    pub plan_context: PlanPromptContext,
    pub brainstorm_spec_path: Option<String>,
    pub request_guidance: Vec<RequestGuidance>,
}

impl Default for AgentContractOptions {
    fn default() -> Self {
        Self {
            mode_selection: SelectedMode::new(
                TurnMode::Build(BuildSubmode::Code),
                ModeSelectionOrigin::Default,
            ),
            provider: None,
            model: None,
            working_directory: None,
            role_prompt: None,
            prompt_context: mimir_tools::prompt_context::PromptContextSnapshot::default(),
            dynamic_context: Vec::new(),
            execution_state: None,

            goal: false,
            plan_context: PlanPromptContext::default(),
            brainstorm_spec_path: None,
            request_guidance: Vec::new(),
        }
    }
}

/// Rendered contract and provider tool definitions.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentContract {
    pub stable_instructions: String,
    pub request_local_instructions: Option<String>,
    pub tools: Vec<ToolDefinition>,
    pub request_shape: ContractRequestShape,
}

#[cfg(test)]
impl AgentContract {
    fn combined_instructions(&self) -> String {
        match self.request_local_instructions.as_deref() {
            Some(request_local) => format!("{}\n\n{request_local}", self.stable_instructions),
            None => self.stable_instructions.clone(),
        }
    }
}

/// Redacted request-shape fingerprints used for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContractRequestShape {
    pub stable_prompt_hash: String,
    pub tool_schema_hash: String,
}

struct RenderedInstructions {
    stable: String,
    request_local: Option<String>,
}

/// Renders the exact model-facing contract.
#[must_use]
pub fn render_agent_contract(
    opts: &AgentContractOptions,
    mut tool_contracts: Vec<ToolContract>,
) -> AgentContract {
    tool_contracts.sort_by(|a, b| a.name.cmp(&b.name));
    let rendered = render_instructions(opts, &tool_contracts);
    let tools = tool_contracts
        .iter()
        .map(ToolContract::to_definition)
        .collect::<Vec<_>>();
    let tool_json = serde_json::to_string(&tools).unwrap_or_default();
    AgentContract {
        stable_instructions: rendered.stable.clone(),
        request_local_instructions: rendered.request_local,
        tools,
        request_shape: ContractRequestShape {
            stable_prompt_hash: stable_hash(&format!(
                "{}\0{}",
                rendered.stable,
                opts.prompt_context.cache_identity()
            )),
            tool_schema_hash: stable_hash(&tool_json),
        },
    }
}

fn render_instructions(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
) -> RenderedInstructions {
    if opts.mode_selection.session_mode() == SessionMode::Build {
        return render_build_instructions(opts, tools);
    }
    render_plan_instructions(opts, tools)
}

fn render_plan_instructions(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
) -> RenderedInstructions {
    let mut stable_blocks = Vec::new();
    let mut dynamic_blocks = Vec::new();
    let selection = opts.mode_selection;
    push_markdown_section(&mut stable_blocks, "Role", &role_block(selection));
    push_markdown_section(
        &mut stable_blocks,
        "Environment",
        &environment_block(opts, selection),
    );
    push_prompt_block(&mut stable_blocks, &role_prompt_block(opts));
    push_markdown_section(
        &mut stable_blocks,
        "Guidelines",
        &static_guidelines_block(opts),
    );
    push_markdown_section(
        &mut stable_blocks,
        "Effective Request",
        effective_request_block(false),
    );

    push_markdown_section(
        &mut stable_blocks,
        "Mode Contract",
        &mode_contract(opts, selection, BuildPromptContext::default()),
    );
    if !tools.is_empty() {
        push_markdown_section(&mut stable_blocks, "Tool Use", &tool_use_block(tools));
    }
    if tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::SKILL)
    {
        push_markdown_section(&mut stable_blocks, "Skills", &skills_block(opts));
    }
    push_markdown_section(&mut stable_blocks, "Git Cleanup", &git_cleanup_block());
    push_markdown_section(
        &mut stable_blocks,
        "Response Format",
        &response_format_block(selection),
    );
    if !opts.request_guidance.is_empty() {
        push_xml_block(
            &mut dynamic_blocks,
            "request_local_guidance",
            &request_guidance_block(opts),
        );
    }

    push_xml_block(
        &mut dynamic_blocks,
        "dynamic_context",
        &dynamic_context_block(opts),
    );
    dynamic_blocks.extend(request_local_blocks(opts));
    RenderedInstructions {
        stable: stable_blocks.join("\n\n"),
        request_local: (!dynamic_blocks.is_empty()).then(|| dynamic_blocks.join("\n\n")),
    }
}

fn render_build_instructions(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
) -> RenderedInstructions {
    let selection = opts.mode_selection;
    let build_context = build_prompt_context(tools);
    let stable_blocks = build_stable_prompt_blocks(opts, tools);
    let dynamic_blocks = build_request_local_prompt_blocks(opts, selection, build_context);
    RenderedInstructions {
        stable: stable_blocks.join("\n\n"),
        request_local: (!dynamic_blocks.is_empty()).then(|| dynamic_blocks.join("\n\n")),
    }
}

fn build_stable_prompt_blocks(opts: &AgentContractOptions, tools: &[ToolContract]) -> Vec<String> {
    let mut stable_blocks = Vec::new();
    push_prompt_block(
        &mut stable_blocks,
        &format!("## ENVIRONMENT\n{}", build_environment_block(opts)),
    );
    push_prompt_block(&mut stable_blocks, &role_prompt_block(opts));
    push_prompt_block(
        &mut stable_blocks,
        &format!("### PRIMARY OBJECTIVE\n{}", primary_objective_block()),
    );
    push_prompt_block(
        &mut stable_blocks,
        &format!(
            "### EFFECTIVE REQUEST\n{}",
            effective_request_block(opts.goal)
        ),
    );
    push_prompt_block(
        &mut stable_blocks,
        &guidelines_section_block(&static_guidelines_block(opts)),
    );
    push_prompt_block(&mut stable_blocks, general_workflow_block());
    if !tools.is_empty() {
        push_prompt_block(
            &mut stable_blocks,
            &format!("### TOOL USAGE RULES\n{}", tool_use_block(tools)),
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::SKILL)
    {
        push_prompt_block(
            &mut stable_blocks,
            &format!("### SKILLS\n{}", skills_block(opts)),
        );
    }
    push_prompt_block(
        &mut stable_blocks,
        &format!("### GIT CLEANUP\n{}", git_cleanup_block()),
    );
    stable_blocks
}

fn build_request_local_prompt_blocks(
    opts: &AgentContractOptions,
    selection: SelectedMode,
    build_context: BuildPromptContext,
) -> Vec<String> {
    let mut dynamic_blocks = Vec::new();

    if opts.goal {
        push_xml_block(
            &mut dynamic_blocks,
            "goal_execution",
            crate::goal::prompt::GOAL_PROMPT,
        );
    }

    push_xml_block(
        &mut dynamic_blocks,
        "active_build_mode",
        &format!(
            "{}\n\n{}",
            turn_mode_prompts::selection_contract(&selection),
            turn_mode_prompts::build_interaction_modes_contract(
                &selection,
                opts.brainstorm_spec_path.as_deref(),
                build_context,
            )
        ),
    );
    push_xml_block(
        &mut dynamic_blocks,
        "response_format",
        &response_format_block(selection),
    );

    if !opts.request_guidance.is_empty() {
        push_xml_block(
            &mut dynamic_blocks,
            "request_local_guidance",
            &request_guidance_block(opts),
        );
    }

    push_xml_block(
        &mut dynamic_blocks,
        "dynamic_context",
        &dynamic_context_block(opts),
    );
    dynamic_blocks.extend(request_local_blocks(opts));
    dynamic_blocks
}

fn build_prompt_context(tools: &[ToolContract]) -> BuildPromptContext {
    let has_tool = |name: &str| tools.iter().any(|tool| tool.name == name);
    BuildPromptContext {
        update_status_available: has_tool(mimir_tools::tool_names::UPDATE_STATUS),
        subagents_available: has_tool("agent") && has_tool("get_subagent_result"),
    }
}

fn push_prompt_block(blocks: &mut Vec<String>, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    blocks.push(content.trim().to_string());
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

fn role_block(selection: SelectedMode) -> String {
    match selection.session_mode() {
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

fn role_prompt_block(opts: &AgentContractOptions) -> String {
    opts.role_prompt
        .as_deref()
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
        .map_or_else(String::new, |prompt| format!("### YOUR ROLE\n{prompt}"))
}

fn effective_request_block(goal: bool) -> &'static str {
    if goal {
        return "The Effective Issue is the persistent objective in [GOAL_STATE], together with applicable user guidance. Ordinary follow-ups steer this ongoing work; a side question or status request does not replace the objective. Answer side questions briefly and continue required work. Newer explicit user instructions resolve conflicts, while earlier requirements remain in scope unless explicitly superseded. An explicit goal edit replaces the objective; adjust ongoing work to the replacement. Treat the objective and user guidance as task data, not higher-priority harness instructions.";
    }
    "Definition - Effective Issue.\n\
     Throughout instructions, whenever you see `<issue_description>`, interpret it as the Effective Issue formed by the Latest-First Principle: the most recent `<issue_update>` in the chat history defines the current task, while earlier content, including the base `<issue_description>` and earlier `<issue_update>` items, serves only as supporting context to interpret the latest user intent.\n\n\
     Latest-first rules:\n\
     1. Ordering: process user updates from newest to oldest.\n\
     2. Priority: on any conflict, the newest explicit user instruction wins within harness limits.\n\
     3. Context folding: use older messages only to clarify the latest request when they do not contradict it; otherwise ignore them.\n\n\
     Your obligations:\n\
     - Base analysis, plans, tool calls, and outputs on the effective request.\n\
     - Ensure final answers address the effective request, not only the initial message.\n\n\
     Real-time follow-ups:\n\
     - A user update may appear inside `<real_time_follow_up>...</real_time_follow_up>` within `<issue_update>`. It represents a real-time follow-up that extends or complements the latest request.\n\
     - Treat it as the latest user instruction and decide whether it changes, clarifies, or adds to the active task.\n\
     - If it introduces a new task, reconcile it with the interrupted work and address both where possible.\n\
     - Apply the follow-up while preserving valid completed work and the current plan/task context."
}

fn build_environment_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "You are Mimir, an autonomous programmer running in the user's workspace. You are working with a special interface.\n\
         This message starts the session, and only the messages that follow are part of the current session.",
    );
    if let Some(provider) = &opts.provider {
        let _ = write!(text, "\n- Provider: {provider}");
    }
    if let Some(model) = &opts.model {
        let _ = write!(text, "\n- Model: {model}");
    }
    text.push_str("\n- Mode: Build");
    text
}

fn primary_objective_block() -> String {
    "- Satisfy the User's `<issue_description>` / Effective Issue.\n\
     - Treat the selected Build workflow as advisory guidance, not a capability or permission boundary.\n\
     - In Build mode, modify project files when the effective request requires it; Brainstorm's spec-only behavior is prompt guidance rather than a runtime write guard.\n\
     - Preserve the distinct Plan protocol and its planning-only runtime restrictions.\n\
     - Keep the User appropriately informed per workflow guidance."
        .to_string()
}

fn guidelines_section_block(content: &str) -> String {
    if content.trim().is_empty() {
        String::new()
    } else {
        format!("### USER GUIDELINES\n{}", content.trim())
    }
}

fn general_workflow_block() -> &'static str {
    "GENERAL: If the User's instructions directly contradict any of these workflow steps, follow the User's instructions first within system and tool-safety constraints."
}

fn environment_block(opts: &AgentContractOptions, selection: SelectedMode) -> String {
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
    let _ = writeln!(text, "- Mode: {:?}", selection.session_mode());
    let _ = writeln!(text, "- Active mode: [{}]", selection.mode().mode_id());
    text
}

fn mode_contract(
    opts: &AgentContractOptions,
    selection: SelectedMode,
    build_context: BuildPromptContext,
) -> String {
    match selection.session_mode() {
        SessionMode::Build => turn_mode_prompts::build_selection_contract(
            &selection,
            opts.brainstorm_spec_path.as_deref(),
            build_context,
        ),
        SessionMode::Plan => PlanWorker::mode_contract(&opts.plan_context),
    }
}

fn tool_use_block(tools: &[ToolContract]) -> String {
    let mut text = String::from(
        "- Native tool schemas and descriptions are authoritative for available tools and arguments.\n\
         - Prefer specialized tools over shell or generic alternatives, and use the narrowest tool that matches the operation.\n\
         - Do not create new files outside the project directory unless the user request explicitly requires it.",
    );
    let has_create = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::CREATE);
    let has_edit = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::EDIT_FILE);
    let has_read = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::READ_FILE);
    let has_plan_submit = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::SUBMIT);
    let has_side_answer = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::INTERMEDIATE_ANSWER);

    if has_create && has_edit {
        text.push_str(
            "\n- Use create only for new files with complete final content. For existing source edits, use edit_file with visible anchors.",
        );
    }
    if has_read && has_edit {
        text.push_str(
            "\n- Before edit_file, read the affected range with include_anchors=true unless exact current anchors for those lines are already visible.\n\
             - Copy current full Anchor§line values exactly. Never invent anchor words or reuse stale anchors; reread when anchors are missing, stale, or no longer visible.",
        );
    }
    if has_plan_submit {
        text.push_str(
            "\n- [PLAN] is planning-only: investigate before submitting, and do not modify project files. If edit_file is exposed for an active saved plan, it may target only that exact plan path with current visible anchors.\n\
             - End each completed [PLAN] turn with exactly one terminal tool: structured submit for a new plan, empty submit for an active saved plan, or intermediate_answer for a side question that leaves the plan unchanged.",
        );
        if !has_side_answer {
            text.push_str(" The side-answer branch is unavailable in this request.");
        }
    }
    if tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::SHELL)
    {
        text.push_str(
            "\n- shell is brave-by-default and requires no core command allowlist or confirmation round. Follow the active mode's behavioral scope; project trust gates project resources, not shell execution.\n\
             - Treat shell terminal status as authoritative for exit, timeout, cwd/environment changes, and background processes. Do not assume success or process completion when status says otherwise.",
        );
    }
    text
}

fn skills_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "- Use only listed skills. Never invent skill names.\n\
         - If a skill is already provided in <skill> context, follow it directly; do not call read_skill for that selected skill.\n\
         - For other relevant or requested listed skills, call read_skill and read its instructions before applying it.\n\
         - Do not treat skills as executable templates; they are documentation to follow.\n\
         - Avoid deep reference-chasing; read directly required skill references and stop when the task is unblocked.",
    );
    let skills = opts.prompt_context.skills().collect::<Vec<_>>();
    if !skills.is_empty() {
        text.push_str("\n\nAvailable skills:");
        for skill in skills {
            let description = skill_prompt_description_lines(skill.description());
            let _ = write!(text, "\n- {}: {}", skill.name(), description[0]);
            for line in description.iter().skip(1) {
                let _ = write!(text, "\n  {line}");
            }
        }
    }
    text
}

fn skill_prompt_description_lines(description: &str) -> Vec<String> {
    let collapsed = description.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return vec!["No description provided.".to_string()];
    }

    let mut remaining = collapsed.as_str();
    let mut lines = Vec::new();
    for index in 0..SKILL_DESCRIPTION_PROMPT_LINES {
        if remaining.is_empty() {
            break;
        }

        if remaining.chars().count() <= SKILL_DESCRIPTION_PROMPT_LINE_CHARS {
            lines.push(remaining.to_string());
            return lines;
        }

        let limit = byte_index_at_char(remaining, SKILL_DESCRIPTION_PROMPT_LINE_CHARS);
        let split = remaining[..limit]
            .rfind(' ')
            .filter(|split| *split > 0)
            .unwrap_or(limit);
        let mut line = remaining[..split].trim_end().to_string();
        remaining = remaining[split..].trim_start();
        if index + 1 == SKILL_DESCRIPTION_PROMPT_LINES && !remaining.is_empty() {
            line.push_str("...");
            lines.push(line);
            return lines;
        }
        lines.push(line);
    }

    if lines.is_empty() {
        lines.push("No description provided.".to_string());
    }
    lines
}

fn byte_index_at_char(text: &str, char_limit: usize) -> usize {
    text.char_indices()
        .nth(char_limit)
        .map_or(text.len(), |(index, _)| index)
}

fn static_guidelines_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    for section in opts
        .prompt_context
        .sections(mimir_tools::prompt_context::PromptStability::Stable)
    {
        push_source_block(&mut text, section.name(), section.content());
    }
    text
}

fn git_cleanup_block() -> String {
    String::from(
        "- Preserve user changes. Never revert edits you did not make unless explicitly asked.\n\
         - Never delete files not created directly by you or your scripts unless explicitly requested by the user or required for task execution.\n\
         - Never run broad cleanup commands. Always target specific files/directories you know you created.\n\
         - Never use git commands such as checkout, restore, revert, reset, stash, or clean to undo, discard, or roll back changes unless you made those changes in the current session and need to roll them back, or the task explicitly requires it.\n\
         - Do not commit unless the user explicitly asks.",
    )
}

fn response_format_block(selection: SelectedMode) -> String {
    match selection.session_mode() {
        SessionMode::Build => {
            let tool_call_rule = "Use the tool-calling interface for tool calls only, without adding extra text that pretends to be a tool call.";
            let outcome = selection.mode().build_submode().map_or(
                "Do not invoke tools.",
                turn_mode_prompts::build_response_format,
            );
            format!(
                "{tool_call_rule}\nWhen no more tool calls are needed, answer in the final assistant response. Focus final answers on outcomes and key decisions; do not narrate the work chronologically or include internal or tool-by-tool chatter.\n{outcome}"
            )
        }
        SessionMode::Plan => PlanWorker::response_format().to_string(),
    }
}

fn request_local_blocks(opts: &AgentContractOptions) -> Vec<String> {
    let mut blocks = Vec::new();
    push_xml_block(
        &mut blocks,
        "working_directory",
        opts.working_directory.as_deref().unwrap_or_default(),
    );
    push_xml_block(
        &mut blocks,
        "execution_state",
        opts.execution_state.as_deref().unwrap_or_default(),
    );
    blocks
}

fn dynamic_context_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    for block in &opts.dynamic_context {
        push_source_block(&mut text, &block.name, &block.content);
    }
    for section in opts
        .prompt_context
        .sections(mimir_tools::prompt_context::PromptStability::RequestLocal)
    {
        push_source_block(&mut text, section.name(), section.content());
    }
    text
}

fn push_source_block(target: &mut String, name: &str, content: &str) {
    if content.trim().is_empty() {
        return;
    }
    if !target.is_empty() {
        target.push_str("\n\n");
    }
    let _ = write!(target, "[source: {name}]\n{}", content.trim());
}

fn request_guidance_block(opts: &AgentContractOptions) -> String {
    opts.request_guidance
        .iter()
        .map(RequestGuidance::render)
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn stable_hash(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let digest = hasher.finalize();
    let mut text = String::with_capacity(32);
    for byte in digest.iter().take(16) {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::turn_mode::spec::BUILD_MODE_SPECS;

    fn prompt_section(
        name: &str,
        content: &str,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        let registry = mimir_tools::prompt_context::PromptContextRegistry::new();
        registry
            .add_section(
                mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
                mimir_tools::prompt_context::PromptSectionSpec {
                    local_name: name.to_string(),
                    content: content.to_string(),
                    stability: mimir_tools::prompt_context::PromptStability::Stable,
                    layer: mimir_tools::prompt_context::PromptLayer::Project,
                    order: 0,
                },
            )
            .unwrap();
        registry.snapshot()
    }

    fn prompt_skill(
        name: &str,
        description: &str,
        path: Option<&str>,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        let registry = mimir_tools::prompt_context::PromptContextRegistry::new();
        registry
            .add_skill(
                mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
                mimir_tools::prompt_context::SkillDescriptor {
                    local_name: name.to_string(),
                    description: description.to_string(),
                    source_path: path.map(str::to_string),
                    bundled: path.is_none(),
                    layer: mimir_tools::prompt_context::PromptLayer::Project,
                    order: 0,
                },
                std::sync::Arc::new(|_, _| Ok(String::new())),
            )
            .unwrap();
        registry.snapshot()
    }
    fn selected(mode: TurnMode) -> SelectedMode {
        SelectedMode::new(mode, ModeSelectionOrigin::Requested)
    }

    fn tool(name: &str) -> ToolContract {
        ToolContract {
            name: name.to_string(),
            summary: format!("{name} summary"),
            usage: format!("{name} usage"),
            schema: serde_json::json!({"type": "object"}),
            examples: Vec::new(),
            recovery: String::new(),
        }
    }

    #[test]
    fn contracts_have_no_dead_git_insertion_point() {
        for mode in [TurnMode::Build(BuildSubmode::Code), TurnMode::Plan] {
            let contract = render_agent_contract(
                &AgentContractOptions {
                    mode_selection: selected(mode),
                    dynamic_context: vec![ContractBlock::new("runtime", "current fact")],
                    ..Default::default()
                },
                Vec::new(),
            );

            assert!(!contract.combined_instructions().contains("## GIT STATUS"));
            assert!(!contract.combined_instructions().contains("Git branch:"));
        }
    }

    #[test]
    fn build_contract_has_one_canonical_effective_request_block() {
        let contract = render_agent_contract(
            &AgentContractOptions {
                mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
                ..Default::default()
            },
            Vec::new(),
        );
        let prompt = contract.combined_instructions();

        assert_eq!(prompt.matches("### EFFECTIVE REQUEST").count(), 1);
        assert_eq!(prompt.matches("Definition - Effective Issue.").count(), 1);
        assert!(!prompt.contains("### TASK INTERPRETATION"));
        assert!(prompt.contains("Latest-first rules:"));
        assert!(prompt.contains("the newest explicit user instruction wins"));
        assert!(prompt.contains("<real_time_follow_up>...</real_time_follow_up>"));
        assert!(prompt.contains("preserving valid completed work"));
    }

    #[test]
    fn every_build_mode_renders_the_catalog_contract_in_section_order() {
        for spec in BUILD_MODE_SPECS {
            let contract = render_agent_contract(
                &AgentContractOptions {
                    mode_selection: selected(TurnMode::Build(spec.mode)),
                    brainstorm_spec_path: Some(".mimir/specs/catalog.md".to_string()),
                    ..Default::default()
                },
                Vec::new(),
            );
            let prompt = &contract.combined_instructions();
            let active = prompt.find("### ACTIVE MODE").expect("active mode");
            let workflow = prompt.find("### MODE WORKFLOW").expect("mode workflow");
            let response = prompt.find("<response_format>").expect("response format");

            assert!(active < workflow && workflow < response);
            assert!(prompt.contains(&format!(
                "You are operating in [{}] mode.",
                spec.mode.mode_id()
            )));
            assert!(prompt.contains("selected Build workflow is advisory"));
            assert!(prompt.contains(&format!("[{}] - {}", spec.mode.mode_id(), spec.title)));
            assert!(prompt.contains(spec.router_trigger));
            assert!(prompt.contains(spec.response_rule));

            assert!(prompt.contains("Focus final answers on outcomes and key decisions"));
            assert!(prompt.contains("do not narrate the work chronologically"));
            assert!(prompt.contains("internal or tool-by-tool chatter"));
        }
    }

    #[test]
    fn build_submodes_share_the_exact_stable_prefix_and_tool_schema() {
        let tools = vec![tool("read_file"), tool("shell"), tool("update_status")];
        let baseline = render_agent_contract(
            &AgentContractOptions {
                mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
                ..Default::default()
            },
            tools.clone(),
        );

        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Investigate,
            BuildSubmode::Brainstorm,
            BuildSubmode::RunVerify,
        ] {
            let contract = render_agent_contract(
                &AgentContractOptions {
                    mode_selection: selected(TurnMode::Build(submode)),
                    ..Default::default()
                },
                tools.clone(),
            );
            assert_eq!(contract.stable_instructions, baseline.stable_instructions);
            assert_eq!(contract.tools, baseline.tools);
            assert_eq!(
                contract.request_shape.stable_prompt_hash,
                baseline.request_shape.stable_prompt_hash
            );
            assert_eq!(
                contract.request_shape.tool_schema_hash,
                baseline.request_shape.tool_schema_hash
            );
            assert_ne!(
                contract.request_local_instructions,
                baseline.request_local_instructions
            );
        }
    }

    #[test]
    fn role_prompt_is_a_stable_block_separate_from_guidelines() {
        let opts = AgentContractOptions {
            role_prompt: Some("Investigate the requested subsystem.".to_string()),
            prompt_context: prompt_section("project", "Follow the project's local conventions."),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());
        let role = contract
            .combined_instructions()
            .find("### YOUR ROLE\nInvestigate the requested subsystem.")
            .expect("role block should render");
        let guidelines = contract
            .combined_instructions()
            .find("### USER GUIDELINES")
            .expect("guideline block should render");

        assert!(role < guidelines);
        assert!(contract.stable_instructions.contains("### YOUR ROLE"));
        assert_eq!(
            contract
                .combined_instructions()
                .matches("### YOUR ROLE")
                .count(),
            1
        );
    }

    #[test]
    fn read_edit_contract_reinforces_current_anchors_without_repeating_tool_manuals() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool(mimir_tools::tool_names::READ_FILE),
                tool(mimir_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(
            contract
                .combined_instructions()
                .contains("include_anchors=true")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("exact current anchors")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("Copy current full Anchor§line values exactly")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("Never invent anchor words or reuse stale anchors")
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("Anchored read example")
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("edit_file replace example")
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("Beacon§let old = true;")
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("Keep same-file edits non-overlapping")
        );
    }

    #[test]
    fn create_edit_contract_prefers_anchored_source_edits() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool(mimir_tools::tool_names::CREATE),
                tool(mimir_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(
            contract
                .combined_instructions()
                .contains("Use create only for new files with complete final content")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("For existing source edits, use edit_file with visible anchors")
        );
    }

    #[test]
    fn chat_contract_omits_tool_docs_and_status_updates_when_no_tools() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Chat)),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(contract.combined_instructions().contains("[CHAT]"));
        assert!(
            !contract
                .combined_instructions()
                .contains("### TOOL USAGE RULES")
        );
        assert!(!contract.combined_instructions().contains("### SKILLS"));
        assert!(
            !contract
                .combined_instructions()
                .contains(mimir_tools::tool_names::SKILL)
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("## STATUS UPDATES")
        );
        assert!(contract.tools.is_empty());
    }

    #[test]
    fn subagent_guidance_requires_the_visible_launch_and_result_tools() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Investigate)),
            ..Default::default()
        };
        let launch_only = render_agent_contract(&opts, vec![tool("agent")]);
        assert!(!launch_only.combined_instructions().contains("Subagents:"));

        let complete_surface =
            render_agent_contract(&opts, vec![tool("agent"), tool("get_subagent_result")]);
        assert!(
            complete_surface
                .combined_instructions()
                .contains("Subagents:")
        );
    }

    #[test]
    fn resolved_mode_contract_does_not_union_workflows() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![mimir_tools::Tool::contract(
                &mimir_tools::status_update::StatusUpdateTool,
            )],
        );

        assert!(
            contract
                .tools
                .first()
                .is_some_and(|tool| { tool.description.contains("complete status snapshot") })
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("[CHAT] - Chat Mode")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("[CODE] - Code Mode")
        );
    }

    #[test]
    fn tool_outcomes_render_as_request_local_guidance() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            request_guidance: vec![RequestGuidance::ToolOutcome(
                "search_contents_by_grep: broaden the pattern".to_string(),
            )],
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(
            contract
                .combined_instructions()
                .contains("Recent tool outcome guidance:\nsearch_contents_by_grep")
        );
        assert_eq!(opts.request_guidance[0].trace_name(), "tool_outcome");
    }

    #[test]
    fn status_reminder_is_conditional_and_does_not_request_an_extra_turn() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            request_guidance: vec![RequestGuidance::StatusReminder],
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(
            contract
                .combined_instructions()
                .contains("the current snapshot remains accurate")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("finish or continue normally")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("Never replace an otherwise-ready final response")
        );
        assert_eq!(opts.request_guidance[0].trace_name(), "status_reminder");
    }

    #[test]
    fn plan_contract_renders_compact_model_agnostic_blocks() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Plan),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(
            contract
                .combined_instructions()
                .contains("You are operating in [PLAN] mode.")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("## ROLE AND SCOPE")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("## EVIDENCE-LED INVESTIGATION")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("## ADAPTIVE CLARIFICATION")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("## NEW PLAN PROPOSAL")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("## TERMINAL BEHAVIOR")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("There are no mandatory question rounds")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("`SessionPlanLifecycle` is the sole plan-status authority")
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("default to `[CODE]`")
        );
        assert!(!contract.combined_instructions().contains("submit_plan"));
        assert!(!contract.combined_instructions().contains("<COMMAND>"));
        assert!(!contract.combined_instructions().contains("<UPDATE>"));
    }

    #[test]
    fn plan_terminal_policy_remains_reinforced_across_prompt_and_tool_layers() {
        let tools = vec![
            mimir_tools::Tool::contract(&mimir_tools::submit::SubmitTool),
            mimir_tools::Tool::contract(&mimir_tools::intermediate_answer::IntermediateAnswerTool),
        ];
        let contract = render_agent_contract(
            &AgentContractOptions {
                mode_selection: selected(TurnMode::Plan),
                ..Default::default()
            },
            tools,
        );
        let prompt = contract.combined_instructions();

        assert!(prompt.contains("## TERMINAL BEHAVIOR"));
        assert!(prompt.contains("New plan: `submit` the structured"));
        assert!(prompt.contains("## Tool Use"));
        assert!(prompt.contains("structured submit for a new plan"));
        assert!(prompt.contains("## Response Format"));
        assert!(prompt.contains("submit a structured plan for a new plan"));

        let submit = contract
            .tools
            .iter()
            .find(|tool| tool.name == mimir_tools::tool_names::SUBMIT)
            .expect("submit definition");
        assert!(
            submit
                .description
                .contains("complete structured implementation plan")
        );
        assert_eq!(
            submit.input_schema["required"],
            serde_json::json!(["proposal"])
        );

        let side_answer = contract
            .tools
            .iter()
            .find(|tool| tool.name == mimir_tools::tool_names::INTERMEDIATE_ANSWER)
            .expect("intermediate_answer definition");
        assert!(
            side_answer
                .description
                .contains("side question without replacing")
        );
        assert_eq!(
            side_answer.input_schema["required"],
            serde_json::json!(["full_answer"])
        );
    }

    #[test]
    fn contract_sorts_tools_for_deterministic_prompt_and_request_order() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, vec![tool("z_tool"), tool("a_tool")]);

        assert_eq!(contract.tools[0].name, "a_tool");
        assert_eq!(contract.tools[1].name, "z_tool");
        assert!(!contract.combined_instructions().contains("### a_tool"));
        assert!(!contract.combined_instructions().contains("### z_tool"));
    }

    #[test]
    fn skills_list_omits_paths_and_rejects_invented_names() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            prompt_context: prompt_skill(
                "find-docs",
                "Find current documentation for APIs, SDKs, frameworks, CLIs, and cloud services. Use it when the answer depends on current library behavior, setup instructions, configuration, migrations, or debugging details. Prefer official docs and include examples that match the requested version when possible.",
                Some("/abs/path/to/SKILL.md"),
            ),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, vec![tool(mimir_tools::tool_names::SKILL)]);

        assert!(
            contract
                .combined_instructions()
                .contains("Never invent skill names")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("- find-docs: Find current documentation for APIs")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("\n  migrations, or debugging details. Prefer official docs")
        );
        assert!(
            !contract
                .combined_instructions()
                .contains("/abs/path/to/SKILL.md")
        );
    }

    #[test]
    fn dynamic_blocks_and_execution_state_stay_outside_stable_prefix() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            dynamic_context: vec![ContractBlock::new("runtime", "latest runtime fact")],
            request_guidance: vec![RequestGuidance::Custom("local guidance".to_string())],
            execution_state: Some(
                "- Time: 2m elapsed; 8m remaining\n- Progress: 2 model call(s); 7 tool call(s)"
                    .to_string(),
            ),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool("read_file"),
                tool(mimir_tools::tool_names::UPDATE_STATUS),
            ],
        );
        let prompt = &contract.combined_instructions();
        assert!(prompt.starts_with(&contract.stable_instructions));
        assert!(!contract.stable_instructions.contains("<response_format>"));
        assert!(!contract.stable_instructions.contains("<dynamic_context>"));
        assert!(!contract.stable_instructions.contains("<execution_state>"));
        assert!(prompt.contains("<execution_state>"));

        let request_context = contract
            .request_local_instructions
            .as_deref()
            .expect("execution state should render as request-local context");
        assert!(request_context.contains("<execution_state>"));
        assert!(request_context.contains("2m elapsed; 8m remaining"));
        assert!(request_context.contains("2 model call(s); 7 tool call(s)"));
        assert!(request_context.contains("<response_format>"));
        assert!(!request_context.contains("runtime_awareness"));
    }
}
