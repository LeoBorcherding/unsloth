//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use cersei_tools::ToolContract;
use cersei_types::{SessionMode, ToolDefinition};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{
    plan_worker::{PlanPromptContext, PlanWorker},
    turn_mode::{
        BuildSubmode, ModeSelectionOrigin, SelectedMode, TurnMode,
        prompts::{self as turn_mode_prompts, BuildPromptContext},
        spec::{BUILD_MODE_SPECS, WriteBoundary},
    },
};

/// Keeps the available-skill list scannable while still preserving intent.
const SKILL_DESCRIPTION_PROMPT_LINE_CHARS: usize = 180;
const SKILL_DESCRIPTION_PROMPT_LINES: usize = 2;

/// Pre-computed git repository information for the contract.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GitSnapshot {
    pub branch: String,
    pub recent_commits: Vec<String>,
    pub status_lines: Vec<String>,
    pub user: Option<String>,
}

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
    Finalization,
    StatusReminder,
    ToolOutcome(String),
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

            Self::Finalization => "finalization",
            Self::MaxTokenContinuation => "max_token_continuation",
            Self::StatusReminder => "status_reminder",
            Self::ToolOutcome(_) => "tool_outcome",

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

            Self::Finalization => "Finalize now in one concise response. Preserve the best result, state what was verified and what time pressure prevented, and do not start or continue ordinary work. In Plan mode, use only `submit` or `intermediate_answer` when a terminal tool is required.".to_string(),
            Self::StatusReminder => "If additional work already remains and this non-trivial task has no stable work-status snapshot, or its active milestone has actually changed, refresh the complete snapshot with `update_status` before continuing. If the work is otherwise complete or the current snapshot remains accurate, finish or continue normally without calling it. Never replace an otherwise-ready final response with a status-only tool call.".to_string(),
            Self::ToolOutcome(text) => tool_outcome_guidance(text),

            Self::FileContextChanged(paths) => file_context_changed_guidance(paths),
            Self::PlanIntent(text) | Self::Custom(text) => text.clone(),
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
    pub subordinate_guidelines: Vec<ContractBlock>,
    pub dynamic_context: Vec<ContractBlock>,

    pub memory_context: Option<String>,
    pub git_status: Option<GitSnapshot>,

    pub execution_state: Option<String>,
    pub plan_context: PlanPromptContext,
    pub brainstorm_spec_path: Option<String>,
    pub request_guidance: Vec<RequestGuidance>,
    pub available_skills: Vec<SkillSummary>,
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
            subordinate_guidelines: Vec::new(),
            dynamic_context: Vec::new(),

            memory_context: None,
            git_status: None,

            execution_state: None,
            plan_context: PlanPromptContext::default(),
            brainstorm_spec_path: None,
            request_guidance: Vec::new(),
            available_skills: Vec::new(),
        }
    }
}

/// Skill metadata rendered in the skills block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillSummary {
    pub name: String,
    pub description: String,
    pub path: Option<String>,
}

/// Rendered contract and provider tool definitions.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentContract {
    pub system_prompt: String,
    pub stable_system_prompt: String,
    pub request_context: Option<String>,
    pub tools: Vec<ToolDefinition>,
    pub cache_identity: ContractCacheIdentity,
}

/// Stable prompt fingerprints used for automatic prompt-cache family selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContractCacheIdentity {
    pub stable_prompt_hash: String,
    pub tool_schema_hash: String,
}

struct RenderedSystemPrompt {
    full_prompt: String,
    stable_prefix: String,
    request_context: Option<String>,
}

/// Renders the exact model-facing contract.
#[must_use]
pub fn render_agent_contract(
    opts: &AgentContractOptions,
    mut tool_contracts: Vec<ToolContract>,
) -> AgentContract {
    tool_contracts.sort_by(|a, b| a.name.cmp(&b.name));
    let rendered = render_system_prompt(opts, &tool_contracts);
    let tools = tool_contracts
        .iter()
        .map(ToolContract::to_definition)
        .collect::<Vec<_>>();
    let tool_json = serde_json::to_string(&tools).unwrap_or_default();
    AgentContract {
        system_prompt: rendered.full_prompt,
        stable_system_prompt: rendered.stable_prefix.clone(),

        request_context: rendered.request_context,
        tools,
        cache_identity: ContractCacheIdentity {
            stable_prompt_hash: stable_hash(&rendered.stable_prefix),
            tool_schema_hash: stable_hash(&tool_json),
        },
    }
}

fn render_system_prompt(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
) -> RenderedSystemPrompt {
    if opts.mode_selection.session_mode() == SessionMode::Build {
        return render_build_system_prompt(opts, tools);
    }
    render_plan_system_prompt(opts, tools)
}

fn render_plan_system_prompt(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
) -> RenderedSystemPrompt {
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
        latest_first_block(),
    );

    push_prompt_block(&mut stable_blocks, &memory_context_block(opts));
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
        .any(|tool| tool.name == cersei_tools::tool_names::SKILL)
    {
        push_markdown_section(&mut stable_blocks, "Skills", &skills_block(opts));
    }
    push_markdown_section(&mut stable_blocks, "Git Cleanup", &git_cleanup_block());
    push_markdown_section(
        &mut stable_blocks,
        "Response Format",
        &response_format_block(selection),
    );
    push_markdown_section(&mut dynamic_blocks, "Git Status", &git_status_block(opts));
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
    let stable_prefix = stable_blocks.join("\n\n");
    let mut blocks = stable_blocks;
    blocks.extend(dynamic_blocks);
    RenderedSystemPrompt {
        full_prompt: blocks.join("\n\n"),
        stable_prefix,
        request_context: request_context_block(opts),
    }
}

fn render_build_system_prompt(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
) -> RenderedSystemPrompt {
    let selection = opts.mode_selection;
    let build_context = build_prompt_context(tools);
    let stable_blocks = build_stable_prompt_blocks(opts, tools, selection, build_context);
    let dynamic_blocks = build_dynamic_prompt_blocks(opts);

    let stable_prefix = stable_blocks.join("\n\n");
    let mut blocks = stable_blocks;
    blocks.extend(dynamic_blocks);
    RenderedSystemPrompt {
        full_prompt: blocks.join("\n\n"),
        stable_prefix,
        request_context: request_context_block(opts),
    }
}

fn build_stable_prompt_blocks(
    opts: &AgentContractOptions,
    tools: &[ToolContract],
    selection: SelectedMode,
    build_context: BuildPromptContext,
) -> Vec<String> {
    let mut stable_blocks = Vec::new();
    push_prompt_block(
        &mut stable_blocks,
        &format!(
            "## ENVIRONMENT\n{}",
            build_environment_block(opts, selection)
        ),
    );
    push_prompt_block(&mut stable_blocks, &role_prompt_block(opts));
    push_prompt_block(
        &mut stable_blocks,
        &format!("### PRIMARY OBJECTIVE\n{}", primary_objective_block()),
    );
    push_prompt_block(
        &mut stable_blocks,
        &format!("### TASK INTERPRETATION\n{}", task_interpretation_block()),
    );
    push_prompt_block(
        &mut stable_blocks,
        &format!("### EFFECTIVE REQUEST\n{}", latest_first_block()),
    );
    push_prompt_block(
        &mut stable_blocks,
        &guidelines_section_block(&static_guidelines_block(opts)),
    );
    push_prompt_block(&mut stable_blocks, &memory_context_block(opts));
    push_prompt_block(
        &mut stable_blocks,
        &turn_mode_prompts::selection_contract(&selection),
    );
    push_prompt_block(
        &mut stable_blocks,
        &turn_mode_prompts::build_interaction_modes_contract(
            &selection,
            opts.brainstorm_spec_path.as_deref(),
            build_context,
        ),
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
        .any(|tool| tool.name == cersei_tools::tool_names::SKILL)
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
    push_prompt_block(
        &mut stable_blocks,
        &format!("## RESPONSE FORMAT\n{}", response_format_block(selection)),
    );
    stable_blocks
}

fn build_dynamic_prompt_blocks(opts: &AgentContractOptions) -> Vec<String> {
    let mut dynamic_blocks = Vec::new();

    push_prompt_block(
        &mut dynamic_blocks,
        &git_status_section_block(&git_status_block(opts)),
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
    dynamic_blocks
}

fn build_prompt_context(tools: &[ToolContract]) -> BuildPromptContext {
    BuildPromptContext {
        update_status_available: tools
            .iter()
            .any(|tool| tool.name == cersei_tools::tool_names::UPDATE_STATUS),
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

fn latest_first_block() -> &'static str {
    "Latest-first rules:\n\
     1. Ordering: process user updates from newest to oldest.\n\
     2. Priority: on any conflict, the newest explicit user instruction wins within harness limits.\n\
     3. Context folding: use older messages only to clarify the latest request when they do not contradict it; otherwise ignore them.\n\n\
     Your obligations:\n\
     - Base analysis, plans, tool calls, and outputs on the effective request.\n\
     - Ensure final answers address the effective request, not only the initial message.\n\n\
     Real-time follow-ups:\n\
     - A user update may appear inside <real_time_follow_up>...</real_time_follow_up>.\n\
     - Treat it as the latest user instruction and decide whether it changes, clarifies, or adds to the active task.\n\
     - If it introduces a new task, reconcile it with the interrupted work and address both where possible.\n\
     - Apply the follow-up while preserving valid completed work and the current plan/task context."
}

fn build_environment_block(opts: &AgentContractOptions, selection: SelectedMode) -> String {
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
    if let Some(cwd) = &opts.working_directory {
        let _ = write!(text, "\n- Working directory: {cwd}");
    }
    let _ = write!(text, "\n- Mode: {:?}", selection.session_mode());
    let _ = write!(text, "\n- Active mode: [{}]", selection.mode().mode_id());
    text
}

fn primary_objective_block() -> String {
    let workspace_modes = BUILD_MODE_SPECS
        .iter()
        .filter(|spec| spec.capabilities.writes == WriteBoundary::Workspace)
        .map(|spec| format!("[{}]", spec.mode.mode_id()))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "- Satisfy the User's `<issue_description>` / Effective Issue.\n\
         - Follow the runtime-selected active mode and strictly enforce its rules.\n\
         - Modify project files only in workspace-write modes ({workspace_modes}); [BRAINSTORM] may create or update only its Spec file. Do not modify project files in other modes.\n\
         - Keep the User appropriately informed per mode rules."
    )
}

fn task_interpretation_block() -> &'static str {
    "Definition - Effective Issue.\n\
     Throughout instructions, whenever you see `<issue_description>`, interpret it as the Effective Issue formed by the Latest-First Principle: the most recent `<issue_update>` in the chat history defines the current task, while earlier content, including the base `<issue_description>` and earlier `<issue_update>` items, serves only as supporting context to interpret the latest user intent.\n\n\
     Occasionally, a `<real_time_follow_up>` tag may appear inside `<issue_update>`. This represents a real-time follow-up that extends or complements the last `<issue_description>` or `<issue_update>`."
}

fn guidelines_section_block(content: &str) -> String {
    if content.trim().is_empty() {
        String::new()
    } else {
        format!("### USER GUIDELINES\n{}", content.trim())
    }
}

fn git_status_section_block(content: &str) -> String {
    if content.trim().is_empty() {
        String::new()
    } else {
        format!("## GIT STATUS\n{}", content.trim())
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
        .any(|tool| tool.name == cersei_tools::tool_names::CREATE);
    let has_edit = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::EDIT_FILE);
    let has_read = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::READ_FILE);
    let has_plan_submit = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::SUBMIT);
    let has_side_answer = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::INTERMEDIATE_ANSWER);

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
        .any(|tool| tool.name == cersei_tools::tool_names::SHELL)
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
    if !opts.available_skills.is_empty() {
        text.push_str("\n\nAvailable skills:");
        for skill in &opts.available_skills {
            let description = skill_prompt_description_lines(&skill.description);
            let _ = write!(text, "\n- {}: {}", skill.name, description[0]);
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
    for block in &opts.subordinate_guidelines {
        push_source_block(&mut text, &block.name, &block.content);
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

fn git_status_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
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

fn response_format_block(selection: SelectedMode) -> String {
    match selection.session_mode() {
        SessionMode::Build => {
            let tool_call_rule = "Use the tool-calling interface for tool calls only, without adding extra text that pretends to be a tool call.";
            let outcome = selection.mode().build_submode().map_or(
                "Do not invoke tools.",
                turn_mode_prompts::build_response_format,
            );
            format!(
                "{tool_call_rule}\nWhen no more tool calls are needed, answer in the final assistant response.\n{outcome}"
            )
        }
        SessionMode::Plan => PlanWorker::response_format().to_string(),
    }
}

fn memory_context_block(opts: &AgentContractOptions) -> String {
    opts.memory_context.clone().unwrap_or_default()
}

fn request_context_block(opts: &AgentContractOptions) -> Option<String> {
    let mut blocks = Vec::new();
    push_xml_block(
        &mut blocks,
        "execution_state",
        opts.execution_state.as_deref().unwrap_or_default(),
    );
    (!blocks.is_empty()).then(|| blocks.join("\n\n"))
}

fn dynamic_context_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    for block in &opts.dynamic_context {
        push_source_block(&mut text, &block.name, &block.content);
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
    fn build_contract_uses_mimir_style_sections_and_tool_definitions() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            working_directory: Some("/repo".to_string()),
            ..Default::default()
        };
        let contract = render_agent_contract(&opts, vec![tool("read_file")]);

        assert!(contract.system_prompt.contains("## ENVIRONMENT"));
        assert!(contract.system_prompt.contains("### PRIMARY OBJECTIVE"));
        assert!(contract.system_prompt.contains("### TASK INTERPRETATION"));
        assert!(contract.system_prompt.contains("### ACTIVE MODE"));
        assert!(contract.system_prompt.contains("### MODE WORKFLOW"));
        assert!(contract.system_prompt.contains("### TOOL USAGE RULES"));
        let mode_selection = contract
            .system_prompt
            .find("### ACTIVE MODE")
            .expect("active mode should render");
        let tool_rules = contract
            .system_prompt
            .find("### TOOL USAGE RULES")
            .expect("tool rules should render");
        let workflow = contract
            .system_prompt
            .find("### MODE WORKFLOW")
            .expect("interaction workflow should render");
        let general = contract
            .system_prompt
            .find("GENERAL: If the User's instructions directly contradict")
            .expect("general workflow override should render");
        assert!(mode_selection < workflow);
        assert!(workflow < general);
        assert!(general < tool_rules);
        assert!(!contract.system_prompt.contains("## Role"));
        assert!(!contract.system_prompt.contains("## Mode Contract"));
        assert!(!contract.system_prompt.contains("<role>"));
        assert!(!contract.system_prompt.contains("<mode_contract>"));
        assert!(!contract.system_prompt.contains("<tool_contract>"));
        assert!(
            contract
                .system_prompt
                .contains("Review the project codebase")
        );
        assert!(contract.system_prompt.contains("Define Test Strategy"));
        assert!(contract.system_prompt.contains("private working outline"));
        assert!(contract.system_prompt.contains("[CODE]"));
        assert!(contract.system_prompt.contains("Active mode: [CODE]"));
        assert!(contract.system_prompt.contains("<real_time_follow_up>"));
        assert!(contract.system_prompt.contains("Native tool schemas"));
        assert!(!contract.system_prompt.contains("<COMMAND>"));
        assert!(!contract.system_prompt.contains("<UPDATE>"));
        assert!(!contract.system_prompt.contains("### read_file"));
        assert!(!contract.system_prompt.contains("Signature: `read_file("));
        assert!(!contract.system_prompt.contains("Visible tools:"));
        assert!(!contract.system_prompt.contains("CORE_CAPABILITIES"));
        assert_eq!(contract.tools[0].name, "read_file");
        assert!(contract.tools[0].description.contains("read_file summary"));
        assert!(
            !contract.tools[0]
                .description
                .contains("Signature: `read_file(")
        );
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
            let prompt = &contract.system_prompt;
            let active = prompt.find("### ACTIVE MODE").expect("active mode");
            let workflow = prompt.find("### MODE WORKFLOW").expect("mode workflow");
            let response = prompt.find("## RESPONSE FORMAT").expect("response format");

            assert!(active < workflow && workflow < response);
            assert!(prompt.contains(&format!(
                "You are operating in [{}] mode.",
                spec.mode.mode_id()
            )));
            assert!(prompt.contains("remain fixed for the entire request"));
            assert!(prompt.contains(&format!("[{}] - {}", spec.mode.mode_id(), spec.title)));
            assert!(prompt.contains(spec.router_trigger));
            assert!(prompt.contains(spec.response_rule));
            assert!(!prompt.contains("switch to `["));
            assert!(!prompt.contains("<COMMAND>"));
            assert!(!prompt.contains("<UPDATE>"));
            if spec.handoff_modes.is_empty() {
                assert!(!prompt.contains("Subsequent-request hand-off:"));
            } else {
                assert!(prompt.contains("Subsequent-request hand-off:"));
                assert!(prompt.contains("applies only to a later request"));
            }
        }
    }

    #[test]
    fn role_prompt_is_a_stable_block_separate_from_guidelines() {
        let opts = AgentContractOptions {
            role_prompt: Some("Investigate the requested subsystem.".to_string()),
            subordinate_guidelines: vec![ContractBlock::new(
                "project",
                "Follow the project's local conventions.",
            )],
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());
        let role = contract
            .system_prompt
            .find("### YOUR ROLE\nInvestigate the requested subsystem.")
            .expect("role block should render");
        let guidelines = contract
            .system_prompt
            .find("### USER GUIDELINES")
            .expect("guideline block should render");

        assert!(role < guidelines);
        assert!(contract.stable_system_prompt.contains("### YOUR ROLE"));
        assert_eq!(contract.system_prompt.matches("### YOUR ROLE").count(), 1);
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
                tool(cersei_tools::tool_names::READ_FILE),
                tool(cersei_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(contract.system_prompt.contains("include_anchors=true"));
        assert!(contract.system_prompt.contains("exact current anchors"));
        assert!(
            contract
                .system_prompt
                .contains("Copy current full Anchor§line values exactly")
        );
        assert!(
            contract
                .system_prompt
                .contains("Never invent anchor words or reuse stale anchors")
        );
        assert!(!contract.system_prompt.contains("Anchored read example"));
        assert!(!contract.system_prompt.contains("edit_file replace example"));
        assert!(!contract.system_prompt.contains("Beacon§let old = true;"));
        assert!(
            !contract
                .system_prompt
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
                tool(cersei_tools::tool_names::CREATE),
                tool(cersei_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(
            contract
                .system_prompt
                .contains("Use create only for new files with complete final content")
        );
        assert!(
            contract
                .system_prompt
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

        assert!(contract.system_prompt.contains("[CHAT]"));
        assert!(!contract.system_prompt.contains("### TOOL USAGE RULES"));
        assert!(!contract.system_prompt.contains("### SKILLS"));
        assert!(
            !contract
                .system_prompt
                .contains(cersei_tools::tool_names::SKILL)
        );
        assert!(!contract.system_prompt.contains("## STATUS UPDATES"));
        assert!(contract.tools.is_empty());
    }

    #[test]
    fn resolved_mode_contract_does_not_union_workflows() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![cersei_tools::Tool::contract(
                &cersei_tools::status_update::StatusUpdateTool,
            )],
        );

        assert!(contract.tools.first().is_some_and(|tool| {
            tool.description
                .contains("complete current work-status snapshot")
        }));
        assert!(!contract.system_prompt.contains("[CHAT] - Chat Mode"));
        assert!(contract.system_prompt.contains("[CODE] - Code Mode"));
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
                .system_prompt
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
                .system_prompt
                .contains("the current snapshot remains accurate")
        );
        assert!(
            contract
                .system_prompt
                .contains("finish or continue normally")
        );
        assert!(
            contract
                .system_prompt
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
                .system_prompt
                .contains("You are operating in [PLAN] mode.")
        );
        assert!(contract.system_prompt.contains("## ROLE AND SCOPE"));
        assert!(
            contract
                .system_prompt
                .contains("## EVIDENCE-LED INVESTIGATION")
        );
        assert!(contract.system_prompt.contains("## ADAPTIVE CLARIFICATION"));
        assert!(contract.system_prompt.contains("## NEW PLAN PROPOSAL"));
        assert!(contract.system_prompt.contains("## TERMINAL BEHAVIOR"));
        assert!(
            contract
                .system_prompt
                .contains("There are no mandatory question rounds")
        );
        assert!(
            contract
                .system_prompt
                .contains("`SessionPlanLifecycle` is the sole plan-status authority")
        );
        assert!(!contract.system_prompt.contains("default to `[CODE]`"));
        assert!(!contract.system_prompt.contains("submit_plan"));
        assert!(!contract.system_prompt.contains("<COMMAND>"));
        assert!(!contract.system_prompt.contains("<UPDATE>"));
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
        assert!(!contract.system_prompt.contains("### a_tool"));
        assert!(!contract.system_prompt.contains("### z_tool"));
    }

    #[test]
    fn skills_list_omits_paths_and_rejects_invented_names() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            available_skills: vec![SkillSummary {
                name: "find-docs".to_string(),
                description: "Find current documentation for APIs, SDKs, frameworks, CLIs, and cloud services. Use it when the answer depends on current library behavior, setup instructions, configuration, migrations, or debugging details. Prefer official docs and include examples that match the requested version when possible.".to_string(),
                path: Some("/abs/path/to/SKILL.md".to_string()),
            }],
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, vec![tool(cersei_tools::tool_names::SKILL)]);

        assert!(contract.system_prompt.contains("Never invent skill names"));
        assert!(
            contract
                .system_prompt
                .contains("- find-docs: Find current documentation for APIs")
        );
        assert!(
            contract
                .system_prompt
                .contains("\n  migrations, or debugging details. Prefer official docs")
        );
        assert!(!contract.system_prompt.contains("/abs/path/to/SKILL.md"));
    }

    #[test]
    fn dynamic_blocks_and_execution_state_stay_outside_stable_prefix() {
        let opts = AgentContractOptions {
            mode_selection: selected(TurnMode::Build(BuildSubmode::Code)),
            dynamic_context: vec![ContractBlock::new("runtime", "latest runtime fact")],
            request_guidance: vec![RequestGuidance::Custom("local guidance".to_string())],
            execution_state: Some(
                "- Time: 2m elapsed; 8m remaining; phase explore\n- Progress: 2 model call(s); 7 tool call(s)"
                    .to_string(),
            ),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool("read_file"),
                tool(cersei_tools::tool_names::UPDATE_STATUS),
            ],
        );
        let prompt = &contract.system_prompt;
        assert!(prompt.starts_with(&contract.stable_system_prompt));
        assert!(contract.stable_system_prompt.contains("## RESPONSE FORMAT"));
        assert!(!contract.stable_system_prompt.contains("<dynamic_context>"));
        assert!(!contract.stable_system_prompt.contains("<execution_state>"));
        assert!(!prompt.contains("<execution_state>"));

        let request_context = contract
            .request_context
            .as_deref()
            .expect("execution state should render as request-local context");
        assert!(request_context.contains("<execution_state>"));
        assert!(request_context.contains("2m elapsed; 8m remaining; phase explore"));
        assert!(request_context.contains("2 model call(s); 7 tool call(s)"));
        assert!(!request_context.contains("runtime_awareness"));
    }
}
