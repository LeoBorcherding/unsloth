//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use cersei_tools::ToolContract;
use cersei_types::{SessionMode, ToolDefinition};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[cfg(test)]
use crate::turn_mode::BuildSubmode;
use crate::{
    plan_worker::PlanPromptContext,
    turn_mode::{
        ModeSelection, TurnMode,
        prompts::{self as turn_mode_prompts, BuildPromptContext},
    },
};

/// Keeps the available-skill list scannable while still preserving intent.
const SKILL_DESCRIPTION_PROMPT_LINE_CHARS: usize = 180;
const SKILL_DESCRIPTION_PROMPT_LINES: usize = 2;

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
    RepeatedToolErrors,
    MaxTokenContinuation,
    PreCompactionStatusRefresh,
    ToolOutcome(String),
    PlanIntent(String),
    FileContextChanged(Vec<String>),
    Custom(String),
}

impl ContractNudge {
    /// Stable name for traces and metrics; avoids recording full custom text.
    #[must_use]
    pub fn trace_name(&self) -> &'static str {
        match self {
            Self::StaleStatus => "stale_status",
            Self::RepeatedToolErrors => "repeated_tool_errors",
            Self::MaxTokenContinuation => "max_token_continuation",
            Self::PreCompactionStatusRefresh => "pre_compaction_status_refresh",
            Self::ToolOutcome(_) => "tool_outcome",

            Self::PlanIntent(_) => "plan_intent",
            Self::FileContextChanged(_) => "file_context_changed",
            Self::Custom(_) => "custom",
        }
    }

    /// Renders the nudge as a request-local system block.
    #[must_use]
    pub fn render(&self) -> String {
        self.render_for_prompt(true)
    }

    fn render_for_prompt(&self, update_status_available: bool) -> String {
        match self {
            Self::StaleStatus if update_status_available => {
                "Refresh update_status if it is stale, sending the complete current snapshot with at most one in_progress item.".to_string()
            }
            Self::StaleStatus => String::new(),
            Self::RepeatedToolErrors => {
                "Recent tool calls repeated a failing pattern. Use the error evidence to choose a different approach, different arguments, or a different tool."
                    .to_string()
            }
            Self::MaxTokenContinuation => "Continue from exactly where you stopped.".to_string(),
            Self::PreCompactionStatusRefresh if update_status_available => {
                "Before context compaction, record any important current work status with update_status."
                    .to_string()
            }
            Self::PreCompactionStatusRefresh => {
                "Before context compaction, preserve important current state in concise text.".to_string()
            }
            Self::ToolOutcome(text) => tool_outcome_nudge(text),

            Self::FileContextChanged(paths) => file_context_changed_nudge(paths),
            Self::PlanIntent(text) | Self::Custom(text) => text.clone(),
        }
    }
}

fn file_context_changed_nudge(paths: &[String]) -> String {
    let mut text = String::from(
        "[FILE_STATE_ALERT]\nCached file context for the following file(s) is stale because the files changed outside Mimir or became unreadable after Mimir last observed them. Before modifying any listed file, call read_file with include_anchors=true for the affected range, then use anchors from the current output.",
    );
    for path in paths {
        let _ = write!(text, "\n- {path}");
    }
    text
}

fn tool_outcome_nudge(text: &str) -> String {
    format!("Recent tool outcome guidance:\n{}", text.trim())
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

    Failed,
}

/// Dynamic runtime awareness exposed to the contract.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeAwarenessSnapshot {
    pub current_turn: u32,
    pub max_turns: Option<u32>,
    pub turns_after_current: Option<u32>,
    pub elapsed_seconds: u64,
    pub shell: Option<RuntimeShellAwareness>,
    pub background_processes: Vec<RuntimeBackgroundProcess>,
    pub observations: Vec<RuntimeAwarenessObservation>,
}

/// Shell state visible to runtime awareness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeShellAwareness {
    pub cwd: Option<String>,
    pub exported_env_vars: usize,
    pub removed_env_vars: usize,
}

/// Background shell process visible to runtime awareness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeBackgroundProcess {
    pub pid: u32,
    pub cwd: String,
    pub command: String,
    pub log_path: String,
}

/// Recent tool observation visible to runtime awareness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeAwarenessObservation {
    pub sequence: u64,
    pub kind: String,
    pub tool_name: String,
    pub summary: String,
    pub is_error: bool,
    pub duration_millis: Option<u64>,
    pub paths: Vec<String>,
}

/// Options for rendering the complete agent contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentContractOptions {
    pub mode_selection: ModeSelection,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub working_directory: Option<String>,
    pub effective_request: Option<String>,
    pub subordinate_guidelines: Vec<ContractBlock>,
    pub dynamic_context: Vec<ContractBlock>,

    pub memory_context: Option<String>,
    pub git_status: Option<GitSnapshot>,
    pub mcp_instructions: Vec<ContractBlock>,
    pub status_update: Option<StatusUpdate>,

    pub runtime_awareness: Option<RuntimeAwarenessSnapshot>,
    pub plan_context: PlanPromptContext,
    pub brainstorm_spec_path: Option<String>,
    pub nudges: Vec<ContractNudge>,
    pub has_auto_compact: bool,
    pub available_skills: Vec<SkillSummary>,
}

impl Default for AgentContractOptions {
    fn default() -> Self {
        Self {
            mode_selection: ModeSelection::code_task(),
            provider: None,
            model: None,
            working_directory: None,
            effective_request: None,
            subordinate_guidelines: Vec::new(),
            dynamic_context: Vec::new(),

            memory_context: None,
            git_status: None,
            mcp_instructions: Vec::new(),
            status_update: None,

            runtime_awareness: None,
            plan_context: PlanPromptContext::default(),
            brainstorm_spec_path: None,
            nudges: Vec::new(),
            has_auto_compact: false,
            available_skills: Vec::new(),
        }
    }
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
    pub stable_system_prompt: String,
    pub request_context: Option<String>,
    pub tools: Vec<ToolDefinition>,
    pub tool_contracts: Vec<ToolContract>,
    pub cache_identity: ContractCacheIdentity,
}

/// Stable prompt fingerprints used for automatic prompt-cache family selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
        tool_contracts,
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
    let selection = opts.mode_selection.clone();
    push_markdown_section(&mut stable_blocks, "Role", &role_block(&selection));
    push_markdown_section(
        &mut stable_blocks,
        "Environment",
        &environment_block(opts, &selection),
    );
    push_markdown_section(
        &mut stable_blocks,
        "Guidelines",
        &static_guidelines_block(opts),
    );

    push_prompt_block(&mut stable_blocks, &memory_context_block(opts));
    push_markdown_section(
        &mut stable_blocks,
        "Mode Contract",
        &mode_contract(opts, &selection, BuildPromptContext::default()),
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
        &response_format_block(opts, &selection, BuildPromptContext::default()),
    );
    push_markdown_section(&mut dynamic_blocks, "Git Status", &git_status_block(opts));
    if !opts.nudges.is_empty() {
        push_xml_block(
            &mut dynamic_blocks,
            "request_local_guidance",
            &nudges_block(opts, false),
        );
    }

    push_xml_block(
        &mut dynamic_blocks,
        "dynamic_context",
        &dynamic_context_block(opts),
    );
    push_xml_block(
        &mut dynamic_blocks,
        "effective_request",
        &effective_request_block(opts.effective_request.as_deref()),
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
    let selection = opts.mode_selection.clone();
    let build_context = build_prompt_context(tools);
    let stable_blocks = build_stable_prompt_blocks(opts, tools, &selection, build_context);
    let dynamic_blocks = build_dynamic_prompt_blocks(opts, &selection, build_context);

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
    selection: &ModeSelection,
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
        &guidelines_section_block(&static_guidelines_block(opts)),
    );
    push_prompt_block(&mut stable_blocks, &memory_context_block(opts));
    push_prompt_block(
        &mut stable_blocks,
        &turn_mode_prompts::selection_contract(selection),
    );
    push_prompt_block(
        &mut stable_blocks,
        &turn_mode_prompts::build_interaction_modes_contract(
            selection,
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
    if build_status_updates_allowed(selection, build_context) {
        push_prompt_block(
            &mut stable_blocks,
            &format!("## STATUS UPDATES\n{}", status_updates_block()),
        );
    }
    push_prompt_block(
        &mut stable_blocks,
        &format!(
            "## RESPONSE FORMAT\n{}",
            response_format_block(opts, selection, build_context)
        ),
    );
    stable_blocks
}

fn build_dynamic_prompt_blocks(
    opts: &AgentContractOptions,
    selection: &ModeSelection,
    build_context: BuildPromptContext,
) -> Vec<String> {
    let mut dynamic_blocks = Vec::new();

    let status_updates_allowed = build_status_updates_allowed(selection, build_context);
    if status_updates_allowed {
        push_xml_block(
            &mut dynamic_blocks,
            "current_status",
            &current_status_block(opts),
        );
    }
    push_prompt_block(
        &mut dynamic_blocks,
        &git_status_section_block(&git_status_block(opts)),
    );
    if !opts.nudges.is_empty() {
        push_xml_block(
            &mut dynamic_blocks,
            "request_local_guidance",
            &nudges_block(opts, status_updates_allowed),
        );
    }

    push_xml_block(
        &mut dynamic_blocks,
        "dynamic_context",
        &dynamic_context_block(opts),
    );
    push_xml_block(
        &mut dynamic_blocks,
        "effective_request",
        &effective_request_block(opts.effective_request.as_deref()),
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

fn build_status_updates_allowed(selection: &ModeSelection, context: BuildPromptContext) -> bool {
    context.update_status_available && selection.allows_status_updates()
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

fn role_block(selection: &ModeSelection) -> String {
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

fn effective_request_block(request: Option<&str>) -> String {
    let mut text = String::from(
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
         - Apply the follow-up while preserving valid completed work and the current plan/task context.",
    );
    if let Some(request) = request.filter(|request| !request.trim().is_empty()) {
        let _ = write!(text, "\n\nCurrent request:\n{request}");
    }
    text
}

fn build_environment_block(opts: &AgentContractOptions, selection: &ModeSelection) -> String {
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
    let _ = write!(
        text,
        "\n- Selected-mode set: {}",
        mode_set_for_environment(selection)
    );
    if opts.has_auto_compact {
        text.push_str("\n- Context compaction may summarize old tool output; preserve important facts in concise text.");
    }
    text
}

fn mode_set_for_environment(selection: &ModeSelection) -> String {
    selection
        .modes()
        .iter()
        .map(|mode| format!("[{}]", mode.mode_id()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn primary_objective_block() -> &'static str {
    "- Satisfy the User's `<issue_description>` / Effective Issue.\n\
     - Choose the correct mode and strictly follow its rules.\n\
     - Only modify the codebase when it is truly required, and only in edit-enabled modes (`[CODE]` or `[FAST_CODE]`); `[BRAINSTORM]` may create/update only its Spec file; in all other modes, do not modify the project.\n\
     - Keep the User appropriately informed per mode rules."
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

fn environment_block(opts: &AgentContractOptions, selection: &ModeSelection) -> String {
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
    if selection.session_mode() == SessionMode::Build {
        let _ = writeln!(
            text,
            "- Selected-mode set: {}",
            selection.mode_labels().join(", ")
        );
    }
    if opts.has_auto_compact {
        text.push_str("- Context compaction may summarize old tool output; preserve important facts in concise text.\n");
    }
    text
}

fn mode_contract(
    opts: &AgentContractOptions,
    selection: &ModeSelection,
    build_context: BuildPromptContext,
) -> String {
    match selection.session_mode() {
        SessionMode::Build => turn_mode_prompts::build_selection_contract(
            selection,
            opts.brainstorm_spec_path.as_deref(),
            build_context,
        ),
        SessionMode::Plan => format!(
            "{}\n\n{}",
            turn_mode_prompts::plan_mode_contract(),
            crate::plan_worker::PlanWorker::system_instructions(&opts.plan_context)
        ),
    }
}

fn tool_use_block(tools: &[ToolContract]) -> String {
    let mut text = String::from(
        "- Provider tool schemas and descriptions are authoritative for available tools and arguments.\n\
         - Use specialized tools instead of general ones whenever possible.\n\
         - Use the narrowest tool that matches the operation.\n\
         - Do not create new files outside the project directory unless the user request explicitly requires it.",
    );
    let has_create = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::CREATE);
    let has_edit = tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::EDIT_FILE);
    if has_create && has_edit {
        text.push_str(
            "\n- Use create only for new files with complete final content. For existing source edits, use edit_file with visible anchors.",
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::READ_FILE)
        && tools
            .iter()
            .any(|tool| tool.name == cersei_tools::tool_names::EDIT_FILE)
    {
        text.push_str(
            "\n- Anchored read_file output is the control plane for edit_file. Copy current full-line anchors exactly, including the anchor word and line text.\n\
             - Anchor words are opaque runtime tokens; never invent them from symbols, filenames, or line text. If you cannot see the exact Anchor§line now, call read_file with include_anchors=true.\n\
             - Replacement text is raw final file content; do not include anchor prefixes in replacement text.\n\
             - Prefer one edit_file call with a files array for related independent edits. Keep same-file edits non-overlapping when practical; merge touching ranges into one replace edit.\n\
             - Reread with include_anchors=true only when anchors are stale, missing, or not visible for the affected range.\n\n\
             Anchored read example:\n\
             ```json\n\
             {\"paths\":[\"src/lib.rs\"],\"include_anchors\":true}\n\
             ```\n\
             The output includes anchored lines such as `Beacon§let old = true;`.\n\n\
             edit_file replace example:\n\
             ```json\n\
             {\"files\":[{\"path\":\"src/lib.rs\",\"edits\":[{\"edit_type\":\"replace\",\"anchor\":\"Beacon§let old = true;\",\"end_anchor\":\"Beacon§let old = true;\",\"text\":\"let old = false;\"}]}]}\n\
             ```",
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == cersei_tools::tool_names::SHELL)
    {
        text.push_str(
            "\n- shell follows the active mode contract; use dedicated tools for file viewing, writes, and code discovery.\n- Do not combine special tool work or MCP operations inside terminal commands.",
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

fn status_updates_block() -> String {
    String::from(
        "- Use the `update_status` tool as the single transient work-status surface for non-trivial multi-step Build/implementation work when the selected mode allows status updates.\n\
         - Send a complete current snapshot on each call: concise analysis, all relevant items with step/status, and an optional next_step. Do not maintain a second todo list in plan/spec files unless that file is itself the requested deliverable.\n\
         - Use `update_status` after enough context has been gathered to expose the current work outline/status; update it when the active step, blocker, failure, or verification result changes.\n\
         - Do not perform an extra status update when the task is completed; answer directly in the final assistant response.\n\
         - Do not use `update_status` for few-step tasks. If a quick mode evolves into multi-step work, use `update_status` to inform the User.\n\
         - Keep updates concise: critical findings, decisions, blockers, verified outcomes, structured items, and next step.\n\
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

fn response_format_block(
    _opts: &AgentContractOptions,
    selection: &ModeSelection,
    context: BuildPromptContext,
) -> String {
    match selection.session_mode() {
        SessionMode::Build => {
            let tool_call_rule = if context.update_status_available {
                "Use the tool-calling interface for tool calls only, without adding extra text that pretends to be a tool call. Use `update_status` for progress only when the selected mode allows it."
            } else {
                "Use the tool-calling interface for tool calls only, without adding extra text that pretends to be a tool call."
            };
            let formats = selection
                .modes()
                .iter()
                .filter_map(|mode| match mode {
                    TurnMode::Build(submode) => Some(format!(
                        "- [{}]: {}",
                        submode.mode_id(),
                        turn_mode_prompts::build_response_format(*submode)
                    )),
                    TurnMode::Plan => None,
                })
                .collect::<Vec<_>>();
            let outcome = if formats.len() == 1 {
                formats
                    .first()
                    .and_then(|format| format.split_once(": "))
                    .map_or_else(String::new, |(_, text)| text.to_string())
            } else {
                format!(
                    "Use the final response format for the selected mode contract you choose:\n{}",
                    formats.join("\n")
                )
            };
            format!(
                "{tool_call_rule}\nWhen no more tool calls are needed, answer in the final assistant response.\n{outcome}"
            )
        }
        SessionMode::Plan => {
            "Finish with a Plan Mode terminal tool: call `submit` with a structured plan, call `submit` without parameters for an active edited plan artifact, or call `intermediate_answer` for a side question that does not change the plan.".to_string()
        }
    }
}

fn memory_context_block(opts: &AgentContractOptions) -> String {
    opts.memory_context.clone().unwrap_or_default()
}

fn runtime_awareness_block(opts: &AgentContractOptions) -> String {
    let Some(snapshot) = &opts.runtime_awareness else {
        return String::new();
    };

    let mut text = String::new();
    let _ = write!(
        text,
        "- Run: turn {}{}; elapsed {}s",
        snapshot.current_turn,
        snapshot
            .max_turns
            .map(|max_turns| format!("/{max_turns}"))
            .unwrap_or_default(),
        snapshot.elapsed_seconds
    );
    if let Some(turns_after_current) = snapshot.turns_after_current {
        let _ = write!(text, "; turns_after_current {turns_after_current}");
    }
    text.push('\n');

    if let Some(shell) = &snapshot.shell {
        let cwd = shell.cwd.as_deref().unwrap_or("<workspace>");
        let _ = writeln!(
            text,
            "- Shell: cwd {cwd}; exported_env_vars {}; removed_env_vars {}",
            shell.exported_env_vars, shell.removed_env_vars
        );
    }

    if !snapshot.background_processes.is_empty() {
        text.push_str("- Background processes:");
        for process in &snapshot.background_processes {
            let _ = write!(
                text,
                "\n  - pid {} cwd {} command: {} log: {}",
                process.pid, process.cwd, process.command, process.log_path
            );
        }
        text.push('\n');
    }

    if !snapshot.observations.is_empty() {
        text.push_str("- Recent runtime observations:");
        for observation in &snapshot.observations {
            let error = if observation.is_error { " error" } else { "" };
            let duration = observation
                .duration_millis
                .map(|duration| format!(" {duration}ms"))
                .unwrap_or_default();
            let _ = write!(
                text,
                "\n  - #{} {}:{}{}{} — {}",
                observation.sequence,
                observation.kind,
                observation.tool_name,
                duration,
                error,
                observation.summary
            );
            if !observation.paths.is_empty() {
                let _ = write!(text, " paths: {}", observation.paths.join(", "));
            }
        }
        text.push('\n');
    }

    text.trim_end().to_string()
}
fn request_context_block(opts: &AgentContractOptions) -> Option<String> {
    let mut blocks = Vec::new();
    push_xml_block(
        &mut blocks,
        "runtime_awareness",
        &runtime_awareness_block(opts),
    );
    if blocks.is_empty() {
        None
    } else {
        Some(blocks.join("\n\n"))
    }
}

fn dynamic_context_block(opts: &AgentContractOptions) -> String {
    let mut text = String::new();
    for block in &opts.mcp_instructions {
        push_source_block(&mut text, &format!("mcp: {}", block.name), &block.content);
    }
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

fn nudges_block(opts: &AgentContractOptions, update_status_available: bool) -> String {
    opts.nudges
        .iter()
        .map(|nudge| nudge.render_for_prompt(update_status_available))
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
    fn build_contract_uses_mimir_style_sections_and_tool_definitions() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
            working_directory: Some("/repo".to_string()),
            ..Default::default()
        };
        let contract = render_agent_contract(&opts, vec![tool("read_file")]);

        assert!(contract.system_prompt.contains("## ENVIRONMENT"));
        assert!(contract.system_prompt.contains("### PRIMARY OBJECTIVE"));
        assert!(contract.system_prompt.contains("### TASK INTERPRETATION"));
        assert!(contract.system_prompt.contains("### MODE SELECTION PRIMER"));
        assert!(
            contract
                .system_prompt
                .contains("### INTERACTION MODES & WORKFLOW")
        );
        assert!(contract.system_prompt.contains("### TOOL USAGE RULES"));
        let mode_selection = contract
            .system_prompt
            .find("### MODE SELECTION PRIMER")
            .expect("mode selection primer should render");
        let tool_rules = contract
            .system_prompt
            .find("### TOOL USAGE RULES")
            .expect("tool rules should render");
        let workflow = contract
            .system_prompt
            .find("### INTERACTION MODES & WORKFLOW")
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
        assert!(contract.system_prompt.contains("Selected-mode set: [CODE]"));
        assert!(contract.system_prompt.contains("<real_time_follow_up>"));
        assert!(contract.system_prompt.contains("Provider tool schemas"));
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
    fn read_edit_contract_keeps_anchor_examples_compact() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool(cersei_tools::tool_names::READ_FILE),
                tool(cersei_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(contract.system_prompt.contains("Anchored read example"));
        assert!(contract.system_prompt.contains("include_anchors"));
        assert!(contract.system_prompt.contains("edit_file replace example"));
        assert!(contract.system_prompt.contains("Beacon§let old = true;"));
        assert!(
            contract
                .system_prompt
                .contains("Anchor words are opaque runtime tokens")
        );
        assert!(
            contract
                .system_prompt
                .contains("do not include anchor prefixes in replacement text")
        );
        assert!(
            contract
                .system_prompt
                .contains("Keep same-file edits non-overlapping when practical")
        );
    }

    #[test]
    fn create_edit_contract_prefers_anchored_source_edits() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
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
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Chat)),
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
    fn multi_mode_contract_uses_selected_mode_set_for_status_and_response_format() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::new(vec![
                TurnMode::Build(BuildSubmode::Chat),
                TurnMode::Build(BuildSubmode::AdvancedChat),
                TurnMode::Build(BuildSubmode::Code),
            ]),
            ..Default::default()
        };

        let contract =
            render_agent_contract(&opts, vec![tool(cersei_tools::tool_names::UPDATE_STATUS)]);

        assert!(contract.system_prompt.contains("## STATUS UPDATES"));
        assert!(
            contract
                .system_prompt
                .contains("single transient work-status surface")
        );
        assert!(
            contract.system_prompt.contains(
                "Use the final response format for the selected mode contract you choose"
            )
        );
        assert!(contract.system_prompt.contains("- [CHAT]: Answer directly"));
        assert!(
            contract
                .system_prompt
                .contains("- [CODE]: Final responses should be concise")
        );
    }

    #[test]
    fn status_nudges_do_not_mention_unavailable_update_status() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::code_task(),
            nudges: vec![
                ContractNudge::StaleStatus,
                ContractNudge::PreCompactionStatusRefresh,
            ],
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(
            contract
                .system_prompt
                .contains("preserve important current state in concise text")
        );
        assert!(
            !contract
                .system_prompt
                .contains("Refresh update_status if it is stale")
        );
        assert!(
            !contract
                .system_prompt
                .contains("record any important current state with update_status")
        );
    }

    #[test]
    fn status_nudges_render_update_status_when_tool_available() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::code_task(),
            nudges: vec![
                ContractNudge::StaleStatus,
                ContractNudge::PreCompactionStatusRefresh,
            ],
            ..Default::default()
        };

        let contract =
            render_agent_contract(&opts, vec![tool(cersei_tools::tool_names::UPDATE_STATUS)]);

        assert!(
            contract
                .system_prompt
                .contains("Refresh update_status if it is stale")
        );
        assert!(
            contract
                .system_prompt
                .contains("record any important current work status with update_status")
        );
    }

    #[test]
    fn tool_outcome_nudges_render_as_request_local_guidance() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::code_task(),
            nudges: vec![ContractNudge::ToolOutcome(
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
        assert_eq!(opts.nudges[0].trace_name(), "tool_outcome");
    }

    #[test]
    fn plan_contract_includes_plan_mode_preamble() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Plan),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(
            contract
                .system_prompt
                .contains("You are operating in [PLAN] mode.")
        );
        assert!(!contract.system_prompt.contains("default to `[CODE]`"));
        assert!(contract.system_prompt.contains("## OBJECTIVE"));
        assert!(contract.system_prompt.contains("Use the submit tool"));
        assert!(!contract.system_prompt.contains("submit_plan"));
    }

    #[test]
    fn contract_sorts_tools_for_deterministic_prompt_and_request_order() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, vec![tool("z_tool"), tool("a_tool")]);

        assert_eq!(contract.tool_contracts[0].name, "a_tool");
        assert_eq!(contract.tool_contracts[1].name, "z_tool");
        assert_eq!(contract.tools[0].name, "a_tool");
        assert_eq!(contract.tools[1].name, "z_tool");
        assert!(!contract.system_prompt.contains("### a_tool"));
        assert!(!contract.system_prompt.contains("### z_tool"));
    }

    #[test]
    fn skills_list_omits_paths_and_rejects_invented_names() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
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
    fn dynamic_blocks_render_after_stable_prefix() {
        let opts = AgentContractOptions {
            mode_selection: ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
            effective_request: Some("Implement cache support".to_string()),
            dynamic_context: vec![ContractBlock::new("runtime", "latest runtime fact")],
            status_update: Some(StatusUpdate {
                analysis: Some("working".to_string()),
                ..Default::default()
            }),
            nudges: vec![ContractNudge::Custom("local nudge".to_string())],

            runtime_awareness: Some(RuntimeAwarenessSnapshot {
                current_turn: 2,
                max_turns: Some(5),
                turns_after_current: Some(3),
                elapsed_seconds: 12,
                observations: vec![RuntimeAwarenessObservation {
                    sequence: 7,
                    kind: "shell".to_string(),
                    tool_name: "shell".to_string(),
                    summary: "shell completed: cargo test".to_string(),
                    is_error: false,
                    duration_millis: Some(1200),
                    paths: Vec::new(),
                }],
                ..Default::default()
            }),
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
        assert!(!contract.stable_system_prompt.contains("<current_status>"));
        assert!(!contract.stable_system_prompt.contains("<dynamic_context>"));

        assert!(
            !contract
                .stable_system_prompt
                .contains("<runtime_awareness>")
        );

        let response = prompt
            .find("## RESPONSE FORMAT")
            .expect("stable response format should render");
        let status = prompt
            .find("<current_status>")
            .expect("status should render dynamically");
        let nudge = prompt
            .find("<request_local_guidance>")
            .expect("nudge should render dynamically");

        assert!(!prompt.contains("<runtime_awareness>"));
        let request_context = contract
            .request_context
            .as_deref()
            .expect("runtime awareness should render as request-local context");
        let dynamic = prompt
            .find("<dynamic_context>")
            .expect("dynamic context should render dynamically");
        let effective = prompt
            .find("<effective_request>")
            .expect("effective request should render dynamically");

        assert!(response < status);
        assert!(status < nudge);
        assert!(nudge < dynamic);
        assert!(request_context.contains("<runtime_awareness>"));
        assert!(request_context.contains("turn 2/5"));
        assert!(request_context.contains("turns_after_current 3"));
        assert!(request_context.contains("#7 shell:shell 1200ms"));
        assert!(dynamic < effective);
    }
}
