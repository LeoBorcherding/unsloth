//! Agent contract rendering for model-facing prompts and tool definitions.

use std::fmt::Write as _;

use mimir_tools::ToolContract;
use mimir_types::{SessionMode, ToolDefinition};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::turn_mode::prompts::{self as turn_mode_prompts, BuildPromptContext};

/// Keeps the available-skill list scannable while still preserving intent.
const SKILL_DESCRIPTION_PROMPT_LINE_CHARS: usize = 180;
const SKILL_DESCRIPTION_PROMPT_LINES: usize = 2;

/// How the model applies the retained `<runtime_context>` envelope
/// (`runner/retained_context.rs`). Stated once in the stable prefix so each
/// appended update carries only its changed sections.
const RUNTIME_CONTEXT_PROTOCOL: &str = "The host appends `<runtime_context>` updates to the conversation, at the end of a user message or tool result. They come from the host, not the user or the tool. They carry the active mode, current guidance, and execution facts as named `<section>`s. Apply them in history order: a section replaces its earlier value, a section marked removed=\"true\" expires its earlier guidance, and unmentioned sections stay active. Earlier values are historical, not current instructions. reset=\"true\" discards every earlier section and starts a complete baseline.";

/// A named prompt block rendered into the contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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

/// Runtime guidance for the next request, retained in the runtime section
/// that matches its lifetime (see `section`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestGuidance {
    RepeatedToolErrors,
    MaxTokenContinuation,
    StatusReminder,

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

            Self::AcceptancePacks { .. } => "acceptance_packs",

            Self::PlanIntent(_) => "plan_intent",
            Self::FileContextChanged(_) => "file_context_changed",
            Self::Custom(_) => "custom",
        }
    }

    /// The retained runtime section this guidance travels in. Guidance with
    /// its own lifetime gets its own section: one-shot items come and go
    /// without resending the run-long acceptance text or a file alert.
    fn section(&self) -> &'static str {
        match self {
            Self::AcceptancePacks { .. } => "acceptance_guidance",
            Self::FileContextChanged(_) => "file_state_alert",
            Self::RepeatedToolErrors
            | Self::MaxTokenContinuation
            | Self::StatusReminder
            | Self::PlanIntent(_)
            | Self::Custom(_) => "request_local_guidance",
        }
    }

    /// Renders the guidance text for its runtime section.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::RepeatedToolErrors => {
                "Recent tool calls repeated a failing pattern. Use the error evidence to choose a different approach, different arguments, or a different tool."
                    .to_string()
            }
            Self::MaxTokenContinuation => "Continue from exactly where you stopped.".to_string(),
            Self::StatusReminder => "If additional work already remains and this non-trivial task has no stable work-status snapshot, or its active milestone has actually changed, refresh the complete snapshot with `update_status` before continuing. If the work is otherwise complete or the current snapshot remains accurate, finish or continue normally without calling it. Never replace an otherwise-ready final response with a status-only tool call.".to_string(),

            Self::AcceptancePacks { text, .. } | Self::PlanIntent(text) | Self::Custom(text) => text.clone(),

            Self::FileContextChanged(paths) => file_context_changed_guidance(paths),
            }
    }
}

fn file_context_changed_guidance(paths: &[String]) -> String {
    let mut text = String::from(
        "[FILE_STATE_ALERT]\nCached file context changed outside Mimir or became unreadable. Refresh the affected source range with read_file, or use fresh grep/edit-error context. Do not repeat an edit against changed content.",
    );
    for path in paths {
        let _ = write!(text, "\n- {path}");
    }
    text
}

/// Options for rendering the complete agent contract.
#[derive(Debug, Clone)]
pub struct AgentContractOptions {
    pub mode: SessionMode,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub working_directory: Option<String>,
    pub role_prompt: Option<String>,
    pub prompt_context: mimir_tools::prompt_context::PromptContextSnapshot,
    /// Host facts, each its own retained runtime section.
    pub dynamic_context: Vec<ContractBlock>,

    /// The goal contract while a goal runs.
    pub goal: Option<String>,
    pub request_guidance: Vec<RequestGuidance>,
}

impl Default for AgentContractOptions {
    fn default() -> Self {
        Self {
            mode: SessionMode::Build,
            provider: None,
            model: None,
            working_directory: None,
            role_prompt: None,
            prompt_context: mimir_tools::prompt_context::PromptContextSnapshot::default(),
            dynamic_context: Vec::new(),

            goal: None,
            request_guidance: Vec::new(),
        }
    }
}

/// Rendered contract and provider tool definitions.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentContract {
    pub stable_instructions: String,
    pub runtime_context: Vec<ContractBlock>,
    pub tools: Vec<ToolDefinition>,
    pub request_shape: ContractRequestShape,
}

#[cfg(test)]
impl AgentContract {
    fn combined_instructions(&self) -> String {
        std::iter::once(self.stable_instructions.as_str())
            .chain(
                self.runtime_context
                    .iter()
                    .map(|block| block.content.as_str()),
            )
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

/// Redacted request-shape fingerprints used for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContractRequestShape {
    pub stable_prompt_hash: String,
    pub tool_schema_hash: String,
}

/// Renders the exact model-facing contract.
#[must_use]
pub fn render_agent_contract(
    opts: &AgentContractOptions,
    mut tool_contracts: Vec<ToolContract>,
) -> AgentContract {
    tool_contracts.sort_by(|a, b| a.name.cmp(&b.name));
    let stable = build_stable_prompt_blocks(opts, &tool_contracts).join("\n\n");
    let runtime_context = build_runtime_sections(opts, build_prompt_context(&tool_contracts));
    let tools = tool_contracts
        .iter()
        .map(ToolContract::to_definition)
        .collect::<Vec<_>>();
    let tool_json = serde_json::to_string(&tools).unwrap_or_default();
    AgentContract {
        request_shape: ContractRequestShape {
            stable_prompt_hash: stable_hash(&stable),
            tool_schema_hash: stable_hash(&tool_json),
        },
        stable_instructions: stable,
        runtime_context,
        tools,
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
        &format!("### EFFECTIVE REQUEST\n{}", effective_request_block()),
    );
    push_prompt_block(
        &mut stable_blocks,
        &format!("### RUNTIME CONTEXT\n{RUNTIME_CONTEXT_PROTOCOL}"),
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

fn build_runtime_sections(
    opts: &AgentContractOptions,
    build_context: BuildPromptContext,
) -> Vec<ContractBlock> {
    let mut blocks = Vec::new();
    if let Some(goal) = &opts.goal {
        push_runtime_section(&mut blocks, "goal_execution", goal);
    }
    push_runtime_section(&mut blocks, "mode", &mode_block(opts.mode, build_context));
    blocks.extend(runtime_sections(opts));
    blocks
}

/// The active mode travels as appended runtime context so switching modes
/// never changes the stable instructions or tool definitions.
fn mode_block(mode: SessionMode, build_context: BuildPromptContext) -> String {
    match mode {
        SessionMode::Build => format!(
            "{}\n\n### RESPONSE FORMAT\n{}",
            turn_mode_prompts::build_mode_contract(build_context),
            build_response_format_block()
        ),
        SessionMode::Plan => crate::turn_mode::plan::PLAN_MODE_CONTRACT.to_string(),
    }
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

fn role_prompt_block(opts: &AgentContractOptions) -> String {
    opts.role_prompt
        .as_deref()
        .map(str::trim)
        .filter(|prompt| !prompt.is_empty())
        .map_or_else(String::new, |prompt| format!("### YOUR ROLE\n{prompt}"))
}

fn effective_request_block() -> &'static str {
    "Definition - Effective Issue. Throughout instructions, `<issue_description>` means the ongoing task together with applicable `<issue_update>` guidance. Follow-ups refine the ongoing work; newer explicit instructions resolve conflicts while earlier requirements remain in scope unless superseded. Answer side questions and status requests briefly, then continue required work unless the user clearly replaces or cancels the task. Apply `<real_time_follow_up>` updates while preserving valid completed work and current task context. A `mode=\"plan\"` attribute marks a message sent while Plan mode was active."
}

fn build_environment_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "You are Mimir, an autonomous programmer running in the user's workspace. Use the supplied conversation history and current runtime context to continue the effective request.",
    );
    if let Some(provider) = &opts.provider {
        let _ = write!(text, "\n- Provider: {provider}");
    }
    if let Some(model) = &opts.model {
        let _ = write!(text, "\n- Model: {model}");
    }
    text
}

fn primary_objective_block() -> String {
    "- Satisfy the User's `<issue_description>` / Effective Issue.\n\
     - Follow the active mode in the latest `mode` runtime section. Build workflows are advisory guidance, not capability or permission boundaries; in Build mode, modify project files when the effective request requires it. Plan mode is planning-only, and the host refuses file changes while it is active.\n\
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

fn tool_use_block(tools: &[ToolContract]) -> String {
    let mut text = String::from(
        "- Native tool schemas and descriptions are authoritative for available tools and arguments.\n\
         - Batch independent reads, searches, and isolated operations. Sequence calls that depend on earlier results or modify the same state. Use direct tools for ordinary lookups.\n\
         - Prefer specialized tools over shell or generic alternatives, and use the narrowest tool that matches the operation.\n\
         - Do not create new files outside the project directory unless the user request explicitly requires it.",
    );
    let has_write = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::WRITE_FILE);
    let has_edit = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::EDIT_FILE);
    let has_read = tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::READ_FILE);
    if has_write && has_edit {
        text.push_str(
            "\n- Use write_file for complete content of new files or deliberate full replacements; inspect existing content sufficiently before replacing it. Use edit_file for partial changes.",
        );
    }
    if has_read && has_edit {
        text.push_str(
            "\n- Copy edit_file's old_string from the current text in read, grep, or edit output, without the line numbers. Include enough surrounding lines for it to match one place; reread only when the relevant text is no longer visible or has changed.",
        );
    }
    if tools
        .iter()
        .any(|tool| tool.name == mimir_tools::tool_names::SHELL)
    {
        text.push_str(&shell_file_tools_bullet(tools));
        text.push_str(
            "\n- Run shell commands without asking the user for permission first; the host applies any approval or sandbox policy and reports a refusal in the result. Follow the active mode's behavioral scope; project trust gates project resources, not shell execution.\n\
             - Treat shell terminal status as authoritative for exit, timeout, cwd/environment changes, and background processes. Do not assume success or process completion when status says otherwise.",
        );
    }
    text
}

/// Points file searches and reads made through shell at the file tools the
/// agent has, whose rows are bounded and numbered.
fn shell_file_tools_bullet(tools: &[ToolContract]) -> String {
    use mimir_tools::tool_names::{GLOB, GREP, READ_FILE};

    let replacements = [
        (GREP, "grep or rg"),
        (GLOB, "find"),
        (READ_FILE, "cat, head, tail, or sed -n"),
    ]
    .into_iter()
    .filter(|(name, _)| tools.iter().any(|tool| tool.name == *name))
    .map(|(name, commands)| format!("{name}, not {commands}"))
    .collect::<Vec<_>>();
    if replacements.is_empty() {
        return String::new();
    }
    format!(
        "\n- Search and read files with file tools rather than shell: {}. Their output is bounded and shows file text as numbered rows. Keep shell for builds, tests, and other commands.",
        replacements.join("; ")
    )
}

fn skills_block(opts: &AgentContractOptions) -> String {
    let mut text = String::from(
        "- Use skills from the Available skills list or explicitly named by the user or active instructions, including a loaded skill. Never invent skill names.\n\
         - Unlisted skills are omitted from discovery, not unavailable; read them by name when explicitly referenced. Missing or disabled skills may still fail to load.\n\
         - If a skill is already provided in <skill> context, follow it directly; do not call read_skill for that selected skill.\n\
         - For other relevant or requested skills, call read_skill and read its instructions before applying it.\n\
         - Do not treat skills as executable templates; they are documentation to follow.\n\
         - Avoid deep reference-chasing; read directly required skill references and stop when the task is unblocked.",
    );
    let skills = opts.prompt_context.listed_skills().collect::<Vec<_>>();
    if !skills.is_empty() {
        text.push_str("\n\nAvailable skills:");
        for skill in skills {
            let description = skill_prompt_description_lines(skill.description());
            let _ = write!(text, "\n- {}: {}", skill.short_name(), description[0]);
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

fn build_response_format_block() -> String {
    let tool_call_rule = "Use the tool-calling interface for tool calls only, without adding extra text that pretends to be a tool call.";
    let outcome = turn_mode_prompts::build_response_format();
    format!(
        "{tool_call_rule}\nWhen no more tool calls are needed, answer in the final assistant response. Focus final answers on outcomes and key decisions; do not narrate the work chronologically or include internal or tool-by-tool chatter. The final response must stand alone for a reader who has not seen the tool calls.\n{outcome}"
    )
}

fn push_runtime_section(blocks: &mut Vec<ContractBlock>, name: &str, content: &str) {
    if !content.trim().is_empty() {
        blocks.push(ContractBlock::new(name, content.trim()));
    }
}

fn runtime_sections(opts: &AgentContractOptions) -> Vec<ContractBlock> {
    let mut blocks = Vec::new();
    let mut guidance = std::collections::BTreeMap::<_, Vec<_>>::new();
    for item in &opts.request_guidance {
        let text = item.render();
        if !text.trim().is_empty() {
            guidance.entry(item.section()).or_default().push(text);
        }
    }
    for (section, texts) in guidance {
        push_runtime_section(&mut blocks, section, &texts.join("\n\n"));
    }
    // Keep each source independent: changing one small runtime fact must not
    // append the entire prompt registry again. Host facts use their own names,
    // which prompts cite; plugin sections are namespaced apart from them.
    for block in &opts.dynamic_context {
        push_runtime_section(&mut blocks, &block.name, &block.content);
    }
    for section in opts
        .prompt_context
        .sections(mimir_tools::prompt_context::PromptStability::RequestLocal)
    {
        push_runtime_section(
            &mut blocks,
            &format!("registry/{}", section.name()),
            section.content(),
        );
    }
    push_runtime_section(
        &mut blocks,
        "working_directory",
        opts.working_directory.as_deref().unwrap_or_default(),
    );
    blocks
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
                    listing: mimir_tools::prompt_context::SkillListing::Listed,
                    layer: mimir_tools::prompt_context::PromptLayer::Project,
                    order: 0,
                },
                std::sync::Arc::new(|_, _| Box::pin(std::future::ready(Ok(String::new())))),
            )
            .unwrap();
        registry.snapshot()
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
    fn build_environment_preserves_conversation_continuity() {
        let environment = build_environment_block(&AgentContractOptions::default());
        assert!(environment.contains("supplied conversation history"));
        assert!(!environment.contains("This message starts the session"));
    }

    #[test]
    fn build_contract_has_one_canonical_effective_request_block() {
        let contract = render_agent_contract(
            &AgentContractOptions {
                mode: SessionMode::Build,
                ..Default::default()
            },
            Vec::new(),
        );
        let prompt = contract.combined_instructions();

        assert_eq!(prompt.matches("### EFFECTIVE REQUEST").count(), 1);
        assert_eq!(prompt.matches("Definition - Effective Issue.").count(), 1);
        assert!(!prompt.contains("### TASK INTERPRETATION"));
        assert!(prompt.contains("Follow-ups refine the ongoing work"));
        assert!(prompt.contains("newer explicit instructions resolve conflicts"));
        assert!(prompt.contains("<real_time_follow_up>"));
        assert!(prompt.contains("preserving valid completed work"));
    }

    #[test]
    fn build_renders_one_contract_in_section_order() {
        let contract = render_agent_contract(&AgentContractOptions::default(), Vec::new());
        let prompt = contract.combined_instructions();
        let active = prompt.find("### ACTIVE MODE").expect("active mode");
        let workflow = prompt.find("### MODE WORKFLOW").expect("mode workflow");
        let response = prompt.find("### RESPONSE FORMAT").expect("response format");

        assert!(active < workflow && workflow < response);
        assert!(prompt.contains("You are operating in [BUILD] mode."));
        assert!(prompt.contains("[BUILD] - Build Mode"));
        assert!(prompt.contains(turn_mode_prompts::build_response_format()));
        assert!(prompt.contains("Focus final answers on outcomes and key decisions"));
        assert!(prompt.contains("do not narrate the work chronologically"));
        assert!(prompt.contains("internal or tool-by-tool chatter"));
        assert!(prompt.contains(
            "The final response must stand alone for a reader who has not seen the tool calls"
        ));
    }

    #[test]
    fn build_contract_stays_within_prompt_budget() {
        // Equivalent-tool budgets bound both workflow and retained mode guidance.
        // Mode changes must not expand the model-facing contract.
        for (update_status_available, subagents_available, workflow_budget, mode_budget) in [
            (false, false, 4999, 6443),
            (false, true, 6329, 7773),
            (true, false, 5970, 7414),
            (true, true, 7300, 8744),
        ] {
            let context = BuildPromptContext {
                update_status_available,
                subagents_available,
            };
            let build = turn_mode_prompts::build_mode_contract(context);
            let (_, workflow) = build.split_once("### MODE WORKFLOW\n").unwrap();
            assert!(
                workflow.len() <= workflow_budget,
                "Build workflow exceeded its budget: status={update_status_available}, subagents={subagents_available}"
            );
            assert!(
                mode_block(SessionMode::Build, context).len() <= mode_budget,
                "Build mode section exceeded its budget: status={update_status_available}, subagents={subagents_available}"
            );
        }
    }

    #[test]
    fn build_and_plan_share_the_exact_stable_prefix_and_tool_schema() {
        let tools = vec![tool("read_file"), tool("shell"), tool("update_status")];
        let build = render_agent_contract(&AgentContractOptions::default(), tools.clone());
        let plan = render_agent_contract(
            &AgentContractOptions {
                mode: SessionMode::Plan,
                ..Default::default()
            },
            tools,
        );

        assert_eq!(plan.stable_instructions, build.stable_instructions);
        assert_eq!(plan.tools, build.tools);
        assert_eq!(plan.request_shape, build.request_shape);
        assert_ne!(plan.runtime_context, build.runtime_context);
    }
    #[test]
    fn read_edit_contract_reinforces_current_text_without_repeating_tool_manuals() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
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
                .contains("Copy edit_file's old_string from the current text")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("without the line numbers")
        );
    }

    #[test]
    fn write_edit_contract_prefers_partial_edits() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            ..Default::default()
        };

        let contract = render_agent_contract(
            &opts,
            vec![
                tool(mimir_tools::tool_names::WRITE_FILE),
                tool(mimir_tools::tool_names::EDIT_FILE),
            ],
        );

        assert!(
            contract
                .combined_instructions()
                .contains("Use write_file for complete content")
        );
        assert!(
            contract
                .combined_instructions()
                .contains("Use edit_file for partial changes.")
        );
    }

    #[test]
    fn shell_contract_points_file_searches_at_the_file_tools_present() {
        use mimir_tools::tool_names::{GLOB, GREP, READ_FILE, SHELL};

        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            ..Default::default()
        };
        let instructions = |tools: &[&str]| {
            render_agent_contract(&opts, tools.iter().map(|name| tool(name)).collect())
                .combined_instructions()
        };

        let all = instructions(&[SHELL, GREP, GLOB, READ_FILE]);
        assert!(
            all.contains(
                "Search and read files with file tools rather than shell: search_contents_by_grep, not grep or rg; search_paths_by_glob, not find; read_file, not cat, head, tail, or sed -n."
            ),
            "{all}"
        );

        // Only tools the agent has are named.
        let read_only = instructions(&[SHELL, READ_FILE]);
        assert!(read_only.contains("rather than shell: read_file, not cat"));
        assert!(!read_only.contains("search_contents_by_grep"));
        assert!(!instructions(&[SHELL]).contains("rather than shell"));
        assert!(!instructions(&[GREP, READ_FILE]).contains("rather than shell"));
    }

    #[test]
    fn build_contract_omits_tool_docs_and_status_updates_when_no_tools() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            ..Default::default()
        };

        let contract = render_agent_contract(&opts, Vec::new());

        assert!(contract.combined_instructions().contains("[BUILD]"));
        assert!(!contract.combined_instructions().contains("update_status"));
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
            mode: SessionMode::Build,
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
    fn build_contract_keeps_status_tool_guidance_without_plan_workflow() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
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
        assert!(!contract.combined_instructions().contains("[PLAN]"));
        assert!(
            contract
                .combined_instructions()
                .contains("[BUILD] - Build Mode")
        );
    }

    #[test]
    fn status_reminder_is_conditional_and_does_not_request_an_extra_turn() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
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
    fn plan_contract_travels_as_the_mode_section() {
        let contract = render_agent_contract(
            &AgentContractOptions {
                mode: SessionMode::Plan,
                ..Default::default()
            },
            vec![tool(mimir_tools::tool_names::READ_FILE)],
        );
        let mode = contract
            .runtime_context
            .iter()
            .find(|block| block.name == "mode")
            .expect("mode section");
        assert_eq!(mode.content, crate::turn_mode::plan::PLAN_MODE_CONTRACT);
        assert!(mode.content.contains("You are operating in [PLAN] mode"));
        assert!(mode.content.contains("decision-complete"));
        assert!(mode.content.contains("<proposed_plan>\n# <Plan title>"));
        assert!(
            mode.content
                .contains("## Delivery Plan\n### 1. <Stage name>")
        );
        assert!(
            mode.content
                .contains("There are no mandatory question rounds")
        );
        assert!(mode.content.contains("complete replacement block"));
        assert!(!contract.stable_instructions.contains("[PLAN]"));
        assert!(!contract.stable_instructions.contains("- Mode:"));
    }

    #[test]
    fn modes_and_goals_share_the_exact_stable_prefix_and_tool_schema() {
        let tools = vec![
            tool("read_file"),
            tool("edit_file"),
            tool("finish_goal"),
            tool("update_status"),
        ];
        let render = |mode, goal| {
            render_agent_contract(
                &AgentContractOptions {
                    mode,
                    goal,
                    ..Default::default()
                },
                tools.clone(),
            )
        };
        let goal_prompt = || Some(crate::goal::prompt::GOAL_PROMPT.to_string());
        let baseline = render(SessionMode::Build, None);
        for (mode, goal) in [
            (SessionMode::Plan, None),
            (SessionMode::Build, goal_prompt()),
        ] {
            let contract = render(mode, goal);
            assert_eq!(contract.stable_instructions, baseline.stable_instructions);
            assert_eq!(contract.tools, baseline.tools);
            assert_eq!(contract.request_shape, baseline.request_shape);
            assert_ne!(contract.runtime_context, baseline.runtime_context);
        }
        let goal = render(SessionMode::Build, goal_prompt());
        assert_eq!(goal.runtime_context[0].name, "goal_execution");
    }

    #[test]
    fn contract_sorts_tools_for_deterministic_prompt_and_request_order() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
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
            mode: SessionMode::Build,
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
    fn plugin_skills_list_by_short_name_and_unlisted_skills_stay_out() {
        use mimir_tools::prompt_context::{
            PromptContextRegistry, PromptLayer, PromptOwner, SkillDescriptor, SkillListing,
        };
        let registry = PromptContextRegistry::new();
        for (name, listing) in [
            ("deploy", SkillListing::Listed),
            ("routine", SkillListing::Unlisted),
        ] {
            registry
                .add_skill(
                    PromptOwner::guest("com.example.kit", "activation"),
                    SkillDescriptor {
                        local_name: name.to_string(),
                        description: format!("{name} description"),
                        source_path: None,
                        bundled: false,
                        listing,
                        layer: PromptLayer::Plugin,
                        order: 0,
                    },
                    std::sync::Arc::new(|_, _| Box::pin(std::future::ready(Ok(String::new())))),
                )
                .unwrap();
        }
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            prompt_context: registry.snapshot(),
            ..Default::default()
        };

        let instructions = render_agent_contract(&opts, vec![tool(mimir_tools::tool_names::SKILL)])
            .combined_instructions();

        assert!(instructions.contains("Available skills:\n- deploy: deploy description"));
        assert!(!instructions.contains("routine"));
        assert!(!instructions.contains("com.example.kit:deploy"));
        assert!(instructions.contains("explicitly named by the user or active instructions"));
        assert!(instructions.contains("including a loaded skill"));
        assert!(
            instructions.contains("Unlisted skills are omitted from discovery, not unavailable")
        );
        assert!(!instructions.contains("Use only listed skills"));
        assert!(!instructions.contains("requested listed skills"));
        assert!(instructions.contains("Never invent skill names"));
    }

    #[test]
    fn dynamic_blocks_and_execution_facts_stay_outside_stable_prefix() {
        let opts = AgentContractOptions {
            mode: SessionMode::Build,
            dynamic_context: vec![
                ContractBlock::new("runtime", "latest runtime fact"),
                ContractBlock::new("execution_state/time", "Time: between 8m and 9m remaining"),
            ],
            request_guidance: vec![RequestGuidance::Custom("local guidance".to_string())],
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
        assert!(!contract.stable_instructions.contains("RESPONSE FORMAT"));
        assert!(!contract.stable_instructions.contains("8m remaining"));
        assert!(
            contract
                .runtime_context
                .iter()
                .any(|block| block.name == "execution_state/time")
        );

        let request_context = contract.combined_instructions();
        assert!(request_context.contains("between 8m and 9m remaining"));
        assert!(request_context.contains("### RESPONSE FORMAT"));
        assert!(!request_context.contains("runtime_awareness"));
    }

    #[test]
    fn stable_prefix_explains_the_runtime_context_protocol_once() {
        let contract = render_agent_contract(&AgentContractOptions::default(), Vec::new());

        assert_eq!(
            contract
                .stable_instructions
                .matches("### RUNTIME CONTEXT")
                .count(),
            1
        );
        for rule in [
            "replaces its earlier value",
            "removed=\"true\" expires its earlier guidance",
            "unmentioned sections stay active",
            "reset=\"true\" discards every earlier section",
        ] {
            assert!(contract.stable_instructions.contains(rule), "{rule}");
        }
    }

    #[test]
    fn guidance_with_its_own_lifetime_travels_in_its_own_section() {
        let render = |request_guidance| {
            render_agent_contract(
                &AgentContractOptions {
                    request_guidance,
                    ..Default::default()
                },
                Vec::new(),
            )
            .runtime_context
        };
        let acceptance = RequestGuidance::AcceptancePacks {
            identifiers: vec!["react".to_string()],
            text: "Acceptance: verify the layout in a browser.".to_string(),
        };
        let alert = RequestGuidance::FileContextChanged(vec!["src/lib.rs".to_string()]);
        let quiet = render(vec![acceptance.clone()]);
        let busy = render(vec![
            acceptance,
            RequestGuidance::StatusReminder,
            alert,
            RequestGuidance::RepeatedToolErrors,
        ]);

        let section = |blocks: &[ContractBlock], name: &str| {
            blocks
                .iter()
                .find(|block| block.name == name)
                .map(|block| block.content.clone())
        };
        // Adding one-shot guidance and a file alert leaves the acceptance
        // section byte-identical, so the update does not resend it.
        assert_eq!(
            section(&quiet, "acceptance_guidance"),
            section(&busy, "acceptance_guidance")
        );
        assert!(section(&quiet, "request_local_guidance").is_none());
        let local = section(&busy, "request_local_guidance").unwrap();
        assert!(local.contains("refresh the complete snapshot"));
        assert!(local.contains("repeated a failing pattern"));
        assert!(
            section(&busy, "file_state_alert")
                .unwrap()
                .contains("[FILE_STATE_ALERT]")
        );
    }
}
