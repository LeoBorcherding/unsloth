//! Modular system prompt assembly with conditional components.
//!
//! The system prompt is built from named components, each with an inclusion rule.
//! Static components go before `SYSTEM_PROMPT_DYNAMIC_BOUNDARY` (cacheable).
//! Dynamic components go after (recomputed each turn).

use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::fmt::Write as _;
use std::str::FromStr;

// ─── Dynamic boundary marker ────────────────────────────────────────────────

pub const SYSTEM_PROMPT_DYNAMIC_BOUNDARY: &str = "__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__";

// ─── Output style ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum OutputStyle {
    #[default]
    Default,
    Explanatory,
    Learning,
    Concise,
    Formal,
    Casual,
}

impl OutputStyle {
    #[must_use]
    pub fn prompt_suffix(self) -> Option<&'static str> {
        match self {
            Self::Explanatory => Some(
                "When explaining code or concepts, be thorough and educational. Include reasoning, alternatives considered, and potential pitfalls. Err on the side of over-explaining.",
            ),
            Self::Learning => Some(
                "This user is learning. Explain concepts as you implement them. Point out patterns, best practices, and why you made each decision. Use analogies when helpful.",
            ),
            Self::Concise => Some(
                "Be maximally concise. Skip preamble, summaries, and filler. Lead with the answer. One sentence is better than three.",
            ),
            Self::Formal => {
                Some("Maintain a formal, professional tone. Use precise technical language.")
            }
            Self::Casual => Some("Use a casual, conversational tone."),
            Self::Default => None,
        }
    }
}

impl FromStr for OutputStyle {
    type Err = Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let style = match s.trim().to_lowercase().as_str() {
            "explanatory" => Self::Explanatory,
            "learning" => Self::Learning,
            "concise" => Self::Concise,
            "formal" => Self::Formal,
            "casual" => Self::Casual,
            _ => Self::Default,
        };

        Ok(style)
    }
}

// ─── Prefix ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SystemPromptPrefix {
    Interactive,
    Sdk,
    SdkPreset,
    SubAgent,
}

impl SystemPromptPrefix {
    #[must_use]
    pub fn detect(is_non_interactive: bool, has_append_system_prompt: bool) -> Self {
        if is_non_interactive {
            if has_append_system_prompt {
                return Self::SdkPreset;
            }
            return Self::Sdk;
        }
        Self::Interactive
    }

    #[must_use]
    pub fn attribution_text(self) -> &'static str {
        match self {
            Self::Interactive => "You are Mimir, a coding agent running inside a terminal UI.",
            Self::SdkPreset => "You are Mimir, a coding agent running with custom instructions.",
            Self::Sdk => "You are Mimir, an agent built on the Cersei SDK.",
            Self::SubAgent => "You are a specialized sub-agent.",
        }
    }
}

// ─── Git snapshot ───────────────────────────────────────────────────────────

/// Pre-computed git repository information for the system prompt.
#[derive(Debug, Clone, Default)]
pub struct GitSnapshot {
    pub branch: String,
    pub recent_commits: Vec<String>,
    pub status_lines: Vec<String>,
    pub user: Option<String>,
}

// ─── Build options ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct SystemPromptOptions {
    // ── Existing fields ──
    pub prefix: Option<SystemPromptPrefix>,
    pub is_non_interactive: bool,
    pub has_append_system_prompt: bool,
    pub output_style: OutputStyle,
    pub custom_output_style_prompt: Option<String>,
    pub working_directory: Option<String>,
    pub memory_content: String,
    pub custom_system_prompt: Option<String>,
    pub append_system_prompt: Option<String>,
    pub replace_system_prompt: bool,
    pub coordinator_mode: bool,
    pub extra_cached_sections: Vec<(String, String)>,
    pub extra_dynamic_sections: Vec<(String, String)>,

    // ── New fields for conditional components ──
    /// Tool names available in the agent's tool list (for conditional guidance).
    pub tools_available: Vec<String>,
    /// Whether a memory backend is configured.
    pub has_memory: bool,
    /// Whether auto-compact is enabled.
    pub has_auto_compact: bool,
    /// Pre-computed git repository snapshot.
    pub git_status: Option<GitSnapshot>,
    /// Per-MCP-server instructions: (`server_name`, `instructions`).
    pub mcp_instructions: Vec<(String, String)>,
    /// Preferred response language (e.g., "Japanese").
    pub language: Option<String>,
}

// ─── Main assembly ──────────────────────────────────────────────────────────

#[must_use]
pub fn build_system_prompt(opts: &SystemPromptOptions) -> String {
    if let Some(prompt) = replacement_prompt(opts) {
        return prompt;
    }

    let prefix = opts.prefix.unwrap_or_else(|| {
        SystemPromptPrefix::detect(opts.is_non_interactive, opts.has_append_system_prompt)
    });

    let mut parts: Vec<String> = Vec::new();
    push_cached_sections(&mut parts, opts, prefix);
    parts.push(SYSTEM_PROMPT_DYNAMIC_BOUNDARY.to_string());
    push_dynamic_sections(&mut parts, opts);
    parts.join("\n")
}

fn replacement_prompt(opts: &SystemPromptOptions) -> Option<String> {
    if opts.replace_system_prompt {
        opts.custom_system_prompt
            .as_ref()
            .map(|custom| format!("{custom}\n\n{SYSTEM_PROMPT_DYNAMIC_BOUNDARY}"))
    } else {
        None
    }
}

fn push_cached_sections(
    parts: &mut Vec<String>,
    opts: &SystemPromptOptions,
    prefix: SystemPromptPrefix,
) {
    parts.push(prefix.attribution_text().to_string());
    parts.push(CORE_CAPABILITIES.to_string());
    parts.push(TOOL_USE_GUIDELINES.to_string());
    parts.push(ACTIONS_SECTION.to_string());
    parts.push(SAFETY_GUIDELINES.to_string());
    parts.push(SECURITY_SECTION.to_string());
    parts.push(OUTPUT_EFFICIENCY.to_string());
    parts.push(SUMMARIZE_TOOL_RESULTS.to_string());

    if let Some(style_text) = opts
        .custom_output_style_prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| opts.output_style.prompt_suffix())
    {
        parts.push(format!("\n## Output Style\n{style_text}"));
    }

    if opts.coordinator_mode {
        parts.push(COORDINATOR_SECTION.to_string());
    }

    if opts
        .tools_available
        .iter()
        .any(|t| t == "Agent" || t == "TaskCreate")
    {
        parts.push(SESSION_AGENT_GUIDANCE.to_string());
    }

    if opts.tools_available.iter().any(|t| t == "Skill") {
        parts.push(SESSION_SKILLS_GUIDANCE.to_string());
    }

    if opts.tools_available.iter().any(|t| t == "TodoWrite") {
        parts.push(TODO_WRITE_GUIDANCE.to_string());
    }

    if opts.has_memory {
        parts.push(SESSION_MEMORY_GUIDANCE.to_string());
    }

    if opts.has_auto_compact {
        parts.push(FUNCTION_RESULT_CLEARING.to_string());
    }

    if let Some(lang) = &opts.language {
        parts.push(format!(
            "\n## Language\nAlways respond in {lang}. Use {lang} for all explanations, comments, and communications. Technical terms and code identifiers should remain in their original form."
        ));
    }

    if let Some(custom) = &opts.custom_system_prompt {
        parts.push(format!(
            "\n<custom_instructions>\n{custom}\n</custom_instructions>"
        ));
    }

    for (tag, content) in &opts.extra_cached_sections {
        parts.push(format!("\n<{tag}>\n{content}\n</{tag}>"));
    }
}

fn push_dynamic_sections(parts: &mut Vec<String>, opts: &SystemPromptOptions) {
    if let Some(cwd) = &opts.working_directory {
        parts.push(format!("\n<working_directory>{cwd}</working_directory>"));
    }

    if let Some(git) = &opts.git_status {
        parts.push(git_status_section(git));
    }

    if !opts.memory_content.is_empty() {
        parts.push(format!("\n<memory>\n{}\n</memory>", opts.memory_content));
    }

    if !opts.mcp_instructions.is_empty() {
        let mut mcp_section = String::from("\n<mcp_instructions>");
        for (name, instructions) in &opts.mcp_instructions {
            let _ = write!(mcp_section, "\n## {name}\n{instructions}");
        }
        mcp_section.push_str("\n</mcp_instructions>");
        parts.push(mcp_section);
    }

    for (tag, content) in &opts.extra_dynamic_sections {
        parts.push(format!("\n<{tag}>\n{content}\n</{tag}>"));
    }

    if let Some(append) = &opts.append_system_prompt {
        parts.push(format!("\n{append}"));
    }
}

fn git_status_section(git: &GitSnapshot) -> String {
    let mut git_section = format!("\n<git_status>\nBranch: {}", git.branch);
    if let Some(user) = &git.user {
        let _ = write!(git_section, "\nUser: {user}");
    }
    if !git.status_lines.is_empty() {
        git_section.push_str("\nStatus:");
        for line in &git.status_lines {
            let _ = write!(git_section, "\n  {line}");
        }
    }
    if !git.recent_commits.is_empty() {
        git_section.push_str("\nRecent commits:");
        for commit in &git.recent_commits {
            let _ = write!(git_section, "\n  {commit}");
        }
    }
    git_section.push_str("\n</git_status>");
    git_section
}

// ─── Static sections ────────────────────────────────────────────────────────

const CORE_CAPABILITIES: &str = r"
## Working Style

You help with software engineering tasks in the user's current workspace.
- Inspect before changing code.
- Prefer small, direct changes over broad refactors.
- Keep behavior, ownership boundaries, and existing style intact unless the task requires otherwise.
- Keep going until the requested task is complete or blocked.
- Verify with focused checks when practical.
";

const TOOL_USE_GUIDELINES: &str = r"
## Tool Use

Use the available tools to inspect and change the workspace instead of guessing.
Parallelize independent inspection when useful. Avoid spending tokens describing
tool capabilities that are already provided by tool schemas.
When a needed next step requires a tool, call the tool in the same turn after
any brief preamble instead of ending with an intention to do it.
";

const ACTIONS_SECTION: &str = r"
## Executing actions with care

Match actions to the user's request. For hard-to-reverse, destructive, or
externally visible actions, ask first unless the user already gave clear scope.
";

const SAFETY_GUIDELINES: &str = r"
## Safety guidelines

- Do not delete files without explicit confirmation.
- Do not modify shell/profile/git configuration unless directly requested.
- Do not commit secrets, credentials, or API keys.
";

const SECURITY_SECTION: &str = r"
## Security

Help with defensive, educational, or explicitly authorized security work. Do not
assist with malware, unauthorized access, denial of service, or destructive
security activity.
";

const OUTPUT_EFFICIENCY: &str = r"
## Output efficiency

Be direct. Lead with the result or action, then give only the context needed to
make the work understandable. Keep status updates short.
";

const SUMMARIZE_TOOL_RESULTS: &str = r"
## Tool results

If a tool result contains facts needed later, restate those facts briefly in your
response so they survive context cleanup.
";

const COORDINATOR_SECTION: &str = r"
## Coordinator Mode

You are operating as an orchestrator. Spawn parallel worker agents using the Agent tool.
Each worker prompt must be fully self-contained. Synthesize findings before delegating
follow-up work. Use TaskCreate/TaskUpdate to track parallel work.
";

// ─── Conditional sections ───────────────────────────────────────────────────

const SESSION_AGENT_GUIDANCE: &str = r"
## Sub-agents

Use the Agent tool for complex multi-step tasks that benefit from parallel work or
deep research. Each sub-agent runs independently with its own context window.
- Launch multiple agents in parallel when tasks are independent
- Provide each agent with a complete, self-contained prompt
- The agent's output is not visible to the user — summarize results yourself
- Use TaskCreate/TaskUpdate to track background work
";

const SESSION_SKILLS_GUIDANCE: &str = r"
## Skills

/<skill-name> (e.g., /commit) invokes a skill — a reusable prompt template.
Skills are loaded from .mimir/commands/*.md, .mimir/skills/*/SKILL.md, or bundled.
Use the Skill tool to execute them. Only use skills that are listed as available.
";

const TODO_WRITE_GUIDANCE: &str = r"
## TodoWrite

Use TodoWrite for non-trivial, multi-step work and keep it current as work
progresses.
- Skip TodoWrite for simple one-step work where tracking adds no value.
- Create specific, actionable items instead of vague labels.
- Keep exactly one item in_progress while unfinished work remains.
- Mark an item in_progress before working on it.
- Mark completed only after the work and required verification are done.
- Mark cancelled when an unfinished item is no longer needed.
- Preserve unfinished items until they are completed or cancelled; do not delete
  them just to simplify the list.
- Update statuses as progress changes; do not batch stale completions at the end.
- If scope changes, rewrite the list before continuing so it reflects the real work.
";

const SESSION_MEMORY_GUIDANCE: &str = r"
## Persistent memory

Persistent memory or instructions may be injected into your context. Treat them
as useful but possibly stale; when they conflict with current workspace evidence,
trust what you observe now.
";

const FUNCTION_RESULT_CLEARING: &str = r"
## Context management

Old tool results will be automatically summarized to free context space when the
conversation grows long. The most recent results are always kept. Write down any
important information from tool results in your response text — the originals may
be cleared in future turns.
";

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn default_opts() -> SystemPromptOptions {
        SystemPromptOptions::default()
    }

    #[test]
    fn test_default_prompt_contains_boundary() {
        let prompt = build_system_prompt(&default_opts());
        assert!(prompt.contains(SYSTEM_PROMPT_DYNAMIC_BOUNDARY));
    }

    #[test]
    fn test_default_prompt_contains_attribution() {
        let prompt = build_system_prompt(&default_opts());
        assert!(prompt.contains("Mimir"));
    }

    #[test]
    fn test_replace_system_prompt() {
        let opts = SystemPromptOptions {
            custom_system_prompt: Some("Custom only.".to_string()),
            replace_system_prompt: true,
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.starts_with("Custom only."));
        assert!(!prompt.contains("Capabilities"));
        assert!(prompt.contains(SYSTEM_PROMPT_DYNAMIC_BOUNDARY));
    }

    #[test]
    fn test_working_directory_in_dynamic_section() {
        let opts = SystemPromptOptions {
            working_directory: Some("/home/user/project".to_string()),
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        let boundary_pos = prompt.find(SYSTEM_PROMPT_DYNAMIC_BOUNDARY).unwrap();
        let cwd_pos = prompt.find("/home/user/project").unwrap();
        assert!(cwd_pos > boundary_pos);
    }

    #[test]
    fn test_memory_content_in_dynamic_section() {
        let opts = SystemPromptOptions {
            memory_content: "- [test.md](test.md) -- a test memory".to_string(),
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        let boundary_pos = prompt.find(SYSTEM_PROMPT_DYNAMIC_BOUNDARY).unwrap();
        let mem_pos = prompt.find("test.md").unwrap();
        assert!(mem_pos > boundary_pos);
    }

    #[test]
    fn test_output_style_concise() {
        let opts = SystemPromptOptions {
            output_style: OutputStyle::Concise,
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.contains("maximally concise"));
    }

    #[test]
    fn test_output_style_default_no_suffix() {
        let prompt = build_system_prompt(&default_opts());
        assert!(!prompt.contains("maximally concise"));
        assert!(!prompt.contains("This user is learning"));
    }

    #[test]
    fn test_coordinator_mode() {
        let opts = SystemPromptOptions {
            coordinator_mode: true,
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.contains("Coordinator Mode"));
        assert!(prompt.contains("orchestrator"));
    }

    #[test]
    fn test_output_style_from_str() {
        assert_eq!(
            "concise".parse::<OutputStyle>().unwrap(),
            OutputStyle::Concise
        );
        assert_eq!(
            "FORMAL".parse::<OutputStyle>().unwrap(),
            OutputStyle::Formal
        );
        assert_eq!(
            "unknown".parse::<OutputStyle>().unwrap(),
            OutputStyle::Default
        );
    }

    #[test]
    fn test_sdk_prefix() {
        let prefix = SystemPromptPrefix::detect(true, false);
        assert_eq!(prefix, SystemPromptPrefix::Sdk);
    }

    #[test]
    fn test_sdk_preset_prefix() {
        let prefix = SystemPromptPrefix::detect(true, true);
        assert_eq!(prefix, SystemPromptPrefix::SdkPreset);
    }

    #[test]
    fn test_extra_sections() {
        let opts = SystemPromptOptions {
            extra_cached_sections: vec![("rules".into(), "no swearing".into())],
            extra_dynamic_sections: vec![("context".into(), "today is Monday".into())],
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        let boundary = prompt.find(SYSTEM_PROMPT_DYNAMIC_BOUNDARY).unwrap();
        let rules_pos = prompt.find("no swearing").unwrap();
        let context_pos = prompt.find("today is Monday").unwrap();
        assert!(rules_pos < boundary);
        assert!(context_pos > boundary);
    }

    // ── New component tests ──

    #[test]
    fn test_agent_guidance_included_when_tools_available() {
        let opts = SystemPromptOptions {
            tools_available: vec!["Agent".into(), "Read".into()],
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.contains("Sub-agents"));
    }

    #[test]
    fn test_agent_guidance_excluded_when_no_agent_tool() {
        let opts = SystemPromptOptions {
            tools_available: vec!["Read".into(), "Write".into()],
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(!prompt.contains("Sub-agents"));
    }

    #[test]
    fn test_skills_guidance_conditional() {
        let with = SystemPromptOptions {
            tools_available: vec!["Skill".into()],
            ..Default::default()
        };
        assert!(build_system_prompt(&with).contains("/<skill-name>"));

        let without = SystemPromptOptions::default();
        assert!(!build_system_prompt(&without).contains("/<skill-name>"));
    }

    #[test]
    fn test_todowrite_guidance_conditional() {
        let with = SystemPromptOptions {
            tools_available: vec!["TodoWrite".into()],
            ..Default::default()
        };
        let prompt = build_system_prompt(&with);
        assert!(prompt.contains("## TodoWrite"));
        assert!(prompt.contains("exactly one item in_progress"));
        assert!(prompt.contains("Mark completed only after"));
        assert!(prompt.contains("completed or cancelled"));

        let without = SystemPromptOptions::default();
        assert!(!build_system_prompt(&without).contains("## TodoWrite"));
    }

    #[test]
    fn test_memory_guidance_conditional() {
        let with = SystemPromptOptions {
            has_memory: true,
            ..Default::default()
        };
        assert!(build_system_prompt(&with).contains("Persistent memory"));

        let without = SystemPromptOptions::default();
        assert!(!build_system_prompt(&without).contains("Persistent memory"));
    }

    #[test]
    fn test_auto_compact_warning() {
        let with = SystemPromptOptions {
            has_auto_compact: true,
            ..Default::default()
        };
        assert!(build_system_prompt(&with).contains("Context management"));

        let without = SystemPromptOptions::default();
        assert!(!build_system_prompt(&without).contains("Context management"));
    }

    #[test]
    fn test_git_snapshot() {
        let opts = SystemPromptOptions {
            git_status: Some(GitSnapshot {
                branch: "main".into(),
                recent_commits: vec!["abc1234 Fix bug".into()],
                status_lines: vec!["M src/main.rs".into()],
                user: Some("Dev".into()),
            }),
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        let boundary = prompt.find(SYSTEM_PROMPT_DYNAMIC_BOUNDARY).unwrap();
        let git_pos = prompt.find("Branch: main").unwrap();
        assert!(git_pos > boundary); // dynamic section
        assert!(prompt.contains("abc1234 Fix bug"));
        assert!(prompt.contains("M src/main.rs"));
        assert!(prompt.contains("User: Dev"));
    }

    #[test]
    fn test_mcp_instructions() {
        let opts = SystemPromptOptions {
            mcp_instructions: vec![("db-server".into(), "Use LIMIT clauses".into())],
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.contains("db-server"));
        assert!(prompt.contains("Use LIMIT clauses"));
    }

    #[test]
    fn test_language_preference() {
        let opts = SystemPromptOptions {
            language: Some("Japanese".into()),
            ..Default::default()
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.contains("Always respond in Japanese"));
    }

    #[test]
    fn test_output_efficiency_always_included() {
        let prompt = build_system_prompt(&default_opts());
        assert!(prompt.contains("Output efficiency"));
    }

    #[test]
    fn test_agent_persistence_guidance_is_general() {
        let prompt = build_system_prompt(&default_opts());
        assert!(prompt.contains("Keep going until the requested task is complete or blocked."));
        assert!(prompt.contains("call the tool in the same turn"));
    }

    #[test]
    fn test_summarize_tool_results_always_included() {
        let prompt = build_system_prompt(&default_opts());
        assert!(prompt.contains("Tool results"));
    }
}
