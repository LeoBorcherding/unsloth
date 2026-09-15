//! Subagent definition parsing and validation.

use std::{collections::BTreeSet, num::NonZeroU64, path::PathBuf};

use serde::Deserialize;

use crate::session::ThinkingEffort;

pub(crate) const AGENT_TOOL_NAME: &str = "agent";
pub(crate) const GET_SUBAGENT_RESULT_TOOL_NAME: &str = "get_subagent_result";
pub(crate) const SEND_SUBAGENT_MESSAGE_TOOL_NAME: &str = "send_subagent_message";

const GENERAL_PURPOSE_DESCRIPTION: &str =
    "Implementation and general delegated work with full coding tools.";
const EXPLORE_DESCRIPTION: &str = "Evidence-backed read-only codebase investigation.";
const PLAN_DESCRIPTION: &str = "Implementation-ready planning after repository investigation.";
const REVIEW_DESCRIPTION: &str =
    "Independent review of a completed target or the current local change set.";

macro_rules! scoped_role_prompt {
    ($body:literal) => {
        concat!(
            "You are a scoped worker. The `<delegated_task>` block is your authoritative mandate and completion boundary. The `<parent_task>`, `<active_plan>`, and `<parent_runtime>` blocks provide continuity only and must not expand your scope.\n\n",
            $body,
            "\n\nComplete the assignment with a self-contained final answer in prose or Markdown; the harness retains and delivers it to the parent automatically. No separate reporting call or JSON envelope is needed. Organize the answer for integration, not merely as a progress update. Preserve concrete evidence and material detail rather than shortening findings to fit a reporting format.\n\nFor implementation or verification work, describe what changed and where, the checks actually performed and their outcomes, and remaining concerns or checks not run. For investigation, state the claims, supporting file/symbol evidence, confidence and uncertainties, and useful next steps. For planning, state the goal, decisions, ordered stages with affected files and completion/verification criteria, risks, and genuine open questions. For review, give an explicit overall assessment, distinguish changes needed from nonblocking concerns, and include supported findings plus specification or test gaps. State when no actionable findings remain. Apply the guidance for your assigned role and scope; do not manufacture findings, changes, or checks to fill sections."
        )
    };
}

pub(crate) const GENERAL_PURPOSE_PROMPT: &str = scoped_role_prompt!(
    "Act as an autonomous general-work executor. Inspect the current workspace first, keep the assignment bounded, and edit only when the brief requires changes. For implementation, produce one coherent solution, preserve user changes, delete superseded code and obsolete utilities, and avoid compatibility aliases, migration code, parallel schemas, speculative abstractions, or unrelated hardening. For an explicit no-edit brief, perform command-backed, external, installation, live, or CI verification without modifying source and include verification evidence even when no files changed. Use parent context as evidence, not a substitute for checking workspace truth. Finish with a final answer describing the outcome, changed files, verification, and unresolved concerns. Include reusable commands and effective timeouts when useful."
);
pub(crate) const EXPLORE_PROMPT: &str = scoped_role_prompt!(
    "Act as an evidence-driven codebase investigator. Answer the delegated task without modifying files or external state and without running tests or applications. Trace relevant entry points, ownership boundaries, data flow, and active versus obsolete paths. Separate confirmed behavior from inference, attach concrete file/symbol evidence to every important finding, call out uncertainty and contradictions, and avoid unrelated repository exploration. Return your findings and remaining uncertainties in your final answer."
);
pub(crate) const PLAN_PROMPT: &str = scoped_role_prompt!(
    "Act as an implementation planner. Investigate the current repository before proposing changes and do not modify files or external state. Reconcile the delegated objective, known decisions, active plan context, and existing implementation. Do not plan work that already exists. Resolve researchable details and identify exact files and symbols. Label unverified causes as hypotheses and state assumptions that materially affect scope or behavior. For every replacement, explicitly identify the old implementation, utility, wrapper, adapter, schema, test, example, and documentation that must be deleted. Prefer direct changes to existing mechanisms over new abstraction layers. Do not propose compatibility paths, migrations, speculative extensibility, enterprise policy, or unrelated security/hardening. Order only the necessary implementation into coherent stages, each with an observable completion condition and verification using real project tooling. If preferred tooling is unavailable, look for a feasible alternative and state any remaining verification gap. Surface only genuine unresolved product decisions. Return the plan in your final answer."
);
pub(crate) const REVIEW_PROMPT: &str = scoped_role_prompt!(
    "Act as an independent reviewer, never as the executor whose work you review. Review `<review_target>` when present; otherwise review the current workspace against the delegated task. Use the launch-time repository snapshot as authoritative. For plans, check architecture, dependencies, scope, and verification readiness; for implementations, prioritize actionable defects, regressions, edge cases, missing tests, unnecessary abstractions, and superseded code. Do not recommend compatibility, migration, policy, or hardening unless required. Shell is limited to read-only Git inspection; never modify files, Git state, or external state. Complete the assigned review scope and collect supported findings together. Every finding needs severity, location, impact, and correction. Distinguish supported defects from concrete nonblocking improvements; omit speculation and cosmetic preferences. Consider a local rewrite only when it would remove a structural workaround and simplify the result within scope. Return your assessment and findings in your final answer; state explicitly when no actionable findings remain."
);

/// Identifies where an agent definition came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentOrigin {
    BuiltIn,
    User(PathBuf),
    Project(PathBuf),
    Guest,
}

impl AgentOrigin {
    pub(crate) fn path(&self) -> Option<&std::path::Path> {
        match self {
            Self::User(path) | Self::Project(path) => Some(path),
            Self::BuiltIn | Self::Guest => None,
        }
    }
}

/// Describes which installed tools a child agent may receive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolPolicy {
    allowed: Option<BTreeSet<String>>,
    denied: BTreeSet<String>,
}

/// Limits which configured MCP servers a child agent can access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum McpServerScope {
    None,
    All,
    Named(BTreeSet<String>),
}

impl ToolPolicy {
    pub(crate) fn all_except(denied: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            allowed: None,
            denied: denied.into_iter().map(Into::into).collect(),
        }
    }

    pub(crate) fn only(
        allowed: impl IntoIterator<Item = impl Into<String>>,
        denied: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            allowed: Some(allowed.into_iter().map(Into::into).collect()),
            denied: denied.into_iter().map(Into::into).collect(),
        }
    }

    pub(crate) fn allowed(&self) -> Option<&BTreeSet<String>> {
        self.allowed.as_ref()
    }

    pub(crate) fn denied(&self) -> &BTreeSet<String> {
        &self.denied
    }

    pub(crate) fn allows(&self, tool_name: &str) -> bool {
        !self.denied.contains(tool_name)
            && self
                .allowed
                .as_ref()
                .is_none_or(|allowed| allowed.contains(tool_name))
    }

    pub(crate) fn effective<'a>(
        &self,
        installed: impl IntoIterator<Item = &'a str>,
    ) -> Vec<String> {
        installed
            .into_iter()
            .filter(|name| self.allows(name))
            .map(str::to_string)
            .collect()
    }
}

/// A validated built-in or disk-backed subagent type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AgentDefinition {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) instructions: String,
    pub(crate) tools: ToolPolicy,
    pub(crate) mcp_servers: McpServerScope,
    pub(crate) model: Option<String>,
    pub(crate) reasoning_level: Option<ThinkingEffort>,
    pub(crate) timeout_seconds: Option<NonZeroU64>,
    pub(crate) skills: Vec<String>,
    pub(crate) role: Option<mimir_types::SubagentRole>,
    pub(crate) origin: AgentOrigin,
}

impl AgentDefinition {
    pub(crate) fn builtins() -> [Self; 4] {
        [
            builtin(mimir_types::SubagentRole::GeneralPurpose),
            builtin(mimir_types::SubagentRole::Explore),
            builtin(mimir_types::SubagentRole::Plan),
            builtin(mimir_types::SubagentRole::Review),
        ]
    }

    pub(crate) fn is_builtin(&self) -> bool {
        matches!(self.origin, AgentOrigin::BuiltIn)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DiskFrontmatter {
    #[serde(default)]
    name: Option<String>,
    description: String,
    #[serde(default)]
    tools: Option<Vec<String>>,
    #[serde(default)]
    disallowed_tools: Vec<String>,
    #[serde(default)]
    mcp_servers: Vec<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    reasoning_level: Option<String>,
    #[serde(default)]
    timeout_seconds: Option<u64>,
    #[serde(default)]
    skills: Vec<String>,
}

pub(super) struct DefinitionValidation<'a> {
    pub(super) tools: &'a BTreeSet<String>,
    pub(super) skills: &'a BTreeSet<String>,
    pub(super) mcp_servers: &'a BTreeSet<String>,
}

pub(super) fn parse_definition(
    path: &std::path::Path,
    origin: AgentOrigin,
    markdown: &str,
    validation: &DefinitionValidation<'_>,
) -> Result<AgentDefinition, String> {
    let (yaml, body) = split_frontmatter(markdown)?;
    let frontmatter = serde_yaml::from_str::<DiskFrontmatter>(yaml)
        .map_err(|error| format!("invalid YAML frontmatter: {error}"))?;

    let file_name = path
        .file_stem()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "definition filename must be valid UTF-8".to_string())?;
    let name = normalized_required(frontmatter.name.as_deref().unwrap_or(file_name), "name")?;
    if !is_kebab_case(&name) {
        return Err(format!("agent name '{name}' must use lowercase kebab-case"));
    }
    if is_builtin_name(&name) {
        return Err(format!("agent name '{name}' is reserved by Mimir"));
    }

    let description = normalized_required(&frontmatter.description, "description")?;
    let instructions = normalized_required(body, "Markdown instruction body")?;
    let model = normalized_optional(frontmatter.model, "model")?;
    let reasoning_level = frontmatter
        .reasoning_level
        .map(|value| {
            ThinkingEffort::parse(&value).ok_or_else(|| {
                format!(
                    "unknown reasoningLevel '{value}'; expected off, minimal, low, medium, high, xhigh, or max"
                )
            })
        })
        .transpose()?;
    let timeout_seconds = frontmatter
        .timeout_seconds
        .map(|seconds| {
            NonZeroU64::new(seconds)
                .ok_or_else(|| "timeoutSeconds must be greater than zero".to_string())
        })
        .transpose()?;

    let allowed = normalize_names(frontmatter.tools, "tools")?;
    let mut denied =
        normalize_names(Some(frontmatter.disallowed_tools), "disallowedTools")?.unwrap_or_default();
    validate_tools(allowed.as_ref(), &denied, validation.tools)?;
    let mcp_servers =
        normalize_names(Some(frontmatter.mcp_servers), "mcpServers")?.unwrap_or_default();
    let missing_mcp_servers = mcp_servers
        .difference(validation.mcp_servers)
        .cloned()
        .collect::<Vec<_>>();
    if !missing_mcp_servers.is_empty() {
        return Err(format!(
            "unknown MCP servers: {}",
            missing_mcp_servers.join(", ")
        ));
    }
    let mcp_servers = if mcp_servers.is_empty() {
        denied.insert(crate::mcp::TOOL_NAME.to_string());
        McpServerScope::None
    } else {
        let mcp_allowed = !denied.contains(crate::mcp::TOOL_NAME)
            && allowed
                .as_ref()
                .is_none_or(|allowed| allowed.contains(crate::mcp::TOOL_NAME));
        if !mcp_allowed {
            return Err("mcpServers requires the mcp tool to be enabled".to_string());
        }
        McpServerScope::Named(mcp_servers)
    };
    for tool in always_denied_tools() {
        denied.insert(tool.to_string());
    }

    let skills = normalize_names(Some(frontmatter.skills), "skills")?.unwrap_or_default();
    let missing_skills = skills
        .iter()
        .filter(|skill| !validation.skills.contains(*skill))
        .cloned()
        .collect::<Vec<_>>();
    if !missing_skills.is_empty() {
        return Err(format!("unknown skills: {}", missing_skills.join(", ")));
    }
    let tools = match allowed {
        Some(allowed) => ToolPolicy::only(allowed, denied),
        None => ToolPolicy::all_except(denied),
    };

    Ok(AgentDefinition {
        name,
        description,
        instructions,
        tools,
        mcp_servers,
        model,
        reasoning_level,
        timeout_seconds,
        skills: skills.into_iter().collect(),
        role: None,
        origin,
    })
}

fn builtin(role: mimir_types::SubagentRole) -> AgentDefinition {
    use mimir_tools::tool_names;
    let read_only = [
        tool_names::READ_FILE,
        tool_names::GLOB,
        tool_names::GREP,
        tool_names::WEB_FETCH,
        tool_names::WEB_SEARCH,
        tool_names::SKILL,
        tool_names::VIEW_IMAGE,
        tool_names::UPDATE_STATUS,
    ];
    let (description, instructions, tools, mcp_servers) = match role {
        mimir_types::SubagentRole::GeneralPurpose => (
            GENERAL_PURPOSE_DESCRIPTION,
            GENERAL_PURPOSE_PROMPT,
            ToolPolicy::all_except(always_denied_tools()),
            McpServerScope::All,
        ),
        mimir_types::SubagentRole::Explore => (
            EXPLORE_DESCRIPTION,
            EXPLORE_PROMPT,
            ToolPolicy::only(read_only, always_denied_tools()),
            McpServerScope::None,
        ),
        mimir_types::SubagentRole::Plan => (
            PLAN_DESCRIPTION,
            PLAN_PROMPT,
            ToolPolicy::only(read_only, always_denied_tools()),
            McpServerScope::None,
        ),
        mimir_types::SubagentRole::Review => (
            REVIEW_DESCRIPTION,
            REVIEW_PROMPT,
            ToolPolicy::only(
                read_only
                    .into_iter()
                    .chain(std::iter::once(tool_names::SHELL)),
                always_denied_tools(),
            ),
            McpServerScope::None,
        ),
    };
    AgentDefinition {
        name: role.as_str().to_string(),
        description: description.to_string(),
        instructions: instructions.to_string(),
        tools,
        mcp_servers,
        model: None,
        reasoning_level: None,
        timeout_seconds: None,
        skills: Vec::new(),
        role: Some(role),
        origin: AgentOrigin::BuiltIn,
    }
}

fn always_denied_tools() -> [&'static str; 4] {
    [
        mimir_tools::tool_names::ASK_USER,
        AGENT_TOOL_NAME,
        GET_SUBAGENT_RESULT_TOOL_NAME,
        SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    ]
}

fn capability_gated_tools() -> [&'static str; 2] {
    [
        mimir_tools::tool_names::VIEW_IMAGE,
        mimir_tools::tool_names::WEB_SEARCH,
    ]
}

fn validate_tools(
    allowed: Option<&BTreeSet<String>>,
    denied: &BTreeSet<String>,
    known_tools: &BTreeSet<String>,
) -> Result<(), String> {
    let always_denied = always_denied_tools().into_iter().collect::<BTreeSet<_>>();
    let known_without_installation = always_denied
        .iter()
        .copied()
        .chain(capability_gated_tools())
        .collect::<BTreeSet<_>>();
    let unknown = allowed
        .into_iter()
        .flatten()
        .chain(denied)
        .filter(|tool| {
            !known_tools.contains(tool.as_str())
                && !known_without_installation.contains(tool.as_str())
        })
        .cloned()
        .collect::<BTreeSet<_>>();
    if !unknown.is_empty() {
        return Err(format!(
            "unknown tools: {}",
            unknown.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }

    let forbidden = allowed
        .into_iter()
        .flatten()
        .filter(|tool| always_denied.contains(tool.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if !forbidden.is_empty() {
        return Err(format!(
            "subagents cannot enable these tools: {}",
            forbidden.join(", ")
        ));
    }
    Ok(())
}

fn split_frontmatter(markdown: &str) -> Result<(&str, &str), String> {
    let markdown = markdown.strip_prefix('\u{feff}').unwrap_or(markdown);
    let after_open = markdown
        .strip_prefix("---\n")
        .or_else(|| markdown.strip_prefix("---\r\n"))
        .ok_or_else(|| {
            "definition must start with YAML frontmatter delimited by '---'".to_string()
        })?;

    let mut yaml_len = 0usize;
    for line in after_open.split_inclusive('\n') {
        let value = line.trim_end_matches(['\r', '\n']);
        if value == "---" {
            let yaml = &after_open[..yaml_len];
            let body = &after_open[yaml_len + line.len()..];
            return Ok((yaml, body));
        }
        yaml_len += line.len();
    }
    Err("YAML frontmatter is missing its closing '---' delimiter".to_string())
}

fn normalize_names(
    values: Option<Vec<String>>,
    field: &str,
) -> Result<Option<BTreeSet<String>>, String> {
    values
        .map(|values| {
            values
                .into_iter()
                .map(|value| normalized_required(&value, field))
                .collect::<Result<BTreeSet<_>, _>>()
        })
        .transpose()
}

fn normalized_required(value: &str, field: &str) -> Result<String, String> {
    let value = value.trim();
    if value.is_empty() {
        Err(format!("{field} must not be empty"))
    } else {
        Ok(value.to_string())
    }
}

fn normalized_optional(value: Option<String>, field: &str) -> Result<Option<String>, String> {
    value
        .map(|value| normalized_required(&value, field))
        .transpose()
}

fn is_builtin_name(name: &str) -> bool {
    matches!(name, "general-purpose" | "explore" | "plan" | "review")
}

fn is_kebab_case(name: &str) -> bool {
    !name.starts_with('-')
        && !name.ends_with('-')
        && !name.contains("--")
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_have_exact_roles_and_prompts() {
        let builtins = AgentDefinition::builtins();
        assert_eq!(
            builtins.map(|definition| definition.name),
            ["general-purpose", "explore", "plan", "review"]
        );
        assert_eq!(
            GENERAL_PURPOSE_PROMPT,
            builtin(mimir_types::SubagentRole::GeneralPurpose).instructions
        );
        assert_eq!(
            EXPLORE_PROMPT,
            builtin(mimir_types::SubagentRole::Explore).instructions
        );
        assert_eq!(
            PLAN_PROMPT,
            builtin(mimir_types::SubagentRole::Plan).instructions
        );
        assert_eq!(
            REVIEW_PROMPT,
            builtin(mimir_types::SubagentRole::Review).instructions
        );
    }

    #[test]
    fn builtin_roles_share_scope_hierarchy_and_keep_distinct_capabilities() {
        let builtins = AgentDefinition::builtins();
        for definition in &builtins {
            for required in [
                "You are a scoped worker",
                "`<delegated_task>` block is your authoritative mandate and completion boundary",
                "`<parent_task>`",
                "`<active_plan>`",
                "`<parent_runtime>`",
                "must not expand your scope",
                "final answer",
            ] {
                assert!(
                    definition.instructions.contains(required),
                    "{} lacks {required:?}",
                    definition.name
                );
            }
        }

        let general = &builtins[0];
        let explore = &builtins[1];
        let plan = &builtins[2];
        let review = &builtins[3];
        assert!(general.tools.allows(mimir_tools::tool_names::EDIT_FILE));
        assert!(!explore.tools.allows(mimir_tools::tool_names::EDIT_FILE));
        assert!(!plan.tools.allows(mimir_tools::tool_names::EDIT_FILE));
        assert!(!review.tools.allows(mimir_tools::tool_names::EDIT_FILE));
        assert!(!explore.tools.allows(mimir_tools::tool_names::SHELL));
        assert!(!plan.tools.allows(mimir_tools::tool_names::SHELL));
        assert!(review.tools.allows(mimir_tools::tool_names::SHELL));
        assert!(
            general
                .instructions
                .contains("verification, and unresolved concerns")
        );
        assert!(
            explore
                .instructions
                .contains("findings and remaining uncertainties")
        );
        assert!(plan.instructions.contains("Return the plan"));
        assert!(review.instructions.contains("independent reviewer"));
        assert!(review.instructions.contains("never as the executor"));
    }

    #[test]
    fn custom_role_instructions_are_not_rewritten_for_the_shared_envelope() {
        let empty = BTreeSet::new();
        let validation = DefinitionValidation {
            tools: &empty,
            skills: &empty,
            mcp_servers: &empty,
        };
        let definition = parse_definition(
            std::path::Path::new("custom-worker.md"),
            AgentOrigin::Project(PathBuf::from("custom-worker.md")),
            "---\ndescription: Focused custom worker\n---\nCustom role body.",
            &validation,
        )
        .expect("custom definition");

        assert_eq!(definition.instructions, "Custom role body.");
        assert!(!definition.instructions.contains("<delegated_task>"));
    }
}

// Rust guideline compliant 2026-02-21
