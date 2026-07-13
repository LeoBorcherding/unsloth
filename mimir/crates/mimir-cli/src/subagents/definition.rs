//! Subagent definition parsing and validation.

use std::{collections::BTreeSet, num::NonZeroU64, path::PathBuf};

use serde::Deserialize;

use crate::session::ThinkingEffort;

pub(crate) const AGENT_TOOL_NAME: &str = "agent";
pub(crate) const GET_SUBAGENT_RESULT_TOOL_NAME: &str = "get_subagent_result";
pub(crate) const SEND_SUBAGENT_MESSAGE_TOOL_NAME: &str = "send_subagent_message";

const BUILTIN_AGENT_DESCRIPTION: &str =
    "Completes a focused task autonomously with Mimir's coding tools.";
const BUILTIN_AGENT_INSTRUCTIONS: &str = "Use the available coding tools to investigate and implement the delegated task. Base decisions on current workspace evidence.";
const BUILTIN_EXPLORE_DESCRIPTION: &str =
    "Explores the codebase and returns precise, read-only findings.";
const BUILTIN_EXPLORE_INSTRUCTIONS: &str = "Explore the requested area without modifying files or external state. You may use shell only for non-mutating evidence such as Git status, diff, and history inspection; do not run tests or applications. Trace relevant code paths, cite concrete files and symbols, and return a concise account of what you found.";

/// Identifies where an agent definition came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentOrigin {
    BuiltIn,
    User(PathBuf),
    Project(PathBuf),
}

impl AgentOrigin {
    pub(crate) fn path(&self) -> Option<&std::path::Path> {
        match self {
            Self::BuiltIn => None,
            Self::User(path) | Self::Project(path) => Some(path),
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
    pub(crate) nickname_candidates: Vec<String>,
    pub(crate) origin: AgentOrigin,
}

impl AgentDefinition {
    pub(crate) fn builtins() -> [Self; 2] {
        [builtin_agent(), builtin_explore()]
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
    #[serde(default)]
    nickname_candidates: Option<Vec<String>>,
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
    let nickname_candidates = validate_nickname_candidates(frontmatter.nickname_candidates)?;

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
        nickname_candidates,
        origin,
    })
}

fn builtin_agent() -> AgentDefinition {
    AgentDefinition {
        name: "agent".to_string(),
        description: BUILTIN_AGENT_DESCRIPTION.to_string(),
        instructions: BUILTIN_AGENT_INSTRUCTIONS.to_string(),
        tools: ToolPolicy::all_except(always_denied_tools()),
        mcp_servers: McpServerScope::All,
        model: None,
        reasoning_level: None,
        timeout_seconds: None,
        skills: Vec::new(),
        nickname_candidates: Vec::new(),
        origin: AgentOrigin::BuiltIn,
    }
}

fn builtin_explore() -> AgentDefinition {
    use cersei_tools::tool_names;

    let allowed = [
        tool_names::READ_FILE,
        tool_names::GLOB,
        tool_names::GREP,
        tool_names::CODE_SEARCH,
        tool_names::SHELL,
        tool_names::WEB_FETCH,
        tool_names::WEB_SEARCH,
        tool_names::MEMORY_READ,
        tool_names::SKILL,
        tool_names::VIEW_IMAGE,
        tool_names::UPDATE_STATUS,
    ];
    AgentDefinition {
        name: "explore".to_string(),
        description: BUILTIN_EXPLORE_DESCRIPTION.to_string(),
        instructions: BUILTIN_EXPLORE_INSTRUCTIONS.to_string(),
        tools: ToolPolicy::only(allowed, always_denied_tools()),
        mcp_servers: McpServerScope::None,
        model: None,
        reasoning_level: None,
        timeout_seconds: None,
        skills: Vec::new(),
        nickname_candidates: Vec::new(),
        origin: AgentOrigin::BuiltIn,
    }
}

fn always_denied_tools() -> [&'static str; 4] {
    [
        cersei_tools::tool_names::ASK_USER,
        AGENT_TOOL_NAME,
        GET_SUBAGENT_RESULT_TOOL_NAME,
        SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    ]
}

fn capability_gated_tools() -> [&'static str; 2] {
    [
        cersei_tools::tool_names::VIEW_IMAGE,
        cersei_tools::tool_names::WEB_SEARCH,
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

fn validate_nickname_candidates(values: Option<Vec<String>>) -> Result<Vec<String>, String> {
    let Some(values) = values else {
        return Ok(Vec::new());
    };
    if values.is_empty() {
        return Err("nicknameCandidates must contain at least one name".to_string());
    }

    let mut unique = BTreeSet::new();
    let mut nicknames = Vec::with_capacity(values.len());
    for value in values {
        let nickname = normalized_required(&value, "nicknameCandidates")?;
        if nickname.chars().count() > 24 {
            return Err(format!(
                "nickname '{nickname}' must be at most 24 characters"
            ));
        }
        if !nickname
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b' ' | b'-' | b'_'))
        {
            return Err(format!(
                "nickname '{nickname}' may use only ASCII letters, digits, spaces, hyphens, and underscores"
            ));
        }
        if !unique.insert(nickname.to_ascii_lowercase()) {
            return Err(format!("nickname '{nickname}' is duplicated"));
        }
        nicknames.push(nickname);
    }
    Ok(nicknames)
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
    matches!(name, "agent" | "explore")
}

fn is_kebab_case(name: &str) -> bool {
    !name.starts_with('-')
        && !name.ends_with('-')
        && !name.contains("--")
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

// Rust guideline compliant 2026-02-21
