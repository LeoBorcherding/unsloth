//! Discovery and precedence for Mimir subagent profiles.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use mimir_agent::profiles::AgentProfileOwner;

use crate::{session::SessionConfig, trust::ProjectResource};

use super::definition::{DefinitionValidation, NativeProfile, builtins, parse_definition};

/// Filesystem roots consulted during subagent discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CatalogRoots {
    pub(crate) user_agents_dir: PathBuf,
    pub(crate) project_agents_dir: Option<PathBuf>,
}

impl CatalogRoots {
    pub(crate) fn for_session(session: &SessionConfig) -> Self {
        let user_agents_dir = session.agent_dir.join("agents");
        let project_agents_dir = session
            .project_trusted
            .then(|| ProjectResource::CustomAgents.path(&session.cwd));
        Self {
            user_agents_dir,
            project_agents_dir,
        }
    }
}

/// A non-fatal problem encountered while loading an agent catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CatalogWarning {
    pub(crate) path: PathBuf,
    pub(crate) message: String,
}

impl std::fmt::Display for CatalogWarning {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.path.display(), self.message)
    }
}

/// The validated subagent types available to one Mimir session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeProfileDiscovery {
    profiles: Vec<NativeProfile>,
    warnings: Vec<CatalogWarning>,
}

impl NativeProfileDiscovery {
    pub(crate) fn discover(
        session: &SessionConfig,
        known_tools: &[String],
        known_skills: &[String],
        known_mcp_servers: &[String],
    ) -> Self {
        Self::from_roots(
            CatalogRoots::for_session(session),
            known_tools,
            known_skills,
            known_mcp_servers,
        )
    }

    pub(crate) fn from_roots(
        roots: CatalogRoots,
        known_tools: &[String],
        known_skills: &[String],
        known_mcp_servers: &[String],
    ) -> Self {
        let known_tools = known_tools.iter().cloned().collect::<BTreeSet<_>>();
        let known_skills = known_skills.iter().cloned().collect::<BTreeSet<_>>();
        let known_mcp_servers = known_mcp_servers.iter().cloned().collect::<BTreeSet<_>>();
        let validation = DefinitionValidation {
            tools: &known_tools,
            skills: &known_skills,
            mcp_servers: &known_mcp_servers,
        };
        let mut warnings = Vec::new();
        let mut custom = BTreeMap::<String, NativeProfile>::new();

        for profile in load_directory(
            &roots.user_agents_dir,
            DefinitionScope::User,
            &validation,
            &mut warnings,
        ) {
            custom.insert(profile.1.name.clone(), profile);
        }
        if let Some(project_dir) = roots.project_agents_dir {
            for profile in load_directory(
                &project_dir,
                DefinitionScope::Project,
                &validation,
                &mut warnings,
            ) {
                custom.insert(profile.1.name.clone(), profile);
            }
        }

        let mut profiles = builtins().into_iter().collect::<Vec<_>>();
        profiles.extend(custom.into_values());
        Self { profiles, warnings }
    }

    pub(crate) fn profiles(&self) -> &[NativeProfile] {
        &self.profiles
    }

    pub(crate) fn warnings(&self) -> &[CatalogWarning] {
        &self.warnings
    }

    #[cfg(test)]
    pub(crate) fn find(
        &self,
        name: &str,
    ) -> Option<&mimir_agent::profiles::AgentProfileDescriptor> {
        self.profiles
            .iter()
            .map(|(_, descriptor)| descriptor)
            .find(|descriptor| descriptor.name.eq_ignore_ascii_case(name))
    }

    #[cfg(test)]
    pub(crate) fn owner(&self, name: &str) -> Option<&AgentProfileOwner> {
        self.profiles
            .iter()
            .find(|(_, descriptor)| descriptor.name.eq_ignore_ascii_case(name))
            .map(|(owner, _)| owner)
    }
}

#[derive(Debug, Clone, Copy)]
enum DefinitionScope {
    User,
    Project,
}

fn load_directory(
    directory: &Path,
    scope: DefinitionScope,
    validation: &DefinitionValidation<'_>,
    warnings: &mut Vec<CatalogWarning>,
) -> Vec<NativeProfile> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(error) => {
            warnings.push(CatalogWarning {
                path: directory.to_path_buf(),
                message: format!("could not read agent directory: {error}"),
            });
            return Vec::new();
        }
    };

    let mut paths = entries
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry.path()),
            Err(error) => {
                warnings.push(CatalogWarning {
                    path: directory.to_path_buf(),
                    message: format!("could not inspect directory entry: {error}"),
                });
                None
            }
        })
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("md"))
        })
        .collect::<Vec<_>>();
    paths.sort_unstable();

    let mut definitions = Vec::new();
    let mut names = BTreeSet::new();
    for path in paths {
        let markdown = match fs::read_to_string(&path) {
            Ok(markdown) => markdown,
            Err(error) => {
                warnings.push(CatalogWarning {
                    path: path.clone(),
                    message: format!("could not read agent definition: {error}"),
                });
                continue;
            }
        };
        let owner = match scope {
            DefinitionScope::User => AgentProfileOwner::user_file(path.display().to_string()),
            DefinitionScope::Project => AgentProfileOwner::project_file(path.display().to_string()),
        };
        match parse_definition(&path, owner, &markdown, validation) {
            Ok(profile) if names.insert(profile.1.name.clone()) => {
                definitions.push(profile);
            }
            Ok(profile) => warnings.push(CatalogWarning {
                path,
                message: format!(
                    "duplicate agent name '{}' in the same catalog; the first definition wins",
                    profile.1.name
                ),
            }),
            Err(message) => warnings.push(CatalogWarning { path, message }),
        }
    }
    definitions
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::session::ThinkingEffort;
    use crate::subagents::definition::{
        AGENT_TOOL_NAME, GET_SUBAGENT_RESULT_TOOL_NAME, SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    };
    use mimir_agent::profiles::{AgentMcpScope, AgentProfileOwner};

    fn roots(temp: &tempfile::TempDir, include_project: bool) -> CatalogRoots {
        CatalogRoots {
            user_agents_dir: temp.path().join("user"),
            project_agents_dir: include_project.then(|| temp.path().join("project")),
        }
    }

    fn known_tools() -> Vec<String> {
        [
            mimir_tools::tool_names::READ_FILE,
            mimir_tools::tool_names::GREP,
            mimir_tools::tool_names::SUBMIT,
            mimir_tools::tool_names::SHELL,
            crate::mcp::TOOL_NAME,
        ]
        .into_iter()
        .map(str::to_string)
        .collect()
    }

    fn known_mcp_servers() -> Vec<String> {
        ["docs", "github"].into_iter().map(str::to_string).collect()
    }

    fn write_definition(directory: &Path, file: &str, markdown: &str) {
        fs::create_dir_all(directory).unwrap();
        fs::write(directory.join(file), markdown).unwrap();
    }

    #[test]
    fn catalog_always_contains_builtin_roles() {
        let temp = tempfile::tempdir().unwrap();
        let catalog = NativeProfileDiscovery::from_roots(
            roots(&temp, false),
            &known_tools(),
            &[],
            &known_mcp_servers(),
        );

        assert_eq!(
            catalog
                .profiles()
                .iter()
                .map(|(_, descriptor)| descriptor.name.as_str())
                .collect::<Vec<_>>(),
            ["general-purpose", "explore", "plan", "review"]
        );
        assert!(
            catalog
                .find("explore")
                .unwrap()
                .tools
                .allows(mimir_tools::tool_names::READ_FILE)
        );
        assert!(
            !catalog
                .find("explore")
                .unwrap()
                .tools
                .allows(mimir_tools::tool_names::SHELL)
        );

        assert!(
            catalog
                .find("review")
                .unwrap()
                .tools
                .allows(mimir_tools::tool_names::SHELL)
        );
        assert_eq!(
            catalog.find("general-purpose").unwrap().mcp_servers,
            AgentMcpScope::All
        );
        assert_eq!(
            catalog.find("explore").unwrap().mcp_servers,
            AgentMcpScope::None
        );
    }

    #[test]
    fn agent_lookup_is_case_insensitive() {
        let temp = tempfile::tempdir().unwrap();
        let catalog = NativeProfileDiscovery::from_roots(
            roots(&temp, false),
            &known_tools(),
            &[],
            &known_mcp_servers(),
        );

        assert_eq!(catalog.find("Explore").unwrap().name, "explore");
        assert_eq!(catalog.find("EXPLORE").unwrap().name, "explore");
    }

    #[test]
    fn project_definition_overrides_same_named_user_definition() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, true);
        write_definition(
            &roots.user_agents_dir,
            "reviewer.md",
            "---\ndescription: User reviewer\n---\nReview from the user catalog.\n",
        );
        write_definition(
            roots.project_agents_dir.as_ref().unwrap(),
            "reviewer.md",
            "---\ndescription: Project reviewer\n---\nReview this project.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());
        let reviewer = catalog.find("reviewer").unwrap();

        assert_eq!(reviewer.description, "Project reviewer");
        assert!(matches!(
            catalog.owner("reviewer"),
            Some(AgentProfileOwner::ProjectFile(_))
        ));
        assert!(catalog.warnings().is_empty());
    }

    #[test]
    fn capability_gated_tools_do_not_invalidate_agent_definitions() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "visual-reviewer.md",
            "---\ndescription: Reviews rendered output\ntools: [view_image, web_search]\n---\nUse optional capabilities when the session provides them.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        assert!(catalog.find("visual-reviewer").is_some());
        assert!(catalog.warnings().is_empty());
    }

    #[test]
    fn untrusted_catalog_roots_do_not_load_project_agents() {
        let temp = tempfile::tempdir().unwrap();
        let untrusted_roots = roots(&temp, false);
        let project_dir = temp.path().join("project");
        write_definition(
            &project_dir,
            "project-only.md",
            "---\ndescription: Project only\n---\nExplore the project.\n",
        );

        let catalog = NativeProfileDiscovery::from_roots(
            untrusted_roots,
            &known_tools(),
            &[],
            &known_mcp_servers(),
        );

        assert!(catalog.find("project-only").is_none());
    }

    #[test]
    fn discovery_uses_the_sessions_configured_agent_directory() {
        let temp = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(temp.path().join("project"), "isolated");
        session.agent_dir = temp.path().join("isolated-agent");
        write_definition(
            &session.agent_dir.join("agents"),
            "isolated-reviewer.md",
            "---\ndescription: Reviews this isolated agent home\n---\nReview the project.\n",
        );
        let catalog = NativeProfileDiscovery::discover(&session, &known_tools(), &[], &[]);
        assert!(catalog.find("isolated-reviewer").is_some());
        assert!(catalog.warnings().is_empty());
    }

    #[test]
    fn focused_frontmatter_is_parsed_and_normalized() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "reviewer.md",
            "---\nname: code-reviewer\ndescription: Reviews focused changes\ntools:\n  - read_file\n  - search_contents_by_grep\n  - mcp\ndisallowedTools:\n  - shell\nmcpServers:\n  - github\n  - docs\nmodel: sonnet\nreasoningLevel: medium\ntimeoutSeconds: 720\nskills:\n  - rust-review\n---\nReview the requested code and cite findings.\n",
        );

        let catalog = NativeProfileDiscovery::from_roots(
            roots,
            &known_tools(),
            &["rust-review".to_string()],
            &known_mcp_servers(),
        );
        let reviewer = catalog.find("code-reviewer").unwrap();

        assert_eq!(reviewer.model_class.as_deref(), Some("sonnet"));
        assert_eq!(
            reviewer.reasoning_level.as_deref(),
            Some(ThinkingEffort::Medium.as_str())
        );
        assert_eq!(reviewer.timeout_seconds.unwrap().get(), 720);
        assert_eq!(reviewer.skills, ["rust-review"]);
        assert!(reviewer.tools.allows(mimir_tools::tool_names::READ_FILE));
        assert!(!reviewer.tools.allows(mimir_tools::tool_names::SHELL));
        assert_eq!(
            reviewer.mcp_servers,
            AgentMcpScope::Named(BTreeSet::from(["docs".to_string(), "github".to_string(),]))
        );
    }

    #[test]
    fn custom_agents_without_named_servers_cannot_use_mcp() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "implicit.md",
            "---\ndescription: Has implicit tools\n---\nDo work.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "empty.md",
            "---\ndescription: Has an empty MCP scope\nmcpServers: []\ntools: [read_file, mcp]\n---\nDo work.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        for name in ["implicit", "empty"] {
            let definition = catalog.find(name).unwrap();
            assert_eq!(definition.mcp_servers, AgentMcpScope::None);
            assert!(!definition.tools.allows(crate::mcp::TOOL_NAME));
        }
    }

    #[test]
    fn named_mcp_servers_require_the_gateway_tool() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "missing-mcp.md",
            "---\ndescription: Omits the gateway\nmcpServers: [github]\ntools: [read_file]\n---\nDo work.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "denied-mcp.md",
            "---\ndescription: Denies the gateway\nmcpServers: [github]\ndisallowedTools: [mcp]\n---\nDo work.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        assert!(catalog.find("missing-mcp").is_none());
        assert!(catalog.find("denied-mcp").is_none());
        assert_eq!(catalog.warnings().len(), 2);
        assert!(catalog.warnings().iter().all(|warning| {
            warning
                .message
                .contains("mcpServers requires the mcp tool to be enabled")
        }));
    }

    #[test]
    fn unknown_named_mcp_server_rejects_the_definition_with_a_warning() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "missing-server.md",
            "---\ndescription: Uses an absent server\nmcpServers: [gitub]\ntools: [mcp]\n---\nDo work.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        assert!(catalog.find("missing-server").is_none());
        assert_eq!(catalog.warnings().len(), 1);
        assert!(
            catalog.warnings()[0]
                .message
                .contains("unknown MCP servers: gitub")
        );
    }

    #[test]
    fn unsupported_frontmatter_alias_is_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "reviewer.md",
            "---\ndescription: Reviews focused changes\neffort: high\n---\nReview the requested code.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        assert!(catalog.find("reviewer").is_none());
        assert_eq!(catalog.warnings().len(), 1);
        assert!(catalog.warnings()[0].message.contains("unknown field"));
    }

    #[test]
    fn invalid_definitions_become_visible_warnings() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "general-purpose.md",
            "---\ndescription: Attempts to replace a builtin\n---\nDo work.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "bad-tools.md",
            "---\ndescription: Uses a missing tool\ntools: [not_installed]\n---\nDo work.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "bad-timeout.md",
            "---\ndescription: Has no time\ntimeoutSeconds: 0\n---\nDo work.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "bad-field.md",
            "---\ndescription: Typo\ntimeoutSecond: 2\n---\nDo work.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "bad-skill.md",
            "---\ndescription: Missing skill\nskills: [not-installed]\n---\nDo work.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        assert_eq!(catalog.profiles().len(), 4);
        assert_eq!(catalog.warnings().len(), 5);
        let warnings = catalog
            .warnings()
            .iter()
            .map(|warning| warning.message.as_str())
            .collect::<Vec<_>>();
        assert!(warnings.iter().any(|warning| warning.contains("reserved")));
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("unknown tools"))
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("greater than zero"))
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("unknown field"))
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("unknown skills"))
        );
    }

    #[test]
    fn custom_tool_policies_always_exclude_parent_controls() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "unrestricted.md",
            "---\ndescription: Uses the child-safe toolset\n---\nComplete the requested task.\n",
        );
        write_definition(
            &roots.user_agents_dir,
            "recursive.md",
            "---\ndescription: Attempts recursive delegation\ntools: [agent, ask_user, get_subagent_result, send_subagent_message]\n---\nDelegate the requested task.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());
        let unrestricted = catalog.find("unrestricted").unwrap();
        for parent_control in [
            mimir_tools::tool_names::ASK_USER,
            AGENT_TOOL_NAME,
            GET_SUBAGENT_RESULT_TOOL_NAME,
            SEND_SUBAGENT_MESSAGE_TOOL_NAME,
        ] {
            assert!(!unrestricted.tools.allows(parent_control));
        }
        assert!(catalog.find("recursive").is_none());
        assert!(catalog.warnings().iter().any(|warning| {
            warning
                .message
                .contains("subagents cannot enable these tools")
        }));
    }

    #[test]
    fn invalid_project_override_leaves_valid_user_definition_available() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, true);
        write_definition(
            &roots.user_agents_dir,
            "reviewer.md",
            "---\ndescription: User reviewer\n---\nReview from user config.\n",
        );
        write_definition(
            roots.project_agents_dir.as_ref().unwrap(),
            "reviewer.md",
            "---\ndescription: Project reviewer\ntools: [missing]\n---\nReview from project config.\n",
        );

        let catalog =
            NativeProfileDiscovery::from_roots(roots, &known_tools(), &[], &known_mcp_servers());

        assert_eq!(
            catalog.find("reviewer").unwrap().description,
            "User reviewer"
        );
        assert_eq!(catalog.warnings().len(), 1);
    }
}

// Rust guideline compliant 2026-02-21
