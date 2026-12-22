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
            mimir_tools::tool_names::WRITE_FILE,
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
    fn capability_gated_tools_do_not_invalidate_agent_definitions() {
        let temp = tempfile::tempdir().unwrap();
        let roots = roots(&temp, false);
        write_definition(
            &roots.user_agents_dir,
            "visual-reviewer.md",
            "---\ndescription: Reviews rendered output\ntools: [view_image]\n---\nUse optional capabilities when the session provides them.\n",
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
}
