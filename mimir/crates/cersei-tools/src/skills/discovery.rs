//! Agent Skills discovery for bundled and `SKILL.md` directory skills.

use super::{LoadedSkill, SkillMeta, bundled};
use serde::Deserialize;
use std::{
    collections::HashSet,
    fmt,
    path::{Path, PathBuf},
};

pub const MAX_SKILL_NAME_LEN: usize = 64;
pub const MAX_SKILL_DESCRIPTION_LEN: usize = 1024;

pub const PROJECT_MIMIR_SKILLS_DIR: &str = ".mimir/skills";
pub const PROJECT_AGENTS_SKILLS_DIR: &str = ".agents/skills";
const PROJECT_SKILL_DIRS: &[&str] = &[PROJECT_MIMIR_SKILLS_DIR, PROJECT_AGENTS_SKILLS_DIR];
const GLOBAL_SKILL_DIRS: &[&str] = &[".mimir/skills", ".agents/skills"];
const SKILL_FILE_NAME: &str = "SKILL.md";

/// Complete discovered Agent Skills catalog.
#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    skills: Vec<LoadedSkill>,
    warnings: Vec<SkillWarning>,
}

/// Non-fatal skill catalog issue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillWarning {
    pub path: Option<PathBuf>,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkillRootKind {
    Project,
    Global,
}

#[derive(Debug, Clone)]
struct SkillRoot {
    path: PathBuf,
    kind: SkillRootKind,
}

#[derive(Debug, Deserialize)]
struct DiskSkillFrontmatter {
    name: String,
    description: String,
    #[serde(flatten)]
    _unused: serde_yaml::Mapping,
}

impl SkillCatalog {
    /// Returns loaded skills in deterministic precedence order.
    #[must_use]
    pub fn skills(&self) -> &[LoadedSkill] {
        &self.skills
    }

    /// Returns metadata for loaded skills.
    #[must_use]
    pub fn metas(&self) -> Vec<SkillMeta> {
        self.skills.iter().map(|skill| skill.meta.clone()).collect()
    }

    /// Returns non-fatal discovery warnings.
    #[must_use]
    pub fn warnings(&self) -> &[SkillWarning] {
        &self.warnings
    }

    /// Finds a skill by exact case-insensitive name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<&LoadedSkill> {
        self.skills
            .iter()
            .find(|skill| skill.meta.name.eq_ignore_ascii_case(name))
    }
}

impl SkillWarning {
    fn new(path: Option<PathBuf>, message: impl Into<String>) -> Self {
        Self {
            path,
            message: message.into(),
        }
    }
}

impl fmt::Display for SkillWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.path {
            Some(path) => write!(formatter, "{}: {}", path.display(), self.message),
            None => formatter.write_str(&self.message),
        }
    }
}

/// Discovers bundled skills, then project skills, then global skills.
///
/// Pass `None` for `project_root` when project skills are not trusted.
#[must_use]
pub fn discover_catalog(project_root: Option<&Path>) -> SkillCatalog {
    let mut catalog = SkillCatalog::default();
    let mut seen_names = HashSet::new();

    for skill in bundled::BUNDLED_SKILLS {
        seen_names.insert(skill.name.to_lowercase());
        catalog.skills.push(bundled::load_bundled(skill));
    }

    for root in build_skill_roots(project_root) {
        scan_skill_root(&root, &mut catalog, &mut seen_names);
    }

    catalog
}

/// Loads a skill by name from the active catalog.
#[must_use]
pub fn load_skill(name: &str, project_root: Option<&Path>) -> Option<LoadedSkill> {
    discover_catalog(project_root).find(name).cloned()
}

/// Loads an exact selected skill identity.
#[must_use]
pub fn load_selected_skill(
    name: &str,
    path: Option<&Path>,
    project_root: Option<&Path>,
) -> Option<LoadedSkill> {
    match path {
        Some(path) => discover_catalog(project_root)
            .skills()
            .iter()
            .find(|skill| {
                skill.meta.name.eq_ignore_ascii_case(name)
                    && skill
                        .meta
                        .path
                        .as_deref()
                        .is_some_and(|skill_path| Path::new(skill_path) == path)
            })
            .cloned(),
        None => load_skill(name, project_root),
    }
}

fn build_skill_roots(project_root: Option<&Path>) -> Vec<SkillRoot> {
    let mut roots = Vec::new();
    if let Some(project_root) = project_root {
        roots.extend(PROJECT_SKILL_DIRS.iter().map(|dir| SkillRoot {
            path: project_root.join(dir),
            kind: SkillRootKind::Project,
        }));
    }
    if let Some(home) = dirs::home_dir() {
        roots.extend(GLOBAL_SKILL_DIRS.iter().map(|dir| SkillRoot {
            path: home.join(dir),
            kind: SkillRootKind::Global,
        }));
    }
    roots
}

fn scan_skill_root(root: &SkillRoot, catalog: &mut SkillCatalog, seen_names: &mut HashSet<String>) {
    let Ok(entries) = std::fs::read_dir(&root.path) else {
        return;
    };

    let mut skill_dirs = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    skill_dirs.sort();

    let mut seen_in_root = HashSet::new();
    for skill_dir in skill_dirs {
        let skill_file = skill_dir.join(SKILL_FILE_NAME);
        if !skill_file.is_file() {
            continue;
        }
        let loaded = match load_disk_skill(&skill_file) {
            Ok(loaded) => loaded,
            Err(message) => {
                catalog
                    .warnings
                    .push(SkillWarning::new(Some(skill_file), message));
                continue;
            }
        };

        let normalized_name = loaded.meta.name.to_lowercase();
        if !seen_in_root.insert(normalized_name.clone()) {
            catalog.warnings.push(SkillWarning::new(
                Some(skill_file),
                format!(
                    "duplicate skill `{}` ignored within {} skill root",
                    loaded.meta.name,
                    root.kind.label()
                ),
            ));
            continue;
        }
        if seen_names.contains(&normalized_name) {
            catalog.warnings.push(SkillWarning::new(
                Some(skill_file),
                format!(
                    "duplicate skill `{}` ignored because a higher-precedence skill already exists",
                    loaded.meta.name
                ),
            ));
            continue;
        }

        seen_names.insert(normalized_name);
        catalog.skills.push(loaded);
    }
}

fn load_disk_skill(skill_file: &Path) -> Result<LoadedSkill, String> {
    let content = std::fs::read_to_string(skill_file)
        .map_err(|error| format!("failed to read skill: {error}"))?;
    let (frontmatter, body) = parse_skill_doc(&content)?;
    validate_skill_doc(&frontmatter, skill_file)?;

    Ok(LoadedSkill {
        meta: SkillMeta {
            name: frontmatter.name,
            description: frontmatter.description,
            path: Some(skill_file.display().to_string()),
            bundled: false,
        },
        content: body,
    })
}

fn parse_skill_doc(content: &str) -> Result<(DiskSkillFrontmatter, String), String> {
    let after_open = content
        .strip_prefix("---")
        .ok_or_else(|| "SKILL.md must start with YAML frontmatter".to_string())?;
    let close_pos = after_open
        .find("\n---")
        .ok_or_else(|| "SKILL.md has unterminated YAML frontmatter".to_string())?;
    let yaml = after_open[..close_pos].trim();
    let body = after_open[close_pos + 4..]
        .trim_start_matches(['\n', '\r'])
        .to_string();
    let frontmatter = serde_yaml::from_str::<DiskSkillFrontmatter>(yaml)
        .map_err(|error| format!("invalid skill frontmatter: {error}"))?;
    Ok((frontmatter, body))
}

fn validate_skill_doc(frontmatter: &DiskSkillFrontmatter, skill_file: &Path) -> Result<(), String> {
    if !is_kebab_case(&frontmatter.name) {
        return Err(
            "frontmatter `name` must be kebab-case ASCII lowercase, digits, and `-`".to_string(),
        );
    }
    if frontmatter.name.chars().count() > MAX_SKILL_NAME_LEN {
        return Err(format!(
            "frontmatter `name` exceeds {MAX_SKILL_NAME_LEN} characters"
        ));
    }
    if frontmatter.description.trim().is_empty() {
        return Err("frontmatter `description` is required".to_string());
    }
    if frontmatter.description.chars().count() > MAX_SKILL_DESCRIPTION_LEN {
        return Err(format!(
            "frontmatter `description` exceeds {MAX_SKILL_DESCRIPTION_LEN} characters"
        ));
    }
    let Some(parent_name) = skill_file
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
    else {
        return Err("SKILL.md must live in a named skill directory".to_string());
    };
    if parent_name != frontmatter.name {
        return Err(format!(
            "frontmatter `name` must match parent directory `{parent_name}`"
        ));
    }
    Ok(())
}

fn is_kebab_case(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.first() == Some(&b'-') || bytes.last() == Some(&b'-') {
        return false;
    }
    let mut previous_hyphen = false;
    for byte in bytes {
        let valid = byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-';
        if !valid || (previous_hyphen && *byte == b'-') {
            return false;
        }
        previous_hyphen = *byte == b'-';
    }
    true
}

impl SkillRootKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Global => "global",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_skill(root: &Path, name: &str, description: &str, body: &str) {
        let skill_dir = root.join(name);
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join(SKILL_FILE_NAME),
            format!("---\nname: {name}\ndescription: {description}\n---\n\n{body}"),
        )
        .unwrap();
    }

    #[test]
    fn catalog_has_no_bundled_skills_by_default() {
        let catalog = discover_catalog(None);
        assert!(catalog.skills().iter().all(|skill| !skill.meta.bundled));
    }

    #[test]
    fn discover_project_skill() {
        let tmp = tempfile::tempdir().unwrap();
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "my-skill",
            "Skills format skill",
            "# Skill content",
        );

        let catalog = discover_catalog(Some(tmp.path()));
        let custom = catalog.skills().iter().find(|s| s.meta.name == "my-skill");
        assert!(custom.is_some(), "Should discover skills format skill");
        assert!(!custom.unwrap().meta.bundled);
    }

    #[test]
    fn discover_agents_skills_format() {
        let tmp = tempfile::tempdir().unwrap();
        write_skill(
            &tmp.path().join(".agents/skills"),
            "agent-skill",
            "Agent skill",
            "# Agent Skill",
        );

        let catalog = discover_catalog(Some(tmp.path()));
        assert!(
            catalog
                .skills()
                .iter()
                .any(|skill| skill.meta.name == "agent-skill")
        );
    }

    #[test]
    fn commands_format_is_not_discovered() {
        let tmp = tempfile::tempdir().unwrap();
        let cmd_dir = tmp.path().join(".mimir/commands");
        fs::create_dir_all(&cmd_dir).unwrap();
        fs::write(
            cmd_dir.join("my-skill.md"),
            "---\ndescription: My custom skill\n---\n\nDo work.",
        )
        .unwrap();

        let catalog = discover_catalog(Some(tmp.path()));
        assert!(
            !catalog
                .skills()
                .iter()
                .any(|skill| skill.meta.name == "my-skill")
        );
    }

    #[test]
    fn earlier_project_skill_roots_take_precedence() {
        let tmp = tempfile::tempdir().unwrap();
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "deploy",
            "Mimir deploy",
            "# Mimir deploy",
        );
        write_skill(
            &tmp.path().join(".agents/skills"),
            "deploy",
            "Agent deploy",
            "# Agent deploy",
        );

        let catalog = discover_catalog(Some(tmp.path()));
        let deploy = catalog
            .skills()
            .iter()
            .find(|skill| skill.meta.name == "deploy")
            .unwrap();
        assert_eq!(deploy.meta.description, "Mimir deploy");
        assert!(deploy.content.contains("Mimir deploy"));
        assert!(
            catalog
                .warnings()
                .iter()
                .any(|warning| warning.message.contains("duplicate skill `deploy`"))
        );
    }

    #[test]
    fn invalid_skill_reports_warning_without_aborting() {
        let tmp = tempfile::tempdir().unwrap();
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "valid-skill",
            "Valid skill",
            "# Valid",
        );
        let invalid_dir = tmp.path().join(".mimir/skills/bad-name");
        fs::create_dir_all(&invalid_dir).unwrap();
        fs::write(
            invalid_dir.join(SKILL_FILE_NAME),
            "---\nname: BadName\ndescription: Bad\n---\n\n# Bad",
        )
        .unwrap();

        let catalog = discover_catalog(Some(tmp.path()));
        assert!(
            catalog
                .skills()
                .iter()
                .any(|skill| skill.meta.name == "valid-skill")
        );
        assert!(
            catalog
                .warnings()
                .iter()
                .any(|warning| warning.message.contains("kebab-case"))
        );
    }

    #[test]
    fn parent_directory_must_match_name() {
        let tmp = tempfile::tempdir().unwrap();
        let skill_dir = tmp.path().join(".mimir/skills/actual-dir");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join(SKILL_FILE_NAME),
            "---\nname: declared-name\ndescription: Mismatch\n---\n\n# Mismatch",
        )
        .unwrap();

        let catalog = discover_catalog(Some(tmp.path()));
        assert!(
            catalog
                .warnings()
                .iter()
                .any(|warning| warning.message.contains("parent directory"))
        );
    }

    #[test]
    fn load_disk_skill_by_name() {
        let tmp = tempfile::tempdir().unwrap();
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "deploy",
            "Deploy to prod",
            "Run deploy steps.",
        );

        let loaded = load_skill("deploy", Some(tmp.path())).unwrap();
        assert!(!loaded.meta.bundled);
        assert!(loaded.content.contains("Run deploy steps"));
    }

    #[test]
    fn load_selected_skill_uses_exact_path() {
        let tmp = tempfile::tempdir().unwrap();
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "deploy",
            "Deploy to prod",
            "Run deploy steps.",
        );
        let path = tmp.path().join(".mimir/skills/deploy/SKILL.md");

        let loaded = load_selected_skill("deploy", Some(&path), Some(tmp.path())).unwrap();
        assert_eq!(loaded.meta.name, "deploy");
        assert!(loaded.content.contains("Run deploy steps"));
    }
}
