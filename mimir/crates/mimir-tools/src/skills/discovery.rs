//! Agent Skills discovery for bundled and `SKILL.md` directory skills.

use super::{LoadedSkill, SkillMeta, bundled};
use serde::Deserialize;
use std::{
    collections::HashSet,
    ffi::OsString,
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

/// Optional additional native skill root for this process.
/// Its children follow the same `<name>/SKILL.md` layout as other native roots.
pub const MIMIR_SKILLS_DIR_ENV: &str = "MIMIR_SKILLS_DIR";

/// Reads `MIMIR_SKILLS_DIR`, if set to a non-empty value.
#[must_use]
pub fn extra_skill_root() -> Option<PathBuf> {
    parse_extra_skill_root(std::env::var_os(MIMIR_SKILLS_DIR_ENV))
}

fn parse_extra_skill_root(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

/// Complete discovered Agent Skills catalog.
#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    skills: Vec<LoadedSkill>,
    shadowed: Vec<LoadedSkill>,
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
    Extra,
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
    #[serde(default, rename = "disable-model-invocation")]
    disable_model_invocation: bool,
    #[serde(flatten)]
    _unused: serde_yaml::Mapping,
}

impl SkillCatalog {
    /// All valid definitions, including lower-precedence duplicates for management.
    pub fn definitions(&self) -> impl Iterator<Item = (&LoadedSkill, bool)> {
        self.skills
            .iter()
            .map(|skill| (skill, true))
            .chain(self.shadowed.iter().map(|skill| (skill, false)))
    }

    /// Returns loaded skills in deterministic precedence order.
    #[must_use]
    pub fn skills(&self) -> &[LoadedSkill] {
        &self.skills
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

/// Discovers bundled skills, then project skills, then the extra skill root
/// named by `MIMIR_SKILLS_DIR`, then global skills.
///
/// Pass `None` for `project_root` when project skills are not trusted.
#[must_use]
pub fn discover_catalog(project_root: Option<&Path>) -> SkillCatalog {
    discover_catalog_from(project_root, extra_skill_root().as_deref())
}

fn discover_catalog_from(project_root: Option<&Path>, extra_root: Option<&Path>) -> SkillCatalog {
    discover_sources(
        build_skill_roots(project_root, extra_root),
        crate::host_config::path(),
    )
}

fn discover_sources(roots: Vec<SkillRoot>, config: Option<PathBuf>) -> SkillCatalog {
    let host = config.map(|path| {
        crate::host_config::agent_skill_directories(&path)
            .map_err(|message| SkillWarning::new(Some(path), message))
    });
    let mut catalog = SkillCatalog::default();
    let managed = match host.transpose() {
        Ok(value) => value.flatten(),
        Err(warning) => {
            catalog.warnings.push(warning);
            Some(Vec::new())
        }
    };
    let mut seen_names = HashSet::new();

    for skill in bundled::BUNDLED_SKILLS {
        seen_names.insert(skill.name.to_lowercase());
        catalog.skills.push(bundled::load_bundled(skill));
    }

    for root in roots {
        if root.kind == SkillRootKind::Global
            && root.path.ends_with(".agents/skills")
            && let Some(directories) = &managed
        {
            scan_directories(
                directories
                    .iter()
                    .filter(|path| path.is_absolute())
                    .cloned(),
                root.kind,
                &mut catalog,
                &mut seen_names,
            );
            continue;
        }
        scan_skill_root(&root, &mut catalog, &mut seen_names);
    }

    catalog
}

fn build_skill_roots(project_root: Option<&Path>, extra_root: Option<&Path>) -> Vec<SkillRoot> {
    let mut roots = Vec::new();
    if let Some(project_root) = project_root {
        roots.extend(PROJECT_SKILL_DIRS.iter().map(|dir| SkillRoot {
            path: project_root.join(dir),
            kind: SkillRootKind::Project,
        }));
    }
    if let Some(extra_root) = extra_root {
        roots.push(SkillRoot {
            path: extra_root.to_path_buf(),
            kind: SkillRootKind::Extra,
        });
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

    scan_directories(skill_dirs, root.kind, catalog, seen_names);
}

fn scan_directories(
    directories: impl IntoIterator<Item = PathBuf>,
    kind: SkillRootKind,
    catalog: &mut SkillCatalog,
    seen_names: &mut HashSet<String>,
) {
    let mut seen_in_root = HashSet::new();
    for skill_dir in directories {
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
                    kind.label()
                ),
            ));
            catalog.shadowed.push(loaded);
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
            catalog.shadowed.push(loaded);
            continue;
        }

        seen_names.insert(normalized_name);
        catalog.skills.push(loaded);
    }
}

fn load_disk_skill(skill_file: &Path) -> Result<LoadedSkill, String> {
    let content = std::fs::read_to_string(skill_file)
        .map_err(|error| format!("failed to read skill: {error}"))?;
    parse_disk_skill(skill_file, &content)
}

/// Validate a document using exactly the discovery rules without writing it.
///
/// # Errors
/// Returns a diagnostic for invalid frontmatter or a mismatched directory name.
pub fn parse_disk_skill(skill_file: &Path, content: &str) -> Result<LoadedSkill, String> {
    let (frontmatter, body) = parse_skill_doc(content)?;
    validate_skill_doc(&frontmatter, skill_file)?;

    Ok(LoadedSkill {
        meta: SkillMeta {
            name: frontmatter.name,
            description: frontmatter.description,
            path: Some(skill_file.display().to_string()),
            bundled: false,
        },
        listing: if frontmatter.disable_model_invocation {
            crate::prompt_context::SkillListing::Unlisted
        } else {
            crate::prompt_context::SkillListing::Listed
        },
        content: body,
    })
}

fn parse_skill_doc(content: &str) -> Result<(DiskSkillFrontmatter, String), String> {
    let (yaml, body) = mimir_types::markdown::split_frontmatter(content).ok_or_else(|| {
        "SKILL.md must start with a YAML frontmatter block opened and closed by '---' lines"
            .to_string()
    })?;
    let yaml = yaml.trim();
    let body = body.trim_start_matches(['\n', '\r']).to_string();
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
            Self::Extra => "extra",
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
    fn host_directories_replace_the_global_agents_scan_and_keep_original_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let global = tmp.path().join(".agents/skills");
        let external = tmp.path().join("external");
        write_skill(&global, "disabled", "Off", "Disabled");
        write_skill(&external, "shared", "On", "Shared");
        let source = tmp.path().join("host.json");
        let selected = external.join("shared");
        fs::write(
            &source,
            serde_json::json!({"agentSkillDirectories":[selected]}).to_string(),
        )
        .unwrap();
        let root = SkillRoot {
            path: global,
            kind: SkillRootKind::Global,
        };
        let catalog = discover_sources(vec![root], Some(source));
        assert!(catalog.find("disabled").is_none());
        assert_eq!(
            catalog.find("shared").unwrap().meta.path.as_deref(),
            selected.join("SKILL.md").to_str()
        );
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
    fn disable_model_invocation_unlists_the_skill() {
        use crate::prompt_context::SkillListing;
        let path = Path::new("/skills/quiet/SKILL.md");
        let parse = |flag: &str| {
            parse_disk_skill(
                path,
                &format!("---\nname: quiet\ndescription: Quiet\n{flag}---\nBody"),
            )
            .map(|skill| skill.listing)
        };
        assert_eq!(parse(""), Ok(SkillListing::Listed));
        assert_eq!(
            parse("disable-model-invocation: false\n"),
            Ok(SkillListing::Listed)
        );
        assert_eq!(
            parse("disable-model-invocation: true\n"),
            Ok(SkillListing::Unlisted)
        );
        assert!(parse("disable-model-invocation: maybe\n").is_err());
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
        let definitions: Vec<_> = catalog
            .definitions()
            .filter(|(skill, _)| skill.meta.name == "deploy")
            .map(|(skill, selected)| (skill.meta.description.as_str(), selected))
            .collect();
        assert_eq!(
            definitions,
            [("Mimir deploy", true), ("Agent deploy", false)]
        );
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
    fn parse_extra_skill_root_ignores_missing_and_empty_values() {
        assert_eq!(parse_extra_skill_root(None), None);
        assert_eq!(parse_extra_skill_root(Some(OsString::new())), None);
        assert_eq!(
            parse_extra_skill_root(Some(OsString::from("/tmp/extra"))),
            Some(PathBuf::from("/tmp/extra"))
        );
    }

    #[test]
    fn extra_root_sits_between_trusted_project_and_home_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let extra = tmp.path().join("extra-skills");
        let roots = build_skill_roots(Some(tmp.path()), Some(&extra));

        let project_end = roots
            .iter()
            .position(|root| root.kind != SkillRootKind::Project)
            .unwrap_or(roots.len());
        assert!(project_end > 0, "expected at least one project root");
        assert_eq!(roots[project_end].kind, SkillRootKind::Extra);
        assert_eq!(roots[project_end].path, extra);
        for root in &roots[project_end + 1..] {
            assert_eq!(root.kind, SkillRootKind::Global);
        }
    }

    #[test]
    fn extra_root_skill_is_discovered_without_a_trusted_project() {
        let tmp = tempfile::tempdir().unwrap();
        let extra = tmp.path().join("extra-skills");
        write_skill(&extra, "extra-skill", "From the wizard", "# Extra");
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "project-skill",
            "Untrusted project",
            "# Project",
        );

        let catalog = discover_catalog_from(None, Some(&extra));
        assert!(
            catalog
                .skills()
                .iter()
                .any(|skill| skill.meta.name == "extra-skill"),
            "extra root skill should be discovered even without a trusted project"
        );
        assert!(
            !catalog
                .skills()
                .iter()
                .any(|skill| skill.meta.name == "project-skill"),
            "untrusted project skills must stay omitted"
        );
    }

    #[test]
    fn project_skill_takes_precedence_over_duplicate_extra_root_skill() {
        let tmp = tempfile::tempdir().unwrap();
        let extra = tmp.path().join("extra-skills");
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "dup-skill",
            "Project version",
            "# Project",
        );
        write_skill(&extra, "dup-skill", "Extra version", "# Extra");

        let catalog = discover_catalog_from(Some(tmp.path()), Some(&extra));
        let dup = catalog.find("dup-skill").unwrap();
        assert_eq!(dup.meta.description, "Project version");
        assert!(
            catalog
                .warnings()
                .iter()
                .any(|warning| warning.message.contains("duplicate skill `dup-skill`"))
        );
    }

    #[test]
    fn missing_extra_root_is_silently_skipped() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("does-not-exist");
        write_skill(
            &tmp.path().join(".mimir/skills"),
            "only-skill",
            "Only",
            "# Only",
        );

        let catalog = discover_catalog_from(Some(tmp.path()), Some(&missing));
        assert!(
            catalog
                .skills()
                .iter()
                .any(|skill| skill.meta.name == "only-skill")
        );
        assert!(catalog.warnings().is_empty());
    }

    #[test]
    fn extra_root_skill_respects_disable_model_invocation() {
        use crate::prompt_context::SkillListing;
        let tmp = tempfile::tempdir().unwrap();
        let extra = tmp.path().join("extra-skills");
        let skill_dir = extra.join("quiet-extra");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join(SKILL_FILE_NAME),
            "---\nname: quiet-extra\ndescription: Quiet\ndisable-model-invocation: true\n---\n\nBody",
        )
        .unwrap();

        let catalog = discover_catalog_from(None, Some(&extra));
        let skill = catalog
            .skills()
            .iter()
            .find(|skill| skill.meta.name == "quiet-extra")
            .expect("extra root skill should be discovered");
        assert_eq!(skill.listing, SkillListing::Unlisted);
    }
}
