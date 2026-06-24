use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DefaultProjectTrust {
    #[default]
    Ask,
    Always,
    Never,
}

impl DefaultProjectTrust {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "ask" => Some(Self::Ask),
            "always" => Some(Self::Always),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectTrustInteraction {
    Prompt,
    Headless,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectTrustEntry {
    pub path: PathBuf,
    pub trusted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectTrustStore {
    path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectTrustUpdate {
    path: PathBuf,
    trusted: Option<bool>,
}

impl ProjectTrustStore {
    pub fn new(agent_dir: impl Into<PathBuf>) -> Self {
        Self {
            path: agent_dir.into().join("trust.json"),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn get(&self, cwd: &Path) -> io::Result<Option<ProjectTrustEntry>> {
        let data = read_trust_file(&self.path)?;
        let mut current = canonical_project_path(cwd);
        loop {
            let key = trust_key(&current);
            if let Some(trusted) = data.get(&key).copied() {
                return Ok(Some(ProjectTrustEntry {
                    path: current,
                    trusted,
                }));
            }

            if !current.pop() {
                return Ok(None);
            }
        }
    }

    pub fn set(&self, path: &Path, trusted: bool) -> io::Result<()> {
        self.set_many(&[ProjectTrustUpdate {
            path: path.to_path_buf(),
            trusted: Some(trusted),
        }])
    }

    fn set_many(&self, updates: &[ProjectTrustUpdate]) -> io::Result<()> {
        let mut data = read_trust_file(&self.path)?;
        for update in updates {
            let key = trust_key(&canonical_project_path(&update.path));
            if let Some(trusted) = update.trusted {
                data.insert(key, trusted);
            } else {
                data.remove(&key);
            }
        }
        write_trust_file(&self.path, &data)
    }
}

pub fn resolve_project_trust(
    cwd: &Path,
    store: &ProjectTrustStore,
    default_project_trust: DefaultProjectTrust,
    trust_override: Option<bool>,
    interaction: ProjectTrustInteraction,
) -> (bool, Vec<String>) {
    if let Some(trusted) = trust_override {
        return (trusted, Vec::new());
    }

    if !has_trust_requiring_project_resources(cwd) {
        return (true, Vec::new());
    }

    let mut warnings = Vec::new();
    match store.get(cwd) {
        Ok(Some(entry)) => return (entry.trusted, warnings),
        Ok(None) => {}
        Err(error) => warnings.push(format!(
            "failed to read project trust store {}: {error}",
            store.path().display()
        )),
    }

    match default_project_trust {
        DefaultProjectTrust::Always => return (true, warnings),
        DefaultProjectTrust::Never => return (false, warnings),
        DefaultProjectTrust::Ask => {}
    }

    if interaction == ProjectTrustInteraction::Headless {
        return (false, warnings);
    }

    match prompt_project_trust(cwd) {
        Ok(choice) => {
            if let Err(error) = save_project_trust_choice(cwd, store, &choice) {
                warnings.push(format!(
                    "failed to update project trust store {}: {error}",
                    store.path().display()
                ));
            }
            (choice.trusted, warnings)
        }
        Err(error) => {
            warnings.push(format!("failed to ask for project trust: {error}"));
            (false, warnings)
        }
    }
}

pub fn has_trust_requiring_project_resources(cwd: &Path) -> bool {
    let cwd = canonical_project_path(cwd);
    let user_agents_skills =
        home_dir().map(|home| canonical_project_path(&home).join(".agents").join("skills"));
    let mimir_dir = cwd.join(".mimir");
    if mimir_dir.join("settings.json").is_file() || mimir_dir.join("skills").is_dir() {
        return true;
    }

    for dir in ancestor_dirs(&cwd) {
        let agents_skills = dir.join(".agents").join("skills");
        let has_project_agents_skills =
            agents_skills.is_dir() && Some(&agents_skills) != user_agents_skills.as_ref();
        if has_project_agents_skills {
            return true;
        }
    }
    false
}

fn save_project_trust_choice(
    cwd: &Path,
    store: &ProjectTrustStore,
    choice: &ProjectTrustChoice,
) -> io::Result<()> {
    let trust_path = canonical_project_path(cwd);
    match choice.kind {
        ProjectTrustChoiceKind::Trust => store.set(&trust_path, true),
        ProjectTrustChoiceKind::TrustParent => {
            let Some(parent) = trust_path.parent() else {
                return store.set(&trust_path, true);
            };
            store.set_many(&[
                ProjectTrustUpdate {
                    path: parent.to_path_buf(),
                    trusted: Some(true),
                },
                ProjectTrustUpdate {
                    path: trust_path,
                    trusted: None,
                },
            ])
        }
        ProjectTrustChoiceKind::TrustSessionOnly | ProjectTrustChoiceKind::DistrustSessionOnly => {
            Ok(())
        }
        ProjectTrustChoiceKind::Distrust => store.set(&trust_path, false),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjectTrustChoiceKind {
    Trust,
    TrustParent,
    TrustSessionOnly,
    Distrust,
    DistrustSessionOnly,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProjectTrustChoice {
    kind: ProjectTrustChoiceKind,
    trusted: bool,
}

fn prompt_project_trust(cwd: &Path) -> io::Result<ProjectTrustChoice> {
    let cwd = canonical_project_path(cwd);
    let parent = cwd.parent().map(Path::to_path_buf);
    let mut choices = vec![(
        "Trust this folder".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::Trust,
            trusted: true,
        },
    )];
    if let Some(parent) = &parent {
        choices.push((
            format!("Trust parent folder ({})", parent.display()),
            ProjectTrustChoice {
                kind: ProjectTrustChoiceKind::TrustParent,
                trusted: true,
            },
        ));
    }
    choices.push((
        "Trust this session only".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::TrustSessionOnly,
            trusted: true,
        },
    ));
    choices.push((
        "Do not trust".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::Distrust,
            trusted: false,
        },
    ));
    choices.push((
        "Do not trust this session only".to_string(),
        ProjectTrustChoice {
            kind: ProjectTrustChoiceKind::DistrustSessionOnly,
            trusted: false,
        },
    ));

    eprintln!("Trust project folder?");
    eprintln!("{}", cwd.display());
    eprintln!("This allows Mimir to load project settings and skills.");
    for (index, (label, _choice)) in choices.iter().enumerate() {
        eprintln!("  {}. {label}", index + 1);
    }
    eprint!("Select an option: ");
    io::stderr().flush()?;

    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    let selected = answer
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|index| index.checked_sub(1))
        .and_then(|index| choices.get(index))
        .map(|(_label, choice)| choice.clone());

    Ok(selected.unwrap_or(ProjectTrustChoice {
        kind: ProjectTrustChoiceKind::DistrustSessionOnly,
        trusted: false,
    }))
}

fn read_trust_file(path: &Path) -> io::Result<BTreeMap<String, bool>> {
    let contents = match fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(error),
    };

    let parsed =
        serde_json::from_str::<BTreeMap<String, Option<bool>>>(&contents).map_err(|error| {
            io::Error::other(format!(
                "failed to parse {} as path trust map: {error}",
                path.display()
            ))
        })?;
    Ok(parsed
        .into_iter()
        .filter_map(|(path, trusted)| trusted.map(|trusted| (path, trusted)))
        .collect())
}

fn write_trust_file(path: &Path, data: &BTreeMap<String, bool>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut json = serde_json::to_vec_pretty(data).map_err(io::Error::other)?;
    json.push(b'\n');
    fs::write(path, json)
}

fn trust_key(path: &Path) -> String {
    path.display().to_string().replace('\\', "/")
}

fn canonical_project_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    fs::canonicalize(&absolute).unwrap_or(absolute)
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
}

fn ancestor_dirs(project_root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut current = project_root.to_path_buf();
    loop {
        dirs.push(current.clone());
        if !current.pop() {
            break;
        }
    }
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trust_store_uses_parent_lookup() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        let child = repo.join("child");
        fs::create_dir_all(&child).expect("child should be created");
        let store = ProjectTrustStore::new(temp.path().join("agent"));

        store.set(&repo, true).expect("trust should be saved");

        let entry = store
            .get(&child)
            .expect("trust should load")
            .expect("parent trust should match");
        assert_eq!(entry.path, canonical_project_path(&repo));
        assert!(entry.trusted);
    }

    #[test]
    fn trust_store_records_false_trust() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        fs::create_dir_all(&repo).expect("repo should be created");
        let store = ProjectTrustStore::new(temp.path().join("agent"));

        store.set(&repo, false).expect("trust should be saved");

        assert!(
            !store
                .get(&repo)
                .expect("trust should load")
                .expect("trust entry should exist")
                .trusted
        );
    }

    #[test]
    fn no_project_resources_are_trusted() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let store = ProjectTrustStore::new(temp.path().join("agent"));

        let (trusted, warnings) = resolve_project_trust(
            temp.path(),
            &store,
            DefaultProjectTrust::Ask,
            None,
            ProjectTrustInteraction::Headless,
        );

        assert!(trusted);
        assert!(warnings.is_empty());
    }

    #[test]
    fn agents_instruction_files_do_not_require_project_trust() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        fs::create_dir_all(repo.join(".mimir")).expect("mimir dir should be created");
        fs::write(repo.join("AGENTS.md"), "Project rules").expect("agents should be written");
        fs::write(repo.join(".mimir/AGENTS.md"), "Local rules")
            .expect("local agents should be written");
        let store = ProjectTrustStore::new(temp.path().join("agent"));

        let (trusted, warnings) = resolve_project_trust(
            &repo,
            &store,
            DefaultProjectTrust::Ask,
            None,
            ProjectTrustInteraction::Headless,
        );

        assert!(!has_trust_requiring_project_resources(&repo));
        assert!(trusted);
        assert!(warnings.is_empty());
    }

    #[test]
    fn mimir_commands_do_not_require_project_trust() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        fs::create_dir_all(repo.join(".mimir/commands")).expect("commands dir should be created");
        let store = ProjectTrustStore::new(temp.path().join("agent"));

        let (trusted, warnings) = resolve_project_trust(
            &repo,
            &store,
            DefaultProjectTrust::Ask,
            None,
            ProjectTrustInteraction::Headless,
        );

        assert!(!has_trust_requiring_project_resources(&repo));
        assert!(trusted);
        assert!(warnings.is_empty());
    }

    #[test]
    fn headless_ask_denies_project_resources_without_saved_trust() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        fs::create_dir_all(repo.join(".mimir")).expect("mimir dir should be created");
        fs::write(repo.join(".mimir/settings.json"), "{}").expect("settings should be written");
        let store = ProjectTrustStore::new(temp.path().join("agent"));

        let (trusted, warnings) = resolve_project_trust(
            &repo,
            &store,
            DefaultProjectTrust::Ask,
            None,
            ProjectTrustInteraction::Headless,
        );

        assert!(!trusted);
        assert!(warnings.is_empty());
    }

    #[test]
    fn trust_required_surfaces_still_require_project_trust() {
        fn assert_requires_trust(temp: &Path, name: &str, setup: impl FnOnce(&Path)) {
            let repo = temp.join(name);
            fs::create_dir_all(&repo).expect("repo should be created");
            setup(&repo);
            let store = ProjectTrustStore::new(temp.join(format!("agent-{name}")));

            let (trusted, warnings) = resolve_project_trust(
                &repo,
                &store,
                DefaultProjectTrust::Ask,
                None,
                ProjectTrustInteraction::Headless,
            );

            assert!(has_trust_requiring_project_resources(&repo));
            assert!(!trusted);
            assert!(warnings.is_empty());
        }

        let temp = tempfile::tempdir().expect("tempdir should be created");
        assert_requires_trust(temp.path(), "settings", |repo| {
            fs::create_dir_all(repo.join(".mimir")).expect("mimir dir should be created");
            fs::write(repo.join(".mimir/settings.json"), "{}").expect("settings should be written");
        });
        assert_requires_trust(temp.path(), "mimir-skills", |repo| {
            fs::create_dir_all(repo.join(".mimir/skills"))
                .expect("mimir skills dir should be created");
        });
        assert_requires_trust(temp.path(), "agent-skills", |repo| {
            fs::create_dir_all(repo.join(".agents/skills"))
                .expect("agent skills dir should be created");
        });
    }

    #[test]
    fn saved_trust_wins_over_default_never() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        fs::create_dir_all(repo.join(".mimir")).expect("mimir dir should be created");
        fs::write(repo.join(".mimir/settings.json"), "{}").expect("settings should be written");
        let store = ProjectTrustStore::new(temp.path().join("agent"));
        store.set(&repo, true).expect("trust should be saved");

        let (trusted, warnings) = resolve_project_trust(
            &repo,
            &store,
            DefaultProjectTrust::Never,
            None,
            ProjectTrustInteraction::Headless,
        );

        assert!(trusted);
        assert!(warnings.is_empty());
    }

    #[test]
    fn trust_store_ignores_null_entries() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let repo = temp.path().join("repo");
        fs::create_dir_all(&repo).expect("repo should be created");
        let store = ProjectTrustStore::new(temp.path().join("agent"));
        fs::create_dir_all(
            store
                .path()
                .parent()
                .expect("trust path should have parent"),
        )
        .expect("agent dir should be created");
        let mut data = BTreeMap::new();
        data.insert(
            trust_key(&canonical_project_path(&repo)),
            serde_json::Value::Null,
        );
        let contents = serde_json::to_vec(&data).expect("trust json should serialize");
        fs::write(store.path(), contents).expect("trust file should be written");

        assert!(store.get(&repo).expect("trust should load").is_none());
    }
}
