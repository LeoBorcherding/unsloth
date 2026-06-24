//! Mimir instruction loading.
//!
//! Loads AGENTS.md instruction files from Mimir-owned locations:
//! 1. User: `~/.mimir/AGENTS.md`
//! 2. Project: `AGENTS.md`, walking from ancestors to the working directory
//! 3. Local: `.mimir/AGENTS.md`, walking from ancestors to the working directory

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Scope of a Mimir instruction file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstructionScope {
    User = 0,
    Project = 1,
    Local = 2,
}

/// A loaded Mimir instruction file with metadata.
#[derive(Debug, Clone)]
pub struct InstructionFileInfo {
    pub path: PathBuf,
    pub scope: InstructionScope,
    pub content: String,
    pub mtime: u64,
}

const MAX_INCLUDE_DEPTH: usize = 10;
const MAX_INCLUDE_SIZE: u64 = 40_000;

/// Load all Mimir instruction files for a project.
///
/// Files are returned in prompt order: user instructions first, then project
/// and local files from the outermost ancestor to the working directory.
#[must_use]
pub fn load_all_instruction_files(project_root: &Path) -> Vec<InstructionFileInfo> {
    load_instruction_files(project_root)
}

/// Load Mimir instruction files for a project.
///
/// User instructions are loaded first. Project and local instructions are
/// always loaded from the outermost ancestor to the working directory.
#[must_use]
pub fn load_instruction_files(project_root: &Path) -> Vec<InstructionFileInfo> {
    let mut files = Vec::new();

    if let Some(info) = dirs::home_dir()
        .map(|home| home.join(".mimir").join("AGENTS.md"))
        .and_then(|path| load_instruction_file(&path, InstructionScope::User))
    {
        files.push(info);
    }

    for dir in ancestor_dirs(project_root) {
        let project_path = dir.join("AGENTS.md");
        if let Some(info) = load_instruction_file(&project_path, InstructionScope::Project) {
            files.push(info);
        }

        let local_path = dir.join(".mimir").join("AGENTS.md");
        if let Some(info) = load_instruction_file(&local_path, InstructionScope::Local) {
            files.push(info);
        }
    }

    files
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

    dirs.reverse();
    dirs
}

fn load_instruction_file(path: &Path, scope: InstructionScope) -> Option<InstructionFileInfo> {
    let content = std::fs::read_to_string(path).ok()?;
    if content.trim().is_empty() {
        return None;
    }

    let mtime = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_secs());

    let body = crate::strip_frontmatter(&content);
    let base_dir = path.parent().unwrap_or(Path::new("."));
    let mut visited = HashSet::new();
    visited.insert(path.to_path_buf());
    let expanded = expand_includes(&body, base_dir, &mut visited, 0);

    Some(InstructionFileInfo {
        path: path.to_path_buf(),
        scope,
        content: expanded,
        mtime,
    })
}

fn expand_includes(
    content: &str,
    base_dir: &Path,
    visited: &mut HashSet<PathBuf>,
    depth: usize,
) -> String {
    if depth >= MAX_INCLUDE_DEPTH {
        return content.to_string();
    }

    let mut result = String::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(include_path) = trimmed.strip_prefix("@include ") {
            let include_path = include_path.trim();
            let expanded_path = if let Some(rest) = include_path.strip_prefix("~/") {
                let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
                home.join(rest)
            } else {
                base_dir.join(include_path)
            };

            if visited.contains(&expanded_path) {
                let _ = writeln!(result, "<!-- circular @include: {include_path} -->");
                continue;
            }

            if let Ok(meta) = std::fs::metadata(&expanded_path)
                && meta.len() > MAX_INCLUDE_SIZE
            {
                let _ = writeln!(
                    result,
                    "<!-- @include too large: {include_path} ({} bytes, max {MAX_INCLUDE_SIZE}) -->",
                    meta.len(),
                );
                continue;
            }

            if let Ok(included_content) = std::fs::read_to_string(&expanded_path) {
                visited.insert(expanded_path.clone());
                let included_dir = expanded_path.parent().unwrap_or(base_dir);
                let expanded = expand_includes(&included_content, included_dir, visited, depth + 1);
                result.push_str(&expanded);
                result.push('\n');
            } else {
                let _ = writeln!(result, "<!-- @include not found: {include_path} -->");
            }
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }

    result
}

/// Build a merged instruction prompt from loaded files.
#[must_use]
pub fn build_instruction_prompt(files: &[InstructionFileInfo]) -> String {
    let global = files
        .iter()
        .filter(|file| file.scope == InstructionScope::User)
        .filter_map(trimmed_content)
        .collect::<Vec<_>>()
        .join("\n\n");
    let local = files
        .iter()
        .filter(|file| file.scope != InstructionScope::User)
        .filter_map(trimmed_content)
        .collect::<Vec<_>>()
        .join("\n\n");

    if global.is_empty() && local.is_empty() {
        return String::new();
    }

    let mut prompt = String::from(
        "## GUIDELINES\n\
         You should follow the User's guidelines, marked by the XML tag `<guidelines>`, as closely as possible.\n\
         <guidelines>\n",
    );

    if !global.is_empty() {
        prompt.push_str("GLOBAL GUIDELINES FROM ~/.mimir/AGENTS.md (lower priority):\n");
        prompt.push_str(&global);
        prompt.push_str("\n\n");
    }

    if !local.is_empty() {
        prompt.push_str("LOCAL PROJECT GUIDELINES (higher priority):\n");
        prompt.push_str(&local);
        prompt.push_str("\n\n");
    }

    if !global.is_empty() && !local.is_empty() {
        prompt.push_str(
            "NOTE: If global and local guidelines conflict, the LOCAL project guidelines take precedence.\n",
        );
    }

    prompt.push_str("</guidelines>");
    prompt
}

fn trimmed_content(file: &InstructionFileInfo) -> Option<&str> {
    let content = file.content.trim();
    (!content.is_empty()).then_some(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_project_agents_md() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("AGENTS.md"), "# Project Rules\n\nUse Rust.").unwrap();

        let files = load_all_instruction_files(tmp.path());
        let project = files
            .iter()
            .find(|file| file.scope == InstructionScope::Project);

        assert!(project.is_some());
        assert!(project.unwrap().content.contains("Use Rust"));
    }

    #[test]
    fn loads_local_mimir_agents_md() {
        let tmp = tempfile::tempdir().unwrap();
        let mimir_dir = tmp.path().join(".mimir");
        std::fs::create_dir_all(&mimir_dir).unwrap();
        std::fs::write(mimir_dir.join("AGENTS.md"), "Local overrides here.").unwrap();

        let files = load_all_instruction_files(tmp.path());
        let local = files
            .iter()
            .find(|file| file.scope == InstructionScope::Local);

        assert!(local.is_some());
        assert!(local.unwrap().content.contains("Local overrides"));
    }

    #[test]
    fn ignores_other_defaults() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("GUIDES.md"), "Should not load").unwrap();
        let other_dir = tmp.path().join(".other");
        std::fs::create_dir_all(&other_dir).unwrap();
        std::fs::write(other_dir.join("GUIDES.md"), "Should not load local").unwrap();

        let files = load_all_instruction_files(tmp.path());

        assert!(
            files
                .iter()
                .all(|file| !file.content.contains("Should not load"))
        );
    }

    #[test]
    fn walks_ancestors_outermost_first() {
        let tmp = tempfile::tempdir().unwrap();
        let child = tmp.path().join("child").join("grandchild");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::write(tmp.path().join("AGENTS.md"), "Root").unwrap();
        std::fs::write(child.join("AGENTS.md"), "Child").unwrap();

        let files = load_all_instruction_files(&child);
        let project_contents = files
            .iter()
            .filter(|file| file.scope == InstructionScope::Project)
            .map(|file| file.content.trim().to_string())
            .collect::<Vec<_>>();

        assert_eq!(project_contents, vec!["Root", "Child"]);
    }

    #[test]
    fn project_comes_before_local_in_same_directory() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("AGENTS.md"), "Project").unwrap();
        let mimir_dir = tmp.path().join(".mimir");
        std::fs::create_dir_all(&mimir_dir).unwrap();
        std::fs::write(mimir_dir.join("AGENTS.md"), "Local").unwrap();

        let files = load_all_instruction_files(tmp.path());
        let project_idx = files
            .iter()
            .position(|file| file.scope == InstructionScope::Project);
        let local_idx = files
            .iter()
            .position(|file| file.scope == InstructionScope::Local);

        assert!(project_idx < local_idx);
    }

    #[test]
    fn expands_includes() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("main.md"),
            "Before\n@include extra.md\nAfter",
        )
        .unwrap();
        std::fs::write(tmp.path().join("extra.md"), "INCLUDED CONTENT").unwrap();

        let mut visited = HashSet::new();
        visited.insert(tmp.path().join("main.md"));
        let content = std::fs::read_to_string(tmp.path().join("main.md")).unwrap();
        let expanded = expand_includes(&content, tmp.path(), &mut visited, 0);

        assert!(expanded.contains("Before"));
        assert!(expanded.contains("INCLUDED CONTENT"));
        assert!(expanded.contains("After"));
    }

    #[test]
    fn detects_circular_include() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.md"), "@include b.md").unwrap();
        std::fs::write(tmp.path().join("b.md"), "@include a.md").unwrap();

        let mut visited = HashSet::new();
        visited.insert(tmp.path().join("a.md"));
        let content = std::fs::read_to_string(tmp.path().join("a.md")).unwrap();
        let expanded = expand_includes(&content, tmp.path(), &mut visited, 0);

        assert!(expanded.contains("circular"));
    }

    #[test]
    fn builds_instruction_prompt_with_global_and_local_sections() {
        let files = vec![
            InstructionFileInfo {
                path: PathBuf::from("a.md"),
                scope: InstructionScope::User,
                content: "Rule 1".into(),
                mtime: 0,
            },
            InstructionFileInfo {
                path: PathBuf::from("b.md"),
                scope: InstructionScope::Project,
                content: "Rule 2".into(),
                mtime: 0,
            },
        ];

        let prompt = build_instruction_prompt(&files);

        assert!(prompt.starts_with("## GUIDELINES"));
        assert!(prompt.contains("<guidelines>"));
        assert!(prompt.contains("GLOBAL GUIDELINES FROM ~/.mimir/AGENTS.md (lower priority):"));
        assert!(prompt.contains("LOCAL PROJECT GUIDELINES (higher priority):"));
        assert!(prompt.contains("Rule 1"));
        assert!(prompt.contains("Rule 2"));
        assert!(prompt.contains(
            "NOTE: If global and local guidelines conflict, the LOCAL project guidelines take precedence."
        ));
        assert!(prompt.ends_with("</guidelines>"));
    }

    #[test]
    fn builds_global_only_instruction_prompt() {
        let files = vec![InstructionFileInfo {
            path: PathBuf::from("a.md"),
            scope: InstructionScope::User,
            content: "Global rule".into(),
            mtime: 0,
        }];

        let prompt = build_instruction_prompt(&files);

        assert!(prompt.contains("GLOBAL GUIDELINES FROM ~/.mimir/AGENTS.md (lower priority):"));
        assert!(prompt.contains("Global rule"));
        assert!(!prompt.contains("LOCAL PROJECT GUIDELINES"));
        assert!(!prompt.contains("NOTE:"));
    }

    #[test]
    fn builds_local_only_instruction_prompt() {
        let files = vec![InstructionFileInfo {
            path: PathBuf::from("b.md"),
            scope: InstructionScope::Project,
            content: "Local rule".into(),
            mtime: 0,
        }];

        let prompt = build_instruction_prompt(&files);

        assert!(prompt.contains("LOCAL PROJECT GUIDELINES (higher priority):"));
        assert!(prompt.contains("Local rule"));
        assert!(!prompt.contains("GLOBAL GUIDELINES"));
        assert!(!prompt.contains("NOTE:"));
    }

    #[test]
    fn skips_empty_files() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("AGENTS.md"), "").unwrap();

        let files = load_all_instruction_files(tmp.path());

        assert!(
            files
                .iter()
                .all(|file| file.scope != InstructionScope::Project)
        );
    }

    #[test]
    fn strips_frontmatter() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("AGENTS.md"),
            "---\nscope: project\n---\n\nActual content.",
        )
        .unwrap();

        let files = load_all_instruction_files(tmp.path());
        let project = files
            .iter()
            .find(|file| file.scope == InstructionScope::Project)
            .unwrap();

        assert!(project.content.contains("Actual content"));
        assert!(!project.content.contains("scope: project"));
    }
}
