//! Editing a directory-backed native skill, `<root>/<name>/SKILL.md`, under the
//! global or trusted-project `.mimir/skills` and `.agents/skills` roots, or the
//! single extra root named by `MIMIR_SKILLS_DIR`.
use std::{
    fs, io,
    path::{Path, PathBuf},
};

use mimir_tools::skills::discovery::{
    PROJECT_AGENTS_SKILLS_DIR, PROJECT_MIMIR_SKILLS_DIR, extra_skill_root, parse_disk_skill,
};

#[derive(Clone, Debug)]
pub(crate) struct SkillFile {
    path: PathBuf,
    content: String,
}

impl SkillFile {
    /// Opens `path` if it is a `SKILL.md` directly inside a writable native root.
    pub(crate) fn open(path: &Path, cwd: &Path, trusted: bool) -> io::Result<Self> {
        Self::open_in(path, &roots(cwd, trusted))
    }

    fn open_in(path: &Path, roots: &[PathBuf]) -> io::Result<Self> {
        let inside_root = roots.iter().any(|root| {
            path.strip_prefix(root).is_ok_and(|relative| {
                relative.components().count() == 2 && relative.ends_with("SKILL.md")
            })
        });
        if !inside_root {
            return Err(invalid("skill is outside writable native roots"));
        }
        Ok(Self {
            path: path.to_path_buf(),
            content: fs::read_to_string(path)?,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn content(&self) -> &str {
        &self.content
    }

    pub(crate) fn edit(&self, content: &str) -> io::Result<()> {
        parse_disk_skill(&self.path, content).map_err(invalid)?;
        crate::config::replace_if_unchanged(
            &self.path,
            Some(self.content.as_bytes()),
            content.as_bytes(),
        )
    }

    /// Removes the whole skill directory, including references.
    pub(crate) fn remove(&self) -> io::Result<()> {
        self.ensure_unchanged()?;
        fs::remove_dir_all(self.path.parent().expect("skill file has a directory"))
    }

    fn ensure_unchanged(&self) -> io::Result<()> {
        if fs::read_to_string(&self.path).ok().as_deref() == Some(self.content.as_str()) {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "skill changed on disk; refresh before saving or removing",
            ))
        }
    }
}

/// Global roots intentionally do not follow `MIMIR_CODING_AGENT_DIR`.
fn roots(cwd: &Path, trusted: bool) -> Vec<PathBuf> {
    let mut bases = dirs::home_dir().into_iter().collect::<Vec<_>>();
    if trusted {
        bases.push(cwd.to_path_buf());
    }
    let mut roots = bases
        .iter()
        .flat_map(|base| {
            [PROJECT_MIMIR_SKILLS_DIR, PROJECT_AGENTS_SKILLS_DIR].map(|root| base.join(root))
        })
        .collect::<Vec<_>>();
    roots.extend(extra_skill_root());
    roots
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SKILL: &str = "---\nname: demo\ndescription: Demo skill\n---\n\nBody.\n";

    #[test]
    fn edits_and_removes_only_unchanged_project_skills() {
        let project = tempfile::tempdir().unwrap();
        let directory = project.path().join(PROJECT_MIMIR_SKILLS_DIR).join("demo");
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("SKILL.md");
        fs::write(&path, SKILL).unwrap();

        assert!(SkillFile::open(&path, project.path(), false).is_err());
        let file = SkillFile::open(&path, project.path(), true).unwrap();
        let edited = SKILL.replace("Body.", "Edited.");
        file.edit(&edited).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), edited);

        // `file` still holds the original content, so it is now stale.
        assert_eq!(
            file.edit(SKILL).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(file.remove().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        SkillFile::open(&path, project.path(), true)
            .unwrap()
            .remove()
            .unwrap();
        assert!(!directory.exists());
    }

    #[test]
    fn edits_and_removes_skills_under_an_injected_extra_root() {
        let extra = tempfile::tempdir().unwrap();
        let directory = extra.path().join("demo");
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("SKILL.md");
        fs::write(&path, SKILL).unwrap();

        assert!(SkillFile::open_in(&path, &[]).is_err());
        let roots = [extra.path().to_path_buf()];
        let file = SkillFile::open_in(&path, &roots).unwrap();
        let edited = SKILL.replace("Body.", "Edited.");
        file.edit(&edited).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), edited);

        SkillFile::open_in(&path, &roots).unwrap().remove().unwrap();
        assert!(!directory.exists());
    }
}
