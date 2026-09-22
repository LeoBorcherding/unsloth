//! Directory-backed skill mutations. Callers select a trusted project or global
//! root, never a plugin content path. All mutations serialize per root and check
//! the complete directory revision (including reference files) before committing.
//! Symlinks are deliberately read-only, even when their target stays in the root.
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Component, Path, PathBuf},
};

use mimir_tools::skills::discovery::{
    PROJECT_AGENTS_SKILLS_DIR, PROJECT_MIMIR_SKILLS_DIR, parse_disk_skill,
};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug)]
pub(crate) enum SkillRoot {
    Mimir,
    Agents,
}

impl SkillRoot {
    fn relative_path(self) -> &'static str {
        match self {
            Self::Mimir => PROJECT_MIMIR_SKILLS_DIR,
            Self::Agents => PROJECT_AGENTS_SKILLS_DIR,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SkillFiles {
    root: PathBuf,
}

/// A source-targeted draft token. Its private revision includes references, so a
/// remove confirmation cannot silently delete files added since it was opened.
#[derive(Clone)]
pub(crate) struct SkillFileSnapshot {
    files: SkillFiles,
    path: PathBuf,
    content: String,
    revision: BTreeMap<PathBuf, Option<[u8; 32]>>,
}

impl std::fmt::Debug for SkillFileSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillFileSnapshot")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl SkillFiles {
    /// `project` must be the selected session project, not a contributed source.
    pub(crate) fn project(project: &Path, root: SkillRoot) -> io::Result<Self> {
        let root = absolute_checked(&project.join(root.relative_path()))?;
        Ok(Self { root })
    }

    /// Skill roots intentionally do not follow `MIMIR_CODING_AGENT_DIR`.
    pub(crate) fn global(root: SkillRoot) -> io::Result<Self> {
        Self::project(
            &dirs::home_dir().ok_or_else(|| invalid("home directory unavailable"))?,
            root,
        )
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Exact path must be `<selected-root>/<directory>/SKILL.md`. Bundled and
    /// plugin-provided records have no writable path under these native roots.
    pub(crate) fn read(&self, path: &Path) -> io::Result<SkillFileSnapshot> {
        let path = absolute_checked(path)?;
        let relative = path
            .strip_prefix(&self.root)
            .map_err(|_| invalid("skill is outside selected root"))?;
        let parts = relative.components().collect::<Vec<_>>();
        if parts.len() != 2 || parts[1].as_os_str() != "SKILL.md" {
            return Err(invalid(
                "select a directory-backed SKILL.md in the selected root",
            ));
        }
        let directory = path
            .parent()
            .ok_or_else(|| invalid("skill directory missing"))?;
        let revision = tree_revision(directory)?;
        let content = fs::read_to_string(&path)?;
        // Detect edits racing the read of the body.
        if revision.get(Path::new("SKILL.md")) != Some(&Some(digest(content.as_bytes()))) {
            return Err(conflict());
        }
        Ok(SkillFileSnapshot {
            files: self.clone(),
            path,
            content,
            revision,
        })
    }

    pub(crate) fn create(&self, name: &str, content: &str) -> io::Result<SkillFileSnapshot> {
        let directory = self.skill_directory(name)?;
        let path = directory.join("SKILL.md");
        validate(&path, content)?;
        let _lock = self.lock()?;
        check_path(&directory)?;
        // create_dir, unlike rename, refuses even an empty existing directory.
        fs::create_dir(&directory)?;
        if let Err(error) = write_new(&path, content.as_bytes()) {
            let _ = fs::remove_dir_all(&directory);
            return Err(error);
        }
        self.read(&path)
    }

    pub(crate) fn import(&self, source: &Path) -> io::Result<SkillFileSnapshot> {
        let source = absolute_checked(source)?;
        let name = source
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| invalid("source must be a named skill directory"))?;
        let directory = self.skill_directory(name)?;
        let source_revision = tree_revision(&source)?;
        let content = fs::read_to_string(source.join("SKILL.md"))?;
        validate(&directory.join("SKILL.md"), &content)?;
        if directory.starts_with(&source) || source.starts_with(&directory) {
            return Err(invalid("source and destination skill directories overlap"));
        }
        let _lock = self.lock()?;
        check_path(&directory)?;
        fs::create_dir(&directory)?;
        let result = Self::copy_import(&source, &directory, &source_revision);
        if let Err(error) = result {
            let _ = fs::remove_dir_all(&directory);
            return Err(error);
        }
        self.read(&directory.join("SKILL.md"))
    }

    fn copy_import(
        source: &Path,
        destination: &Path,
        revision: &BTreeMap<PathBuf, Option<[u8; 32]>>,
    ) -> io::Result<()> {
        for (relative, hash) in revision {
            if relative == Path::new("SKILL.md") {
                continue;
            }
            let target = destination.join(relative);
            if hash.is_none() {
                fs::create_dir(&target)?;
            } else {
                let source_file = source.join(relative);
                check_path(&source_file)?;
                let bytes = fs::read(&source_file)?;
                if Some(digest(&bytes)) != *hash {
                    return Err(conflict());
                }
                write_new(&target, &bytes)?;
                fs::set_permissions(&target, fs::metadata(source_file)?.permissions())?;
            }
        }
        check_path(&source.join("SKILL.md"))?;
        let content = fs::read(source.join("SKILL.md"))?;
        if &tree_revision(source)? != revision
            || revision.get(Path::new("SKILL.md")) != Some(&Some(digest(&content)))
        {
            return Err(conflict());
        }
        // Publish the discovery entry only once references have been copied.
        write_new(&destination.join("SKILL.md"), &content)
    }

    fn skill_directory(&self, name: &str) -> io::Result<PathBuf> {
        let mut parts = Path::new(name).components();
        if !matches!(parts.next(), Some(Component::Normal(_)))
            || parts.next().is_some()
            || name.contains(['/', '\\'])
        {
            return Err(invalid("skill name must be one directory component"));
        }
        Ok(self.root.join(name))
    }

    fn lock(&self) -> io::Result<File> {
        check_path(&self.root)?;
        fs::create_dir_all(&self.root)?;
        let path = self.root.join(".authoring.lock");
        check_path(&path)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        file.lock()?;
        check_path(&self.root)?;
        check_path(&path)?;
        Ok(file)
    }
}

impl SkillFileSnapshot {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
    pub(crate) fn content(&self) -> &str {
        &self.content
    }

    pub(crate) fn edit(&self, content: &str) -> io::Result<Self> {
        validate(&self.path, content)?;
        let _lock = self.files.lock()?;
        self.check_revision()?;
        let directory = self
            .path
            .parent()
            .ok_or_else(|| invalid("skill directory missing"))?;
        let mut temporary = tempfile::NamedTempFile::new_in(&self.files.root)?;
        temporary.write_all(content.as_bytes())?;
        temporary
            .as_file()
            .set_permissions(fs::metadata(&self.path)?.permissions())?;
        temporary.as_file().sync_all()?;
        self.check_revision()?;
        mimir_memory::atomic_file::replace(temporary.path(), &self.path)?;
        if let Err(error) = mimir_memory::atomic_file::sync_parent(directory) {
            tracing::warn!(%error, "skill saved but directory sync failed");
        }
        self.files.read(&self.path)
    }

    pub(crate) fn remove(&self) -> io::Result<()> {
        let _lock = self.files.lock()?;
        self.check_revision()?;
        fs::remove_dir_all(
            self.path
                .parent()
                .ok_or_else(|| invalid("skill directory missing"))?,
        )
    }

    fn check_revision(&self) -> io::Result<()> {
        let current = self.files.read(&self.path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                conflict()
            } else {
                error
            }
        })?;
        if current.revision != self.revision {
            return Err(conflict());
        }
        Ok(())
    }
}

fn validate(path: &Path, content: &str) -> io::Result<()> {
    parse_disk_skill(path, content).map(|_| ()).map_err(invalid)
}

fn absolute_checked(path: &Path) -> io::Result<PathBuf> {
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(invalid("parent traversal is not allowed"));
    }
    let path = std::path::absolute(path)?;
    check_path(&path)?;
    Ok(path)
}

fn check_path(path: &Path) -> io::Result<()> {
    for ancestor in path.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(metadata)
                if metadata.file_type().is_symlink()
                    || (!metadata.is_file() && !metadata.is_dir()) =>
            {
                return Err(invalid("symlink or non-regular skill paths are read-only"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn tree_revision(directory: &Path) -> io::Result<BTreeMap<PathBuf, Option<[u8; 32]>>> {
    check_path(directory)?;
    let mut revision = BTreeMap::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(parent) = pending.pop() {
        for entry in fs::read_dir(&parent)? {
            let entry = entry?;
            let path = entry.path();
            check_path(&path)?;
            let relative = path
                .strip_prefix(directory)
                .map_err(|_| invalid("skill path escaped root"))?
                .to_path_buf();
            if entry.file_type()?.is_dir() {
                revision.insert(relative, None);
                pending.push(path);
            } else {
                revision.insert(relative, Some(digest(&fs::read(path)?)));
            }
        }
    }
    Ok(revision)
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn conflict() -> io::Error {
    io::Error::new(
        io::ErrorKind::WouldBlock,
        "skill directory changed; refresh before saving or removing",
    )
}

#[cfg(test)]
mod tests;
