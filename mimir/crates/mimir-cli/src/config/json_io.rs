use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use serde::Serialize;
use serde_json::{Map, Value};

/// An object document and its exact on-disk revision, including absence.
///
/// Missing files read as empty objects without creating directories. Paths are
/// made absolute and symlinks followed, so the real file is what gets
/// replaced. Contents are deliberately omitted from Debug (they may be secret).
#[derive(Clone)]
pub(crate) struct DocumentSnapshot {
    path: PathBuf,
    revision: Option<Vec<u8>>,
    value: Value,
}

impl std::fmt::Debug for DocumentSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocumentSnapshot")
            .field("path", &self.path)
            .field("exists", &self.revision.is_some())
            .finish_non_exhaustive()
    }
}

impl DocumentSnapshot {
    pub(crate) fn read(path: &Path) -> io::Result<Self> {
        let path = std::path::absolute(path)?;
        if path.file_name().is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "configuration path needs a filename",
            ));
        }
        let path = resolve_document_path(&path)?;
        let revision = match fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let value = match &revision {
            Some(bytes) => serde_json::from_slice(bytes).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("failed to parse {}: {error}", path.display()),
                )
            })?,
            None => Value::Object(Map::new()),
        };
        if !value.is_object() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is not a JSON object", path.display()),
            ));
        }
        Ok(Self {
            path,
            revision,
            value,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn value(&self) -> &Value {
        &self.value
    }

    /// Commit an edit of the current object if the document still has this
    /// snapshot's revision; a stale revision returns `WouldBlock`, and callers
    /// must refresh rather than silently retry a user edit (see [`Self::modify`]).
    ///
    /// Unknown fields survive because the closure edits the current object. The
    /// returned snapshot is the committed revision.
    pub(crate) fn update(
        &self,
        edit: impl FnOnce(&mut Map<String, Value>) -> io::Result<()>,
    ) -> io::Result<Self> {
        let _writer = WRITERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut current = Self::read(&self.path)?;
        self.check_revision(&current)?;
        edit(
            current
                .value
                .as_object_mut()
                .expect("validated object document"),
        )?;
        let bytes = json_bytes(&current.value)?;
        commit(&self.path, self.revision.as_deref(), &bytes)?;
        current.revision = Some(bytes);
        Ok(current)
    }

    /// Read-edit-commit for machine writers: a concurrent change is re-read and
    /// the edit re-applied, up to three attempts.
    pub(crate) fn modify(
        path: &Path,
        mut edit: impl FnMut(&mut Map<String, Value>) -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut attempts = 0;
        loop {
            match Self::read(path)?.update(&mut edit) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock && attempts < 2 => {
                    attempts += 1;
                }
                result => return result,
            }
        }
    }

    fn check_revision(&self, current: &Self) -> io::Result<()> {
        if self.revision != current.revision {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "{} changed since it was read; refresh before saving",
                    self.path.display()
                ),
            ));
        }
        Ok(())
    }
}

/// In-process writers are serialized; other processes are caught by the
/// revision recheck in [`replace_if_unchanged`].
static WRITERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Atomically replace `path` with `bytes` if it still holds exactly `expected`
/// (`None`: absent), else `WouldBlock`. New files are private (0600 on Unix);
/// replacements keep the existing permissions. A directory-sync failure after
/// the commit is only logged, so it cannot invite a duplicate edit.
pub(crate) fn replace_if_unchanged(
    path: &Path,
    expected: Option<&[u8]>,
    bytes: &[u8],
) -> io::Result<()> {
    let _writer = WRITERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    commit(path, expected, bytes)
}

fn commit(path: &Path, expected: Option<&[u8]>, bytes: &[u8]) -> io::Result<()> {
    let path = std::path::absolute(path)?;
    let parent = path.parent().expect("absolute document path has parent");
    let stale = || {
        io::Error::new(
            io::ErrorKind::WouldBlock,
            format!(
                "{} changed since it was read; refresh before saving",
                path.display()
            ),
        )
    };
    let current = || match fs::read(&path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    };
    if current()?.as_deref() != expected {
        return Err(stale());
    }
    fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(bytes)?;
    if let Ok(metadata) = fs::metadata(&path) {
        temporary
            .as_file()
            .set_permissions(metadata.permissions())?;
    }
    temporary.as_file().sync_all()?;
    // Recheck immediately before committing to catch edits made meanwhile.
    if current()?.as_deref() != expected {
        return Err(stale());
    }
    mimir_memory::atomic_file::replace(temporary.path(), &path)?;
    if let Err(error) = mimir_memory::atomic_file::sync_parent(parent) {
        tracing::warn!(path = %path.display(), %error, "file committed but directory sync failed");
    }
    Ok(())
}

/// Reject links (including dangling links) and non-file destinations before any
/// read/open. Checking ancestors also prevents a missing file under a linked
/// directory from escaping the selected configuration location.
/// The real file behind `path`: symlinks (a dotfiles-managed agent directory,
/// a linked settings file) are followed, so writes replace the target and
/// leave the link in place. Missing trailing components are kept as given.
fn resolve_document_path(path: &Path) -> io::Result<PathBuf> {
    let mut missing = Vec::new();
    let mut existing = path;
    let resolved = loop {
        match fs::canonicalize(existing) {
            Ok(real) => break real,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let (Some(name), Some(parent)) = (existing.file_name(), existing.parent()) else {
                    return Err(error);
                };
                missing.push(name.to_owned());
                existing = parent;
            }
            Err(error) => return Err(error),
        }
    };
    let resolved = missing
        .into_iter()
        .rev()
        .fold(resolved, |path, name| path.join(name));
    if resolved.exists() && !resolved.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", resolved.display()),
        ));
    }
    Ok(resolved)
}

pub(super) fn read_optional_json(path: &Path, warnings: &mut Vec<String>) -> Option<Value> {
    match read_optional_json_for_update(path) {
        Ok(value) => value,
        Err(error) => {
            warnings.push(error.to_string());
            None
        }
    }
}

fn read_optional_json_for_update(path: &Path) -> io::Result<Option<Value>> {
    match fs::read_to_string(path) {
        Ok(contents) => serde_json::from_str(&contents).map(Some).map_err(|error| {
            io::Error::other(format!("failed to parse {}: {error}", path.display()))
        }),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(io::Error::new(
            error.kind(),
            format!("failed to read {}: {error}", path.display()),
        )),
    }
}

pub(super) fn object_field<'a>(
    root: &'a mut Map<String, Value>,
    key: &str,
) -> &'a mut Map<String, Value> {
    if !root.get(key).is_some_and(Value::is_object) {
        root.insert(key.to_string(), Value::Object(Map::new()));
    }
    root.get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("object field was inserted")
}

/// Atomically replace a machine-owned file (caches) with no revision check.
pub(super) fn write_atomic<T: Serialize>(path: &Path, value: &T) -> io::Result<Option<String>> {
    write_atomic_with_parent_sync(path, value, mimir_memory::atomic_file::sync_parent)
}

pub(super) fn write_atomic_with_parent_sync<T: Serialize>(
    path: &Path,
    value: &T,
    sync_parent: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<Option<String>> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("cache.json");
    let temp_path = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let commit_result = (|| {
        let mut temp = io::BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&temp_path)?,
        );
        serde_json::to_writer_pretty(&mut temp, value)?;
        temp.write_all(b"\n")?;
        temp.into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()?;
        mimir_memory::atomic_file::replace(&temp_path, path)
    })();
    if let Err(error) = commit_result {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }

    // The replacement is committed; directory sync only strengthens crash durability.
    Ok(sync_parent(parent).err().map(|error| {
        format!(
            "cache {} was updated, but failed to sync directory {}: {error}",
            path.display(),
            parent.display()
        )
    }))
}

fn json_bytes(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    json.push(b'\n');
    Ok(json)
}

#[cfg(test)]
mod tests;
