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
/// made absolute and symlink components are rejected rather than followed or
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
        check_document_path(&path)?;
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

    /// Serialize cooperating writers through a persistent sibling `.lock` file.
    /// The lock is released on every return (including unwinding), never unlinked.
    /// A stale revision returns `WouldBlock`; callers must refresh, not silently retry
    /// a user edit. The closure runs only after validating the expected revision.
    ///
    /// Unknown fields survive because the closure edits the current object. New
    /// files are private (0600 on Unix); replacements retain existing permissions.
    /// The returned snapshot is the committed revision. Directory-sync failures
    /// after commit are warnings, not errors that might invite a duplicate edit.
    pub(crate) fn update(
        &self,
        edit: impl FnOnce(&mut Map<String, Value>) -> io::Result<()>,
    ) -> io::Result<Self> {
        check_document_path(&self.path)?;
        let parent = self
            .path
            .parent()
            .expect("absolute document path has parent");
        fs::create_dir_all(parent)?;
        let mut lock_name = self
            .path
            .file_name()
            .expect("document has filename")
            .to_os_string();
        lock_name.push(".lock");
        let lock_path = parent.join(lock_name);
        check_document_path(&lock_path)?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let lock = options.open(&lock_path)?;
        lock.lock()?;
        check_document_path(&lock_path)?;

        let mut current = Self::read(&self.path)?;
        self.check_revision(&current)?;
        edit(
            current
                .value
                .as_object_mut()
                .expect("validated object document"),
        )?;
        let bytes = json_bytes(&current.value)?;
        let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
        temporary.write_all(&bytes)?;
        // Recheck immediately before committing, catching external edits during
        // validation. Non-cooperating writers can still race an atomic rename.
        self.check_revision(&Self::read(&self.path)?)?;
        if let Some(metadata) = check_document_path(&self.path)? {
            temporary
                .as_file()
                .set_permissions(metadata.permissions())?;
        }
        temporary.as_file().sync_all()?;
        mimir_memory::atomic_file::replace(temporary.path(), &self.path)?;
        if let Err(error) = mimir_memory::atomic_file::sync_parent(parent) {
            tracing::warn!(path = %self.path.display(), %error, "configuration committed but directory sync failed");
        }
        current.revision = Some(bytes);
        Ok(current)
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

/// Reject links (including dangling links) and non-file destinations before any
/// read/open. Checking ancestors also prevents a missing file under a linked
/// directory from escaping the selected configuration location.
fn check_document_path(path: &Path) -> io::Result<Option<fs::Metadata>> {
    let mut document = None;
    for component in path.ancestors() {
        let metadata = match fs::symlink_metadata(component) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        let valid = if component == path {
            metadata.is_file()
        } else {
            metadata.is_dir()
        };
        if !valid || metadata.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} is a symlink or not a regular configuration path",
                    component.display()
                ),
            ));
        }
        if component == path {
            document = Some(metadata);
        }
    }
    Ok(document)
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

pub(super) fn read_json_object_for_update(path: &Path) -> io::Result<Map<String, Value>> {
    match read_optional_json_for_update(path)? {
        Some(Value::Object(root)) => Ok(root),
        Some(_) => Err(io::Error::other(format!(
            "{} is not a JSON object",
            path.display()
        ))),
        None => Ok(Map::new()),
    }
}

pub(super) fn read_optional_json_for_update(path: &Path) -> io::Result<Option<Value>> {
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

pub(super) fn write_json(path: &Path, value: &Value) -> io::Result<()> {
    let json = json_bytes(value)?;
    write_bytes(path, &json)
}

pub(super) fn atomic_write_json<T: Serialize>(
    path: &Path,
    value: &T,
) -> io::Result<Option<String>> {
    atomic_write_json_with_parent_sync(path, value, mimir_memory::atomic_file::sync_parent)
}

pub(super) fn atomic_write_json_with_parent_sync<T: Serialize>(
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
        let mut temp = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temp_path)?;
        serde_json::to_writer_pretty(&mut temp, value)?;
        temp.write_all(b"\n")?;
        temp.sync_all()?;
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

pub(super) fn write_private_json(path: &Path, value: &Value) -> io::Result<()> {
    let json = json_bytes(value)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(&json)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn json_bytes(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    json.push(b'\n');
    Ok(json)
}

fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)
}

#[cfg(test)]
mod tests;
