use std::{
    fs,
    fs::OpenOptions,
    io::{self, Write},
    path::Path,
};

use serde::Serialize;
use serde_json::{Map, Value};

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
