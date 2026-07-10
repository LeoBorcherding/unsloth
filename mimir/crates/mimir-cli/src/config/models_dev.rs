use std::{
    fs::{self, File, OpenOptions, TryLockError},
    future::Future,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::{ConfigStore, MimirSettings, provider_models::apply_models_dev_value};

const DEFAULT_MODELS_DEV_URL: &str = "https://models.dev/api.json";
const MODELS_DEV_URL_ENV: &str = "MIMIR_MODELS_URL";
const MODELS_DEV_PATH_ENV: &str = "MIMIR_MODELS_PATH";
const DISABLE_MODELS_FETCH_ENV: &str = "MIMIR_DISABLE_MODELS_FETCH";
const CACHE_TTL: Duration = Duration::from_mins(5);
const REFRESH_TIMEOUT: Duration = Duration::from_secs(10);
const LOCK_RETRY_INTERVAL: Duration = Duration::from_millis(25);

pub(super) fn apply_models_dev_catalog(
    store: &ConfigStore,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let options = ModelsDevOptions::from_env(store.models_dev_cache_path());
    if let Some(value) = load_local_catalog(&options, warnings) {
        apply_models_dev_value(&value, "models.dev cache", settings, warnings);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelsDevCatalogSnapshot {
    value: Value,
    durability_warning: Option<String>,
}

impl ModelsDevCatalogSnapshot {
    pub(crate) fn apply(&self, settings: &mut MimirSettings, warnings: &mut Vec<String>) {
        apply_models_dev_value(&self.value, "models.dev refresh", settings, warnings);
        if let Some(warning) = &self.durability_warning {
            warnings.push(warning.clone());
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ModelsDevOptions {
    url: String,
    cache_path: PathBuf,
    disable_fetch: bool,
    ttl: Duration,
    timeout: Duration,
}

impl ModelsDevOptions {
    fn from_env(default_cache_path: PathBuf) -> Self {
        let url = std::env::var(MODELS_DEV_URL_ENV).ok().map_or_else(
            || DEFAULT_MODELS_DEV_URL.to_string(),
            |url| models_dev_api_url(&url),
        );
        let cache_path =
            std::env::var_os(MODELS_DEV_PATH_ENV).map_or(default_cache_path, PathBuf::from);
        Self {
            url,
            cache_path,
            disable_fetch: env_fetch_disabled(),
            ttl: CACHE_TTL,
            timeout: REFRESH_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(cache_path: PathBuf) -> Self {
        Self {
            url: DEFAULT_MODELS_DEV_URL.to_string(),
            cache_path,
            disable_fetch: false,
            ttl: CACHE_TTL,
            timeout: REFRESH_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn with_url(mut self, url: impl Into<String>) -> Self {
        self.url = url.into();
        self
    }

    #[cfg(test)]
    pub(super) const fn with_disable_fetch(mut self, disable_fetch: bool) -> Self {
        self.disable_fetch = disable_fetch;
        self
    }

    #[cfg(test)]
    pub(super) const fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = ttl;
        self
    }

    #[cfg(test)]
    pub(super) const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

pub(crate) async fn refresh_models_dev_catalog(
    store: &ConfigStore,
    cancellation: &CancellationToken,
) -> Result<Option<ModelsDevCatalogSnapshot>, String> {
    let options = ModelsDevOptions::from_env(store.models_dev_cache_path());
    refresh_models_dev_catalog_with_fetch(&options, cancellation, |url| {
        let url = url.to_string();
        async move { fetch_models_dev_api(&url).await }
    })
    .await
}

pub(super) fn load_local_catalog(
    options: &ModelsDevOptions,
    warnings: &mut Vec<String>,
) -> Option<Value> {
    read_cached_json(&options.cache_path, warnings)
}

pub(super) async fn refresh_models_dev_catalog_with_fetch<F, Fut>(
    options: &ModelsDevOptions,
    cancellation: &CancellationToken,
    fetch: F,
) -> Result<Option<ModelsDevCatalogSnapshot>, String>
where
    F: FnOnce(&str) -> Fut,
    Fut: Future<Output = Result<String, String>>,
{
    if options.disable_fetch || cache_is_fresh(&options.cache_path, options.ttl) {
        return Ok(None);
    }

    let refresh = async {
        let _lock = acquire_cache_lock(&options.cache_path, cancellation).await?;
        if cache_is_fresh(&options.cache_path, options.ttl) {
            return Ok(None);
        }
        let text = fetch(&options.url).await?;
        let value = parse_catalog_text(&text)?;
        let durability_warning =
            atomic_write_cache(&options.cache_path, &value).map_err(|error| {
                format!(
                    "failed to write models.dev cache {}: {error}",
                    options.cache_path.display()
                )
            })?;
        Ok(Some(ModelsDevCatalogSnapshot {
            value,
            durability_warning,
        }))
    };

    tokio::select! {
        () = cancellation.cancelled() => Err("models.dev refresh cancelled".to_string()),
        result = tokio::time::timeout(options.timeout, refresh) => {
            result.map_err(|_| "models.dev refresh timed out".to_string())?
        }
    }
}

fn models_dev_api_url(source: &str) -> String {
    let source = source.trim();
    if Path::new(source)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    {
        source.to_string()
    } else {
        format!("{}/api.json", source.trim_end_matches('/'))
    }
}

fn env_fetch_disabled() -> bool {
    #[cfg(test)]
    if std::env::var_os("MIMIR_ENABLE_MODELS_FETCH_TEST").is_none() {
        return true;
    }

    std::env::var(DISABLE_MODELS_FETCH_ENV)
        .ok()
        .is_some_and(|value| {
            let value = value.trim();
            !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
        })
}

fn cache_is_fresh(path: &Path, ttl: Duration) -> bool {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .and_then(|modified| modified.elapsed().map_err(io::Error::other))
        .is_ok_and(|age| age < ttl)
}

fn read_cached_json(path: &Path, warnings: &mut Vec<String>) -> Option<Value> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
        Err(error) => {
            warnings.push(format!(
                "failed to read models.dev cache {}: {error}",
                path.display()
            ));
            return None;
        }
    };
    match parse_catalog_text(&text) {
        Ok(value) => Some(value),
        Err(error) => {
            warnings.push(format!(
                "failed to parse models.dev cache {}: {error}",
                path.display()
            ));
            None
        }
    }
}

fn parse_catalog_text(text: &str) -> Result<Value, String> {
    let value: Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    if !value.is_object() {
        return Err("catalog root must be an object".to_string());
    }
    Ok(value)
}

async fn acquire_cache_lock(
    cache_path: &Path,
    cancellation: &CancellationToken,
) -> Result<File, String> {
    let lock_path = cache_path.with_extension("json.lock");
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|error| error.to_string())?;
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(TryLockError::WouldBlock) => {
                tokio::select! {
                    () = cancellation.cancelled() => {
                        return Err("models.dev refresh cancelled".to_string());
                    }
                    () = tokio::time::sleep(LOCK_RETRY_INTERVAL) => {}
                }
            }
            Err(TryLockError::Error(error)) => return Err(error.to_string()),
        }
    }
}

fn atomic_write_cache(path: &Path, value: &Value) -> io::Result<Option<String>> {
    atomic_write_cache_with_parent_sync(path, value, sync_parent_directory)
}

pub(super) fn atomic_write_cache_with_parent_sync(
    path: &Path,
    value: &Value,
    sync_parent: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<Option<String>> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("models.dev.json");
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
        atomic_replace(&temp_path, path)
    })();
    if let Err(error) = commit_result {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }

    // The replacement is already committed; directory sync only strengthens crash durability.
    Ok(sync_parent(parent).err().map(|error| {
        format!(
            "models.dev cache was updated, but failed to sync directory {}: {error}",
            parent.display()
        )
    }))
}

#[cfg(not(windows))]
pub(super) fn atomic_replace(source: &Path, destination: &Path) -> io::Result<()> {
    fs::rename(source, destination)
}

#[cfg(windows)]
pub(super) fn atomic_replace(source: &Path, destination: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
        REPLACEFILE_IGNORE_MERGE_ERRORS, ReplaceFileW,
    };

    fn wide_null(path: &Path) -> Vec<u16> {
        path.as_os_str().encode_wide().chain(Some(0)).collect()
    }

    let destination_exists = destination.exists();
    let source = wide_null(source);
    let destination = wide_null(destination);
    // ReplaceFileW keeps the existing destination intact when replacement fails.
    // SAFETY: both paths are NUL-terminated UTF-16, and optional pointers are null.
    let replaced = unsafe {
        if destination_exists {
            ReplaceFileW(
                destination.as_ptr(),
                source.as_ptr(),
                ptr::null(),
                REPLACEFILE_IGNORE_MERGE_ERRORS,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        } else {
            MoveFileExW(
                source.as_ptr(),
                destination.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        }
    };
    if replaced == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(unix)]
fn sync_parent_directory(parent: &Path) -> io::Result<()> {
    File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent_directory(_parent: &Path) -> io::Result<()> {
    Ok(())
}

async fn fetch_models_dev_api(url: &str) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .timeout(REFRESH_TIMEOUT)
        .user_agent("mimir/models.dev")
        .build()
        .map_err(|error| error.to_string())?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| error.to_string())?
        .error_for_status()
        .map_err(|error| error.to_string())?;
    response.text().await.map_err(|error| error.to_string())
}
