use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

use serde_json::Value;

use super::{ConfigStore, MimirSettings, provider_models::apply_models_dev_value};

const DEFAULT_MODELS_DEV_URL: &str = "https://models.dev/api.json";
const MODELS_DEV_URL_ENV: &str = "MIMIR_MODELS_URL";
const MODELS_DEV_PATH_ENV: &str = "MIMIR_MODELS_PATH";
const DISABLE_MODELS_FETCH_ENV: &str = "MIMIR_DISABLE_MODELS_FETCH";
const CACHE_TTL: Duration = Duration::from_mins(5);
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

pub(super) fn apply_models_dev_catalog(
    store: &ConfigStore,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let options = ModelsDevOptions::from_env(store.models_dev_cache_path());
    if let Some(value) = load_models_dev_catalog(&options, warnings) {
        apply_models_dev_value(&value, "models.dev cache", settings, warnings);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ModelsDevOptions {
    url: String,
    cache_path: PathBuf,
    disable_fetch: bool,
    ttl: Duration,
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
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(cache_path: PathBuf) -> Self {
        Self {
            url: DEFAULT_MODELS_DEV_URL.to_string(),
            cache_path,
            disable_fetch: false,
            ttl: CACHE_TTL,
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
}

fn load_models_dev_catalog(
    options: &ModelsDevOptions,
    warnings: &mut Vec<String>,
) -> Option<Value> {
    load_models_dev_catalog_with_fetch(options, warnings, fetch_models_dev_api)
}

pub(super) fn load_models_dev_catalog_with_fetch(
    options: &ModelsDevOptions,
    warnings: &mut Vec<String>,
    fetch: impl FnOnce(&str) -> Result<String, String>,
) -> Option<Value> {
    let cached = read_cached_json(&options.cache_path, warnings);
    if cache_is_fresh(&options.cache_path, options.ttl)
        && let Some(value) = cached
    {
        return Some(value);
    }

    if options.disable_fetch {
        return cached;
    }

    match fetch(&options.url).and_then(|text| parse_json_text(&text)) {
        Ok(value) => {
            if let Err(error) = write_cache(&options.cache_path, &value) {
                warnings.push(format!(
                    "failed to write models.dev cache {}: {error}",
                    options.cache_path.display()
                ));
            }
            Some(value)
        }
        Err(error) => {
            warnings.push(format!("failed to refresh models.dev catalog: {error}"));
            cached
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
    match serde_json::from_str(&text) {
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

fn parse_json_text(text: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|error| error.to_string())
}

fn write_cache(path: &Path, value: &Value) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_vec_pretty(value)?;
    fs::write(path, text)
}

fn fetch_models_dev_api(url: &str) -> Result<String, String> {
    let url = url.to_string();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = fetch_models_dev_api_on_thread(&url);
        let _ = tx.send(result);
    });
    rx.recv_timeout(FETCH_TIMEOUT + Duration::from_secs(1))
        .map_err(|_| "refresh timed out".to_string())?
}

fn fetch_models_dev_api_on_thread(url: &str) -> Result<String, String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    runtime.block_on(async {
        let client = reqwest::Client::builder()
            .timeout(FETCH_TIMEOUT)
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
    })
}
