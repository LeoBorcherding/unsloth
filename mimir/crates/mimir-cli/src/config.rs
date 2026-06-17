use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
};

use serde_json::{Map, Value, json};

use crate::{codebase::CodebaseSettings, session::ModelSettings};

const AGENT_DIR_ENV: &str = "MIMIR_CODING_AGENT_DIR";

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MimirSettings {
    pub model: ModelSettings,
    pub codebase: CodebaseSettings,
    pub session_dir: Option<PathBuf>,
}

pub fn agent_dir() -> PathBuf {
    std::env::var_os(AGENT_DIR_ENV)
        .map_or_else(|| home_dir().join(".mimir").join("agent"), PathBuf::from)
}

pub fn settings_path() -> PathBuf {
    agent_dir().join("settings.json")
}

pub fn auth_path() -> PathBuf {
    agent_dir().join("auth.json")
}

pub fn project_settings_path(cwd: &Path) -> PathBuf {
    cwd.join(".mimir").join("settings.json")
}

pub fn load_settings(cwd: &Path) -> (MimirSettings, Vec<String>) {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();

    apply_settings_file(&settings_path(), &mut settings, &mut warnings);
    apply_settings_file(&project_settings_path(cwd), &mut settings, &mut warnings);

    (settings, warnings)
}

pub fn save_global_model_settings(model: &ModelSettings) -> io::Result<()> {
    update_global_settings(|root| {
        let model_json = object_field(root, "model");
        model_json.insert(
            "contextWindowTokens".to_string(),
            model.context_window_tokens.map_or(Value::Null, Value::from),
        );
    })
}

pub fn save_global_codebase_settings(codebase: &CodebaseSettings) -> io::Result<()> {
    update_global_settings(|root| {
        let codebase_json = object_field(root, "codebase");
        codebase_json.insert("enabled".to_string(), Value::Bool(codebase.enabled));
        codebase_json.insert("autoIndex".to_string(), Value::Bool(codebase.auto_index));
    })
}

pub fn load_auth() -> (HashMap<String, String>, Vec<String>) {
    let path = auth_path();
    let mut warnings = Vec::new();
    let Some(value) = read_optional_json(&path, &mut warnings) else {
        return (HashMap::new(), warnings);
    };

    let Some(providers) = value.as_object() else {
        return (
            HashMap::new(),
            vec![format!("{} is not a JSON object", path.display())],
        );
    };

    let keys = providers
        .iter()
        .filter_map(|(provider, auth)| {
            let auth = auth.as_object()?;
            let kind = auth.get("type")?.as_str()?;
            let key = auth.get("key")?.as_str()?.trim();
            (kind == "api_key" && !key.is_empty()).then(|| (provider.clone(), key.to_string()))
        })
        .collect();

    (keys, Vec::new())
}

pub fn save_provider_api_key(provider_id: &str, api_key: &str) -> io::Result<()> {
    let path = auth_path();
    let mut warnings = Vec::new();
    let mut root = read_optional_json(&path, &mut warnings)
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();

    root.insert(
        provider_id.to_string(),
        json!({
            "type": "api_key",
            "key": api_key,
        }),
    );
    write_json(&path, &Value::Object(root))
}

fn apply_settings_file(path: &Path, settings: &mut MimirSettings, warnings: &mut Vec<String>) {
    if let Some(value) = read_optional_json(path, warnings) {
        apply_settings_json(settings, &value);
    }
}

fn apply_settings_json(settings: &mut MimirSettings, value: &Value) {
    if let Some(tokens) = value.pointer("/model/contextWindowTokens") {
        if tokens.is_null() {
            settings.model.context_window_tokens = None;
        } else if let Some(tokens) = tokens.as_u64() {
            settings.model.context_window_tokens = Some(tokens);
        }
    }
    if let Some(enabled) = value.pointer("/codebase/enabled").and_then(Value::as_bool) {
        settings.codebase.enabled = enabled;
    }
    if let Some(auto_index) = value
        .pointer("/codebase/autoIndex")
        .and_then(Value::as_bool)
    {
        settings.codebase.auto_index = auto_index;
    }
    if let Some(session_dir) = value.pointer("/sessionDir").and_then(Value::as_str) {
        settings.session_dir = Some(PathBuf::from(session_dir));
    }
}

fn update_global_settings(update: impl FnOnce(&mut Map<String, Value>)) -> io::Result<()> {
    let path = settings_path();
    let mut root = read_optional_json_for_update(&path)?
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    update(&mut root);
    write_json(&path, &Value::Object(root))
}

fn read_optional_json(path: &Path, warnings: &mut Vec<String>) -> Option<Value> {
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

fn object_field<'a>(root: &'a mut Map<String, Value>, key: &str) -> &'a mut Map<String, Value> {
    if !root.get(key).is_some_and(Value::is_object) {
        root.insert(key.to_string(), Value::Object(Map::new()));
    }
    root.get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("object field was inserted")
}

fn write_json(path: &Path, value: &Value) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    json.push(b'\n');
    fs::write(path, json)
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        key: &'static str,
        previous: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: &Path) -> Self {
            let previous = std::env::var_os(key);
            // SAFETY: these tests serialize all reads and writes for this env var.
            unsafe {
                std::env::set_var(key, value);
            }
            Self { key, previous }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            // SAFETY: these tests serialize all reads and writes for this env var.
            unsafe {
                match &self.previous {
                    Some(value) => std::env::set_var(self.key, value),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    #[test]
    fn settings_paths_respect_agent_dir_env() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        assert_eq!(agent_dir(), tempdir.path());
        assert_eq!(settings_path(), tempdir.path().join("settings.json"));
        assert_eq!(auth_path(), tempdir.path().join("auth.json"));
    }

    #[test]
    fn missing_settings_and_auth_load_defaults() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        let (settings, setting_warnings) = load_settings(&cwd);
        let (auth, auth_warnings) = load_auth();

        assert_eq!(settings, MimirSettings::default());
        assert!(setting_warnings.is_empty());
        assert!(auth.is_empty());
        assert!(auth_warnings.is_empty());
    }

    #[test]
    fn project_settings_override_global_settings() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
        let agent_dir = tempdir.path().join("agent");
        fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);

        fs::write(
            settings_path(),
            r#"{"model":{"contextWindowTokens":64000},"codebase":{"enabled":false,"autoIndex":true}}"#,
        )
        .expect("global settings should be written");
        fs::write(
            project_settings_path(&cwd),
            r#"{"codebase":{"enabled":true}}"#,
        )
        .expect("project settings should be written");

        let (settings, warnings) = load_settings(&cwd);

        assert!(warnings.is_empty());
        assert_eq!(settings.model.context_window_tokens, Some(64_000));
        assert!(settings.codebase.enabled);
        assert!(settings.codebase.auto_index);
    }

    #[test]
    fn malformed_settings_fall_back_without_rewriting_file() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
        let path = settings_path();
        fs::write(&path, "{bad json").expect("bad settings should be written");

        let (settings, warnings) = load_settings(&cwd);

        assert_eq!(settings, MimirSettings::default());
        assert_eq!(fs::read_to_string(path).unwrap(), "{bad json");
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn saved_model_settings_apply_to_session_config() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        save_global_model_settings(&ModelSettings {
            context_window_tokens: Some(200_000),
        })
        .expect("model settings should save");
        let config = crate::session::SessionConfig::for_cwd(&cwd);

        assert_eq!(config.model.context_window_tokens, Some(200_000));
    }

    #[test]
    fn saved_codebase_settings_reload() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        save_global_codebase_settings(&CodebaseSettings {
            enabled: true,
            auto_index: false,
        })
        .expect("codebase settings should save");
        let (settings, warnings) = load_settings(&cwd);

        assert!(warnings.is_empty());
        assert!(settings.codebase.enabled);
        assert!(!settings.codebase.auto_index);
    }

    #[test]
    fn auth_key_persists_and_loads() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        save_provider_api_key("openrouter", "sk-test").expect("auth should save");
        let (auth, warnings) = load_auth();

        assert!(warnings.is_empty());
        assert_eq!(auth.get("openrouter"), Some(&"sk-test".to_string()));
    }
}
