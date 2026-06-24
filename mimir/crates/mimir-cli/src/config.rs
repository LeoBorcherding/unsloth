use std::{
    collections::HashMap,
    fs,
    fs::OpenOptions,
    io::{self, Write},
    path::{Path, PathBuf},
};

use cersei::provider::{
    ProviderCapabilities,
    registry::{
        ApiFormat, AuthRequirement, HeaderSpec, ModelSpec, ProviderSpec, ThinkingLevelMap,
        TokenPricing,
    },
};
use serde_json::{Map, Value, json};

use crate::{
    session::{ModelSettings, ThinkingEffort},
    trust::DefaultProjectTrust,
};

const AGENT_DIR_ENV: &str = "MIMIR_CODING_AGENT_DIR";

#[derive(Debug, Clone, PartialEq, Default)]
pub struct MimirSettings {
    pub model: ModelSettings,
    pub session_dir: Option<PathBuf>,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub custom_providers: HashMap<String, ProviderSpec>,
    pub classifier: ClassifierSettings,
    pub default_project_trust: DefaultProjectTrust,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierSettings {
    pub enabled: bool,
    pub provider: Option<String>,
    pub model: Option<String>,
}

impl Default for ClassifierSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            provider: Some("openrouter".to_string()),
            model: Some("openai/gpt-4.1-mini".to_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigStore {
    agent_dir: PathBuf,
}

impl ConfigStore {
    pub fn from_env() -> Self {
        Self::from_agent_dir(default_agent_dir())
    }

    pub fn from_agent_dir(agent_dir: impl Into<PathBuf>) -> Self {
        Self {
            agent_dir: agent_dir.into(),
        }
    }

    #[cfg(test)]
    pub fn for_test() -> Self {
        Self::from_agent_dir(std::env::temp_dir().join(format!(
            "mimir-agent-test-{}-{}",
            std::process::id(),
            cersei::memory::new_session_id()
        )))
    }

    pub fn agent_dir(&self) -> &Path {
        &self.agent_dir
    }

    pub fn settings_path(&self) -> PathBuf {
        self.agent_dir.join("settings.json")
    }

    pub fn auth_path(&self) -> PathBuf {
        self.agent_dir.join("auth.json")
    }

    pub fn models_path(&self) -> PathBuf {
        self.agent_dir.join("models.json")
    }

    pub fn load_settings_with_project(
        &self,
        cwd: &Path,
        include_project: bool,
    ) -> (MimirSettings, Vec<String>) {
        let mut settings = MimirSettings::default();
        let mut warnings = Vec::new();

        apply_settings_file(&self.settings_path(), &mut settings, &mut warnings);
        if include_project {
            Self::apply_project_settings(cwd, &mut settings, &mut warnings);
        }
        apply_models_file(&self.models_path(), &mut settings, &mut warnings);

        (settings, warnings)
    }

    pub(crate) fn load_global_settings(&self) -> (MimirSettings, Vec<String>) {
        self.load_settings_with_project(Path::new("."), false)
    }

    pub(crate) fn apply_project_settings(
        cwd: &Path,
        settings: &mut MimirSettings,
        warnings: &mut Vec<String>,
    ) {
        apply_settings_file(&project_settings_path(cwd), settings, warnings);
    }

    pub fn save_global_model_settings(&self, model: &ModelSettings) -> io::Result<()> {
        self.update_global_settings(|root| {
            let model_json = object_field(root, "model");
            let context_window_tokens = if model.context_window_tokens_manual {
                model.context_window_tokens.map_or(Value::Null, Value::from)
            } else {
                Value::Null
            };
            model_json.insert("contextWindowTokens".to_string(), context_window_tokens);
            model_json.insert(
                "thinkingEffort".to_string(),
                Value::String(model.thinking_effort.as_str().to_string()),
            );
        })
    }

    pub fn save_global_default_model(&self, provider_id: &str, model: &str) -> io::Result<()> {
        self.update_global_settings(|root| {
            root.insert(
                "defaultProvider".to_string(),
                Value::String(provider_id.to_string()),
            );
            root.insert("defaultModel".to_string(), Value::String(model.to_string()));
        })
    }

    pub fn clear_global_default_model(&self) -> io::Result<()> {
        self.update_global_settings(|root| {
            root.remove("defaultProvider");
            root.remove("defaultModel");
        })
    }

    pub fn toggle_hidden_model(&self, provider_id: &str, model: &str) -> io::Result<bool> {
        let path = self.settings_path();
        let mut root = read_json_object_for_update(&path)?;
        let hidden_models = object_field(&mut root, "hiddenModels");
        let mut models = hidden_models
            .get(provider_id)
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |models| {
                models
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            });

        let hidden = if models.iter().any(|hidden_model| hidden_model == model) {
            models.retain(|hidden_model| hidden_model != model);
            false
        } else {
            models.push(model.to_string());
            models.sort();
            models.dedup();
            true
        };

        if models.is_empty() {
            hidden_models.remove(provider_id);
        } else {
            hidden_models.insert(
                provider_id.to_string(),
                Value::Array(models.into_iter().map(Value::String).collect()),
            );
        }
        write_json(&path, &Value::Object(root))?;
        Ok(hidden)
    }

    pub fn load_auth(&self) -> (HashMap<String, String>, Vec<String>) {
        let path = self.auth_path();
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

    pub fn save_provider_api_key(&self, provider_id: &str, api_key: &str) -> io::Result<()> {
        let path = self.auth_path();
        let mut root = read_json_object_for_update(&path)?;

        root.insert(
            provider_id.to_string(),
            json!({
                "type": "api_key",
                "key": api_key,
            }),
        );
        write_private_json(&path, &Value::Object(root))
    }

    pub fn remove_provider_api_key(&self, provider_id: &str) -> io::Result<()> {
        let path = self.auth_path();
        let Some(Value::Object(mut root)) = read_optional_json_for_update(&path)? else {
            return Ok(());
        };
        root.remove(provider_id);
        write_private_json(&path, &Value::Object(root))
    }

    pub fn save_custom_provider(
        &self,
        provider_id: &str,
        name: &str,
        base_url: &str,
        auth: AuthRequirement,
        models: &[String],
    ) -> io::Result<()> {
        let path = self.models_path();
        let mut root = read_json_object_for_update(&path)?;
        let providers = object_field(&mut root, "providers");
        let provider = object_field(providers, provider_id);
        provider.insert("name".to_string(), Value::String(name.to_string()));
        provider.insert("baseUrl".to_string(), Value::String(base_url.to_string()));
        provider.insert(
            "api".to_string(),
            Value::String(ApiFormat::OpenAiChatCompletions.as_str().to_string()),
        );
        provider.insert("auth".to_string(), Value::String(auth.as_str().to_string()));
        provider.insert(
            "models".to_string(),
            Value::Array(
                models
                    .iter()
                    .map(|model| json!({ "id": model }))
                    .collect::<Vec<_>>(),
            ),
        );
        provider.remove("apiKey");
        write_json(&path, &Value::Object(root))
    }

    fn update_global_settings(
        &self,
        update: impl FnOnce(&mut Map<String, Value>),
    ) -> io::Result<()> {
        let path = self.settings_path();
        let mut root = read_json_object_for_update(&path)?;
        update(&mut root);
        write_json(&path, &Value::Object(root))
    }
}

pub fn agent_dir() -> PathBuf {
    ConfigStore::from_env().agent_dir().to_path_buf()
}

pub fn settings_path() -> PathBuf {
    ConfigStore::from_env().settings_path()
}

pub fn auth_path() -> PathBuf {
    ConfigStore::from_env().auth_path()
}

pub fn models_path() -> PathBuf {
    ConfigStore::from_env().models_path()
}

pub fn project_settings_path(cwd: &Path) -> PathBuf {
    cwd.join(".mimir").join("settings.json")
}

pub fn save_global_model_settings(model: &ModelSettings) -> io::Result<()> {
    ConfigStore::from_env().save_global_model_settings(model)
}

pub fn load_auth() -> (HashMap<String, String>, Vec<String>) {
    ConfigStore::from_env().load_auth()
}

pub fn save_provider_api_key(provider_id: &str, api_key: &str) -> io::Result<()> {
    ConfigStore::from_env().save_provider_api_key(provider_id, api_key)
}

pub fn remove_provider_api_key(provider_id: &str) -> io::Result<()> {
    ConfigStore::from_env().remove_provider_api_key(provider_id)
}

pub fn clear_global_default_model() -> io::Result<()> {
    ConfigStore::from_env().clear_global_default_model()
}

pub fn toggle_hidden_model(provider_id: &str, model: &str) -> io::Result<bool> {
    ConfigStore::from_env().toggle_hidden_model(provider_id, model)
}

fn apply_settings_file(path: &Path, settings: &mut MimirSettings, warnings: &mut Vec<String>) {
    if let Some(value) = read_optional_json(path, warnings) {
        apply_settings_json(settings, &value);
    }
}

fn apply_models_file(path: &Path, settings: &mut MimirSettings, warnings: &mut Vec<String>) {
    let Some(value) = read_optional_json(path, warnings) else {
        return;
    };
    let Some(providers) = value.pointer("/providers").and_then(Value::as_object) else {
        warnings.push(format!("{} is missing a providers object", path.display()));
        return;
    };

    for (provider_id, provider) in providers {
        match parse_provider_spec(provider_id, provider) {
            Ok(provider) => {
                settings
                    .custom_providers
                    .insert(provider_id.clone(), provider);
            }
            Err(error) => warnings.push(format!(
                "{} provider '{}': {error}",
                path.display(),
                provider_id
            )),
        }
    }
}

fn apply_settings_json(settings: &mut MimirSettings, value: &Value) {
    if let Some(tokens) = value.pointer("/model/contextWindowTokens") {
        if tokens.is_null() {
            settings.model.context_window_tokens = None;
            settings.model.context_window_tokens_manual = false;
        } else if let Some(tokens) = tokens.as_u64() {
            settings.model.context_window_tokens = Some(tokens);
            settings.model.context_window_tokens_manual = true;
        }
    }
    if let Some(effort) = value
        .pointer("/model/thinkingEffort")
        .and_then(Value::as_str)
        .map(str::trim)
        .and_then(ThinkingEffort::parse)
    {
        settings.model.thinking_effort = effort;
    }
    if let Some(session_dir) = value.pointer("/sessionDir").and_then(Value::as_str) {
        settings.session_dir = Some(PathBuf::from(session_dir));
    }
    if let Some(default_provider) = value.get("defaultProvider") {
        settings.default_provider = non_empty_string(default_provider);
    }
    if let Some(default_model) = value.get("defaultModel") {
        settings.default_model = non_empty_string(default_model);
    }
    if let Some(default_project_trust) = value
        .get("defaultProjectTrust")
        .and_then(Value::as_str)
        .and_then(DefaultProjectTrust::parse)
    {
        settings.default_project_trust = default_project_trust;
    }
    if let Some(hidden_models) = value.get("hiddenModels").and_then(Value::as_object) {
        settings.hidden_models = parse_hidden_models(hidden_models);
    }
    if let Some(classifier) = value.get("classifier").and_then(Value::as_object) {
        if let Some(enabled) = classifier.get("enabled").and_then(Value::as_bool) {
            settings.classifier.enabled = enabled;
        }
        if let Some(provider) = classifier.get("provider") {
            settings.classifier.provider = non_empty_string(provider);
        }
        if let Some(model) = classifier.get("model") {
            settings.classifier.model = non_empty_string(model);
        }
    }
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

fn read_json_object_for_update(path: &Path) -> io::Result<Map<String, Value>> {
    match read_optional_json_for_update(path)? {
        Some(Value::Object(root)) => Ok(root),
        Some(_) => Err(io::Error::other(format!(
            "{} is not a JSON object",
            path.display()
        ))),
        None => Ok(Map::new()),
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

fn non_empty_string(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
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
    let json = json_bytes(value)?;
    write_bytes(path, &json)
}

fn write_private_json(path: &Path, value: &Value) -> io::Result<()> {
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

fn json_bytes(value: &Value) -> io::Result<Vec<u8>> {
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

fn parse_provider_spec(provider_id: &str, value: &Value) -> Result<ProviderSpec, String> {
    let provider = value
        .as_object()
        .ok_or_else(|| "provider must be a JSON object".to_string())?;
    reject_unknown_fields(
        provider,
        &[
            "name",
            "baseUrl",
            "api",
            "auth",
            "envKeys",
            "headers",
            "defaultModel",
            "models",
        ],
        "provider",
    )?;

    let base_url = required_string(provider, "baseUrl")?;
    let api_format = provider
        .get("api")
        .and_then(Value::as_str)
        .and_then(ApiFormat::parse)
        .ok_or_else(|| {
            "api must be one of: anthropic-messages, openai-chat-completions, openai-responses, google-generative-ai".to_string()
        })?;
    let auth = provider
        .get("auth")
        .and_then(Value::as_str)
        .and_then(AuthRequirement::parse)
        .ok_or_else(|| "auth must be one of: required, optional, none".to_string())?;
    let models = provider
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| "models must be an array".to_string())?
        .iter()
        .map(|model| parse_model_spec(model, api_format))
        .collect::<Result<Vec<_>, _>>()?;
    if models.is_empty() {
        return Err("models must contain at least one model".to_string());
    }

    let name = provider
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(provider_id)
        .to_string();
    let default_model = provider
        .get("defaultModel")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map_or_else(|| models[0].id.clone(), str::to_string);

    Ok(ProviderSpec {
        id: provider_id.to_string(),
        name,
        base_url,
        api_format,
        auth,
        env_keys: parse_string_array(provider.get("envKeys"))?,
        headers: parse_headers(provider.get("headers"))?,
        default_model,
        models,
    })
}

fn parse_model_spec(value: &Value, provider_api: ApiFormat) -> Result<ModelSpec, String> {
    let model = value
        .as_object()
        .ok_or_else(|| "model entries must be JSON objects".to_string())?;
    reject_unknown_fields(
        model,
        &[
            "id",
            "name",
            "api",
            "contextWindow",
            "maxOutputTokens",
            "thinking",
            "thinkingLevelMap",
            "pricing",
        ],
        "model",
    )?;

    let id = required_string(model, "id")?;
    let api_format = model
        .get("api")
        .map(|api| {
            api.as_str()
                .and_then(ApiFormat::parse)
                .ok_or_else(|| format!("model '{id}' has unsupported api"))
        })
        .transpose()?;
    let thinking = model
        .get("thinking")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| {
            matches!(
                api_format.unwrap_or(provider_api),
                ApiFormat::OpenAiResponses
            )
        });
    let mut capabilities = ProviderCapabilities {
        streaming: true,
        tool_use: true,
        vision: true,
        thinking,
        system_prompt: true,
        caching: false,
    };
    if matches!(
        api_format.unwrap_or(provider_api),
        ApiFormat::AnthropicMessages
    ) {
        capabilities.caching = true;
    }

    Ok(ModelSpec {
        id,
        name: optional_string(model.get("name")),
        api_format,
        context_window: model.get("contextWindow").and_then(Value::as_u64),
        max_output_tokens: model
            .get("maxOutputTokens")
            .and_then(Value::as_u64)
            .map(u32::try_from)
            .transpose()
            .map_err(|_| "maxOutputTokens must fit in u32".to_string())?,
        capabilities,
        thinking_level_map: parse_thinking_level_map(model.get("thinkingLevelMap"))?,
        pricing: parse_pricing(model.get("pricing"))?,
    })
}

fn reject_unknown_fields(
    object: &Map<String, Value>,
    allowed: &[&str],
    label: &str,
) -> Result<(), String> {
    let unknown = object
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
        .map(String::as_str);
    if let Some(field) = unknown {
        Err(format!("unsupported {label} field '{field}'"))
    } else {
        Ok(())
    }
}

fn required_string(object: &Map<String, Value>, key: &str) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("{key} is required"))
}

fn optional_string(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn parse_string_array(value: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let values = value
        .as_array()
        .ok_or_else(|| "envKeys must be an array".to_string())?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("envKeys[{index}] must be a non-empty string"))
        })
        .collect()
}

fn parse_headers(value: Option<&Value>) -> Result<Vec<HeaderSpec>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let headers = value
        .as_object()
        .ok_or_else(|| "headers must be an object".to_string())?;
    headers
        .iter()
        .map(|(name, value)| {
            let name = name.trim();
            if name.is_empty() {
                return Err("headers must not contain empty names".to_string());
            }
            let value = value
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| format!("header '{name}' must be a non-empty string"))?;
            Ok(HeaderSpec {
                name: name.to_string(),
                value: value.to_string(),
            })
        })
        .collect()
}

fn parse_thinking_level_map(value: Option<&Value>) -> Result<Option<ThinkingLevelMap>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| "thinkingLevelMap must be an object".to_string())?;
    Ok(Some(ThinkingLevelMap {
        low: required_string(map, "low")?,
        medium: required_string(map, "medium")?,
        high: required_string(map, "high")?,
        xhigh: required_string(map, "xhigh")?,
    }))
}

fn parse_pricing(value: Option<&Value>) -> Result<Option<TokenPricing>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let pricing = value
        .as_object()
        .ok_or_else(|| "pricing must be an object".to_string())?;
    let input_per_million = pricing
        .get("inputPerMillion")
        .and_then(Value::as_f64)
        .ok_or_else(|| "pricing.inputPerMillion is required".to_string())?;
    let output_per_million = pricing
        .get("outputPerMillion")
        .and_then(Value::as_f64)
        .ok_or_else(|| "pricing.outputPerMillion is required".to_string())?;
    Ok(Some(TokenPricing {
        input_per_million,
        output_per_million,
        source: optional_string(pricing.get("source")).unwrap_or_else(|| "models.json".to_string()),
    }))
}

fn parse_hidden_models(hidden_models: &Map<String, Value>) -> HashMap<String, Vec<String>> {
    hidden_models
        .iter()
        .filter_map(|(provider_id, models)| {
            let mut models = models
                .as_array()?
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|model| !model.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>();
            models.sort();
            models.dedup();
            (!models.is_empty()).then(|| (provider_id.clone(), models))
        })
        .collect()
}

fn default_agent_dir() -> PathBuf {
    std::env::var_os(AGENT_DIR_ENV)
        .map_or_else(|| home_dir().join(".mimir").join("agent"), PathBuf::from)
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

    fn load_trusted_settings_for_test(cwd: &Path) -> (MimirSettings, Vec<String>) {
        ConfigStore::from_env().load_settings_with_project(cwd, true)
    }

    #[test]
    fn settings_paths_respect_agent_dir_env() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        assert_eq!(agent_dir(), tempdir.path());
        assert_eq!(settings_path(), tempdir.path().join("settings.json"));
        assert_eq!(auth_path(), tempdir.path().join("auth.json"));
        assert_eq!(models_path(), tempdir.path().join("models.json"));
    }

    #[test]
    fn missing_settings_and_auth_load_defaults() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        let (settings, setting_warnings) = load_trusted_settings_for_test(&cwd);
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
            r#"{"model":{"contextWindowTokens":64000}}"#,
        )
        .expect("global settings should be written");
        fs::write(
            project_settings_path(&cwd),
            r#"{"model":{"thinkingEffort":"low"}}"#,
        )
        .expect("project settings should be written");

        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(warnings.is_empty());
        assert_eq!(settings.model.context_window_tokens, Some(64_000));
        assert_eq!(settings.model.thinking_effort, ThinkingEffort::Low);
    }

    #[test]
    fn project_settings_override_classifier_settings() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
        let agent_dir = tempdir.path().join("agent");
        fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);

        fs::write(
            settings_path(),
            r#"{"classifier":{"enabled":true,"provider":"openrouter","model":"openai/gpt-4.1-mini"}}"#,
        )
        .expect("global settings should be written");
        fs::write(
            project_settings_path(&cwd),
            r#"{"classifier":{"enabled":false,"provider":"local","model":"router"}}"#,
        )
        .expect("project settings should be written");

        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(warnings.is_empty());
        assert!(!settings.classifier.enabled);
        assert_eq!(settings.classifier.provider.as_deref(), Some("local"));
        assert_eq!(settings.classifier.model.as_deref(), Some("router"));
    }

    #[test]
    fn saved_default_and_models_json_provider_reload() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
        let store = ConfigStore::from_env();

        fs::write(
            models_path(),
            r#"{"providers":{"ollama":{"name":"Ollama","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"none","models":[{"id":"qwen2.5-coder:7b","name":"Qwen","contextWindow":128000}]}}}"#,
        )
        .expect("models should be written");
        store
            .save_global_default_model("ollama", "qwen2.5-coder:7b")
            .expect("default model should save");
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(warnings.is_empty());
        assert_eq!(settings.default_provider.as_deref(), Some("ollama"));
        assert_eq!(settings.default_model.as_deref(), Some("qwen2.5-coder:7b"));
        let provider = settings
            .custom_providers
            .get("ollama")
            .expect("provider should load");
        assert_eq!(provider.base_url, "http://localhost:11434/v1");
        assert_eq!(provider.models[0].id, "qwen2.5-coder:7b");
        assert_eq!(provider.models[0].name.as_deref(), Some("Qwen"));
        assert_eq!(provider.models[0].context_window, Some(128_000));
    }

    #[test]
    fn legacy_models_json_provider_schema_is_rejected() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        fs::write(
            models_path(),
            r#"{"providers":{"legacy":{"name":"Legacy","baseUrl":"https://example.test/v1","api":"openai-compatible","auth":"required","apiKey":"sk-old","models":[{"id":"legacy-model"}]}}}"#,
        )
        .expect("models should be written");
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(settings.custom_providers.is_empty());
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("provider 'legacy'"));
    }

    #[test]
    fn malformed_env_keys_and_headers_reject_provider() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        fs::write(
            models_path(),
            r#"{"providers":{"bad-env":{"name":"Bad Env","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"required","envKeys":["GOOD_KEY",7],"models":[{"id":"model-a"}]},"bad-header":{"name":"Bad Header","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"none","headers":{"X-Provider":false},"models":[{"id":"model-b"}]}}}"#,
        )
        .expect("models should be written");
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(settings.custom_providers.is_empty());
        assert_eq!(warnings.len(), 2);
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("envKeys[1] must be a non-empty string"))
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("header 'X-Provider' must be a non-empty string"))
        );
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

        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert_eq!(settings, MimirSettings::default());
        assert_eq!(fs::read_to_string(path).unwrap(), "{bad json");
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn malformed_auth_falls_back_and_is_not_rewritten_on_save() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
        let path = auth_path();
        fs::write(&path, "{bad json").expect("bad auth should be written");

        let (auth, warnings) = load_auth();
        let save_error = save_provider_api_key("openrouter", "sk-test").unwrap_err();

        assert!(auth.is_empty());
        assert_eq!(warnings.len(), 1);
        assert!(save_error.to_string().contains("failed to parse"));
        assert_eq!(fs::read_to_string(path).unwrap(), "{bad json");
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
            context_window_tokens_manual: true,
            ..Default::default()
        })
        .expect("model settings should save");
        let config = crate::session::SessionConfig::for_cwd(&cwd);

        assert_eq!(config.model.context_window_tokens, Some(200_000));
        assert_eq!(config.model.thinking_effort, ThinkingEffort::High);
        let raw = fs::read_to_string(settings_path()).expect("settings should be readable");
        assert!(raw.contains(r#""thinkingEffort": "high""#));
    }

    #[test]
    fn xhigh_thinking_effort_loads_from_settings() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        fs::write(settings_path(), r#"{"model":{"thinkingEffort":"xhigh"}}"#)
            .expect("settings should be written");
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(warnings.is_empty());
        assert_eq!(settings.model.thinking_effort, ThinkingEffort::Max);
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

    #[test]
    fn auth_and_default_helpers_update_files() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        let provider_id = "ollama";
        save_provider_api_key(provider_id, "sk-test").expect("auth should save");
        ConfigStore::from_env()
            .save_global_default_model(provider_id, "model-a")
            .expect("default should save");

        remove_provider_api_key(provider_id).expect("auth should remove");
        clear_global_default_model().expect("default should clear");

        let (settings, setting_warnings) = load_trusted_settings_for_test(&cwd);
        let (auth, auth_warnings) = load_auth();
        assert!(setting_warnings.is_empty());
        assert!(auth_warnings.is_empty());
        assert!(!auth.contains_key(provider_id));
        assert_eq!(settings.default_provider, None);
        assert_eq!(settings.default_model, None);
    }

    #[test]
    fn hidden_models_toggle_in_settings() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        assert!(toggle_hidden_model("openrouter", "openrouter/auto").unwrap());
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);
        assert!(warnings.is_empty());
        assert_eq!(
            settings.hidden_models.get("openrouter"),
            Some(&vec!["openrouter/auto".to_string()])
        );

        assert!(!toggle_hidden_model("openrouter", "openrouter/auto").unwrap());
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);
        assert!(warnings.is_empty());
        assert!(settings.hidden_models.is_empty());
    }

    #[test]
    fn save_custom_provider_writes_models_without_api_key() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
        fs::write(
            models_path(),
            r#"{"providers":{"custom-local":{"apiKey":"old-key"}}}"#,
        )
        .expect("old models should be written");

        ConfigStore::from_env()
            .save_custom_provider(
                "custom-local",
                "Local",
                "http://localhost:11434/v1",
                AuthRequirement::Required,
                &["model-a".to_string()],
            )
            .expect("custom provider should save");
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);

        assert!(warnings.is_empty());
        let provider = settings.custom_providers.get("custom-local").unwrap();
        assert_eq!(provider.name, "Local");
        assert_eq!(provider.models[0].id, "model-a");
        assert!(
            !fs::read_to_string(models_path())
                .unwrap()
                .contains("apiKey")
        );
    }

    #[test]
    fn malformed_settings_and_auth_are_not_rewritten_by_new_mutators() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
        fs::write(settings_path(), "{bad settings").expect("bad settings should be written");
        fs::write(auth_path(), "{bad auth").expect("bad auth should be written");

        assert!(clear_global_default_model().is_err());
        assert!(toggle_hidden_model("openrouter", "openrouter/auto").is_err());
        assert!(remove_provider_api_key("openrouter").is_err());

        assert_eq!(
            fs::read_to_string(settings_path()).unwrap(),
            "{bad settings"
        );
        assert_eq!(fs::read_to_string(auth_path()).unwrap(), "{bad auth");
    }

    #[test]
    fn malformed_models_warns_without_rewriting_file() {
        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(&cwd).expect("repo should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
        fs::write(models_path(), "{bad models").expect("bad models should be written");

        let (settings, warnings) = load_trusted_settings_for_test(&cwd);
        let save_error = ConfigStore::from_env()
            .save_custom_provider(
                "custom-local",
                "Local",
                "http://localhost:11434/v1",
                AuthRequirement::None,
                &[],
            )
            .unwrap_err();

        assert!(settings.custom_providers.is_empty());
        assert_eq!(warnings.len(), 1);
        assert!(save_error.to_string().contains("failed to parse"));
        assert_eq!(fs::read_to_string(models_path()).unwrap(), "{bad models");
    }

    #[cfg(unix)]
    #[test]
    fn auth_file_is_user_only_on_unix() {
        use std::os::unix::fs::PermissionsExt;

        let _lock = ENV_LOCK.lock().expect("env lock should not poison");
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

        save_provider_api_key("openrouter", "sk-test").expect("auth should save");

        let mode = fs::metadata(auth_path())
            .expect("auth metadata should load")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
}
