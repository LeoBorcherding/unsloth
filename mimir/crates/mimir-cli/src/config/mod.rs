use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

use cersei_provider::registry::{
    ApiFormat, AuthRequirement, ProviderCredential, ProviderRegistry, ProviderSpec,
};
use cersei_tools::web_search::WebSearchProvider;
use serde_json::{Map, Value, json};

use crate::{
    session::{ClassifierSettings, ModelSettings},
    trust::DefaultProjectTrust,
};

#[cfg(test)]
use self::json_io::read_optional_json_for_update;
use self::json_io::{
    object_field, read_json_object_for_update, read_optional_json, write_json, write_private_json,
};
use self::provider_models::apply_models_file;
use self::settings::apply_settings_file;

mod hooks;

mod json_io;
mod provider_models;
mod settings;

const AGENT_DIR_ENV: &str = "MIMIR_CODING_AGENT_DIR";
const MODELS_DEV_API_URL: &str = "https://models.dev/api.json";
const MODELS_DEV_CACHE_MAX_AGE: Duration = Duration::from_hours(24);

#[derive(Debug, Clone, PartialEq)]
pub struct MimirSettings {
    pub model: ModelSettings,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub classifier: Option<ClassifierSettings>,
    pub brainstorm_mode_enabled: bool,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub custom_providers: HashMap<String, ProviderSpec>,
    pub models_dev_catalog: Option<String>,
    pub default_project_trust: DefaultProjectTrust,
    pub web_search_provider: WebSearchProvider,

    pub theme_name: String,
}

impl Default for MimirSettings {
    fn default() -> Self {
        Self {
            model: ModelSettings::default(),
            default_provider: None,
            default_model: None,
            classifier: None,
            brainstorm_mode_enabled: true,
            hidden_models: HashMap::new(),
            custom_providers: HashMap::new(),
            models_dev_catalog: None,
            default_project_trust: DefaultProjectTrust::default(),
            web_search_provider: WebSearchProvider::default(),

            theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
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
            cersei_memory::new_session_id()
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

    pub fn models_dev_catalog_path(&self) -> PathBuf {
        self.agent_dir.join("models.dev").join("api.json")
    }

    pub fn models_dev_catalog_is_stale(&self) -> bool {
        fs::metadata(self.models_dev_catalog_path())
            .and_then(|metadata| metadata.modified())
            .and_then(|modified| modified.elapsed().map_err(io::Error::other))
            .map_or(true, |age| age >= MODELS_DEV_CACHE_MAX_AGE)
    }

    #[cfg_attr(
        test,
        expect(
            dead_code,
            reason = "models.dev refresh is exercised by non-test startup"
        )
    )]
    pub async fn refresh_models_dev_catalog(&self, client: &reqwest::Client) -> Result<(), String> {
        let response = client
            .get(MODELS_DEV_API_URL)
            .send()
            .await
            .map_err(|error| format!("failed to fetch models.dev catalog: {error}"))?
            .error_for_status()
            .map_err(|error| format!("models.dev catalog request failed: {error}"))?;
        let payload = response
            .text()
            .await
            .map_err(|error| format!("failed to read models.dev catalog: {error}"))?;
        self.save_models_dev_catalog(&payload)
            .map_err(|error| format!("failed to save models.dev catalog: {error}"))
    }

    pub fn save_models_dev_catalog(&self, payload: &str) -> io::Result<()> {
        ProviderRegistry::from_models_dev_json(payload)
            .map_err(|error| io::Error::other(format!("invalid models.dev catalog: {error}")))?;
        let value = serde_json::from_str::<Value>(payload).map_err(io::Error::other)?;
        write_json(&self.models_dev_catalog_path(), &value)
    }

    fn load_models_dev_catalog(&self, warnings: &mut Vec<String>) -> Option<String> {
        let path = self.models_dev_catalog_path();
        let payload = match fs::read_to_string(&path) {
            Ok(payload) => payload,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
            Err(error) => {
                warnings.push(format!("failed to read {}: {error}", path.display()));
                return None;
            }
        };
        if let Err(error) = ProviderRegistry::from_models_dev_json(&payload) {
            warnings.push(format!(
                "Ignoring cached models.dev catalog {}: {error}",
                path.display()
            ));
            return None;
        }
        Some(payload)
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
        settings.models_dev_catalog = self.load_models_dev_catalog(&mut warnings);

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

    pub fn save_global_web_search_provider(&self, provider: WebSearchProvider) -> io::Result<()> {
        self.update_global_settings(|root| {
            let runtime_json = object_field(root, "runtime");
            runtime_json.insert(
                "webSearchProvider".to_string(),
                Value::String(provider.as_str().to_string()),
            );
        })
    }
    pub fn save_global_theme(&self, theme_name: &str) -> io::Result<()> {
        self.update_global_settings(|root| {
            let ui_json = object_field(root, "ui");
            ui_json.insert("theme".to_string(), Value::String(theme_name.to_string()));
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

    #[cfg(test)]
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

    pub fn load_auth(&self) -> (HashMap<String, ProviderCredential>, Vec<String>) {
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

        let mut credentials = HashMap::new();
        for (provider, auth) in providers {
            match serde_json::from_value::<ProviderCredential>(auth.clone()) {
                Ok(credential) if credential.has_auth_material() => {
                    credentials.insert(provider.clone(), credential);
                }
                Ok(_) => warnings.push(format!(
                    "{} auth entry for {provider} is missing usable credential material",
                    path.display()
                )),
                Err(error) => warnings.push(format!(
                    "{} auth entry for {provider} is invalid: {error}",
                    path.display()
                )),
            }
        }

        (credentials, warnings)
    }

    pub fn save_provider_api_key(&self, provider_id: &str, api_key: &str) -> io::Result<()> {
        self.save_provider_credential(provider_id, &ProviderCredential::api_key(api_key))
    }

    pub fn save_provider_credential(
        &self,
        provider_id: &str,
        credential: &ProviderCredential,
    ) -> io::Result<()> {
        let path = self.auth_path();
        let mut root = read_json_object_for_update(&path)?;
        root.insert(provider_id.to_string(), json!(credential));
        write_private_json(&path, &Value::Object(root))
    }

    #[cfg(test)]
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
                    .map(|model| {
                        json!({
                            "id": model,
                            "modalities": {
                                "input": ["text", "image"],
                                "output": ["text"]
                            },
                            "tool_call": true
                        })
                    })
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

fn project_settings_path(cwd: &Path) -> PathBuf {
    cwd.join(".mimir").join("settings.json")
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
mod tests;
