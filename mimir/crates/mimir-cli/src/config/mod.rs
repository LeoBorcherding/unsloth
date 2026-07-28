use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
};

use cersei_provider::registry::{ApiFormat, AuthRequirement, ProviderCredential, ProviderSpec};
use cersei_tools::web_search::WebSearchProvider;
use serde_json::{Map, Value, json};

use crate::{
    session::{ClassifierSettings, SummaryModelSettings, ThinkingEffort},
    trust::{DefaultProjectTrust, ProjectResource},
};

#[cfg(test)]
use self::json_io::read_optional_json_for_update;
use self::json_io::{
    object_field, read_json_object_for_update, read_optional_json, write_json, write_private_json,
};
pub(crate) use self::models_dev::ModelsDevCatalogSnapshot;
use self::models_dev::{apply_models_dev_catalog, refresh_models_dev_catalog};
use self::provider_models::apply_models_file;
use self::settings::apply_settings_file;

mod hooks;

mod json_io;
mod models_dev;
mod provider_models;
mod settings;

const AGENT_DIR_ENV: &str = "MIMIR_CODING_AGENT_DIR";

/// Controls which active subagents appear above the prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum AgentWidgetMode {
    #[default]
    Background,
    All,
    Off,
}

impl AgentWidgetMode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::All => "all",
            Self::Off => "off",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "background" => Some(Self::Background),
            "all" => Some(Self::All),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub(crate) const fn shows(self, background: bool) -> bool {
        match self {
            Self::Background => background,
            Self::All => true,
            Self::Off => false,
        }
    }
}

/// User-scoped subagent execution and display settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubagentSettings {
    pub(crate) widget_mode: AgentWidgetMode,
    pub(crate) max_concurrent: usize,
    pub(crate) default_timeout_seconds: u64,
}

impl Default for SubagentSettings {
    fn default() -> Self {
        Self {
            widget_mode: AgentWidgetMode::Background,
            max_concurrent: crate::subagents::runs::DEFAULT_MAX_CONCURRENT,
            default_timeout_seconds: crate::subagents::runs::DEFAULT_TIMEOUT_SECONDS,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MimirSettings {
    pub thinking_effort: ThinkingEffort,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub classifier: Option<ClassifierSettings>,

    pub summary_model: Option<SummaryModelSettings>,
    pub brainstorm_mode_enabled: bool,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub custom_providers: HashMap<String, ProviderSpec>,
    pub default_project_trust: DefaultProjectTrust,
    pub web_search_provider: WebSearchProvider,
    pub(crate) subagents: SubagentSettings,

    pub theme_name: String,
}

impl Default for MimirSettings {
    fn default() -> Self {
        Self {
            thinking_effort: ThinkingEffort::default(),
            default_provider: None,
            default_model: None,
            classifier: None,

            summary_model: None,
            brainstorm_mode_enabled: true,
            hidden_models: HashMap::new(),
            custom_providers: HashMap::new(),
            default_project_trust: DefaultProjectTrust::default(),
            web_search_provider: WebSearchProvider::default(),
            subagents: SubagentSettings::default(),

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

    pub fn models_dev_cache_path(&self) -> PathBuf {
        self.agent_dir.join("cache").join("models.dev.json")
    }

    pub(crate) async fn refresh_models_dev_catalog(
        &self,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Result<Option<ModelsDevCatalogSnapshot>, String> {
        refresh_models_dev_catalog(self, cancellation).await
    }

    pub fn load_settings_with_project(
        &self,
        cwd: &Path,
        include_project: bool,
    ) -> (MimirSettings, Vec<String>) {
        self.load_settings_with_catalog(cwd, include_project, None)
    }

    pub(crate) fn load_settings_with_snapshot(
        &self,
        cwd: &Path,
        include_project: bool,
        snapshot: &ModelsDevCatalogSnapshot,
    ) -> (MimirSettings, Vec<String>) {
        self.load_settings_with_catalog(cwd, include_project, Some(snapshot))
    }

    fn load_settings_with_catalog(
        &self,
        cwd: &Path,
        include_project: bool,
        snapshot: Option<&ModelsDevCatalogSnapshot>,
    ) -> (MimirSettings, Vec<String>) {
        let mut settings = MimirSettings::default();
        let mut warnings = Vec::new();

        apply_settings_file(&self.settings_path(), &mut settings, &mut warnings);
        if include_project {
            Self::apply_project_settings(cwd, &mut settings, &mut warnings);
        }
        if let Some(snapshot) = snapshot {
            snapshot.apply(&mut settings, &mut warnings);
        } else {
            apply_models_dev_catalog(self, &mut settings, &mut warnings);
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
        apply_settings_file(&ProjectResource::Settings.path(cwd), settings, warnings);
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

    pub fn save_global_thinking_effort(&self, effort: ThinkingEffort) -> io::Result<()> {
        self.update_global_settings(|root| {
            let model_json = object_field(root, "model");
            model_json.insert(
                "thinkingEffort".to_string(),
                Value::String(effort.as_str().to_string()),
            );
        })
    }

    pub fn save_global_theme(&self, theme_name: &str) -> io::Result<()> {
        self.update_global_settings(|root| {
            let ui_json = object_field(root, "ui");
            ui_json.insert("theme".to_string(), Value::String(theme_name.to_string()));
        })
    }

    pub(crate) fn save_global_subagent_settings(
        &self,
        settings: &SubagentSettings,
    ) -> io::Result<()> {
        self.update_global_settings(|root| {
            let subagents = object_field(root, "subagents");
            subagents.insert(
                "widget".to_string(),
                Value::String(settings.widget_mode.as_str().to_string()),
            );
            subagents.insert("maxConcurrent".to_string(), json!(settings.max_concurrent));
            subagents.insert(
                "defaultTimeoutSeconds".to_string(),
                json!(settings.default_timeout_seconds),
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
        if let Some(default_model) = models.first().filter(|model| !model.trim().is_empty()) {
            provider.insert(
                "defaultModel".to_string(),
                Value::String(default_model.clone()),
            );
        }
        let mut model_specs = Map::new();
        for model in models.iter().map(String::as_str).map(str::trim) {
            if !model.is_empty() {
                model_specs.insert(model.to_string(), Value::Object(Map::new()));
            }
        }
        provider.insert("models".to_string(), Value::Object(model_specs));
        provider.remove("apiKey");
        write_json(&path, &Value::Object(root))
    }

    pub fn merge_discovered_provider_models(
        &self,
        provider_id: &str,
        models: &[String],
    ) -> io::Result<usize> {
        let path = self.models_path();
        let mut root = read_json_object_for_update(&path)?;
        let provider = root
            .get_mut("providers")
            .and_then(Value::as_object_mut)
            .and_then(|providers| providers.get_mut(provider_id))
            .and_then(Value::as_object_mut)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("provider '{provider_id}' is not configured"),
                )
            })?;
        let model_specs = provider
            .entry("models")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("provider '{provider_id}' models must be an object"),
                )
            })?;
        let mut discovered = models
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .collect::<Vec<_>>();
        discovered.sort_unstable();
        discovered.dedup();
        let mut added = 0;
        for model in discovered {
            if !model_specs.contains_key(model) {
                model_specs.insert(model.to_string(), Value::Object(Map::new()));
                added += 1;
            }
        }
        if added > 0 {
            write_json(&path, &Value::Object(root))?;
        }
        Ok(added)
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

#[cfg(test)]
fn project_settings_path(cwd: &Path) -> PathBuf {
    ProjectResource::Settings.path(cwd)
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
