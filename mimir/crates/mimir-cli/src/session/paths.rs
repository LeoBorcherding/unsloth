use std::{collections::HashMap, path::PathBuf};

use cersei_provider::registry::ProviderSpec;
use cersei_tools::web_search::WebSearchProvider;

use crate::config::ConfigStore;
use crate::observability::AgentTraceSettings;
use crate::trust::{DefaultProjectTrust, ProjectTrustInteraction, ProjectTrustStore};

/// Model-related settings for a Mimir session.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelSettings {
    pub context_window_tokens: Option<u64>,
    pub context_window_tokens_manual: bool,
    pub thinking_effort: ThinkingEffort,
}

/// Optional lightweight classifier model settings for mode routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierSettings {
    pub provider: Option<String>,
    pub model: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkingEffort {
    Off,
    Low,
    Medium,
    #[default]
    High,
    Max,
}

impl ThinkingEffort {
    const VALUES: [Self; 5] = [Self::Off, Self::Low, Self::Medium, Self::High, Self::Max];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "xhigh",
        }
    }

    pub fn previous(self) -> Self {
        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        let previous = index.checked_sub(1).unwrap_or(Self::VALUES.len() - 1);
        Self::VALUES[previous]
    }

    pub fn next(self) -> Self {
        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        Self::VALUES[(index + 1) % Self::VALUES.len()]
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.as_bytes() {
            b"off" => Some(Self::Off),
            b"low" => Some(Self::Low),
            b"medium" => Some(Self::Medium),
            b"high" => Some(Self::High),
            b"xhigh" | b"max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn thinking_budget_tokens(self) -> Option<u32> {
        let effort = match self {
            Self::Off => return None,
            Self::Low => cersei_agent::EffortLevel::Low,
            Self::Medium => cersei_agent::EffortLevel::Medium,
            Self::High => cersei_agent::EffortLevel::High,
            Self::Max => cersei_agent::EffortLevel::Max,
        };
        Some(effort.thinking_budget_tokens())
    }

    pub const fn reasoning_effort(self) -> cersei_provider::registry::ReasoningEffort {
        match self {
            Self::Off => cersei_provider::registry::ReasoningEffort::Off,
            Self::Low => cersei_provider::registry::ReasoningEffort::Low,
            Self::Medium => cersei_provider::registry::ReasoningEffort::Medium,
            Self::High => cersei_provider::registry::ReasoningEffort::High,
            Self::Max => cersei_provider::registry::ReasoningEffort::XHigh,
        }
    }
}

// Keyboard adjustment should be fine-grained, while the cap preserves the old preset ceiling.
const CONTEXT_WINDOW_STEP_TOKENS: u64 = 1_000;
const CONTEXT_WINDOW_MAX_TOKENS: u64 = 2_000_000;

impl ModelSettings {
    pub fn increase_context_window(&mut self) {
        let current = self.context_window_tokens.unwrap_or_default();
        self.context_window_tokens = Some(
            current
                .saturating_add(CONTEXT_WINDOW_STEP_TOKENS)
                .min(CONTEXT_WINDOW_MAX_TOKENS),
        );
        self.context_window_tokens_manual = true;
    }

    pub fn decrease_context_window(&mut self) {
        self.context_window_tokens = self
            .context_window_tokens
            .and_then(|current| current.checked_sub(CONTEXT_WINDOW_STEP_TOKENS))
            .filter(|tokens| *tokens > 0);
        self.context_window_tokens_manual = self.context_window_tokens.is_some();
    }

    pub fn apply_configured_context_window(&mut self, context_window_tokens: Option<u64>) {
        if !self.context_window_tokens_manual {
            self.context_window_tokens = context_window_tokens;
        }
    }

    pub fn context_window_label(&self) -> String {
        let Some(tokens) = self.context_window_tokens else {
            return "auto".to_string();
        };
        let tokens = format_context_window_tokens(tokens);
        if self.context_window_tokens_manual {
            tokens
        } else {
            format!("auto ({tokens})")
        }
    }
}

fn format_context_window_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 && tokens.is_multiple_of(1_000_000) {
        return format!("{}m", tokens / 1_000_000);
    }
    if tokens >= 1_000 && tokens.is_multiple_of(1_000) {
        return format!("{}k", tokens / 1_000);
    }
    tokens.to_string()
}

/// Session storage settings for a Mimir launch.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionConfig {
    pub id: String,
    pub dir: PathBuf,
    pub cwd: PathBuf,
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
    pub project_trusted: bool,
    pub trace: AgentTraceSettings,
}

impl SessionConfig {
    /// Creates a fresh session for the current working directory.
    pub fn new() -> Self {
        Self::new_with_config_warnings().0
    }

    /// Creates a fresh session and returns non-fatal config load warnings.
    pub fn new_with_config_warnings() -> (Self, Vec<String>) {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let store = ConfigStore::from_env();
        Self::for_cwd_with_launch_options(&store, cwd, None, ProjectTrustInteraction::Headless)
    }

    pub fn new_with_launch_options(
        store: &ConfigStore,
        project_trust_override: Option<bool>,
        interaction: ProjectTrustInteraction,
    ) -> (Self, Vec<String>) {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::for_cwd_with_launch_options(store, cwd, project_trust_override, interaction)
    }

    /// Creates a fresh session for `cwd`.
    #[cfg(test)]
    pub fn for_cwd(cwd: impl Into<PathBuf>) -> Self {
        Self::for_cwd_with_config_warnings(cwd).0
    }

    /// Creates a fresh session for `cwd` and returns non-fatal config load warnings.
    #[cfg(test)]
    pub fn for_cwd_with_config_warnings(cwd: impl Into<PathBuf>) -> (Self, Vec<String>) {
        let store = ConfigStore::from_env();
        Self::for_cwd_with_launch_options(&store, cwd, None, ProjectTrustInteraction::Headless)
    }

    pub fn for_cwd_with_launch_options(
        store: &ConfigStore,
        cwd: impl Into<PathBuf>,
        project_trust_override: Option<bool>,
        interaction: ProjectTrustInteraction,
    ) -> (Self, Vec<String>) {
        let cwd = cwd.into();
        let mut config = Self::with_id(&cwd, cersei_memory::new_session_id());

        let (mut settings, mut warnings) = store.load_global_settings();
        let trust_store = ProjectTrustStore::new(store.agent_dir());
        let (project_trusted, trust_warnings) = crate::trust::resolve_project_trust(
            &cwd,
            &trust_store,
            settings.default_project_trust,
            project_trust_override,
            interaction,
        );
        warnings.extend(trust_warnings);

        if project_trusted {
            ConfigStore::apply_project_settings(&cwd, &mut settings, &mut warnings);
        }
        config.project_trusted = project_trusted;
        config.apply_settings(settings);
        (config, warnings)
    }

    /// Creates a session config for `cwd` with a fixed id.
    pub fn with_id(cwd: impl Into<PathBuf>, id: impl Into<String>) -> Self {
        let cwd = cwd.into();
        let dir = cersei_memory::session_dir_for_cwd(&cwd);
        Self {
            id: id.into(),
            dir,
            cwd,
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
            project_trusted: true,
            trace: AgentTraceSettings::from_env(),
        }
    }

    /// Returns the full JSONL path for this session.
    #[cfg(test)]
    pub fn file_path(&self) -> PathBuf {
        self.dir.join(format!("{}.jsonl", self.id))
    }

    /// Returns the JSONL diagnostics path for this session when tracing is enabled.
    pub fn trace_path(&self) -> PathBuf {
        self.trace
            .dir
            .as_deref()
            .unwrap_or(&self.dir)
            .join(format!("{}.trace.jsonl", self.id))
    }

    pub(crate) fn apply_settings(&mut self, settings: crate::config::MimirSettings) {
        self.model = settings.model;
        self.default_provider = settings.default_provider;
        self.default_model = settings.default_model;
        self.classifier = settings.classifier;
        self.brainstorm_mode_enabled = settings.brainstorm_mode_enabled;
        self.hidden_models = settings.hidden_models;
        self.custom_providers = settings.custom_providers;
        self.models_dev_catalog = settings.models_dev_catalog;
        self.default_project_trust = settings.default_project_trust;
        self.web_search_provider = settings.web_search_provider;

        self.theme_name = settings.theme_name;
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    #[test]
    fn config_uses_cwd_folder_under_mimir_root() {
        let config = SessionConfig::with_id(Path::new("/home/alice/code/unsloth"), "session-a");

        assert_eq!(config.id, "session-a");
        assert_eq!(config.model, ModelSettings::default());
        assert!(config.dir.ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--"
        )));
        assert!(config.file_path().ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--/session-a.jsonl"
        )));
        assert!(config.trace_path().ends_with(Path::new(
            ".mimir/agent/sessions/--home-alice-code-unsloth--/session-a.trace.jsonl"
        )));
    }

    #[test]
    fn trace_path_uses_explicit_trace_dir() {
        let mut config = SessionConfig::with_id(Path::new("/home/alice/code/unsloth"), "session-a");
        config.trace.dir = Some(PathBuf::from("/tmp/mimir-traces"));

        assert_eq!(
            config.trace_path(),
            PathBuf::from("/tmp/mimir-traces/session-a.trace.jsonl")
        );
    }

    #[test]
    fn approve_override_loads_project_settings_for_one_session() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
        fs::write(
            cwd.join(".mimir").join("settings.json"),
            r#"{"model":{"thinkingEffort":"low"}}"#,
        )
        .expect("project settings should be written");
        let store = ConfigStore::from_agent_dir(tempdir.path().join("agent"));

        let (config, warnings) = SessionConfig::for_cwd_with_launch_options(
            &store,
            &cwd,
            Some(true),
            ProjectTrustInteraction::Headless,
        );

        assert!(warnings.is_empty());
        assert!(config.project_trusted);
        assert_eq!(config.model.thinking_effort, ThinkingEffort::Low);
    }

    #[test]
    fn no_approve_override_skips_project_settings_for_one_session() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let cwd = tempdir.path().join("repo");
        fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
        fs::write(
            cwd.join(".mimir").join("settings.json"),
            r#"{"model":{"thinkingEffort":"low"}}"#,
        )
        .expect("project settings should be written");
        let store = ConfigStore::from_agent_dir(tempdir.path().join("agent"));

        let (config, warnings) = SessionConfig::for_cwd_with_launch_options(
            &store,
            &cwd,
            Some(false),
            ProjectTrustInteraction::Headless,
        );

        assert!(warnings.is_empty());
        assert!(!config.project_trusted);
        assert_eq!(config.model.thinking_effort, ThinkingEffort::High);
    }

    #[test]
    fn model_settings_step_context_window_by_one_thousand_tokens() {
        let mut settings = ModelSettings::default();

        settings.increase_context_window();
        assert_eq!(settings.context_window_tokens, Some(1_000));
        assert!(settings.context_window_tokens_manual);

        settings.increase_context_window();
        assert_eq!(settings.context_window_tokens, Some(2_000));
        assert!(settings.context_window_tokens_manual);

        settings.decrease_context_window();
        assert_eq!(settings.context_window_tokens, Some(1_000));
        assert!(settings.context_window_tokens_manual);

        settings.decrease_context_window();
        assert_eq!(settings.context_window_tokens, None);
        assert!(!settings.context_window_tokens_manual);
    }

    #[test]
    fn model_settings_apply_configured_context_only_when_not_manual() {
        let mut settings = ModelSettings::default();

        settings.apply_configured_context_window(Some(1_000_000));
        assert_eq!(settings.context_window_tokens, Some(1_000_000));

        settings.increase_context_window();
        assert_eq!(settings.context_window_tokens, Some(1_001_000));
        settings.apply_configured_context_window(Some(128_000));
        assert_eq!(settings.context_window_tokens, Some(1_001_000));
    }

    #[test]
    fn thinking_effort_defaults_to_high_and_parses_config_values() {
        assert_eq!(
            ModelSettings::default().thinking_effort,
            ThinkingEffort::High
        );
        assert_eq!(ThinkingEffort::parse("off"), Some(ThinkingEffort::Off));
        assert_eq!(ThinkingEffort::parse("low"), Some(ThinkingEffort::Low));
        assert_eq!(
            ThinkingEffort::parse("medium"),
            Some(ThinkingEffort::Medium)
        );
        assert_eq!(ThinkingEffort::parse("high"), Some(ThinkingEffort::High));
        assert_eq!(ThinkingEffort::parse("xhigh"), Some(ThinkingEffort::Max));
        assert_eq!(ThinkingEffort::parse("max"), Some(ThinkingEffort::Max));
        assert_eq!(ThinkingEffort::Max.as_str(), "xhigh");
        assert_eq!(ThinkingEffort::parse("HIGH"), None);
    }
}
