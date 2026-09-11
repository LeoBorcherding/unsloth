use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use mimir_provider::registry::{ProviderSpec, ThinkingLevelMap};
use mimir_tools::web_search::WebSearchProvider;

use crate::config::ConfigStore;
use crate::observability::AgentTraceSettings;
use crate::trust::{DefaultProjectTrust, ProjectTrustInteraction, ProjectTrustStore};

pub(crate) fn tool_output_artifact_dir(
    session_dir: &Path,
    session_id: &str,
) -> mimir_types::Result<PathBuf> {
    mimir_memory::validate_session_id(session_id)?;
    Ok(session_dir
        .join("artifacts")
        .join("sessions")
        .join(session_id))
}

pub(crate) fn delete_tool_output_artifacts(
    session_dir: &Path,
    session_id: &str,
) -> mimir_types::Result<bool> {
    let path = tool_output_artifact_dir(session_dir, session_id)?;
    let Some(root) = mimir_memory::contained_fs::ContainedDir::open(path, false)? else {
        return Ok(false);
    };
    root.remove_self()?;
    Ok(true)
}

/// Optional lightweight classifier model settings for mode routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierSettings {
    pub provider: Option<String>,
    pub model: String,
    pub thinking_effort: Option<ThinkingEffort>,
}

/// Optional dedicated model settings for automatic history summarization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryModelSettings {
    pub provider: String,
    pub model: String,
    pub thinking_effort: Option<ThinkingEffort>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkingEffort {
    Off,
    Minimal,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    Max,
}

impl ThinkingEffort {
    const VALUES: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn next(self) -> Self {
        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        Self::VALUES[(index + 1) % Self::VALUES.len()]
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "minimal" | "min" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "extra-high" | "extra_high" => Some(Self::XHigh),
            "max" | "maximum" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn thinking_budget_tokens(self) -> Option<u32> {
        match self {
            Self::Off => None,
            Self::Minimal | Self::Low => Some(1024),
            Self::Medium => Some(4096),
            Self::High => Some(8192),
            Self::XHigh | Self::Max => Some(32768),
        }
    }

    pub fn supported_for_model(
        reasoning: bool,
        thinking_level_map: Option<&ThinkingLevelMap>,
    ) -> Vec<Self> {
        if !reasoning {
            return vec![Self::Off];
        }
        Self::VALUES
            .into_iter()
            .filter(|effort| {
                thinking_level_map.is_some_and(|map| map.supports_effort(effort.reasoning_effort()))
                    || (thinking_level_map.is_none() && !matches!(effort, Self::XHigh | Self::Max))
            })
            .collect()
    }

    pub fn clamp_for_model(
        self,
        reasoning: bool,
        thinking_level_map: Option<&ThinkingLevelMap>,
    ) -> Self {
        let available = Self::supported_for_model(reasoning, thinking_level_map);
        if available.contains(&self) {
            return self;
        }

        let index = Self::VALUES
            .iter()
            .position(|effort| *effort == self)
            .unwrap_or_default();
        Self::VALUES[index..]
            .iter()
            .chain(Self::VALUES[..index].iter().rev())
            .copied()
            .find(|candidate| available.contains(candidate))
            .unwrap_or(Self::Off)
    }

    pub fn next_for_model(
        self,
        reasoning: bool,
        thinking_level_map: Option<&ThinkingLevelMap>,
    ) -> Self {
        let available = Self::supported_for_model(reasoning, thinking_level_map);
        if available.is_empty() {
            return Self::Off;
        }
        let index = available
            .iter()
            .position(|effort| *effort == self)
            .map_or(0, |index| index + 1);
        available
            .get(index % available.len())
            .copied()
            .unwrap_or(Self::Off)
    }

    pub const fn reasoning_effort(self) -> mimir_provider::registry::ReasoningEffort {
        match self {
            Self::Off => mimir_provider::registry::ReasoningEffort::Off,
            Self::Minimal => mimir_provider::registry::ReasoningEffort::Minimal,
            Self::Low => mimir_provider::registry::ReasoningEffort::Low,
            Self::Medium => mimir_provider::registry::ReasoningEffort::Medium,
            Self::High => mimir_provider::registry::ReasoningEffort::High,
            Self::XHigh => mimir_provider::registry::ReasoningEffort::XHigh,
            Self::Max => mimir_provider::registry::ReasoningEffort::Max,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SessionModelCatalog(pub(crate) mimir_provider::catalog::ModelProviderCatalog);

impl PartialEq for SessionModelCatalog {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Session storage settings for a Mimir launch.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionConfig {
    pub id: String,
    pub dir: PathBuf,
    pub cwd: PathBuf,
    pub agent_dir: PathBuf,
    pub thinking_effort: ThinkingEffort,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub classifier: Option<ClassifierSettings>,

    pub summary_model: Option<SummaryModelSettings>,
    pub brainstorm_mode_enabled: bool,
    pub hidden_models: HashMap<String, Vec<String>>,
    pub custom_providers: HashMap<String, ProviderSpec>,

    pub(crate) model_catalog: SessionModelCatalog,
    pub default_project_trust: DefaultProjectTrust,
    pub web_search_provider: WebSearchProvider,
    pub(crate) subagents: crate::config::SubagentSettings,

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
        let mut config = Self::with_id(&cwd, mimir_memory::new_session_id());
        config.agent_dir = store.agent_dir().to_path_buf();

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
        let dir = mimir_memory::session_dir_for_cwd(&cwd);
        Self {
            id: id.into(),
            dir,
            cwd,
            agent_dir: ConfigStore::from_env().agent_dir().to_path_buf(),
            thinking_effort: ThinkingEffort::default(),
            default_provider: None,
            default_model: None,
            classifier: None,

            summary_model: None,
            brainstorm_mode_enabled: true,
            hidden_models: HashMap::new(),
            custom_providers: HashMap::new(),

            model_catalog: SessionModelCatalog::default(),
            default_project_trust: DefaultProjectTrust::default(),
            web_search_provider: WebSearchProvider::default(),
            subagents: crate::config::SubagentSettings::default(),

            theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
            project_trusted: true,
            trace: AgentTraceSettings::from_env(),
        }
    }
    /// Returns this session's exact raw tool-output artifact subtree.
    ///
    /// # Errors
    ///
    /// Returns an error when the session id is not one safe path component.
    pub fn tool_output_artifact_dir(&self) -> mimir_types::Result<PathBuf> {
        tool_output_artifact_dir(&self.dir, &self.id)
    }

    /// Returns one child's marker-protected artifact subtree under this parent session.
    pub(crate) fn subagent_tool_output_artifact_dir(
        &self,
        run_id: &str,
    ) -> mimir_types::Result<PathBuf> {
        mimir_memory::validate_session_id(run_id)?;
        Ok(self
            .tool_output_artifact_dir()?
            .join("subagents")
            .join(run_id))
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
        self.thinking_effort = settings.thinking_effort;
        self.default_provider = settings.default_provider;
        self.default_model = settings.default_model;
        self.classifier = settings.classifier;

        self.summary_model = settings.summary_model;
        self.brainstorm_mode_enabled = settings.brainstorm_mode_enabled;
        self.hidden_models = settings.hidden_models;
        self.custom_providers = settings.custom_providers;
        self.default_project_trust = settings.default_project_trust;
        self.web_search_provider = settings.web_search_provider;
        self.subagents = settings.subagents;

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
        assert_eq!(config.thinking_effort, ThinkingEffort::default());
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
    fn artifact_root_rejects_dot_session_without_targeting_shared_parent() {
        let temp = tempfile::tempdir().unwrap();
        let shared = temp.path().join("artifacts").join("sessions");
        std::fs::create_dir_all(&shared).unwrap();
        std::fs::write(shared.join("keep"), "keep").unwrap();
        let config = SessionConfig::with_id(temp.path(), ".");

        assert!(config.tool_output_artifact_dir().is_err());
        assert_eq!(
            std::fs::read_to_string(shared.join("keep")).unwrap(),
            "keep"
        );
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
        assert_eq!(config.thinking_effort, ThinkingEffort::Low);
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
        assert_eq!(config.thinking_effort, ThinkingEffort::High);
    }

    #[test]
    fn thinking_effort_defaults_to_high_and_parses_config_values() {
        assert_eq!(ThinkingEffort::default(), ThinkingEffort::High);
        assert_eq!(ThinkingEffort::parse("off"), Some(ThinkingEffort::Off));
        assert_eq!(
            ThinkingEffort::parse("minimal"),
            Some(ThinkingEffort::Minimal)
        );
        assert_eq!(ThinkingEffort::parse("low"), Some(ThinkingEffort::Low));
        assert_eq!(
            ThinkingEffort::parse("medium"),
            Some(ThinkingEffort::Medium)
        );
        assert_eq!(ThinkingEffort::parse("high"), Some(ThinkingEffort::High));
        assert_eq!(ThinkingEffort::parse("xhigh"), Some(ThinkingEffort::XHigh));
        assert_eq!(ThinkingEffort::parse("max"), Some(ThinkingEffort::Max));
        assert_eq!(ThinkingEffort::XHigh.as_str(), "xhigh");
        assert_eq!(ThinkingEffort::Max.as_str(), "max");
        assert_eq!(ThinkingEffort::parse("HIGH"), Some(ThinkingEffort::High));
        for (effort, budget) in [
            (ThinkingEffort::Off, None),
            (ThinkingEffort::Minimal, Some(1024)),
            (ThinkingEffort::Low, Some(1024)),
            (ThinkingEffort::Medium, Some(4096)),
            (ThinkingEffort::High, Some(8192)),
            (ThinkingEffort::XHigh, Some(32768)),
            (ThinkingEffort::Max, Some(32768)),
        ] {
            assert_eq!(effort.thinking_budget_tokens(), budget);
        }
    }

    #[test]
    fn thinking_effort_clamps_to_model_reasoning_levels() {
        let map = ThinkingLevelMap::from_effort_values(["high", "max"]);

        assert_eq!(
            ThinkingEffort::Low.clamp_for_model(true, Some(&map)),
            ThinkingEffort::High
        );
        assert_eq!(
            ThinkingEffort::Max.clamp_for_model(true, Some(&map)),
            ThinkingEffort::Max
        );
        assert_eq!(
            ThinkingEffort::Max.clamp_for_model(true, None),
            ThinkingEffort::High
        );
        assert_eq!(
            ThinkingEffort::High.clamp_for_model(false, Some(&map)),
            ThinkingEffort::Off
        );
    }

    #[test]
    fn gpt_5_6_exposes_native_reasoning_levels() {
        let registry = mimir_provider::registry::ProviderRegistry::builtin();
        let map = registry
            .provider("chatgpt")
            .and_then(|provider| provider.model("gpt-5.6-terra"))
            .and_then(|model| model.thinking_level_map.as_ref())
            .expect("GPT-5.6 Terra should define thinking levels");

        assert_eq!(
            ThinkingEffort::supported_for_model(true, Some(map)),
            vec![
                ThinkingEffort::Off,
                ThinkingEffort::Minimal,
                ThinkingEffort::Low,
                ThinkingEffort::Medium,
                ThinkingEffort::High,
                ThinkingEffort::XHigh,
                ThinkingEffort::Max,
            ]
        );
        assert_eq!(
            map.map(ThinkingEffort::XHigh.reasoning_effort()).as_deref(),
            Some("xhigh")
        );
        assert_eq!(
            map.map(ThinkingEffort::Max.reasoning_effort()).as_deref(),
            Some("max")
        );
    }
    #[test]
    fn artifact_deletion_removes_only_the_exact_session_tree() {
        let temp = tempfile::tempdir().expect("tempdir");
        let session_dir = temp.path().join("sessions");
        let owned = tool_output_artifact_dir(&session_dir, "session-a").expect("owned path");
        let sibling = tool_output_artifact_dir(&session_dir, "session-b").expect("sibling path");
        fs::create_dir_all(&owned).expect("owned tree");
        fs::create_dir_all(&sibling).expect("sibling tree");
        fs::write(owned.join("output.txt"), "owned").expect("owned file");
        fs::write(sibling.join("output.txt"), "sibling").expect("sibling file");

        assert!(delete_tool_output_artifacts(&session_dir, "session-a").expect("delete"));
        assert!(!owned.exists());
        assert!(sibling.exists());
        assert!(!delete_tool_output_artifacts(&session_dir, "session-a").expect("idempotent"));
    }
}
