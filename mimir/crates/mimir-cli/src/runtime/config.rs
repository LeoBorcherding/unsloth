//! Session configuration shared by protocol adapters and plugin controls.

use crate::{runtime::SessionHost, session::ThinkingEffort};
use mimir_agent::SessionMode;

/// Keep selection failures separate from private setup diagnostics until the frontend boundary.
#[derive(Debug, Clone)]
pub(crate) enum ConfigurationError {
    InvalidSelection(String),
    InvalidState(String),
    Setup(std::sync::Arc<color_eyre::eyre::Report>),
}

impl std::fmt::Display for ConfigurationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSelection(message) | Self::InvalidState(message) => {
                formatter.write_str(message)
            }
            Self::Setup(error) => std::fmt::Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for ConfigurationError {}

impl From<ConfigurationError> for String {
    fn from(error: ConfigurationError) -> Self {
        error.to_string()
    }
}

impl From<color_eyre::eyre::Report> for ConfigurationError {
    fn from(error: color_eyre::eyre::Report) -> Self {
        Self::Setup(std::sync::Arc::new(error))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SessionConfiguration {
    pub(crate) settings: crate::session::SessionConfig,
    pub(crate) selected: EffectiveConfig,
    pub(crate) providers: Vec<ProviderChoice>,
    /// Exact selection retained for explicit recovery, not a fallback identity.
    pub(crate) unavailable: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ProviderChoice {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) default_model: String,
    pub(crate) models: Vec<ModelChoice>,
}

#[derive(Debug, Clone)]
pub(crate) struct ModelChoice {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) api_model: String,
    pub(crate) context_window: Option<u64>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) supports_images: bool,
    pub(crate) default_reasoning: Option<ThinkingEffort>,
    pub(crate) preserve_thinking: Option<bool>,
    pub(crate) reasoning: Vec<ThinkingEffort>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EffectiveConfig {
    pub(crate) mode: SessionMode,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) reasoning: ThinkingEffort,
    pub(crate) preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SessionConfigChange {
    pub(crate) settings: Option<crate::session::SessionConfig>,
    pub(crate) mode: Option<SessionMode>,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) reasoning: Option<ThinkingEffort>,
    pub(crate) preserve_thinking: Option<bool>,
}

impl EffectiveConfig {
    pub(crate) fn apply_model_preferences(&self, config: &mut crate::session::SessionConfig) {
        if let Some(value) = self.preserve_thinking
            && self.provider.as_deref() == Some(super::host::studio_local::PROVIDER)
            && let Some(provider) = config
                .custom_providers
                .get_mut(super::host::studio_local::PROVIDER)
            && let Some(model) = std::sync::Arc::make_mut(&mut provider.models)
                .iter_mut()
                .find(|model| Some(model.id.as_str()) == self.model.as_deref())
        {
            model
                .body_params
                .insert("preserve_thinking".into(), serde_json::json!(value));
        }
    }

    pub(crate) fn persistence_entries(&self) -> Vec<mimir_memory::SessionAppendItem> {
        let mut entries = Vec::new();
        if let (Some(provider), Some(model)) = (&self.provider, &self.model) {
            entries.push(mimir_memory::SessionAppendItem::BranchState(
                mimir_types::SessionBranchState {
                    provider: provider.clone(),
                    model: model.clone(),
                    reasoning: Some(self.reasoning.as_str().to_string()),
                    preserve_thinking: self.preserve_thinking,
                },
            ));
        }
        entries.push(mimir_memory::SessionAppendItem::Mode(self.mode));
        entries
    }
}

impl SessionConfiguration {
    pub(crate) fn from_host(host: &SessionHost, mode: SessionMode) -> Self {
        let providers = provider_choices(host.config());
        let mut state = Self {
            settings: host.config().clone(),
            selected: EffectiveConfig {
                mode,
                provider: host
                    .connected_provider
                    .as_ref()
                    .map(|connection| connection.provider_id().into()),
                model: host
                    .connected_provider
                    .as_ref()
                    .map(|connection| connection.model().into()),
                reasoning: host.config().thinking_effort,
                preserve_thinking: None,
            },
            providers,
            unavailable: None,
        };
        state.selected.preserve_thinking = state
            .current_model()
            .and_then(|model| model.preserve_thinking);
        if state.selected.provider.as_deref() == Some(super::host::studio_local::PROVIDER) {
            state.selected.preserve_thinking = state
                .settings
                .custom_providers
                .get(super::host::studio_local::PROVIDER)
                .and_then(|provider| {
                    provider
                        .models
                        .iter()
                        .find(|model| Some(model.id.as_str()) == state.selected.model.as_deref())
                })
                .and_then(|model| model.body_params.get("preserve_thinking"))
                .and_then(serde_json::Value::as_bool)
                .or(state.selected.preserve_thinking);
        }
        if state.selected.model.is_some() {
            state.selected.reasoning = state
                .selected
                .reasoning
                .clamp_to(state.current_reasoning())
                .unwrap_or(state.selected.reasoning);
        }
        state
    }

    pub(crate) fn effective(&self) -> EffectiveConfig {
        self.selected.clone()
    }

    pub(crate) fn restore_projection(
        &mut self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) -> Result<(), String> {
        let mut restored = self.clone();
        if let Some(mode) = projection.mode {
            restored.selected.mode = mode;
        }
        if let Some(branch) = &projection.branch_state {
            restored.unavailable = None;
            if restored
                .select_model(&branch.provider, Some(&branch.model))
                .is_err()
            {
                restored.selected.provider = Some(branch.provider.clone());
                restored.selected.model = Some(branch.model.clone());
                restored.unavailable = Some("Selected model is unavailable. Refresh models, then retry or select a replacement.".into());
            }
            restored.selected.preserve_thinking = if restored.unavailable.is_some() {
                branch.preserve_thinking
            } else {
                restored
                    .current_model()
                    .and_then(|model| model.preserve_thinking)
                    .map(|default| branch.preserve_thinking.unwrap_or(default))
            };
            if let Some(value) = branch.reasoning.as_deref() {
                let requested = ThinkingEffort::parse(value)
                    .ok_or_else(|| "saved reasoning level is invalid".to_string())?;
                restored.selected.reasoning = requested
                    .clamp_to(restored.current_reasoning())
                    .unwrap_or(requested);
            }
        }
        *self = restored;
        Ok(())
    }

    pub(crate) fn apply(&mut self, change: &SessionConfigChange) -> Result<(), String> {
        let mut next = self.clone();
        if let Some(settings) = &change.settings {
            next.settings = settings.clone();
        }
        if change.settings.is_some() || change.provider.is_some() || change.model.is_some() {
            next.providers = provider_choices(&next.settings);
        }
        if change.provider.is_some() || change.model.is_some() {
            let provider = change
                .provider
                .as_deref()
                .or(self.selected.provider.as_deref())
                .ok_or("select a provider before selecting a model")?;
            next.select_model(provider, change.model.as_deref())?;
        }
        if change.settings.is_some() {
            next.reconcile_preservation();
        }
        let mut selected = next.effective();
        // Native settings reload can withdraw a formerly offered level. Reconcile
        // that saved override to today's native controls; explicit user effort
        // below is still validated exactly and never clamped.
        if change.settings.is_some() {
            selected.reasoning = selected
                .reasoning
                .clamp_to(next.current_reasoning())
                .unwrap_or(selected.reasoning);
        }
        if let Some(mode) = change.mode {
            selected.mode = mode;
        }
        if let Some(reasoning) = change.reasoning {
            if next.selected.model.is_some() && next.current_reasoning().is_empty() {
                return Err("selected model has no declared reasoning controls".into());
            }
            selected.reasoning = reasoning;
        }
        if let Some(preserve) = change.preserve_thinking {
            selected.preserve_thinking = Some(preserve);
        }
        next.set(selected)?;
        *self = next;
        Ok(())
    }

    /// Validate the whole selection before publishing it, including explicit reasoning.
    pub(crate) fn set(&mut self, selected: EffectiveConfig) -> Result<(), String> {
        let (Some(provider_id), Some(model_id)) = (&selected.provider, &selected.model) else {
            if selected.provider.is_some() || selected.model.is_some() {
                return Err("provider and model must be selected together".into());
            }
            if selected.preserve_thinking.is_some() {
                return Err("select a model before preserving thinking".into());
            }
            self.selected = selected;
            return Ok(());
        };
        let model = self
            .providers
            .iter()
            .find(|provider| &provider.id == provider_id)
            .ok_or("selected provider is unavailable")?
            .models
            .iter()
            .find(|model| &model.id == model_id)
            .ok_or("selected model is unavailable")?;
        if selected.preserve_thinking.is_some() && model.preserve_thinking.is_none() {
            return Err("selected model does not support preserving thinking".into());
        }
        if !model.reasoning.is_empty() && !model.reasoning.contains(&selected.reasoning) {
            return Err("selected reasoning level is unavailable for this model".into());
        }
        self.selected = selected;
        self.unavailable = None;
        Ok(())
    }

    /// A different qualified identity resets to its native default, never a remembered override.
    pub(crate) fn select_model(
        &mut self,
        provider: &str,
        model: Option<&str>,
    ) -> Result<(), String> {
        let provider = self
            .providers
            .iter()
            .find(|choice| choice.id == provider)
            .ok_or("selected provider is unavailable")?;
        let id = model.unwrap_or(&provider.default_model);
        let model = provider
            .models
            .iter()
            .find(|choice| choice.id == id)
            .ok_or("selected model is unavailable")?;
        let changed = self.selected.provider.as_deref() != Some(provider.id.as_str())
            || self.selected.model.as_deref() != Some(model.id.as_str());
        self.selected.provider = Some(provider.id.clone());
        self.selected.model = Some(model.id.clone());
        if changed {
            self.selected.reasoning = model.default_reasoning.unwrap_or_default();
            self.selected.preserve_thinking = model.preserve_thinking;
        }
        Ok(())
    }

    /// Refresh capability/default without changing an existing supported preference.
    pub(crate) fn reconcile_preservation(&mut self) {
        if let Some(model) = self.current_model() {
            self.selected.preserve_thinking = model
                .preserve_thinking
                .map(|default| self.selected.preserve_thinking.unwrap_or(default));
        }
    }

    pub(crate) fn current_models(&self) -> &[ModelChoice] {
        self.providers
            .iter()
            .find(|provider| Some(provider.id.as_str()) == self.selected.provider.as_deref())
            .map_or(&[], |provider| provider.models.as_slice())
    }

    pub(crate) fn current_model(&self) -> Option<&ModelChoice> {
        self.current_models()
            .iter()
            .find(|model| Some(model.id.as_str()) == self.selected.model.as_deref())
    }

    pub(crate) fn current_reasoning(&self) -> &[ThinkingEffort] {
        self.current_model()
            .map_or(&[], |model| model.reasoning.as_slice())
    }
}

pub(crate) fn provider_choices(config: &crate::session::SessionConfig) -> Vec<ProviderChoice> {
    let registry = crate::llm::connection::registry_for_session(config);
    let mut providers = registry
        .providers()
        .iter()
        .filter(|provider| {
            !crate::llm::connection::provider_is_externally_registered(config, &provider.id)
        })
        .cloned()
        .map(|provider| {
            let mut models = std::sync::Arc::unwrap_or_clone(provider.models);
            if models
                .iter()
                .all(|model| model.id != provider.default_model)
            {
                models.push(mimir_provider::registry::ModelSpec::new(
                    provider.default_model.clone(),
                ));
            }
            let models = models
                .into_iter()
                .map(|model| {
                    let reasoning = ThinkingEffort::supported_for_model(
                        model.thinking_toggle,
                        model.thinking_level_map.as_ref(),
                    );
                    let preserve_thinking = (provider.id == super::host::studio_local::PROVIDER)
                        .then_some(model.preserve_thinking_default)
                        .flatten();
                    ModelChoice {
                        preserve_thinking,
                        name: model.name.unwrap_or_else(|| model.id.clone()),
                        api_model: model.api_model_id.unwrap_or_else(|| model.id.clone()),
                        context_window: model.context_window,
                        max_output_tokens: model.max_output_tokens,
                        supports_images: model.capabilities.vision,
                        id: model.id,
                        default_reasoning: config.default_thinking_effort.clamp_to(&reasoning),
                        reasoning,
                    }
                })
                .collect::<Vec<_>>();
            ProviderChoice {
                id: provider.id,
                name: provider.name,
                default_model: provider.default_model,
                models,
            }
        })
        .collect::<Vec<_>>();

    for contributed in config.model_catalog.0.models() {
        // Session-native registrations are execution generations, not a second
        // source of configuration inventory. Retained generations must not
        // resurrect removed models after a native settings refresh.
        if contributed.owner.starts_with("native-session:") {
            continue;
        }
        let provider = if let Some(provider) = providers
            .iter_mut()
            .find(|provider| provider.id == contributed.provider_id)
        {
            provider
        } else {
            providers.push(ProviderChoice {
                id: contributed.provider_id.clone(),
                name: contributed.provider_display_name,
                default_model: contributed.model.id.clone(),
                models: Vec::new(),
            });
            providers
                .last_mut()
                .expect("contributed provider was inserted")
        };
        if provider
            .models
            .iter()
            .any(|model| model.id == contributed.model.id)
        {
            continue;
        }
        let model = contributed.model;
        let reasoning = ThinkingEffort::supported_for_model(
            model.thinking_toggle,
            model.thinking_level_map.as_ref(),
        );
        provider.models.push(ModelChoice {
            preserve_thinking: None,
            name: model.name.unwrap_or_else(|| model.id.clone()),
            api_model: model.id.clone(),
            context_window: model.context_window,
            max_output_tokens: model.max_output_tokens,
            supports_images: model.capabilities.vision,
            id: model.id,
            default_reasoning: config.default_thinking_effort.clamp_to(&reasoning),
            reasoning,
        });
    }

    for provider in &mut providers {
        provider
            .models
            .sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    }
    providers.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    providers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn disconnected_session_retains_mode_without_fabricating_model_state() {
        let temp = tempfile::tempdir().unwrap();
        let mut settings = crate::session::SessionConfig::with_id(temp.path(), "disconnected");
        settings.thinking_effort = ThinkingEffort::High;
        let host = SessionHost::for_test(settings);
        let mut config = SessionConfiguration::from_host(&host, SessionMode::Build);
        assert_eq!(config.selected.provider, None);
        assert_eq!(config.selected.model, None);
        assert_eq!(config.selected.reasoning, ThinkingEffort::High);
        config
            .apply(&SessionConfigChange {
                mode: Some(SessionMode::Plan),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(config.selected.mode, SessionMode::Plan);
        assert!(matches!(
            config.effective().persistence_entries().as_slice(),
            [mimir_memory::SessionAppendItem::Mode(_)]
        ));
        let runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path()),
            crate::runtime::SessionFrontend::Headless,
        );
        let controller = crate::runtime::controller::SessionController::new(
            runtime,
            host,
            std::sync::Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        );
        controller
            .configure(SessionConfigChange {
                mode: Some(SessionMode::Plan),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(controller.configuration().selected.model, None);
        assert!(!controller.input_context().unwrap().1);
        let controller = std::sync::Arc::new(controller);
        let (sender, _output) = tokio::sync::mpsc::unbounded_channel();
        let result = controller
            .prepare_frontend_input(mimir_agent::RunInput::new("hello"))
            .unwrap()
            .run(sender)
            .await
            .unwrap();
        assert!(matches!(
            result.outcome,
            Err(crate::runtime::controller::PromptError::NoModel)
        ));
        drop(result);

        controller.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn setup_and_selection_errors_retain_their_categories_and_prior_selection() {
        use crate::runtime::{
            RuntimeHost, SessionFrontend, SessionHostOpen, controller::SessionController,
        };
        use mimir_provider::registry::{
            ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderSpec,
        };
        let temp = tempfile::tempdir().unwrap();
        let mut settings = crate::session::SessionConfig::with_id(temp.path(), "setup-errors");
        settings.agent_dir = temp.path().join("agent");
        settings.dir = temp.path().join("sessions");
        let provider = ProviderSpec {
            id: "required-fixture".into(),
            name: "Required fixture".into(),
            base_url: "https://example.invalid/v1".into(),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::Required,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: "fixture-model".into(),
            models: vec![ModelSpec::new("fixture-model")].into(),
        };
        settings
            .custom_providers
            .insert(provider.id.clone(), provider);
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&settings.agent_dir),
            SessionFrontend::Headless,
        );
        let controller = SessionController::new(
            runtime.clone(),
            SessionHost::for_test(settings.clone()),
            std::sync::Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        );
        let before = controller.configuration().effective();
        let invalid = controller
            .configure(SessionConfigChange {
                provider: Some("missing".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(matches!(invalid, ConfigurationError::InvalidSelection(_)));
        let auth = controller
            .configure(SessionConfigChange {
                provider: Some("required-fixture".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        let ConfigurationError::Setup(report) = auth else {
            panic!("expected typed setup error");
        };
        assert!(matches!(
            report.downcast_ref::<mimir_types::MimirError>(),
            Some(mimir_types::MimirError::Auth(_))
        ));
        assert_eq!(controller.configuration().effective(), before);
        controller.shutdown().await.unwrap();

        settings.default_provider = Some("required-fixture".into());
        settings.default_model = Some("fixture-model".into());
        let error = runtime
            .open_controller(
                SessionHostOpen {
                    session_config: settings,
                    mode: SessionMode::Build,
                    frontend: SessionFrontend::Headless,
                    interactive: false,
                    connection: None,
                    resolve_default: true,
                    mcp_servers: Vec::new(),
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .expect_err("opening requires credentials");
        let ConfigurationError::Setup(report) = error else {
            panic!("expected typed setup error");
        };
        assert!(matches!(
            report.downcast_ref::<mimir_types::MimirError>(),
            Some(mimir_types::MimirError::Auth(_))
        ));
    }

    #[test]
    fn unsupported_reasoning_clamps_up_then_down() {
        assert_eq!(
            ThinkingEffort::Low.clamp_to(&[
                ThinkingEffort::Off,
                ThinkingEffort::High,
                ThinkingEffort::Max
            ]),
            Some(ThinkingEffort::High)
        );
        assert_eq!(
            ThinkingEffort::Max.clamp_to(&[ThinkingEffort::Off, ThinkingEffort::High]),
            Some(ThinkingEffort::High)
        );
    }

    #[tokio::test]
    async fn switching_model_resets_reasoning_to_native_default() {
        use mimir_provider::registry::{ModelSpec, ThinkingLevelMap};
        let temp = tempfile::tempdir().unwrap();
        let host =
            SessionHost::for_test(crate::session::SessionConfig::with_id(temp.path(), "reset"));
        let mut state = SessionConfiguration::from_host(&host, SessionMode::Build);
        let mut model = ModelSpec::new("alias");
        model.api_model_id = Some("vendor/wire-model".into());
        model.name = Some("Same model label".into());
        model.thinking_level_map = Some(ThinkingLevelMap::from_effort_values(["low", "high"]));
        let provider = state
            .settings
            .custom_providers
            .entry("fixture".into())
            .or_insert_with(|| {
                crate::llm::connection::registry_for_session(&host.session_config).providers()[0]
                    .clone()
            });
        provider.id = "fixture".into();
        provider.default_model = "first".into();
        let mut first = model.clone();
        first.id = "first".into();
        provider.models = vec![first, model].into();
        state.providers = provider_choices(&state.settings);
        let choices = &state
            .providers
            .iter()
            .find(|provider| provider.id == "fixture")
            .unwrap()
            .models;
        assert_eq!(choices.len(), 2);
        assert_eq!(choices[0].api_model, "vendor/wire-model");
        assert_ne!(choices[0].id, choices[1].id);
        assert_eq!(choices[0].name, choices[1].name);
        state
            .apply(&SessionConfigChange {
                provider: Some("fixture".into()),
                model: Some("first".into()),
                reasoning: Some(ThinkingEffort::Low),
                ..Default::default()
            })
            .unwrap();
        state
            .apply(&SessionConfigChange {
                model: Some("alias".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(state.selected.reasoning, ThinkingEffort::High);
        state
            .apply(&SessionConfigChange {
                reasoning: Some(ThinkingEffort::Low),
                ..Default::default()
            })
            .unwrap();
        state.select_model("fixture", Some("alias")).unwrap();
        assert_eq!(
            state.selected.reasoning,
            ThinkingEffort::Low,
            "same identity retains explicit effort"
        );
        // Rebuilding catalog choices after restoring an override must not turn
        // that saved request override into the defaults for unrelated models.
        state.settings.thinking_effort = ThinkingEffort::Low;
        state.providers = provider_choices(&state.settings);
        state.select_model("fixture", Some("first")).unwrap();
        assert_eq!(state.selected.reasoning, ThinkingEffort::High);
        // Explicit folder settings define the native default, not the last run.
        state.settings.default_thinking_effort = ThinkingEffort::Low;
        state.providers = provider_choices(&state.settings);
        state.select_model("fixture", Some("alias")).unwrap();
        assert_eq!(state.selected.reasoning, ThinkingEffort::Low);
    }

    #[test]
    fn invalid_selection_leaves_current_configuration_intact() {
        let selected = EffectiveConfig {
            preserve_thinking: None,
            mode: SessionMode::Build,
            provider: Some("provider-a".into()),
            model: Some("model-a".into()),
            reasoning: ThinkingEffort::High,
        };
        let mut state = SessionConfiguration {
            unavailable: None,
            settings: crate::session::SessionConfig::with_id(".", "configuration"),
            selected: selected.clone(),
            providers: vec![ProviderChoice {
                id: "provider-a".into(),
                name: "Provider".into(),
                default_model: "model-a".into(),
                models: vec![ModelChoice {
                    preserve_thinking: None,
                    id: "model-a".into(),
                    name: "Model".into(),
                    api_model: "model-a".into(),
                    context_window: None,
                    max_output_tokens: None,
                    supports_images: false,
                    default_reasoning: Some(ThinkingEffort::High),
                    reasoning: vec![ThinkingEffort::Off, ThinkingEffort::High],
                }],
            }],
        };
        let invalid = EffectiveConfig {
            reasoning: ThinkingEffort::Max,
            ..selected.clone()
        };
        assert!(state.set(invalid).is_err());
        assert_eq!(state.effective(), selected);
        assert!(state.select_model("provider-a", Some("missing")).is_err());
        assert_eq!(state.effective(), selected);

        // Saved preferences must remain loadable when today's endpoint cannot disable thinking.
        state.providers[0].models[0].reasoning = vec![ThinkingEffort::High];
        assert!(
            state
                .set(EffectiveConfig {
                    reasoning: ThinkingEffort::Off,
                    ..selected.clone()
                })
                .is_err()
        );
        let mut projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
            "configuration",
            0,
            &mimir_memory::SessionTranscript::default(),
            &mimir_memory::SessionLeafTarget::default(),
        )
        .unwrap();
        for saved in [None, Some("off"), Some("low")] {
            projection.branch_state = Some(mimir_types::SessionBranchState {
                preserve_thinking: None,
                provider: "provider-a".into(),
                model: "model-a".into(),
                reasoning: saved.map(str::to_owned),
            });
            state.restore_projection(&projection).unwrap();
            assert_eq!(state.effective().reasoning, ThinkingEffort::High);
        }
        // A deliberate navigation to an offered saved identity must not inherit
        // an unavailable marker from the branch being left.
        state.unavailable = Some("Previous branch is unavailable".into());
        state.restore_projection(&projection).unwrap();
        assert!(state.unavailable.is_none());
        assert_eq!(state.effective(), selected);
    }
    fn preservation_fixture() -> SessionConfiguration {
        use mimir_provider::registry::{ApiFormat, AuthRequirement, CredentialKind, ProviderSpec};
        let mut config = crate::session::SessionConfig::with_id(".", "preservation");
        let mut provider = ProviderSpec {
            id: "studio-local".into(),
            name: "Studio local".into(),
            base_url: "http://localhost:1".into(),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::Required,
            env_keys: vec![],
            headers: vec![],
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: "first".into(),
            models: std::sync::Arc::default(),
        };
        provider.models = ["first", "second", "plain"]
            .into_iter()
            .map(|id| {
                let mut model = mimir_provider::registry::ModelSpec::new(id);
                if id != "plain" {
                    model.preserve_thinking_default = Some(true);
                    model
                        .body_params
                        .insert("preserve_thinking".into(), serde_json::json!(true));
                }
                model
            })
            .collect::<Vec<_>>()
            .into();
        config
            .custom_providers
            .insert(provider.id.clone(), provider);
        SessionConfiguration {
            settings: config.clone(),
            providers: provider_choices(&config),
            unavailable: None,
            selected: EffectiveConfig {
                provider: None,
                model: None,
                mode: SessionMode::Build,
                reasoning: ThinkingEffort::default(),
                preserve_thinking: None,
            },
        }
    }

    #[test]
    fn preservation_is_session_scoped_and_resets_only_for_new_models() {
        let mut state = preservation_fixture();
        let mut config = state.settings.clone();
        state.select_model("studio-local", Some("first")).unwrap();
        assert_eq!(state.selected.preserve_thinking, Some(true));
        state
            .apply(&SessionConfigChange {
                preserve_thinking: Some(false),
                ..Default::default()
            })
            .unwrap();
        let mut projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
            "preservation",
            0,
            &mimir_memory::SessionTranscript::default(),
            &mimir_memory::SessionLeafTarget::default(),
        )
        .unwrap();
        for (saved, expected) in [(None, true), (Some(false), false)] {
            projection.branch_state = Some(mimir_types::SessionBranchState {
                provider: "studio-local".into(),
                model: "first".into(),
                reasoning: None,
                preserve_thinking: saved,
            });
            state.restore_projection(&projection).unwrap();
            assert_eq!(state.selected.preserve_thinking, Some(expected));
        }
        state.selected.apply_model_preferences(&mut config);
        assert_eq!(
            config.custom_providers["studio-local"].models[0].body_params["preserve_thinking"],
            false
        );
        assert_eq!(
            provider_choices(&config)
                .iter()
                .find(|provider| provider.id == "studio-local")
                .unwrap()
                .models
                .iter()
                .find(|model| model.id == "first")
                .unwrap()
                .preserve_thinking,
            Some(true)
        );
        state.select_model("studio-local", Some("first")).unwrap();
        assert_eq!(state.selected.preserve_thinking, Some(false));
        state
            .providers
            .iter_mut()
            .find(|provider| provider.id == "studio-local")
            .unwrap()
            .models
            .iter_mut()
            .find(|model| model.id == "first")
            .unwrap()
            .preserve_thinking = None;
        state.reconcile_preservation();
        state.apply(&SessionConfigChange::default()).unwrap();
        assert_eq!(state.selected.preserve_thinking, None);
        state.select_model("studio-local", Some("first")).unwrap();
        assert_eq!(state.selected.preserve_thinking, None);
        state.select_model("studio-local", Some("second")).unwrap();
        assert_eq!(state.selected.preserve_thinking, Some(true));
        state.select_model("studio-local", Some("plain")).unwrap();
        assert!(
            state
                .apply(&SessionConfigChange {
                    preserve_thinking: Some(true),
                    ..Default::default()
                })
                .is_err()
        );
        assert_eq!(state.selected.preserve_thinking, None);
    }
}
