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
    pub(crate) reasoning: Vec<ThinkingEffort>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EffectiveConfig {
    pub(crate) mode: SessionMode,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) reasoning: ThinkingEffort,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SessionConfigChange {
    pub(crate) settings: Option<crate::session::SessionConfig>,
    pub(crate) mode: Option<SessionMode>,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) reasoning: Option<ThinkingEffort>,
}

impl EffectiveConfig {
    pub(crate) fn persistence_entries(&self) -> Vec<mimir_memory::SessionAppendItem> {
        let mode = match self.mode {
            SessionMode::Build => {
                mimir_agent::turn_mode::TurnMode::Build(mimir_agent::turn_mode::BuildSubmode::Code)
            }
            SessionMode::Plan => mimir_agent::turn_mode::TurnMode::Plan,
        };
        let mut entries = Vec::new();
        if let (Some(provider), Some(model)) = (&self.provider, &self.model) {
            entries.push(mimir_memory::SessionAppendItem::BranchState(
                mimir_types::SessionBranchState {
                    provider: provider.clone(),
                    model: model.clone(),
                    reasoning: Some(self.reasoning.as_str().to_string()),
                },
            ));
        }
        entries.push(mimir_memory::SessionAppendItem::SelectedMode(
            mimir_agent::turn_mode::SelectedMode::new(
                mode,
                mimir_agent::turn_mode::ModeSelectionOrigin::Requested,
            ),
        ));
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
            },
            providers,
        };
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

    pub(crate) fn with_mode(mut self, mode: SessionMode) -> Self {
        self.selected.mode = mode;
        self
    }

    pub(crate) fn restore_projection(
        &mut self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) -> Result<(), String> {
        let mut restored = self.clone();
        if let Some(mode) = projection.selected_mode {
            restored.selected.mode = mode.session_mode();
        }
        if let Some(branch) = &projection.branch_state {
            restored.select_model(&branch.provider, Some(&branch.model))?;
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
            next.providers = provider_choices(settings);
        }
        if change.provider.is_some() || change.model.is_some() {
            let provider = change
                .provider
                .as_deref()
                .or(self.selected.provider.as_deref())
                .ok_or("select a provider before selecting a model")?;
            next.select_model(provider, change.model.as_deref())?;
        }
        let mut selected = next.effective();
        if let Some(mode) = change.mode {
            selected.mode = mode;
        }
        if let Some(reasoning) = change.reasoning {
            if next.selected.model.is_some() && next.current_reasoning().is_empty() {
                return Err("selected model has no declared reasoning controls".into());
            }
            selected.reasoning = reasoning;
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
        if !model.reasoning.is_empty() && !model.reasoning.contains(&selected.reasoning) {
            return Err("selected reasoning level is unavailable for this model".into());
        }
        self.selected = selected;
        Ok(())
    }

    /// Model changes preserve the closest available reasoning effort.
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
        self.selected.provider = Some(provider.id.clone());
        self.selected.model = Some(model.id.clone());
        self.selected.reasoning = self
            .selected
            .reasoning
            .clamp_to(&model.reasoning)
            .unwrap_or(self.selected.reasoning);
        Ok(())
    }

    pub(crate) fn current_models(&self) -> &[ModelChoice] {
        self.providers
            .iter()
            .find(|provider| Some(provider.id.as_str()) == self.selected.provider.as_deref())
            .map_or(&[], |provider| provider.models.as_slice())
    }

    pub(crate) fn current_reasoning(&self) -> &[ThinkingEffort] {
        self.current_models()
            .iter()
            .find(|model| Some(model.id.as_str()) == self.selected.model.as_deref())
            .map_or(&[], |model| model.reasoning.as_slice())
    }
}

pub(crate) fn provider_choices(config: &crate::session::SessionConfig) -> Vec<ProviderChoice> {
    let registry = crate::llm::connection::registry_for_session(config);
    let mut providers = registry
        .providers()
        .iter()
        .cloned()
        .map(|provider| {
            let mut models = provider.models;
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
                .map(|model| ModelChoice {
                    name: model.name.unwrap_or_else(|| model.id.clone()),
                    id: model.id,
                    reasoning: ThinkingEffort::supported_for_model(
                        model.thinking_toggle,
                        model.thinking_level_map.as_ref(),
                    ),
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
        let provider = if let Some(provider) = providers
            .iter_mut()
            .find(|provider| provider.id == contributed.provider_id)
        {
            provider
        } else {
            providers.push(ProviderChoice {
                id: contributed.provider_id.clone(),
                name: contributed.provider_id.clone(),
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
        provider.models.push(ModelChoice {
            name: model.name.unwrap_or_else(|| model.id.clone()),
            id: model.id,
            reasoning: ThinkingEffort::supported_for_model(
                model.thinking_toggle,
                model.thinking_level_map.as_ref(),
            ),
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
            [mimir_memory::SessionAppendItem::SelectedMode(_)]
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
            models: vec![ModelSpec::new("fixture-model")],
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

    #[test]
    fn invalid_selection_leaves_current_configuration_intact() {
        let selected = EffectiveConfig {
            mode: SessionMode::Build,
            provider: Some("provider-a".into()),
            model: Some("model-a".into()),
            reasoning: ThinkingEffort::High,
        };
        let mut state = SessionConfiguration {
            settings: crate::session::SessionConfig::with_id(".", "configuration"),
            selected: selected.clone(),
            providers: vec![ProviderChoice {
                id: "provider-a".into(),
                name: "Provider".into(),
                default_model: "model-a".into(),
                models: vec![ModelChoice {
                    id: "model-a".into(),
                    name: "Model".into(),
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
                provider: "provider-a".into(),
                model: "model-a".into(),
                reasoning: saved.map(str::to_owned),
            });
            state.restore_projection(&projection).unwrap();
            assert_eq!(state.effective().reasoning, ThinkingEffort::High);
        }
    }
}
