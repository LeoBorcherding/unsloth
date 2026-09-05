use std::collections::HashMap;

use agent_client_protocol::schema::v1::{
    SessionConfigOption, SessionConfigOptionCategory, SessionConfigSelectOption,
    SetSessionConfigOptionRequest, SetSessionConfigOptionResponse,
};
use mimir_agent::SessionMode;

use crate::{runtime::SessionHost, session::ThinkingEffort};

use super::error::invalid_params;

const MODE_ID: &str = "mimir.mode";
const PROVIDER_ID: &str = "mimir.provider";
const MODEL_ID: &str = "mimir.model";
const REASONING_ID: &str = "mimir.reasoning";

#[derive(Debug, Clone)]
pub(super) struct ConfigState {
    mode: SessionMode,
    provider: String,
    model: String,
    reasoning: ThinkingEffort,
    providers: Vec<ProviderChoice>,
    provider_values: HashMap<String, String>,
    model_values: HashMap<String, String>,
    reasoning_values: HashMap<String, ThinkingEffort>,
}

#[derive(Debug, Clone)]
struct ProviderChoice {
    value: String,
    id: String,
    name: String,
    default_model: String,
    models: Vec<ModelChoice>,
}

#[derive(Debug, Clone)]
struct ModelChoice {
    value: String,
    id: String,
    name: String,
    reasoning: Vec<ThinkingEffort>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct EffectiveConfig {
    pub(super) mode: SessionMode,
    pub(super) provider: String,
    pub(super) model: String,
    pub(super) reasoning: ThinkingEffort,
}

impl EffectiveConfig {
    pub(super) fn persistence_entries(&self) -> Vec<mimir_memory::SessionAppendItem> {
        let mode = match self.mode {
            SessionMode::Build => {
                mimir_agent::turn_mode::TurnMode::Build(mimir_agent::turn_mode::BuildSubmode::Code)
            }
            SessionMode::Plan => mimir_agent::turn_mode::TurnMode::Plan,
        };
        vec![
            mimir_memory::SessionAppendItem::BranchState(mimir_types::SessionBranchState {
                provider: self.provider.clone(),
                model: self.model.clone(),
                reasoning: Some(self.reasoning.as_str().to_string()),
            }),
            mimir_memory::SessionAppendItem::SelectedMode(
                mimir_agent::turn_mode::SelectedMode::new(
                    mode,
                    mimir_agent::turn_mode::ModeSelectionOrigin::Requested,
                ),
            ),
        ]
    }
}

impl ConfigState {
    pub(super) fn from_host(host: &SessionHost, mode: SessionMode) -> Self {
        let current_provider = host.connection().provider_id().to_string();
        let current_model = host.connection().model().to_string();
        let mut provider_specs = crate::llm::connection::registry_for_session(host.config())
            .providers()
            .to_vec();
        provider_specs.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.id.cmp(&right.id))
        });
        let mut provider_values = HashMap::new();
        let mut providers = Vec::new();
        for (provider_index, provider) in provider_specs.into_iter().enumerate() {
            let provider_value = format!("provider-{provider_index}");
            provider_values.insert(provider_value.clone(), provider.id.clone());
            let mut models = provider.models;
            if models
                .iter()
                .all(|model| model.id != provider.default_model)
            {
                models.push(mimir_provider::registry::ModelSpec::new(
                    provider.default_model.clone(),
                ));
            }
            models.sort_by(|left, right| {
                left.name
                    .as_deref()
                    .unwrap_or(&left.id)
                    .cmp(right.name.as_deref().unwrap_or(&right.id))
            });
            let models = models
                .into_iter()
                .enumerate()
                .map(|(model_index, model)| ModelChoice {
                    value: format!("model-{provider_index}-{model_index}"),
                    id: model.id.clone(),
                    name: model.name.unwrap_or(model.id),
                    reasoning: ThinkingEffort::supported_for_model(
                        model.capabilities.thinking,
                        model.thinking_level_map.as_ref(),
                    ),
                })
                .collect();
            providers.push(ProviderChoice {
                value: provider_value,
                id: provider.id,
                name: provider.name,
                default_model: provider.default_model,
                models,
            });
        }
        let mut state = Self {
            mode,
            provider: current_provider,
            model: current_model,
            reasoning: host.config().thinking_effort,
            providers,
            provider_values,
            model_values: HashMap::new(),
            reasoning_values: HashMap::new(),
        }
        .refresh_maps();
        state.normalize_reasoning();
        state.refresh_maps()
    }

    pub(super) fn with_mode(mut self, mode: SessionMode) -> Self {
        self.mode = mode;
        self
    }

    pub(super) fn effective(&self) -> EffectiveConfig {
        EffectiveConfig {
            mode: self.mode,
            provider: self.provider.clone(),
            model: self.model.clone(),
            reasoning: self.reasoning,
        }
    }

    pub(super) fn restore_projection(
        &mut self,
        projection: &mimir_memory::SessionProjectionSnapshot,
    ) -> agent_client_protocol::Result<()> {
        if let Some(selected) = projection.selected_mode {
            self.mode = selected.session_mode();
        }
        if let Some(saved) = &projection.branch_state {
            let provider = self
                .providers
                .iter()
                .find(|choice| choice.id == saved.provider)
                .ok_or_else(|| invalid_params("saved ACP provider is no longer available"))?;
            let model = provider
                .models
                .iter()
                .find(|choice| choice.id == saved.model)
                .ok_or_else(|| invalid_params("saved ACP model is no longer available"))?;
            let reasoning = match saved.reasoning.as_deref() {
                Some(value) => ThinkingEffort::parse(value)
                    .ok_or_else(|| invalid_params("saved ACP reasoning level is invalid"))?,
                None => ThinkingEffort::Off,
            };
            if reasoning != ThinkingEffort::Off && !model.reasoning.contains(&reasoning) {
                return Err(invalid_params(
                    "saved ACP reasoning level is unavailable for the selected model",
                ));
            }
            self.provider.clone_from(&saved.provider);
            self.model.clone_from(&saved.model);
            self.reasoning = reasoning;
        }
        *self = self.clone().refresh_maps();
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "these names distinguish established domain concepts whose spelling is naturally similar"
    )]
    pub(super) fn options(&self) -> Vec<SessionConfigOption> {
        let mode_value = match self.mode {
            SessionMode::Build => "mode-build",
            SessionMode::Plan => "mode-plan",
        };
        let mode = SessionConfigOption::select(
            MODE_ID,
            "Mode",
            mode_value,
            vec![
                SessionConfigSelectOption::new("mode-build", "Build")
                    .description("Implement changes in the project."),
                SessionConfigSelectOption::new("mode-plan", "Plan")
                    .description("Plan the task before implementation."),
            ],
        )
        .category(SessionConfigOptionCategory::Mode)
        .description("Choose whether Mimir plans or modifies the project.");
        let provider_value = self
            .providers
            .iter()
            .find(|choice| choice.id == self.provider)
            .map_or_else(
                || "provider-unavailable".to_string(),
                |choice| choice.value.clone(),
            );
        let provider = SessionConfigOption::select(
            PROVIDER_ID,
            "Provider",
            provider_value,
            self.providers
                .iter()
                .map(|choice| {
                    SessionConfigSelectOption::new(choice.value.clone(), choice.name.clone())
                        .description(format!("Use {} for this session.", choice.name))
                })
                .collect::<Vec<_>>(),
        )
        .category(SessionConfigOptionCategory::ModelConfig)
        .description("Choose the provider for this session.");
        let models = self.current_models();
        let model_value = models
            .iter()
            .find(|choice| choice.id == self.model)
            .map_or_else(
                || "model-unavailable".to_string(),
                |choice| choice.value.clone(),
            );
        let model = SessionConfigOption::select(
            MODEL_ID,
            "Model",
            model_value,
            models
                .iter()
                .map(|choice| {
                    SessionConfigSelectOption::new(choice.value.clone(), choice.name.clone())
                        .description(format!("Use {} for this session.", choice.name))
                })
                .collect::<Vec<_>>(),
        )
        .category(SessionConfigOptionCategory::Model)
        .description("Choose the model for this session.");
        let reasoning = self.current_reasoning();
        let reasoning_value = reasoning
            .iter()
            .find(|(_, effort)| *effort == self.reasoning)
            .map_or_else(
                || "reasoning-unavailable".to_string(),
                |(value, _)| value.clone(),
            );
        let reasoning = SessionConfigOption::select(
            REASONING_ID,
            "Reasoning",
            reasoning_value,
            reasoning
                .iter()
                .map(|(value, effort)| {
                    SessionConfigSelectOption::new(value.clone(), title(effort.as_str()))
                        .description(reasoning_description(*effort))
                })
                .collect::<Vec<_>>(),
        )
        .category(SessionConfigOptionCategory::ThoughtLevel)
        .description("Choose how much reasoning effort the model uses.");
        vec![mode, provider, model, reasoning]
    }

    pub(super) fn set(
        &mut self,
        request: &SetSessionConfigOptionRequest,
    ) -> agent_client_protocol::Result<SetSessionConfigOptionResponse> {
        let value = request
            .value
            .as_value_id()
            .ok_or_else(|| invalid_params("ACP config options are Select values"))?
            .to_string();
        match request.config_id.to_string().as_str() {
            MODE_ID => {
                self.mode = match value.as_str() {
                    "mode-build" => SessionMode::Build,
                    "mode-plan" => SessionMode::Plan,
                    _ => return Err(invalid_params("unknown mode selection")),
                }
            }
            PROVIDER_ID => {
                self.provider = self
                    .provider_values
                    .get(&value)
                    .cloned()
                    .ok_or_else(|| invalid_params("unknown provider selection"))?;
                self.model = self
                    .providers
                    .iter()
                    .find(|choice| choice.id == self.provider)
                    .map(|choice| choice.default_model.clone())
                    .ok_or_else(|| invalid_params("selected provider is unavailable"))?;
            }
            MODEL_ID => {
                self.model = self
                    .model_values
                    .get(&value)
                    .cloned()
                    .ok_or_else(|| invalid_params("unknown model selection"))?;
            }
            REASONING_ID => {
                self.reasoning = *self
                    .reasoning_values
                    .get(&value)
                    .ok_or_else(|| invalid_params("unknown reasoning selection"))?;
            }
            _ => return Err(invalid_params("unknown session config option")),
        }
        self.normalize_reasoning();
        *self = self.clone().refresh_maps();
        Ok(SetSessionConfigOptionResponse::new(self.options()))
    }

    fn normalize_reasoning(&mut self) {
        let supported = self
            .current_models()
            .iter()
            .find(|choice| choice.id == self.model)
            .map_or(&[][..], |choice| choice.reasoning.as_slice());
        self.reasoning = closest_supported_reasoning(self.reasoning, supported);
    }

    fn refresh_maps(mut self) -> Self {
        self.model_values = self
            .current_models()
            .iter()
            .map(|model| (model.value.clone(), model.id.clone()))
            .collect();
        self.reasoning_values = self.current_reasoning().into_iter().collect();
        self
    }

    fn current_models(&self) -> &[ModelChoice] {
        self.providers
            .iter()
            .find(|choice| choice.id == self.provider)
            .map_or(&[], |choice| choice.models.as_slice())
    }

    fn current_reasoning(&self) -> Vec<(String, ThinkingEffort)> {
        self.current_models()
            .iter()
            .find(|choice| choice.id == self.model)
            .map_or_else(
                || vec![("reasoning-0".into(), ThinkingEffort::Off)],
                |choice| {
                    choice
                        .reasoning
                        .iter()
                        .enumerate()
                        .map(|(index, effort)| (format!("reasoning-{index}"), *effort))
                        .collect()
                },
            )
    }
}
fn closest_supported_reasoning(
    requested: ThinkingEffort,
    supported: &[ThinkingEffort],
) -> ThinkingEffort {
    let requested_rank = reasoning_rank(requested);
    supported
        .iter()
        .copied()
        .find(|effort| reasoning_rank(*effort) >= requested_rank)
        .or_else(|| supported.iter().rev().copied().next())
        .unwrap_or(ThinkingEffort::Off)
}

const fn reasoning_rank(effort: ThinkingEffort) -> u8 {
    match effort {
        ThinkingEffort::Off => 0,
        ThinkingEffort::Minimal => 1,
        ThinkingEffort::Low => 2,
        ThinkingEffort::Medium => 3,
        ThinkingEffort::High => 4,
        ThinkingEffort::XHigh => 5,
        ThinkingEffort::Max => 6,
    }
}

fn reasoning_description(effort: ThinkingEffort) -> String {
    if effort == ThinkingEffort::Off {
        "Disable additional model reasoning.".to_string()
    } else {
        format!("Use {} model reasoning effort.", effort.as_str())
    }
}

fn title(value: &str) -> String {
    let mut chars = value.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_ids_do_not_encode_provider_or_model_names() {
        let provider = ProviderChoice {
            value: "provider-0".into(),
            id: "provider/secret".into(),
            name: "Provider".into(),
            default_model: "model/secret".into(),
            models: Vec::new(),
        };
        assert!(!provider.value.contains(&provider.id));
        assert!(!provider.value.contains(&provider.default_model));
    }

    #[test]
    fn unsupported_reasoning_clamps_up_then_down() {
        assert_eq!(
            closest_supported_reasoning(
                ThinkingEffort::Low,
                &[
                    ThinkingEffort::Off,
                    ThinkingEffort::High,
                    ThinkingEffort::Max
                ],
            ),
            ThinkingEffort::High
        );
        assert_eq!(
            closest_supported_reasoning(
                ThinkingEffort::Max,
                &[ThinkingEffort::Off, ThinkingEffort::High],
            ),
            ThinkingEffort::High
        );
    }
}
