//! ACP presentation of the runtime's stable session settings.

use super::error::invalid_params;
use crate::{
    runtime::config::{SessionConfigChange, SessionConfiguration},
    session::ThinkingEffort,
};
use agent_client_protocol::schema::v1::{
    SessionConfigOption, SessionConfigOptionCategory, SessionConfigSelectOption,
    SetSessionConfigOptionRequest,
};
use mimir_agent::SessionMode;

pub(super) fn options(config: &SessionConfiguration) -> Vec<SessionConfigOption> {
    let selected = &config.selected;
    vec![
        SessionConfigOption::select(
            "mimir.mode",
            "Mode",
            match selected.mode {
                SessionMode::Build => "mode-build",
                SessionMode::Plan => "mode-plan",
            },
            vec![
                SessionConfigSelectOption::new("mode-build", "Build")
                    .description("Implement changes in the project."),
                SessionConfigSelectOption::new("mode-plan", "Plan")
                    .description("Plan the task before implementation."),
            ],
        )
        .category(SessionConfigOptionCategory::Mode)
        .description("Choose whether Mimir plans or modifies the project."),
        SessionConfigOption::select(
            "mimir.provider",
            "Provider",
            selected
                .provider
                .clone()
                .unwrap_or_else(|| "mimir.disconnected".into()),
            selected
                .provider
                .is_none()
                .then(|| SessionConfigSelectOption::new("mimir.disconnected", "Choose a provider"))
                .into_iter()
                .chain(config.providers.iter().map(|provider| {
                    SessionConfigSelectOption::new(provider.id.clone(), provider.name.clone())
                        .description(format!("Use {} for this session.", provider.name))
                }))
                .collect::<Vec<_>>(),
        )
        .category(SessionConfigOptionCategory::ModelConfig)
        .description("Choose the provider for this session."),
        SessionConfigOption::select(
            "model",
            "Model",
            selected
                .model
                .clone()
                .unwrap_or_else(|| "mimir.disconnected".into()),
            selected
                .model
                .is_none()
                .then(|| SessionConfigSelectOption::new("mimir.disconnected", "Choose a model"))
                .into_iter()
                .chain(config.current_models().iter().map(|model| {
                    SessionConfigSelectOption::new(model.id.clone(), model.name.clone())
                        .description(format!("Use {} for this session.", model.name))
                }))
                .collect::<Vec<_>>(),
        )
        .category(SessionConfigOptionCategory::Model)
        .description("Choose the model for this session."),
        SessionConfigOption::select(
            "mimir.reasoning",
            "Reasoning",
            if selected.model.is_some() {
                selected.reasoning.as_str()
            } else {
                ThinkingEffort::Off.as_str()
            },
            config
                .current_reasoning()
                .iter()
                .map(|effort| {
                    SessionConfigSelectOption::new(effort.as_str(), title(effort.as_str()))
                        .description(if *effort == ThinkingEffort::Off {
                            "Disable additional model reasoning.".to_string()
                        } else {
                            format!("Use {} model reasoning effort.", effort.as_str())
                        })
                })
                .collect::<Vec<_>>(),
        )
        .category(SessionConfigOptionCategory::ThoughtLevel)
        .description("Choose how much reasoning effort the model uses."),
    ]
}

pub(super) fn change(
    request: &SetSessionConfigOptionRequest,
) -> agent_client_protocol::Result<SessionConfigChange> {
    let value = request
        .value
        .as_value_id()
        .ok_or_else(|| invalid_params("ACP config options are Select values"))?
        .to_string();
    let mut change = SessionConfigChange::default();
    match request.config_id.to_string().as_str() {
        "mimir.provider" => change.provider = Some(value),
        "model" => change.model = Some(value),
        "mimir.mode" => {
            change.mode = Some(match value.as_str() {
                "mode-build" => SessionMode::Build,
                "mode-plan" => SessionMode::Plan,
                _ => return Err(invalid_params("unknown mode selection")),
            });
        }
        "mimir.reasoning" => {
            change.reasoning = Some(
                ThinkingEffort::parse(&value)
                    .ok_or_else(|| invalid_params("unknown reasoning selection"))?,
            );
        }
        _ => return Err(invalid_params("unknown session config option")),
    }
    Ok(change)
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
    use crate::runtime::config::{EffectiveConfig, ModelChoice, ProviderChoice};

    #[tokio::test]
    async fn disconnected_options_are_selectable_without_changing_saved_preferences() {
        let temp = tempfile::tempdir().unwrap();
        for effort in [
            ThinkingEffort::Off,
            ThinkingEffort::High,
            ThinkingEffort::Max,
        ] {
            let mut settings = crate::session::SessionConfig::with_id(temp.path(), "disconnected");
            settings.thinking_effort = effort;
            let host = crate::runtime::SessionHost::for_test(settings);
            let config = SessionConfiguration::from_host(&host, SessionMode::Plan);
            let before = config.effective();
            let options = serde_json::to_value(options(&config)).unwrap();
            for option in options.as_array().unwrap() {
                assert!(
                    option["options"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|choice| choice["value"] == option["currentValue"]),
                    "unselectable option: {option}"
                );
            }
            assert_eq!(options[3]["currentValue"], "off");
            assert_eq!(config.effective(), before);
            assert_eq!(config.settings.thinking_effort, effort);
            assert_eq!(config.selected.reasoning, effort);
            assert_eq!(config.selected.provider, None);
            assert_eq!(config.selected.model, None);
        }
    }

    #[test]
    fn model_option_uses_the_portable_id_without_a_legacy_alias() {
        let config = SessionConfiguration {
            settings: crate::session::SessionConfig::default(),
            selected: EffectiveConfig {
                mode: SessionMode::Build,
                provider: Some("fixture".into()),
                model: Some("model-a".into()),
                reasoning: ThinkingEffort::Off,
            },
            providers: vec![ProviderChoice {
                id: "fixture".into(),
                name: "Fixture".into(),
                default_model: "model-a".into(),
                models: vec![ModelChoice {
                    id: "model-a".into(),
                    name: "Model A".into(),
                    reasoning: vec![ThinkingEffort::Off],
                }],
            }],
        };
        let options = serde_json::to_value(options(&config)).unwrap();
        let ids = options
            .as_array()
            .unwrap()
            .iter()
            .map(|option| option["id"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            ["mimir.mode", "mimir.provider", "model", "mimir.reasoning"]
        );
        assert_eq!(options[2]["currentValue"], "model-a");
        assert_eq!(options[2]["category"], "model");
    }

    #[test]
    fn model_selection_accepts_only_the_new_id() {
        let request = |id: &str| {
            serde_json::from_value::<SetSessionConfigOptionRequest>(
                serde_json::json!({"sessionId": "session", "configId": id, "value": "model-b"}),
            )
            .unwrap()
        };
        assert_eq!(
            change(&request("model")).unwrap().model.as_deref(),
            Some("model-b")
        );
        assert!(change(&request("mimir.model")).is_err());
    }
}
