use std::{collections::HashMap, path::Path};

use cersei_tools::web_search::WebSearchProvider;
use serde_json::{Map, Value};

use crate::{
    session::{ClassifierSettings, ThinkingEffort},
    trust::DefaultProjectTrust,
};

use super::{MimirSettings, json_io::read_optional_json};

pub(super) fn apply_settings_file(
    path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    if let Some(value) = read_optional_json(path, warnings) {
        apply_settings_json(settings, &value, warnings);
    }
}

fn apply_settings_json(settings: &mut MimirSettings, value: &Value, warnings: &mut Vec<String>) {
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
    if let Some(classifier) = value.get("classifier") {
        settings.classifier = parse_classifier_settings(classifier, warnings);
    }
    if let Some(enabled) = value.get("brainstormModeEnabled").and_then(Value::as_bool) {
        settings.brainstorm_mode_enabled = enabled;
    }
    if let Some(theme_name) = value.pointer("/ui/theme").and_then(non_empty_string) {
        settings.theme_name = theme_name;
    }

    if let Some(provider) = value
        .pointer("/runtime/webSearchProvider")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        if let Some(provider) = WebSearchProvider::parse(provider) {
            settings.web_search_provider = provider;
        } else {
            warnings.push(format!(
                "Ignoring runtime.webSearchProvider: unknown provider {provider:?}"
            ));
        }
    }
}

fn non_empty_string(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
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

fn parse_classifier_settings(
    value: &Value,
    warnings: &mut Vec<String>,
) -> Option<ClassifierSettings> {
    let Some(object) = value.as_object() else {
        warnings.push("Ignoring classifier settings: classifier must be an object".to_string());
        return None;
    };
    let provider = object.get("provider").and_then(non_empty_string);
    let Some(model) = object.get("model").and_then(non_empty_string) else {
        warnings.push(
            "Ignoring classifier settings: classifier.model is required when classifier is present"
                .to_string(),
        );
        return None;
    };
    Some(ClassifierSettings { provider, model })
}
