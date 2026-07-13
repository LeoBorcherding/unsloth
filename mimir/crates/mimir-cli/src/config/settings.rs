use std::{collections::HashMap, path::Path};

use cersei_tools::web_search::WebSearchProvider;
use serde_json::{Map, Value};

use crate::{
    session::{ClassifierSettings, SummaryModelSettings, ThinkingEffort},
    trust::DefaultProjectTrust,
};

use super::{AgentWidgetMode, MimirSettings, json_io::read_optional_json};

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
    if let Some(effort) = value
        .pointer("/model/thinkingEffort")
        .and_then(Value::as_str)
        .map(str::trim)
        .and_then(ThinkingEffort::parse)
    {
        settings.thinking_effort = effort;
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
    apply_role_model_settings(settings, value, warnings);
    if let Some(enabled) = value.get("brainstormModeEnabled").and_then(Value::as_bool) {
        settings.brainstorm_mode_enabled = enabled;
    }
    if let Some(theme_name) = value.pointer("/ui/theme").and_then(non_empty_string) {
        settings.theme_name = theme_name;
    }
    if let Some(widget) = value.pointer("/subagents/widget").and_then(Value::as_str) {
        if let Some(mode) = AgentWidgetMode::parse(widget) {
            settings.subagents.widget_mode = mode;
        } else {
            warnings.push(format!(
                "Ignoring subagents.widget: expected background, all, or off; got {widget:?}"
            ));
        }
    }
    if let Some(max_concurrent) = value
        .pointer("/subagents/maxConcurrent")
        .and_then(Value::as_u64)
    {
        match usize::try_from(max_concurrent)
            .ok()
            .filter(|value| *value > 0)
        {
            Some(value) => settings.subagents.max_concurrent = value,
            None => warnings
                .push("Ignoring subagents.maxConcurrent: expected a positive integer".to_string()),
        }
    }
    if let Some(timeout_seconds) = value
        .pointer("/subagents/defaultTimeoutSeconds")
        .and_then(Value::as_u64)
    {
        if timeout_seconds > 0 {
            settings.subagents.default_timeout_seconds = timeout_seconds;
        } else {
            warnings.push(
                "Ignoring subagents.defaultTimeoutSeconds: expected a positive integer".to_string(),
            );
        }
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

fn apply_role_model_settings(
    settings: &mut MimirSettings,
    value: &Value,
    warnings: &mut Vec<String>,
) {
    if let Some(classifier) = value.get("classifier") {
        if classifier.is_null() {
            settings.classifier = None;
        } else if let Some(classifier) = parse_classifier_settings(classifier, warnings) {
            settings.classifier = Some(classifier);
        }
    }
    if let Some(summary_model) = value.get("summaryModel") {
        if summary_model.is_null() {
            settings.summary_model = None;
        } else if let Some(summary_model) = parse_summary_model_settings(summary_model, warnings) {
            settings.summary_model = Some(summary_model);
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
    let thinking_effort = parse_role_thinking_effort(object, "classifier", warnings);
    Some(ClassifierSettings {
        provider,
        model,
        thinking_effort,
    })
}

fn parse_summary_model_settings(
    value: &Value,
    warnings: &mut Vec<String>,
) -> Option<SummaryModelSettings> {
    let Some(object) = value.as_object() else {
        warnings.push("Ignoring summaryModel settings: summaryModel must be an object".to_string());
        return None;
    };
    let Some(provider) = object.get("provider").and_then(non_empty_string) else {
        warnings
            .push("Ignoring summaryModel settings: summaryModel.provider is required".to_string());
        return None;
    };
    let Some(model) = object.get("model").and_then(non_empty_string) else {
        warnings.push("Ignoring summaryModel settings: summaryModel.model is required".to_string());
        return None;
    };
    let thinking_effort = parse_role_thinking_effort(object, "summaryModel", warnings);
    Some(SummaryModelSettings {
        provider,
        model,
        thinking_effort,
    })
}

fn parse_role_thinking_effort(
    object: &serde_json::Map<String, Value>,
    role: &str,
    warnings: &mut Vec<String>,
) -> Option<ThinkingEffort> {
    let value = object.get("thinkingEffort")?;
    if value.is_null() {
        return None;
    }
    let effort = value.as_str().and_then(ThinkingEffort::parse);
    if effort.is_none() {
        warnings.push(format!(
            "Ignoring {role}.thinkingEffort: expected off, minimal, low, medium, high, xhigh, max, or null"
        ));
    }
    effort
}
