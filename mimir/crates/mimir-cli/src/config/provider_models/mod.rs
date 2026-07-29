use std::path::Path;

use cersei_provider::{
    ProviderCacheHintPolicy,
    registry::{
        ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderRegistry, ProviderSpec,
    },
};
use serde_json::{Map, Value};

use super::{MimirSettings, json_io::read_optional_json};
use provider::parse_provider_spec;

mod model;
mod provider;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CatalogSource {
    LocalModelsJson,
    ModelsDev,
}

pub(super) fn apply_models_file(
    path: &Path,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let Some(value) = read_optional_json(path, warnings) else {
        return;
    };
    apply_catalog_value(
        &value,
        CatalogSource::LocalModelsJson,
        &path.display().to_string(),
        settings,
        warnings,
    );
}

pub(super) fn apply_models_dev_value(
    value: &Value,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    apply_catalog_value(value, CatalogSource::ModelsDev, label, settings, warnings);
}

fn apply_catalog_value(
    value: &Value,
    source: CatalogSource,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let Some(providers) = providers_object(value, source) else {
        warnings.push(format!("{label} is missing a providers object"));
        return;
    };
    let builtin = ProviderRegistry::builtin();

    for (provider_id, provider) in providers {
        let builtin_id = if source == CatalogSource::ModelsDev && provider_id == "togetherai" {
            "together"
        } else {
            provider_id
        };
        let base = settings
            .custom_providers
            .get(provider_id)
            .cloned()
            .or_else(|| builtin.provider(builtin_id).cloned());
        let catalog_fallbacks = catalog_model_fallbacks(provider_id, provider, source, settings);
        match parse_provider_spec(
            provider_id,
            provider,
            source,
            base.as_ref(),
            &catalog_fallbacks,
        ) {
            Ok(provider) => {
                settings
                    .custom_providers
                    .insert(provider_id.clone(), provider);
            }
            Err(error)
                if source == CatalogSource::ModelsDev
                    && (error == "api URL is required"
                        || error.starts_with("unsupported models.dev")) => {}
            Err(error) => warnings.push(format!("{label} provider '{provider_id}': {error}")),
        }
    }
}

fn providers_object(value: &Value, source: CatalogSource) -> Option<&Map<String, Value>> {
    match source {
        CatalogSource::LocalModelsJson => value.pointer("/providers").and_then(Value::as_object),
        CatalogSource::ModelsDev => value.as_object(),
    }
}

fn catalog_model_fallbacks(
    provider_id: &str,
    provider: &Value,
    source: CatalogSource,
    settings: &MimirSettings,
) -> Vec<ModelSpec> {
    if source != CatalogSource::LocalModelsJson {
        return Vec::new();
    }
    let Some(provider) = provider.as_object() else {
        return Vec::new();
    };
    let Some(models) = provider.get("models").and_then(Value::as_object) else {
        return Vec::new();
    };
    let local_name = provider.get("name").and_then(Value::as_str);
    let local_base_url = provider.get("baseUrl").and_then(Value::as_str);
    models
        .keys()
        .filter_map(|model_id| {
            catalog_model_fallback(
                provider_id,
                local_name,
                local_base_url,
                model_id.trim(),
                settings,
            )
        })
        .collect()
}

fn catalog_model_fallback(
    provider_id: &str,
    local_name: Option<&str>,
    local_base_url: Option<&str>,
    model_id: &str,
    settings: &MimirSettings,
) -> Option<ModelSpec> {
    if model_id.is_empty() {
        return None;
    }
    settings
        .custom_providers
        .values()
        .filter(|provider| !provider.id.starts_with("custom-"))
        .find(|provider| {
            catalog_provider_matches(provider_id, local_name, local_base_url, provider)
                && provider.model(model_id).is_some()
        })
        .and_then(|provider| provider.model(model_id))
        .map(portable_model_metadata)
}

fn catalog_provider_matches(
    provider_id: &str,
    local_name: Option<&str>,
    local_base_url: Option<&str>,
    provider: &ProviderSpec,
) -> bool {
    let provider_id = provider_id
        .strip_prefix("custom-")
        .unwrap_or(provider_id)
        .trim();
    provider.id.eq_ignore_ascii_case(provider_id)
        || local_name.is_some_and(|name| {
            let name = name.trim();
            provider.id.eq_ignore_ascii_case(name) || provider.name.eq_ignore_ascii_case(name)
        })
        || local_base_url.is_some_and(|base_url| same_base_url(base_url, &provider.base_url))
}

fn same_base_url(left: &str, right: &str) -> bool {
    left.trim()
        .trim_end_matches('/')
        .eq_ignore_ascii_case(right.trim().trim_end_matches('/'))
}

fn portable_model_metadata(model: &ModelSpec) -> ModelSpec {
    let mut metadata = ModelSpec::new(&model.id);
    metadata.context_window = model.context_window;
    metadata.max_output_tokens = model.max_output_tokens;
    // Transport capabilities belong to the target provider, not the portable model identity.
    metadata.capabilities.tool_use = model.capabilities.tool_use;
    metadata.capabilities.vision = model.capabilities.vision;
    metadata.capabilities.thinking = model.capabilities.thinking;
    metadata
        .thinking_level_map
        .clone_from(&model.thinking_level_map);
    metadata.thinking_toggle = model.thinking_toggle;
    metadata
}

pub(super) fn empty_provider(provider_id: &str) -> ProviderSpec {
    ProviderSpec {
        id: provider_id.to_string(),
        name: provider_id.to_string(),
        base_url: String::new(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: String::new(),
        models: Vec::new(),
    }
}
