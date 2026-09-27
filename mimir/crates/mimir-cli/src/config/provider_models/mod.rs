use std::path::Path;

use mimir_provider::{
    ProviderCacheHintPolicy,
    registry::{ApiFormat, AuthRequirement, CredentialKind, ProviderRegistry, ProviderSpec},
};
use serde_json::{Map, Value};

use super::{MimirSettings, json_io::read_optional_json, models_dev::ModelsDevCatalog};
pub(super) use metadata::MetadataCatalog;
use provider::parse_provider_spec;

#[cfg(test)]
pub(super) use metadata::CanonicalModels;

mod metadata;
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
    catalog: Option<&ModelsDevCatalog>,
) {
    let Some(value) = read_optional_json(path, warnings) else {
        return;
    };
    let Some(providers) = value.pointer("/providers").and_then(Value::as_object) else {
        warnings.push(format!("{} is missing a providers object", path.display()));
        return;
    };
    let metadata =
        catalog.map(|catalog| MetadataCatalog::new(catalog.providers(), catalog.models()));
    apply_provider_entries(
        providers,
        CatalogSource::LocalModelsJson,
        &path.display().to_string(),
        settings,
        warnings,
        metadata.as_ref(),
    );
}

pub(super) fn apply_models_dev_providers(
    providers: &Map<String, Value>,
    models: &Map<String, Value>,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let metadata = MetadataCatalog::new(providers, models);
    apply_provider_entries(
        providers,
        CatalogSource::ModelsDev,
        label,
        settings,
        warnings,
        Some(&metadata),
    );
}

#[cfg(test)]
pub(super) fn apply_models_dev_provider_fixture(
    value: &Value,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
) {
    let providers = value
        .as_object()
        .expect("models.dev provider fixture must be an object");
    apply_models_dev_providers(providers, &Map::new(), label, settings, warnings);
}

fn apply_provider_entries(
    providers: &Map<String, Value>,
    source: CatalogSource,
    label: &str,
    settings: &mut MimirSettings,
    warnings: &mut Vec<String>,
    catalog: Option<&MetadataCatalog<'_>>,
) {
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
        match parse_provider_spec(provider_id, provider, source, base.as_ref(), catalog) {
            Ok(provider) => {
                settings
                    .custom_providers
                    .insert(provider_id.clone(), provider);
            }
            Err(error)
                if source == CatalogSource::ModelsDev
                    && (error == "api URL is required"
                        || error.starts_with("unsupported models.dev")) => {}
            // Local additions to a provider the catalog has not supplied yet.
            Err(error)
                if source == CatalogSource::LocalModelsJson && error == "baseUrl is required" =>
            {
                tracing::debug!(
                    provider = %provider_id,
                    "{label} provider skipped until the catalog supplies its baseUrl"
                );
            }
            Err(error) => warnings.push(format!("{label} provider '{provider_id}': {error}")),
        }
    }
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
