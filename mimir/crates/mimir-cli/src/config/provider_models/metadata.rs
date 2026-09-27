//! One metadata boundary for configured and discovered model identities.
//! Catalog identity never rewrites the upstream model ID or selects a transport.
use std::collections::HashMap;

use mimir_provider::registry::{ModelSpec, ProviderSpec};
use serde_json::{Map, Value};

use super::{
    CatalogSource, empty_provider,
    model::{ModelParseContext, api_format_from_models_dev_npm, parse_model_spec},
};

/// Local overlays may retain an inherited row only while its request owner is
/// unchanged. Catalog selection replaces metadata, not the alias's wire request.
pub(super) fn local_model_base(
    provider: &ProviderSpec,
    previous: Option<(&ProviderSpec, &ModelSpec)>,
    id: &str,
    patch: &Value,
    catalog: Option<&MetadataCatalog<'_>>,
) -> Result<Option<ModelSpec>, String> {
    let previous_model = previous.map(|(_, model)| model);
    let old_wire_id = previous_model
        .and_then(|model| model.api_model_id.as_deref())
        .unwrap_or(id);
    let wire_id = super::model::optional_string(patch.get("apiModel"));
    let same_identity = wire_id.as_deref().unwrap_or(old_wire_id) == old_wire_id;
    let request = previous_model.filter(|_| same_identity);
    let api = super::model::parse_model_api(patch.get("api"), CatalogSource::LocalModelsJson)?
        .or(request.and_then(|model| model.api_format))
        .unwrap_or(provider.api_format);
    let same_endpoint = previous.is_some_and(|(origin, model)| {
        normalized_url(&provider.base_url)
            .is_some_and(|url| Some(url) == normalized_url(&origin.base_url))
            && api == model.api_format.unwrap_or(origin.api_format)
    });
    if same_identity && same_endpoint && patch.get("catalogModel").is_none() {
        return Ok(previous_model.cloned());
    }
    let mut resolved = match catalog {
        Some(catalog) => catalog.resolve(provider, id, patch, true, request)?,
        None if patch.get("catalogModel").is_some() => {
            return Err("catalogModel requires an available models.dev catalog".into());
        }
        None => None,
    };
    if let Some(request) = request {
        let spec = resolved.get_or_insert_with(|| ModelSpec::new(id));
        spec.api_model_id.clone_from(&request.api_model_id);
        spec.api_format = request.api_format;
        if same_endpoint {
            spec.headers.clone_from(&request.headers);
            spec.body_params.clone_from(&request.body_params);
        }
    }
    Ok(resolved)
}

type UniqueRows<'a> = HashMap<String, Option<&'a Value>>;

/// An immutable per-load index; ambiguity is represented explicitly, not resolved
/// by catalog iteration order. No second persistent model store is introduced.
pub(in crate::config) struct CanonicalModels<'a> {
    rows: &'a Map<String, Value>,
    qualified: UniqueRows<'a>,
    leaves: UniqueRows<'a>,
    versions: UniqueRows<'a>,
}

impl<'a> CanonicalModels<'a> {
    pub(in crate::config) fn new(rows: &'a Map<String, Value>) -> Self {
        let mut qualified = HashMap::new();
        let mut leaves = HashMap::new();
        let mut versions = HashMap::new();
        for (id, value) in rows {
            insert_unique(&mut qualified, id.to_ascii_lowercase(), value);
            let leaf = id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase();
            insert_unique(&mut versions, normalized_version(&leaf), value);
            insert_unique(&mut leaves, leaf, value);
        }
        Self {
            rows,
            qualified,
            leaves,
            versions,
        }
    }

    fn row(&self, id: &str) -> Option<&'a Value> {
        let id = id.trim();
        if let Some(row) = self.rows.get(id) {
            return Some(row);
        }
        let folded = id.to_ascii_lowercase();
        let mut suffix = folded.as_str();
        loop {
            if let Some(row) = self.qualified.get(suffix) {
                return *row;
            }
            let Some((_, rest)) = suffix.split_once('/') else {
                break;
            };
            suffix = rest;
        }
        if let Some(row) = self.leaves.get(suffix) {
            return *row;
        }
        self.versions
            .get(&normalized_version(suffix))
            .copied()
            .flatten()
    }

    pub(in crate::config) fn model(&self, id: &str) -> Option<ModelSpec> {
        portable_model(id, self.row(id)?)
    }
}

fn insert_unique<'a>(rows: &mut UniqueRows<'a>, key: String, value: &'a Value) {
    rows.entry(key)
        .and_modify(|row| *row = None)
        .or_insert(Some(value));
}

fn normalized_version(name: &str) -> String {
    name.split('-')
        .map(|part| {
            part.strip_prefix('v')
                .filter(|tail| tail.starts_with(|c: char| c.is_ascii_digit()))
                .unwrap_or(part)
        })
        .collect::<Vec<_>>()
        .join("-")
}

pub(in crate::config) struct MetadataCatalog<'a> {
    canonical: CanonicalModels<'a>,
    providers: &'a Map<String, Value>,
}

impl<'a> MetadataCatalog<'a> {
    pub(in crate::config) fn new(
        providers: &'a Map<String, Value>,
        models: &'a Map<String, Value>,
    ) -> Self {
        Self {
            canonical: CanonicalModels::new(models),
            providers,
        }
    }

    pub(in crate::config) fn contains_provider(&self, id: &str) -> bool {
        self.providers.contains_key(id)
    }

    pub(in crate::config) fn resolve(
        &self,
        provider: &ProviderSpec,
        id: &str,
        patch: &Value,
        include_endpoint: bool,
        request: Option<&ModelSpec>,
    ) -> Result<Option<ModelSpec>, String> {
        let wire_id = patch
            .get("apiModel")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .or_else(|| request.and_then(|model| model.api_model_id.as_deref()))
            .unwrap_or(id);
        let mut spec = if let Some(reference) = patch.get("catalogModel") {
            let reference = reference
                .as_str()
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| "catalogModel must be a non-empty canonical model ID".to_string())?;
            let row = self.canonical.rows.get(reference).ok_or_else(|| {
                format!("catalogModel '{reference}' is not in the canonical catalog")
            })?;
            Some(portable_model(id, row).ok_or_else(|| {
                format!("catalogModel '{reference}' is not a text/tool model with valid metadata")
            })?)
        } else {
            self.canonical.model(wire_id)
        };
        let api_format = if include_endpoint {
            super::model::parse_model_api(patch.get("api"), CatalogSource::LocalModelsJson)?
                .or(request.and_then(|model| model.api_format))
                .unwrap_or(provider.api_format)
        } else {
            provider.api_format
        };
        if include_endpoint && let Some(row) = self.endpoint_row(provider, wire_id, api_format) {
            let base = spec.get_or_insert_with(|| {
                let mut model = ModelSpec::new(id);
                model.capabilities.tool_use = false;
                model
            });
            // Parse controls in the selected model's dialect, not the provider default.
            base.api_format = Some(api_format);
            spec = Some(parse_model_spec(
                id,
                &metadata_fields(row, true),
                ModelParseContext {
                    source: CatalogSource::ModelsDev,
                    provider,
                    preserve_native_transport: true,
                },
                spec.as_ref(),
            )?);
        }
        if let Some(spec) = &mut spec {
            spec.id = id.to_string();
        }
        Ok(spec)
    }

    fn endpoint_row(
        &self,
        provider: &ProviderSpec,
        wire_id: &str,
        api_format: mimir_provider::registry::ApiFormat,
    ) -> Option<&'a Value> {
        let target = normalized_url(&provider.base_url)?;
        let mut found = None;
        for source in self.providers.values() {
            if source
                .get("api")
                .and_then(Value::as_str)
                .and_then(normalized_url)
                .as_ref()
                != Some(&target)
                || source
                    .get("npm")
                    .and_then(Value::as_str)
                    .and_then(api_format_from_models_dev_npm)
                    != Some(api_format)
            {
                continue;
            }
            let Some(row) = source.get("models").and_then(|models| models.get(wire_id)) else {
                continue;
            };
            if found.is_some_and(|previous| previous != row) {
                return None;
            }
            found = Some(row);
        }
        found
    }
}

fn normalized_url(value: &str) -> Option<String> {
    let mut url = url::Url::parse(value.trim()).ok()?;
    // Queries can select distinct deployments; don't erase them or credentials
    // when establishing equivalence for copying endpoint-specific controls.
    let path = url.path().trim_end_matches('/').to_string();
    url.set_path(&path);
    Some(url.to_string())
}

fn portable_model(id: &str, row: &Value) -> Option<ModelSpec> {
    let outputs_text = row
        .pointer("/modalities/output")
        .and_then(Value::as_array)
        .is_some_and(|values| values.iter().any(|value| value.as_str() == Some("text")));
    if !outputs_text || row.get("tool_call").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    parse_model_spec(
        id,
        &metadata_fields(row, false),
        ModelParseContext {
            source: CatalogSource::ModelsDev,
            provider: &empty_provider("metadata"),
            preserve_native_transport: true,
        },
        None,
    )
    .ok()
}

fn metadata_fields(row: &Value, endpoint: bool) -> Value {
    let mut fields = Map::new();
    for key in ["name", "limit", "modalities", "reasoning", "tool_call"] {
        if let Some(value) = row.get(key) {
            fields.insert(key.to_string(), value.clone());
        }
    }
    if endpoint && let Some(value) = row.get("reasoning_options") {
        fields.insert("reasoning_options".to_string(), value.clone());
    }
    Value::Object(fields)
}
