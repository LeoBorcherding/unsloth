use mimir_provider::registry::{ModelSpec, ProviderRegistry, ThinkingLevelValue};
use serde_json::{Map, Value, json};

use super::{ConfigStore, DocumentSnapshot, json_io::object_field, provider_models};

pub(crate) struct NativeModelSettings {
    pub(crate) provider_id: String,
    pub(crate) model_id: String,
    pub(crate) name: Option<String>,
    pub(crate) effective: Value,
    pub(crate) overrides: Value,
}

impl ConfigStore {
    pub(crate) fn native_model_settings(&self) -> Result<Vec<NativeModelSettings>, String> {
        let document =
            DocumentSnapshot::read(&self.models_path()).map_err(|error| error.to_string())?;
        let (settings, _) = self.load_global_settings();
        let registry = ProviderRegistry::with_configured(settings.custom_providers.into_values());
        let mut rows = Vec::new();
        for provider in registry.providers() {
            for model in provider.models.iter() {
                let overrides = document
                    .value()
                    .get("providers")
                    .and_then(|providers| providers.get(&provider.id))
                    .and_then(|provider| provider.get("models"))
                    .and_then(Value::as_object)
                    .and_then(|models| {
                        models
                            .iter()
                            .rev()
                            .find(|(key, _)| key.trim() == model.id)
                            .map(|(_, value)| value)
                    })
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                rows.push(NativeModelSettings {
                    provider_id: provider.id.clone(),
                    model_id: model.id.clone(),
                    name: model.name.clone(),
                    effective: effective_settings(model),
                    overrides,
                });
            }
        }
        rows.sort_by(|left, right| {
            (&left.provider_id, &left.model_id).cmp(&(&right.provider_id, &right.model_id))
        });
        Ok(rows)
    }

    pub(crate) fn save_native_model_settings(
        &self,
        provider_id: &str,
        model_id: &str,
        patch: &Value,
        remove: &[String],
    ) -> Result<NativeModelSettings, String> {
        if !patch.is_object() {
            return Err("model patch must be a JSON object".into());
        }
        let (settings, _) = self.load_global_settings();
        let registry = ProviderRegistry::with_configured(settings.custom_providers.into_values());
        let provider = registry
            .provider(provider_id)
            .ok_or("native provider is unavailable")?;
        let model = provider
            .model(model_id)
            .ok_or("native model is unavailable")?;
        let catalog = super::models_dev::load_models_dev_catalog(self, &mut Vec::new());
        let metadata = catalog.as_ref().map(|catalog| {
            provider_models::MetadataCatalog::new(catalog.providers(), catalog.models())
        });
        DocumentSnapshot::modify(&self.models_path(), |root| {
            let providers = object_field(root, "providers");
            let provider_patch = object_field(providers, provider_id);
            let models = object_field(provider_patch, "models");
            let key = models
                .keys()
                .rev()
                .find(|key| key.trim() == model_id)
                .cloned()
                .unwrap_or_else(|| model_id.to_string());
            let local = models.entry(key).or_insert_with(|| json!({}));
            for pointer in remove {
                remove_field(local, pointer).map_err(std::io::Error::other)?;
            }
            merge_patch(local, patch);
            provider_models::validate_model_patch(provider, model, local, metadata.as_ref())
                .map_err(std::io::Error::other)?;
            Ok(())
        })
        .map_err(|error| error.to_string())?;
        self.native_model_settings()?
            .into_iter()
            .find(|row| row.provider_id == provider_id && row.model_id == model_id)
            .ok_or_else(|| "saved native model is unavailable".into())
    }
}

fn effective_settings(model: &ModelSpec) -> Value {
    let mut map = Map::new();
    if let Some(levels) = &model.thinking_level_map {
        for (name, value) in [
            ("off", &levels.off),
            ("minimal", &levels.minimal),
            ("low", &levels.low),
            ("medium", &levels.medium),
            ("high", &levels.high),
            ("xhigh", &levels.xhigh),
            ("max", &levels.max),
        ] {
            if let Some(value) = value {
                map.insert(
                    name.into(),
                    match value {
                        ThinkingLevelValue::Label(label) => json!(label),
                        ThinkingLevelValue::Number(number) => json!(number),
                        ThinkingLevelValue::Budget(tokens) => json!({"budgetTokens": tokens}),
                    },
                );
            }
        }
    }
    json!({
        "apiModel": model.api_model_id.as_deref().unwrap_or(&model.id),
        "catalogModel": model.catalog_model_id,
        "limit": {"context": model.context_window, "output": model.max_output_tokens},
        "input": model.input_modalities.clone().unwrap_or_else(|| if model.capabilities.vision { vec!["text".into(), "image".into()] } else { vec!["text".into()] }),
        "reasoning": model.capabilities.thinking,
        "toolCall": model.capabilities.tool_use,
        "reasoningOptions": if model.thinking_toggle { vec![json!({"type": "toggle"})] } else { vec![] },
        "thinkingLevelMap": map,
    })
}

// Unlike JSON Merge Patch, null is a stored value. Only `remove` restores inheritance.
fn merge_patch(target: &mut Value, patch: &Value) {
    if let (Some(target), Some(patch)) = (target.as_object_mut(), patch.as_object()) {
        for (key, value) in patch {
            merge_patch(target.entry(key.clone()).or_insert(Value::Null), value);
        }
    } else {
        target.clone_from(patch);
    }
}

fn remove_field(target: &mut Value, pointer: &str) -> Result<(), String> {
    let Some(path) = pointer.strip_prefix('/') else {
        return Err("remove fields must be JSON pointers".into());
    };
    let parts = path
        .split('/')
        .map(|part| part.replace("~1", "/").replace("~0", "~"))
        .collect::<Vec<_>>();
    let (last, parents) = parts
        .split_last()
        .ok_or("remove fields must select a model field")?;
    let mut current = target;
    for parent in parents {
        let Some(next) = current.get_mut(parent) else {
            return Ok(());
        };
        current = next;
    }
    if let Some(object) = current.as_object_mut() {
        object.remove(last);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempfile::TempDir, ConfigStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = ConfigStore::from_agent_dir(dir.path());
        std::fs::write(store.models_path(), json!({
            "note": "keep root data",
            "providers": {"editable": {
                "name": "Editable", "baseUrl": "https://example.test/v1", "api": "google-generative-ai", "auth": "none",
                "headers": {"X-Keep": "provider"}, "defaultModel": "model",
                "models": {
                    "model": {"apiModel": "wire-id", "limit": {"context": 128_000, "output": 8192}, "reasoning": true,
                        "reasoningOptions": [{"type": "effort", "values": ["low", "high"]}],
                        "thinkingLevelMap": {"low": 1, "high": {"budgetTokens": 4000}},
                        "headers": {"X-Model": "keep"}, "bodyParams": {"keep": null, "other": [1,2]}},
                    "unrelated": {"input": ["text", "audio"], "bodyParams": {"keep": true}}
                }
            }}
        }).to_string()).unwrap();
        (dir, store)
    }

    #[test]
    fn native_settings_preserve_numeric_and_budget_types() {
        let (_dir, store) = fixture();
        let row = store
            .native_model_settings()
            .unwrap()
            .into_iter()
            .find(|row| row.provider_id == "editable" && row.model_id == "model")
            .unwrap();
        assert_eq!(row.effective["apiModel"], "wire-id");
        assert_eq!(
            row.effective["thinkingLevelMap"],
            json!({"low": 1, "high": {"budgetTokens": 4000}})
        );
        assert_eq!(row.overrides["bodyParams"]["keep"], Value::Null);
    }

    #[test]
    fn sparse_save_and_nested_reset_preserve_unmentioned_settings() {
        let (_dir, store) = fixture();
        let before: Value =
            serde_json::from_slice(&std::fs::read(store.models_path()).unwrap()).unwrap();
        let saved = store
            .save_native_model_settings(
                "editable",
                "model",
                &json!({"limit": {"context": 42_000}, "input": ["text", "image"]}),
                &[],
            )
            .unwrap();
        assert_eq!(
            saved.effective["limit"],
            json!({"context": 42_000, "output": 8192})
        );
        assert_eq!(
            saved.overrides["thinkingLevelMap"],
            json!({"low": 1, "high": {"budgetTokens": 4000}})
        );
        let reset = store
            .save_native_model_settings(
                "editable",
                "model",
                &json!({}),
                &["/limit/context".into(), "/input".into()],
            )
            .unwrap();
        assert_eq!(reset.overrides["limit"], json!({"output": 8192}));
        assert_eq!(reset.effective["limit"]["context"], Value::Null);
        assert_eq!(reset.effective["input"], json!(["text"]));
        let after: Value =
            serde_json::from_slice(&std::fs::read(store.models_path()).unwrap()).unwrap();
        assert_eq!(before["note"], after["note"]);
        assert_eq!(
            before["providers"]["editable"]["headers"],
            after["providers"]["editable"]["headers"]
        );
        let old_models = &before["providers"]["editable"]["models"];
        let new_models = &after["providers"]["editable"]["models"];
        assert_eq!(old_models["unrelated"], new_models["unrelated"]);
        for key in [
            "apiModel",
            "headers",
            "bodyParams",
            "reasoningOptions",
            "thinkingLevelMap",
        ] {
            assert_eq!(old_models["model"][key], new_models["model"][key], "{key}");
        }
    }

    #[test]
    fn save_preserves_the_existing_model_key_and_its_unedited_fields() {
        let (_dir, store) = fixture();
        DocumentSnapshot::modify(&store.models_path(), |root| {
            let models = root["providers"]["editable"]["models"]
                .as_object_mut()
                .unwrap();
            let model = models.remove("model").unwrap();
            models.insert(" model ".into(), model);
            Ok(())
        })
        .unwrap();
        let saved = store
            .save_native_model_settings(
                "editable",
                "model",
                &json!({"limit": {"context": 42_000}}),
                &[],
            )
            .unwrap();
        assert_eq!(saved.overrides["headers"], json!({"X-Model": "keep"}));
        assert_eq!(
            saved.overrides["limit"],
            json!({"context": 42_000, "output": 8192})
        );
        let document = DocumentSnapshot::read(&store.models_path()).unwrap();
        let models = document.value()["providers"]["editable"]["models"]
            .as_object()
            .unwrap();
        assert!(models.contains_key(" model "));
        assert!(!models.contains_key("model"));
    }

    #[test]
    fn null_is_literal_and_invalid_patch_leaves_file_unchanged() {
        let (_dir, store) = fixture();
        let saved = store
            .save_native_model_settings(
                "editable",
                "model",
                &json!({"bodyParams": {"literal": null}}),
                &[],
            )
            .unwrap();
        assert!(
            saved.overrides["bodyParams"]
                .as_object()
                .unwrap()
                .contains_key("literal")
        );
        assert_eq!(saved.overrides["bodyParams"]["literal"], Value::Null);
        assert_eq!(
            saved.overrides["thinkingLevelMap"],
            json!({"low": 1, "high": {"budgetTokens": 4000}})
        );
        let before = std::fs::read(store.models_path()).unwrap();
        for patch in [
            json!({"limit": {"context": "invalid"}}),
            json!({"unknown": true}),
            json!([]),
            json!({"catalogModel": "missing/model"}),
        ] {
            assert!(
                store
                    .save_native_model_settings("editable", "model", &patch, &[])
                    .is_err()
            );
            assert_eq!(std::fs::read(store.models_path()).unwrap(), before);
        }
        assert!(
            store
                .save_native_model_settings("plugin-provider", "model", &json!({}), &[])
                .is_err()
        );
        assert_eq!(std::fs::read(store.models_path()).unwrap(), before);
    }
}
