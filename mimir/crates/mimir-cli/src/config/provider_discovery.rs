use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io,
    path::Path,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use mimir_provider::{
    DiscoveredModel,
    registry::{ModelSpec, ProviderRegistry, ProviderSpec},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    MimirSettings, json_io,
    models_dev::ModelsDevCatalog,
    provider_models::{self, apply_discovered_metadata},
};

const DISCOVERY_TTL: Duration = Duration::from_mins(5);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderDiscoveryCache {
    schema: u32,
    #[serde(default)]
    providers: Vec<ProviderDiscoveryEntry>,
}

impl Default for ProviderDiscoveryCache {
    fn default() -> Self {
        Self {
            schema: 1,
            providers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProviderDiscoveryEntry {
    provider_id: String,
    fingerprint: String,
    refreshed_at: u64,
    models: Vec<DiscoveredModel>,
}

pub(super) fn apply_cached_provider_discovery(
    path: &Path,
    settings: &mut MimirSettings,
    catalog: Option<&ModelsDevCatalog>,
    warnings: &mut Vec<String>,
) {
    let cache = read_cache(path, warnings).unwrap_or_default();
    let builtin = ProviderRegistry::builtin();
    let metadata = catalog.map(|catalog| {
        provider_models::MetadataCatalog::new(catalog.providers(), catalog.models())
    });
    for entry in cache.providers {
        let Some(mut provider) = settings
            .custom_providers
            .get(&entry.provider_id)
            .cloned()
            .or_else(|| builtin.provider(&entry.provider_id).cloned())
        else {
            continue;
        };
        if entry.fingerprint != provider_fingerprint(&provider) {
            continue;
        }

        let offline = builtin
            .provider(&entry.provider_id)
            .filter(|offline| !offline.models.is_empty());
        let ranks = entry
            .models
            .iter()
            .filter_map(|model| Some((model.id.clone(), model.metadata.rank?)))
            .collect::<HashMap<_, _>>();
        let mut changed = drop_unlisted_offline_models(&mut provider, offline, &entry.models);
        for existing in Arc::make_mut(&mut provider.models) {
            let wire_id = wire_id(existing);
            if let Some(discovered) = entry.models.iter().find(|model| model.id == wire_id) {
                apply_discovered_metadata(existing, &discovered.metadata);
                changed = true;
            }
        }
        for discovered in entry.models {
            let model_id = &discovered.id;
            if provider.model(model_id).is_some() {
                continue;
            }
            let resolved = metadata
                .as_ref()
                .map(|catalog| {
                    catalog.resolve(&provider, model_id, &serde_json::Value::Null, true, None)
                })
                .transpose();
            let model = match resolved {
                Ok(model) => model.flatten().or_else(|| {
                    let catalog_provider = metadata
                        .as_ref()
                        .is_some_and(|catalog| catalog.contains_provider(&provider.id));
                    let advertised_text_tools =
                        discovered.metadata.tool_call == Some(true)
                            && discovered.metadata.output_modalities.as_ref().is_some_and(
                                |outputs| outputs.iter().any(|output| output == "text"),
                            );
                    (advertised_text_tools
                        || (!catalog_provider && builtin.provider(&provider.id).is_none()))
                    .then(|| ModelSpec::new(model_id))
                }),
                Err(error) => {
                    warnings.push(format!(
                        "provider '{}' model '{model_id}': {error}",
                        provider.id
                    ));
                    None
                }
            };
            if let Some(mut model) = model {
                apply_discovered_metadata(&mut model, &discovered.metadata);
                Arc::make_mut(&mut provider.models).push(model);
                changed = true;
            }
        }
        changed |= order_by_rank(&mut provider, offline, &ranks);
        if changed {
            settings
                .custom_providers
                .insert(entry.provider_id, provider);
        }
    }
    // Validate defaults only after every source has contributed its model rows.
    for provider in settings.custom_providers.values_mut() {
        if provider.model(&provider.default_model).is_none()
            && let Some(model) = provider.models.first()
        {
            provider.default_model.clone_from(&model.id);
        }
    }
}

/// Built-in offline models only stand in until the provider lists its own, so a
/// listing drops the ones it no longer offers.
fn drop_unlisted_offline_models(
    provider: &mut ProviderSpec,
    offline: Option<&ProviderSpec>,
    listed: &[DiscoveredModel],
) -> bool {
    let Some(offline) = offline else {
        return false;
    };
    let before = provider.models.len();
    Arc::make_mut(&mut provider.models).retain(|model| {
        offline.model(&model.id).is_none() || listed.iter().any(|entry| entry.id == wire_id(model))
    });
    provider.models.len() != before
}

/// Ranked listings set the model order, and the provider's top-ranked model replaces
/// the offline default. Models the listing does not rank follow in their prior order.
fn order_by_rank(
    provider: &mut ProviderSpec,
    offline: Option<&ProviderSpec>,
    ranks: &HashMap<String, u32>,
) -> bool {
    if ranks.is_empty() {
        return false;
    }
    Arc::make_mut(&mut provider.models)
        .sort_by_key(|model| ranks.get(wire_id(model)).copied().unwrap_or(u32::MAX));
    if let Some(offline) = offline
        && provider.default_model == offline.default_model
        && let Some(first) = provider.models.first()
    {
        provider.default_model.clone_from(&first.id);
    }
    true
}

fn wire_id(model: &ModelSpec) -> &str {
    model.api_model_id.as_deref().unwrap_or(&model.id)
}

pub(super) fn discovery_is_stale(path: &Path, provider: &ProviderSpec, now: SystemTime) -> bool {
    let Some(cache) = read_cache(path, &mut Vec::new()) else {
        return true;
    };
    let Some(entry) = cache
        .providers
        .iter()
        .find(|entry| entry.provider_id == provider.id)
    else {
        return true;
    };
    if entry.fingerprint != provider_fingerprint(provider) {
        return true;
    }
    now_unix_seconds(now).saturating_sub(entry.refreshed_at) >= DISCOVERY_TTL.as_secs()
}

pub(super) fn replace_provider_models(
    path: &Path,
    provider: &ProviderSpec,
    models: impl IntoIterator<Item = DiscoveredModel>,
    now: SystemTime,
) -> io::Result<()> {
    let _lock = lock_cache(path)?;
    let mut cache = read_cache_for_update(path)?;
    cache
        .providers
        .retain(|entry| entry.provider_id != provider.id);
    cache.providers.push(ProviderDiscoveryEntry {
        provider_id: provider.id.clone(),
        fingerprint: provider_fingerprint(provider),
        refreshed_at: now_unix_seconds(now),
        models: models.into_iter().collect(),
    });
    cache
        .providers
        .sort_unstable_by(|left, right| left.provider_id.cmp(&right.provider_id));
    json_io::write_atomic(path, &cache).map(|_| ())
}

pub(super) fn provider_fingerprint(provider: &ProviderSpec) -> String {
    let normalized_url = url::Url::parse(provider.base_url.trim()).map_or_else(
        |_| provider.base_url.trim().trim_end_matches('/').to_string(),
        |mut url| {
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_fragment(None);
            url.set_query(None);
            let path = url.path().trim_end_matches('/').to_string();
            url.set_path(&path);
            url.to_string().trim_end_matches('/').to_string()
        },
    );
    let endpoint_hash = URL_SAFE_NO_PAD.encode(Sha256::digest(normalized_url.as_bytes()));
    format!("{}|{endpoint_hash}", provider.api_format.as_str())
}

pub(crate) fn same_provider_endpoint(left: &ProviderSpec, right: &ProviderSpec) -> bool {
    left.id == right.id && provider_fingerprint(left) == provider_fingerprint(right)
}

fn read_cache(path: &Path, warnings: &mut Vec<String>) -> Option<ProviderDiscoveryCache> {
    match read_cache_for_update(path) {
        Ok(cache) => Some(cache),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => {
            warnings.push(format!(
                "failed to read provider discovery cache {}: {error}",
                path.display()
            ));
            None
        }
    }
}

fn read_cache_for_update(path: &Path) -> io::Result<ProviderDiscoveryCache> {
    match fs::read_to_string(path) {
        Ok(text) => {
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("failed to parse {}: {error}", path.display()),
                )
            })?;
            if value.get("schema").and_then(serde_json::Value::as_u64) != Some(1) {
                return Ok(ProviderDiscoveryCache::default());
            }
            serde_json::from_value(value)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            Ok(ProviderDiscoveryCache::default())
        }
        Err(error) => Err(error),
    }
}

fn lock_cache(path: &Path) -> io::Result<File> {
    let lock_path = path.with_extension("json.lock");
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    lock.lock()?;
    Ok(lock)
}

fn now_unix_seconds(now: SystemTime) -> u64 {
    now.duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider(base_url: &str) -> ProviderSpec {
        let mut provider = ProviderRegistry::builtin()
            .provider("openai")
            .expect("OpenAI profile should exist")
            .clone();
        provider.id = "fingerprint-test".to_string();
        provider.base_url = base_url.to_string();
        provider
    }

    #[test]
    fn fingerprint_excludes_url_credentials() {
        let first = provider("https://first:secret-one@example.test/v1?api_key=also-secret");
        let second = provider("https://second:secret-two@example.test/v1?token=different");

        let first_fingerprint = provider_fingerprint(&first);
        let second_fingerprint = provider_fingerprint(&second);

        assert_eq!(first_fingerprint, second_fingerprint);
        for secret in ["first", "secret-one", "also-secret"] {
            assert!(!first_fingerprint.contains(secret));
        }
    }

    #[test]
    fn endpoint_change_invalidates_fresh_discovery() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let path = tempdir.path().join("provider-models.json");
        let original = provider("https://example.test/v1");
        let now = UNIX_EPOCH + Duration::from_secs(1_000);
        replace_provider_models(
            &path,
            &original,
            [mimir_provider::DiscoveredModel {
                id: "model-a".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
            now,
        )
        .expect("cache should be written");

        assert!(!discovery_is_stale(&path, &original, now));
        let changed = provider("https://other.example.test/v1");
        assert!(discovery_is_stale(&path, &changed, now));
        assert!(discovery_is_stale(&path, &original, now + DISCOVERY_TTL));
    }

    #[test]
    fn malformed_cache_warns_and_failed_update_preserves_bytes() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let path = tempdir.path().join("provider-models.json");
        std::fs::write(&path, "{malformed cache").expect("cache fixture should be written");
        let mut settings = MimirSettings::default();
        let mut warnings = Vec::new();

        apply_cached_provider_discovery(&path, &mut settings, None, &mut warnings);
        let error = replace_provider_models(
            &path,
            &provider("https://example.test/v1"),
            [mimir_provider::DiscoveredModel {
                id: "model-a".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
            SystemTime::now(),
        )
        .expect_err("malformed cache must not be overwritten");

        assert_eq!(warnings.len(), 1);
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(std::fs::read_to_string(path).unwrap(), "{malformed cache");
    }

    #[test]
    fn cache_updates_serialize_and_preserve_other_provider_entries() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let path = tempdir.path().join("provider-models.json");
        let now = UNIX_EPOCH + Duration::from_secs(2_000);
        let mut first = provider("https://first.example.test/v1");
        first.id = "provider-first".to_string();
        replace_provider_models(
            &path,
            &first,
            [mimir_provider::DiscoveredModel {
                id: "model-first".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
            now,
        )
        .expect("first provider should be cached");

        let held_lock = lock_cache(&path).expect("test should hold the transaction lock");
        let mut second = provider("https://second.example.test/v1");
        second.id = "provider-second".to_string();
        let update_path = path.clone();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let update = std::thread::spawn(move || {
            let result = replace_provider_models(
                &update_path,
                &second,
                [mimir_provider::DiscoveredModel {
                    id: "model-second".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                }],
                now,
            );
            finished_tx
                .send(result)
                .expect("test receiver should remain available");
        });

        assert!(
            finished_rx.recv_timeout(Duration::from_millis(25)).is_err(),
            "cache update must wait for the transaction lock"
        );
        drop(held_lock);
        finished_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("cache update should finish after lock release")
            .expect("second provider should be cached");
        update.join().expect("cache update thread should finish");

        let cache = read_cache_for_update(&path).expect("cache should remain valid");
        let provider_ids = cache
            .providers
            .iter()
            .map(|entry| entry.provider_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(provider_ids, ["provider-first", "provider-second"]);
    }
}
