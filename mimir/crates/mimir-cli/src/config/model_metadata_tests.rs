use super::ConfigStore;
use serde_json::{Value, json};
use std::fs;

fn fixture() -> (tempfile::TempDir, ConfigStore) {
    let dir = tempfile::tempdir().unwrap();
    let store = ConfigStore::from_agent_dir(dir.path());
    fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
    fs::write(
        store.models_dev_cache_path(),
        json!({
            "providers": {
                "endpoint": {
                    "name": "Endpoint", "api": "https://endpoint.test/v1",
                    "npm": "@ai-sdk/openai-compatible", "env": [],
                    "models": {"deepseek-v4.1-flash": {
                        "limit": {"output": 32_000},
                        "reasoning_options": [{"type": "effort", "values": ["low", "high", "max"]}]
                    }}
                }
            },
            "models": {"deepseek/deepseek-v4.1-flash": {
                "name": "DeepSeek V4.1 Flash", "tool_call": true, "reasoning": true,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 1_000_000, "output": 384_000}
            }}
        })
        .to_string(),
    )
    .unwrap();
    (dir, store)
}

fn custom(store: &ConfigStore, models: &Value) {
    fs::write(
        store.models_path(),
        json!({"providers": {"custom-router": {
            "name": "Router", "baseUrl": "https://router.test/v1",
            "api": "openai-chat-completions", "auth": "none", "models": models
        }}})
        .to_string(),
    )
    .unwrap();
}

#[test]
fn api_model_alias_and_explicit_catalog_reference_resolve_metadata_without_rewriting_wire_id() {
    let (_dir, store) = fixture();
    custom(
        &store,
        &json!({
            "friendly": {"apiModel": "route/deepseek-v4.1-flash", "limit": {"context": 200_000}},
            "opaque": {"apiModel": "deployment-123", "catalogModel": "deepseek/deepseek-v4.1-flash"}
        }),
    );
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    let model = provider.model("friendly").unwrap();
    assert_eq!(
        model.api_model_id.as_deref(),
        Some("route/deepseek-v4.1-flash")
    );
    assert_eq!(model.context_window, Some(200_000));
    assert_eq!(model.max_output_tokens, Some(384_000));
    assert!(model.capabilities.vision);
    let model = provider.model("opaque").unwrap();
    assert_eq!(model.api_model_id.as_deref(), Some("deployment-123"));
    assert_eq!(model.context_window, Some(1_000_000));
}

#[test]
fn verified_endpoint_canonical_reference_preserves_opaque_wire_id() {
    let (_dir, store) = fixture();
    let mut catalog: Value =
        serde_json::from_slice(&fs::read(store.models_dev_cache_path()).unwrap()).unwrap();
    catalog["providers"]["endpoint"]["models"]["deployment-123"] = json!({
        "canonical_model_id": "deepseek/deepseek-v4.1-flash", "limit": {"output": 8192},
        "reasoning_options": [{"type": "effort", "values": ["low", "high"]}]
    });
    fs::write(store.models_dev_cache_path(), catalog.to_string()).unwrap();
    fs::write(store.models_path(), json!({"providers": {
        "verified": {"baseUrl": "https://endpoint.test/v1", "api": "openai-chat-completions", "auth": "none", "models": {"friendly": {"apiModel": "deployment-123"}}},
        "wrong-url": {"baseUrl": "https://other.test/v1", "api": "openai-chat-completions", "auth": "none", "models": {"deployment-123": {}}},
        "wrong-api": {"baseUrl": "https://endpoint.test/v1", "api": "openai-responses", "auth": "none", "models": {"deployment-123": {}}}
    }}).to_string()).unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let model = settings.custom_providers["verified"]
        .model("friendly")
        .unwrap();
    assert_eq!(model.api_model_id.as_deref(), Some("deployment-123"));
    assert_eq!(
        model.catalog_model_id.as_deref(),
        Some("deepseek/deepseek-v4.1-flash")
    );
    assert_eq!(model.context_window, Some(1_000_000));
    assert_eq!(model.max_output_tokens, Some(8192));
    assert!(model.capabilities.vision);
    assert!(model.thinking_level_map.is_some());
    for id in ["wrong-url", "wrong-api"] {
        let model = settings.custom_providers[id]
            .model("deployment-123")
            .unwrap();
        assert_eq!(model.catalog_model_id, None);
        assert_eq!(model.context_window, None);
        assert!(model.thinking_level_map.is_none());
    }
}

#[test]
fn endpoint_controls_require_matching_url_and_transport_not_display_name() {
    let (_dir, store) = fixture();
    let make = |url: &str, api: &str| {
        json!({
            "name": "Endpoint", "baseUrl": url, "api": api, "auth": "none",
            "models": {"friendly": {"apiModel": "deepseek-v4.1-flash", "input": ["text"]}}
        })
    };
    fs::write(
        store.models_path(),
        json!({"providers": {
            "same": make("https://endpoint.test/v1/", "openai-chat-completions"),
            "different": make("https://router.test/v1", "openai-chat-completions"),
            "different-api": make("https://endpoint.test/v1", "openai-responses")
        }})
        .to_string(),
    )
    .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let same = settings.custom_providers["same"].model("friendly").unwrap();
    assert_eq!(same.max_output_tokens, Some(32_000));
    assert!(same.thinking_level_map.is_some());
    assert!(
        !same.capabilities.vision,
        "local false must override canonical image support"
    );
    for id in ["different", "different-api"] {
        let model = settings.custom_providers[id].model("friendly").unwrap();
        assert_eq!(model.max_output_tokens, Some(384_000));
        assert!(
            model.thinking_level_map.is_none(),
            "display name must not copy endpoint controls"
        );
    }
}
