use super::ConfigStore;
use mimir_provider::registry::AuthRequirement;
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
fn discovered_custom_models_receive_portable_metadata_and_withdraw() {
    let (_dir, store) = fixture();
    custom(&store, &json!({"manual": {"toolCall": true}}));
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    let id = "iroha/dashscope/deepseek-v4.1-flash";
    store
        .replace_discovered_provider_models(
            provider,
            [mimir_provider::DiscoveredModel {
                id: id.to_string(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
        )
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    let model = provider.model(id).unwrap();
    assert_eq!(model.context_window, Some(1_000_000));
    assert!(model.capabilities.vision && model.capabilities.thinking);
    assert!(model.thinking_level_map.is_none());
    assert!(!model.thinking_toggle);
    assert_eq!(model.api_model_id, None);
    store
        .replace_discovered_provider_models(provider, [])
        .unwrap();
    let (settings, _) = store.load_global_settings();
    assert!(
        settings.custom_providers["custom-router"]
            .model(id)
            .is_none()
    );
    assert!(
        settings.custom_providers["custom-router"]
            .model("manual")
            .is_some()
    );
}

#[test]
fn catalog_provider_admits_new_metadata_rich_models_but_not_unknown_bare_ids() {
    use mimir_provider::{DiscoveredModel, DiscoveredModelMetadata};

    let (_dir, store) = fixture();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["endpoint"];
    store
        .replace_discovered_provider_models(
            provider,
            [
                DiscoveredModel {
                    id: "route/new-model".into(),
                    metadata: DiscoveredModelMetadata {
                        context_length: Some(262_144),
                        max_output_tokens: Some(16_384),
                        input_modalities: Some(vec!["text".into(), "image".into()]),
                        output_modalities: Some(vec!["text".into()]),
                        tool_call: Some(true),
                        reasoning: Some(true),
                        ..DiscoveredModelMetadata::default()
                    },
                },
                DiscoveredModel {
                    id: "unknown-bare".into(),
                    ..DiscoveredModel::default()
                },
                DiscoveredModel {
                    id: "image-generator".into(),
                    metadata: DiscoveredModelMetadata {
                        output_modalities: Some(vec!["image".into()]),
                        tool_call: Some(true),
                        ..DiscoveredModelMetadata::default()
                    },
                },
            ],
        )
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["endpoint"];
    let model = provider
        .model("route/new-model")
        .expect("advertised text/tool model should be admitted");
    assert_eq!(model.id, "route/new-model");
    assert_eq!(model.context_window, Some(262_144));
    assert_eq!(model.max_output_tokens, Some(16_384));
    assert!(
        model.capabilities.vision && model.capabilities.tool_use && model.capabilities.thinking
    );
    assert!(model.api_model_id.is_none());
    assert!(model.thinking_level_map.is_none());
    assert!(!model.thinking_toggle);
    assert!(provider.model("unknown-bare").is_none());
    assert!(provider.model("image-generator").is_none());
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
fn endpoint_controls_use_the_effective_model_api() {
    use mimir_provider::registry::{ApiFormat, ReasoningEffort};

    for (provider_api, model_api, npm, options, budget, toggle) in [
        (
            "openai-chat-completions",
            "anthropic-messages",
            "@ai-sdk/anthropic",
            json!([{ "type": "budget_tokens", "min": 1024, "max": 32_768 }]),
            Some(8192),
            false,
        ),
        (
            "openai-responses",
            "openai-chat-completions",
            "@ai-sdk/openai-compatible",
            json!([{ "type": "toggle" }]),
            None,
            true,
        ),
        (
            "anthropic-messages",
            "openai-chat-completions",
            "@ai-sdk/openai-compatible",
            json!([{ "type": "budget_tokens", "min": 1024, "max": 32_768 }]),
            None,
            false,
        ),
    ] {
        let (_dir, store) = fixture();
        let mut catalog: Value =
            serde_json::from_str(&fs::read_to_string(store.models_dev_cache_path()).unwrap())
                .unwrap();
        catalog["providers"]["endpoint"]["npm"] = json!(npm);
        catalog["providers"]["endpoint"]["models"]["deepseek-v4.1-flash"]["reasoning_options"] =
            options;
        fs::write(store.models_dev_cache_path(), catalog.to_string()).unwrap();
        fs::write(
            store.models_path(),
            json!({"providers": {"alias": {
                "baseUrl": "https://endpoint.test/v1", "api": provider_api, "auth": "none",
                "models": {"friendly": {"apiModel": "deepseek-v4.1-flash", "api": model_api}}
            }}})
            .to_string(),
        )
        .unwrap();
        let (settings, warnings) = store.load_global_settings();
        assert!(warnings.is_empty(), "{warnings:?}");
        let model = settings.custom_providers["alias"]
            .model("friendly")
            .unwrap();
        assert_eq!(model.api_format, ApiFormat::parse(model_api));
        assert_eq!(model.api_model_id.as_deref(), Some("deepseek-v4.1-flash"));
        assert_eq!(
            model.thinking_toggle, toggle,
            "{provider_api} -> {model_api}"
        );
        assert_eq!(
            model
                .thinking_level_map
                .as_ref()
                .and_then(|map| map.budget(ReasoningEffort::High)),
            budget,
            "{provider_api} -> {model_api}",
        );
    }
}

#[test]
fn endpoint_rows_override_only_present_fields_of_canonical_metadata() {
    let (_dir, store) = fixture();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let model = settings.custom_providers["endpoint"]
        .model("deepseek-v4.1-flash")
        .unwrap();
    assert_eq!(model.context_window, Some(1_000_000));
    assert_eq!(model.max_output_tokens, Some(32_000));
    assert!(
        model.capabilities.vision && model.capabilities.thinking && model.capabilities.tool_use
    );
    assert!(model.thinking_level_map.is_some());
}

#[test]
fn canonical_match_preserves_namespace_and_version_variants() {
    let models = json!({
        "one/shared": {"tool_call": true,"modalities":{"output":["text"]},"limit":{"context":1000}},
        "two/shared": {"tool_call": true,"modalities":{"output":["text"]},"limit":{"context":2000}},
        "deepseek/deepseek-v4.1-flash": {"tool_call": true,"modalities":{"output":["text"]},"limit":{"context":1_000_000}}
    });
    let models = super::provider_models::CanonicalModels::new(models.as_object().unwrap());
    let matched = models.model("router/one/shared").unwrap();
    assert_eq!(matched.context_window, Some(1000));
    assert!(models.model("router/shared").is_none());
    let matched = models.model("router/deepseek-4.1-flash").unwrap();
    assert_eq!(matched.context_window, Some(1_000_000));
    for id in [
        "deepseek-v4.1-pro",
        "deepseek-v4.1-flash:free",
        "deepseek-v4-flash",
    ] {
        assert!(models.model(id).is_none());
    }
}

#[test]
fn gateway_metadata_overrides_inherited_fields_then_sparse_user_fields_win() {
    use mimir_provider::{DiscoveredModel, DiscoveredModelMetadata};
    let (_dir, store) = fixture();
    custom(
        &store,
        &json!({
            "inherited": {"apiModel": "deepseek-v4.1-flash"},
            "text-only": {"apiModel": "text-route", "catalogModel": "deepseek/deepseek-v4.1-flash"},
            "absent": {"apiModel": "bare-route", "catalogModel": "deepseek/deepseek-v4.1-flash"},
            " user ": {"apiModel": "deepseek-v4.1-flash", "limit": {"context": 42_000}, "input": ["text", "image"], "reasoning": true, "toolCall": true}
        }),
    );
    let (settings, _) = store.load_global_settings();
    store
        .replace_discovered_provider_models(
            &settings.custom_providers["custom-router"],
            [
                DiscoveredModel {
                    id: "deepseek-v4.1-flash".into(),
                    metadata: DiscoveredModelMetadata {
                        context_length: Some(100_000),
                        input_modalities: Some(vec!["text".into()]),
                        reasoning: Some(false),
                        tool_call: Some(false),
                        ..Default::default()
                    },
                },
                DiscoveredModel {
                    id: "text-route".into(),
                    metadata: DiscoveredModelMetadata {
                        max_input_tokens: Some(120_000),
                        input_modalities: Some(vec!["text".into()]),
                        ..Default::default()
                    },
                },
                DiscoveredModel {
                    id: "bare-route".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
            ],
        )
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    let inherited = provider.model("inherited").unwrap();
    assert_eq!(inherited.context_window, Some(100_000));
    assert_eq!(inherited.max_output_tokens, Some(384_000));
    assert!(
        !inherited.capabilities.vision
            && !inherited.capabilities.thinking
            && !inherited.capabilities.tool_use
    );
    assert!(inherited.thinking_level_map.is_none());
    let text = provider.model("text-only").unwrap();
    assert_eq!(text.context_window, Some(120_000));
    assert!(!text.capabilities.vision);
    assert!(provider.model("absent").unwrap().capabilities.vision);
    let user = provider.model("user").unwrap();
    assert_eq!(user.context_window, Some(42_000));
    assert_eq!(user.max_output_tokens, Some(384_000));
    assert!(user.capabilities.vision && user.capabilities.thinking && user.capabilities.tool_use);
    assert!(
        user.thinking_level_map.is_none(),
        "capability is not an accepted effort declaration"
    );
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
fn onboarding_does_not_copy_discovery_listing_into_user_models() {
    let (_dir, store) = fixture();
    store
        .save_custom_provider(
            "custom-router",
            "Router",
            "https://router.test/v1",
            AuthRequirement::None,
            Some("deepseek-v4.1-flash"),
            &[
                mimir_provider::DiscoveredModel {
                    id: "deepseek-v4.1-flash".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
                mimir_provider::DiscoveredModel {
                    id: "opaque-discovered".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
            ],
        )
        .unwrap();
    let local: Value =
        serde_json::from_str(&fs::read_to_string(store.models_path()).unwrap()).unwrap();
    assert!(
        local["providers"]["custom-router"]["models"]
            .as_object()
            .is_none_or(serde_json::Map::is_empty)
    );
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    assert!(provider.model("opaque-discovered").is_some());
    store
        .replace_discovered_provider_models(provider, [])
        .unwrap();
    let (settings, _) = store.load_global_settings();
    assert!(
        settings.custom_providers["custom-router"]
            .model("opaque-discovered")
            .is_none()
    );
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

#[test]
fn onboarding_preserves_explicit_patches_and_manual_models() {
    let (_dir, store) = fixture();
    custom(
        &store,
        &json!({"kept": {"limit": {"context": 42_000}, "toolCall": true}}),
    );
    store
        .save_custom_provider(
            "custom-router",
            "Router",
            "https://router.test/v1",
            AuthRequirement::None,
            Some("manual-only"),
            &[mimir_provider::DiscoveredModel {
                id: "discovered".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
        )
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    assert_eq!(provider.default_model, "manual-only");
    assert_eq!(provider.model("kept").unwrap().context_window, Some(42_000));
    assert!(provider.model("manual-only").unwrap().capabilities.tool_use);
    store
        .replace_discovered_provider_models(provider, [])
        .unwrap();
    let (settings, _) = store.load_global_settings();
    let provider = &settings.custom_providers["custom-router"];
    assert!(provider.model("manual-only").is_some());
    assert!(provider.model("discovered").is_none());
}

#[test]
fn unknown_catalog_reference_is_reported_not_silently_guessed() {
    let (_dir, store) = fixture();
    custom(
        &store,
        &json!({"opaque": {"catalogModel": "deepseek/does-not-exist"}}),
    );
    let (settings, warnings) = store.load_global_settings();
    assert!(!settings.custom_providers.contains_key("custom-router"));
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("not in the canonical catalog"))
    );
}

#[test]
fn custom_provider_ids_do_not_need_magic_prefix_for_discovery() {
    let (_dir, store) = fixture();
    store
        .save_custom_provider(
            "my-router",
            "Router",
            "https://router.test/v1",
            AuthRequirement::None,
            Some("deepseek-v4.1-flash"),
            &[
                mimir_provider::DiscoveredModel {
                    id: "deepseek-v4.1-flash".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
                mimir_provider::DiscoveredModel {
                    id: "unknown".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
            ],
        )
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["my-router"];
    assert_eq!(
        provider
            .model("deepseek-v4.1-flash")
            .unwrap()
            .context_window,
        Some(1_000_000)
    );
    assert!(provider.model("unknown").is_some());
}

#[test]
fn discovery_selected_default_survives_kept_explicit_models() {
    let (_dir, store) = fixture();
    custom(&store, &json!({"kept": {"limit": {"context": 42_000}}}));
    store
        .save_custom_provider(
            "custom-router",
            "Router",
            "https://router.test/v1",
            AuthRequirement::None,
            Some("discovered"),
            &[mimir_provider::DiscoveredModel {
                id: "discovered".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
        )
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    assert!(provider.model("discovered").is_some());
    assert_eq!(provider.model("kept").unwrap().context_window, Some(42_000));
    assert_eq!(provider.default_model, "discovered");
    store
        .replace_discovered_provider_models(provider, [])
        .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let provider = &settings.custom_providers["custom-router"];
    assert!(provider.model("discovered").is_none());
    assert_eq!(provider.default_model, "kept");
}

#[test]
fn changed_provider_url_recomputes_inherited_models_without_model_patches() {
    let (_dir, store) = fixture();
    fs::write(
        store.models_path(),
        json!({"providers": {"endpoint": {
            "baseUrl": "https://other.test/v1"
        }}})
        .to_string(),
    )
    .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let model = settings.custom_providers["endpoint"]
        .model("deepseek-v4.1-flash")
        .unwrap();
    assert_eq!(model.max_output_tokens, Some(384_000));
    assert_eq!(model.context_window, Some(1_000_000));
    assert!(model.thinking_level_map.is_none());
}

#[test]
fn changed_model_api_recomputes_metadata_and_preserves_explicit_overrides() {
    let (_dir, store) = fixture();
    fs::write(
        store.models_path(),
        json!({"providers": {"endpoint": {
            "models": {"deepseek-v4.1-flash": {
                "api": "openai-responses", "limit": {"context": 42_000}, "input": ["text"]
            }}
        }}})
        .to_string(),
    )
    .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let model = settings.custom_providers["endpoint"]
        .model("deepseek-v4.1-flash")
        .unwrap();
    assert_eq!(model.max_output_tokens, Some(384_000));
    assert!(model.thinking_level_map.is_none());
    assert_eq!(model.context_window, Some(42_000));
    assert!(!model.capabilities.vision);
    assert_eq!(
        model.api_format,
        Some(mimir_provider::registry::ApiFormat::OpenAiResponses)
    );
}

#[test]
fn catalog_metadata_patch_preserves_generated_alias_request_configuration() {
    let (_dir, store) = fixture();
    let mut catalog: Value =
        serde_json::from_str(&fs::read_to_string(store.models_dev_cache_path()).unwrap()).unwrap();
    catalog["providers"]["endpoint"]["models"]["gpt-base"] = json!({
        "api": "openai-responses", "tool_call": true,
        "modalities": {"output": ["text"]},
        "experimental": {"modes": {"fast": {"provider": {
            "headers": {"x-mode": "fast"}, "body": {"service_tier": "priority"}
        }}}}
    });
    fs::write(store.models_dev_cache_path(), catalog.to_string()).unwrap();
    fs::write(
        store.models_path(),
        json!({"providers": {"endpoint": {
            "models": {"gpt-base-fast": {"catalogModel": "deepseek/deepseek-v4.1-flash"}}
        }}})
        .to_string(),
    )
    .unwrap();
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "{warnings:?}");
    let model = settings.custom_providers["endpoint"]
        .model("gpt-base-fast")
        .unwrap();
    assert_eq!(model.api_model_id.as_deref(), Some("gpt-base"));
    assert_eq!(
        model.api_format,
        Some(mimir_provider::registry::ApiFormat::OpenAiResponses)
    );
    assert_eq!(
        model.body_params.get("service_tier"),
        Some(&json!("priority"))
    );
    assert!(
        model
            .headers
            .iter()
            .any(|header| header.name == "x-mode" && header.value == "fast")
    );
    assert_eq!(model.context_window, Some(1_000_000));
    assert!(model.capabilities.vision);
}

#[test]
fn chatgpt_listing_replaces_offline_models_in_ranked_order() {
    use mimir_provider::{
        DiscoveredModel, DiscoveredModelMetadata,
        registry::{ProviderRegistry, ReasoningEffort},
    };

    let dir = tempfile::tempdir().unwrap();
    let store = ConfigStore::from_agent_dir(dir.path());
    let listed = |id: &str, name: &str, rank: u32, efforts: &[&str]| DiscoveredModel {
        id: id.into(),
        metadata: DiscoveredModelMetadata {
            name: Some(name.into()),
            rank: Some(rank),
            reasoning: Some(true),
            reasoning_efforts: Some(efforts.iter().map(|effort| (*effort).into()).collect()),
            context_length: Some(500_000),
            input_modalities: Some(vec!["text".into(), "image".into()]),
            output_modalities: Some(vec!["text".into()]),
            tool_call: Some(true),
            ..DiscoveredModelMetadata::default()
        },
    };
    store
        .replace_discovered_provider_models(
            ProviderRegistry::builtin().provider("chatgpt").unwrap(),
            [
                listed("gpt-6.2-sol", "GPT-6.2-Sol", 2, &["low", "high"]),
                listed("gpt-7-nova", "GPT-7-Nova", 1, &["medium", "max", "ultra"]),
            ],
        )
        .unwrap();

    let (settings, warnings) = store.load_global_settings();

    assert!(warnings.is_empty(), "{warnings:?}");
    let chatgpt = &settings.custom_providers["chatgpt"];
    let ids = chatgpt
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        ids,
        ["gpt-7-nova", "gpt-6.2-sol"],
        "offline models the listing omits are gone"
    );
    assert_eq!(chatgpt.default_model, "gpt-7-nova");
    let nova = chatgpt.model("gpt-7-nova").unwrap();
    assert_eq!(nova.name.as_deref(), Some("GPT-7-Nova"));
    assert_eq!(nova.context_window, Some(500_000));
    assert!(nova.capabilities.thinking && nova.capabilities.tool_use);
    let levels = nova.thinking_level_map.as_ref().unwrap();
    assert!(levels.supports_effort(ReasoningEffort::Max));
    assert!(!levels.supports_effort(ReasoningEffort::Low));
    let sol = chatgpt.model("gpt-6.2-sol").unwrap();
    assert_eq!(sol.name.as_deref(), Some("GPT-6.2-Sol"));
    assert!(
        !sol.thinking_level_map
            .as_ref()
            .unwrap()
            .supports_effort(ReasoningEffort::Max),
        "listed levels replace the offline levels"
    );
}
