use super::*;

#[test]
fn undeclared_reasoning_levels_are_not_controls() {
    let map = ThinkingLevelMap::new(None, None, None, None, None, None, None);
    assert!(!map.supports_effort(ReasoningEffort::High));
    assert!(!map.supports_effort(ReasoningEffort::Off));
    assert_eq!(map.map(ReasoningEffort::High), None);
}

#[test]
fn reasoning_map_does_not_clamp_or_invent_off() {
    let map = ThinkingLevelMap::from_effort_values(["high", "max"]);
    assert!(!map.supports_effort(ReasoningEffort::Off));
    assert_eq!(map.map(ReasoningEffort::Low), None);
}

fn catalog_provider(provider_id: &str, model_id: &str) -> ProviderSpec {
    ProviderSpec {
        id: provider_id.to_string(),
        name: provider_id.to_string(),
        base_url: "https://example.test/v1".to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: crate::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model_id.to_string(),
        models: vec![ModelSpec {
            id: model_id.to_string(),
            context_window: Some(128_000),
            max_output_tokens: Some(16_384),
            ..ModelSpec::new(model_id)
        }]
        .into(),
    }
}

#[test]
fn builtin_registry_keeps_catalog_providers_empty_and_chatgpt_usable_offline() {
    let registry = ProviderRegistry::builtin();

    assert!(registry.provider("openai").unwrap().models.is_empty());
    assert!(registry.provider("anthropic").unwrap().models.is_empty());
    assert!(registry.provider("google").unwrap().models.is_empty());
    let chatgpt = registry.provider("chatgpt").unwrap();
    assert_eq!(chatgpt.default_model, "gpt-6.2-sol");
    let ids = chatgpt
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        ids,
        [
            "gpt-6.2-sol",
            "gpt-6.2-astra",
            "gpt-6.1-terra",
            "gpt-6.1-sol",
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-5.5",
        ],
        "offline models are listed newest first"
    );
    let terra = chatgpt
        .model("gpt-6.1-terra")
        .expect("Terra should be available offline");
    assert_eq!(terra.context_window, Some(500_000));
    assert_eq!(
        terra
            .thinking_level_map
            .as_ref()
            .and_then(|map| map.map(ReasoningEffort::Max)),
        Some(serde_json::json!("max"))
    );
    for (id, context_window) in [("gpt-6.2-sol", 500_000), ("gpt-6.2-astra", 272_000)] {
        let model = chatgpt
            .model(id)
            .expect("GPT-6.2 should be available offline");
        assert_eq!(model.context_window, Some(context_window));
        assert_eq!(
            model
                .thinking_level_map
                .as_ref()
                .and_then(|map| map.map(ReasoningEffort::Max)),
            Some(serde_json::json!("max"))
        );
    }
    for id in ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"] {
        assert_eq!(chatgpt.model(id).unwrap().context_window, Some(272_000));
    }
    let astra = chatgpt
        .model("gpt-6-astra")
        .expect("GPT-6 Astra should be available offline");
    assert_eq!(astra.name.as_deref(), Some("GPT-6 Astra"));
    assert_eq!(astra.context_window, Some(272_000));
    assert_eq!(astra.max_output_tokens, Some(128_000));
    assert!(astra.supports_image_input());
    assert!(astra.capabilities.tool_use);
    assert!(astra.capabilities.thinking);
    assert_eq!(
        astra
            .thinking_level_map
            .as_ref()
            .and_then(|map| map.map(ReasoningEffort::Max)),
        Some(serde_json::json!("max"))
    );

    for (id, name) in [
        ("gpt-6-luna", "GPT-6 Luna"),
        ("gpt-6-sol", "GPT-6 Sol"),
        ("gpt-6.1-sol", "GPT-6.1 Sol"),
    ] {
        let model = chatgpt
            .model(id)
            .expect("GPT-6 model should be available offline");
        assert_eq!(model.name.as_deref(), Some(name));
        assert_eq!(model.context_window, Some(272_000));
        assert_eq!(model.max_output_tokens, Some(128_000));
        assert!(model.supports_image_input());
        assert!(model.capabilities.tool_use);
        assert!(model.capabilities.thinking);
        assert_eq!(
            model
                .thinking_level_map
                .as_ref()
                .and_then(|map| map.map(ReasoningEffort::Max)),
            Some(serde_json::json!("max"))
        );
    }
}

#[test]
fn builtin_cache_hint_policies_are_conservative() {
    let registry = ProviderRegistry::builtin();
    for (provider, expected) in [
        (
            "anthropic",
            crate::ProviderCacheHintPolicy::anthropic_messages(),
        ),
        ("openai", crate::ProviderCacheHintPolicy::openai_api()),
        (
            "openrouter",
            crate::ProviderCacheHintPolicy::sticky_session(),
        ),
        ("chatgpt", crate::ProviderCacheHintPolicy::chatgpt_responses()),
        ("ollama", crate::ProviderCacheHintPolicy::disabled()),
    ] {
        assert_eq!(registry.provider(provider).unwrap().cache_hints, expected);
    }
}

#[test]
fn thinking_level_map_reports_selectable_efforts() {
    let map = ThinkingLevelMap::from_effort_values(["high", "max"]);

    assert!(!map.supports_effort(ReasoningEffort::Off));
    assert!(!map.supports_effort(ReasoningEffort::Low));
    assert!(map.supports_effort(ReasoningEffort::High));
    assert!(!map.supports_effort(ReasoningEffort::XHigh));
    assert!(map.supports_effort(ReasoningEffort::Max));

    let explicit_map = ThinkingLevelMap::from_effort_values(["none", "high"]);
    assert!(explicit_map.supports_effort(ReasoningEffort::Off));
    assert!(explicit_map.supports_effort(ReasoningEffort::High));
    assert!(!explicit_map.supports_effort(ReasoningEffort::XHigh));
    assert!(!explicit_map.supports_effort(ReasoningEffort::Max));
}
#[test]
fn explicit_cache_hints_are_not_replaced_by_model_api_default() {
    let mut provider = catalog_provider("acme", "gpt-5.5");
    provider.cache_hints = crate::ProviderCacheHintPolicy::disabled();
    provider.cache_hints_configured = true;
    std::sync::Arc::make_mut(&mut provider.models)[0].api_format = Some(ApiFormat::OpenAiResponses);
    let registry = ProviderRegistry::with_configured([provider]);
    let auth = AuthStore::no_credentials();

    let resolved = registry
        .resolve_model("acme", "gpt-5.5", &auth)
        .expect("configured catalog model should resolve");

    assert_eq!(
        resolved.cache_hints,
        crate::ProviderCacheHintPolicy::disabled()
    );
}

#[test]
fn resolved_model_keeps_catalog_id_and_exposes_api_model_id() {
    let mut provider = catalog_provider("acme", "gpt-5.4-fast");
    provider.headers.push(HeaderSpec {
        name: "x-provider".to_string(),
        value: "base".to_string(),
    });
    std::sync::Arc::make_mut(&mut provider.models)[0].api_model_id = Some("gpt-5.4".to_string());
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .headers
        .push(HeaderSpec {
            name: "x-mode".to_string(),
            value: "fast".to_string(),
        });
    let registry = ProviderRegistry::with_configured([provider]);
    let auth = AuthStore::no_credentials();

    let resolved = registry
        .resolve_model("acme", "gpt-5.4-fast", &auth)
        .expect("configured mode model should resolve");

    assert_eq!(resolved.model_id(), "gpt-5.4-fast");
    assert_eq!(resolved.api_model_id(), "gpt-5.4");
    assert_eq!(resolved.headers.len(), 2);
    assert!(
        resolved
            .headers
            .iter()
            .any(|header| header.name == "x-mode")
    );
}

#[test]
fn unknown_model_resolution_fails_without_catalog_entry() {
    let registry = ProviderRegistry::with_configured([catalog_provider("openai", "gpt-5.5")]);
    let auth = AuthStore::no_credentials();

    let error = registry
        .resolve_model("openai", "gpt-6", &auth)
        .unwrap_err()
        .to_string();

    assert!(error.contains("Unknown model"));
    assert!(error.contains("gpt-6"));
}

#[test]
fn custom_provider_specs_replace_builtin_models() {
    let registry = ProviderRegistry::with_configured([catalog_provider("openai", "local-default")]);
    let provider = registry.provider("openai").unwrap();

    assert_eq!(provider.base_url, "https://example.test/v1");
    assert!(provider.model("gpt-4o").is_none());
    assert!(provider.model("local-default").is_some());
}

#[test]
fn auth_resolution_handles_required_optional_and_none() {
    let mut required = catalog_provider("openai", "gpt-5.5");
    required.auth = AuthRequirement::Required;
    let mut optional = required.clone();
    optional.id = "optional".to_string();
    optional.auth = AuthRequirement::Optional;
    let mut none = required.clone();
    none.id = "none".to_string();
    none.auth = AuthRequirement::None;
    let registry = ProviderRegistry::with_configured([required, optional, none]);
    let empty = AuthStore::no_credentials();

    assert!(registry.resolve_model("openai", "gpt-5.5", &empty).is_err());
    assert!(matches!(
        registry
            .resolve_model("optional", "gpt-5.5", &empty)
            .unwrap()
            .auth,
        ResolvedAuth::None
    ));
    assert!(matches!(
        registry
            .resolve_model("none", "gpt-5.5", &empty)
            .unwrap()
            .auth,
        ResolvedAuth::None
    ));
}
#[test]
fn resolved_provider_metadata_overrides_transport_placeholders() {
    let mut provider = catalog_provider("resolved", "catalog-model");
    provider.api_format = ApiFormat::OpenAiResponses;
    std::sync::Arc::make_mut(&mut provider.models)[0].api_model_id = Some("wire-model".to_string());
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .capabilities
        .vision = true;
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .capabilities
        .thinking = true;
    provider.cache_hints = crate::ProviderCacheHintPolicy::openai_responses();
    provider.cache_hints_configured = true;
    let registry = ProviderRegistry::with_configured([provider]);
    let resolved = registry
        .resolve_model("resolved", "catalog-model", &AuthStore::no_credentials())
        .expect("model should resolve");

    let built = ProviderRegistry::build_provider(&resolved);

    assert_eq!(built.name(), "resolved");
    assert_eq!(built.context_window("ignored"), 128_000);
    assert!(built.capabilities("ignored").vision);
    assert!(built.capabilities("ignored").thinking);
    assert_eq!(built.cache_hint_policy(), resolved.cache_hints);
}

#[test]
fn chatgpt_provider_requires_oauth_credentials() {
    let mut chatgpt = catalog_provider("chatgpt", "gpt-5.5");
    chatgpt.api_format = ApiFormat::ChatGptResponses;
    chatgpt.credential_kind = CredentialKind::OAuth;
    chatgpt.auth = AuthRequirement::Required;
    let registry = ProviderRegistry::with_configured([chatgpt]);
    let mut auth = AuthStore::no_credentials();

    let missing = registry.resolve_model("chatgpt", "gpt-5.5", &auth);
    assert!(missing.unwrap_err().to_string().contains("OAuth"));

    auth.insert_provider_key("chatgpt", "sk-platform-key");
    let api_key = registry.resolve_model("chatgpt", "gpt-5.5", &auth);
    assert!(api_key.unwrap_err().to_string().contains("OAuth"));
}

#[test]
fn builtin_chatgpt_fallback_model_resolves_with_oauth() {
    let registry = ProviderRegistry::builtin();
    let mut auth = AuthStore::no_credentials();
    auth.insert_provider_credential(
        "chatgpt",
        ProviderCredential::oauth(
            "access-token",
            "refresh-token",
            1_900_000_000_000,
            Some("account-123".to_string()),
        ),
    );

    let resolved = registry
        .resolve_model("chatgpt", "gpt-6-astra", &auth)
        .expect("GPT-6 Astra should resolve from the offline fallback");

    assert_eq!(resolved.api_format, ApiFormat::ChatGptResponses);
    assert_eq!(resolved.model.name.as_deref(), Some("GPT-6 Astra"));
}

#[test]
fn api_key_providers_reject_oauth_credentials() {
    let mut openai = catalog_provider("openai", "gpt-5.5");
    openai.auth = AuthRequirement::Required;
    let registry = ProviderRegistry::with_configured([openai]);
    let mut auth = AuthStore::no_credentials();
    auth.insert_provider_credential(
        "openai",
        ProviderCredential::oauth(
            "access-token",
            "refresh-token",
            1_800_000_000_000,
            Some("account-123".to_string()),
        ),
    );

    let error = registry
        .resolve_model("openai", "gpt-5.5", &auth)
        .unwrap_err()
        .to_string();

    assert!(error.contains("API key"));
    assert!(error.contains("not OAuth"));
}

#[test]
fn debug_redacts_auth_store_and_header_values() {
    let mut auth = AuthStore::no_credentials();
    auth.insert_provider_key("openai", "sk-secret");
    let auth_debug = format!("{auth:?}");

    assert!(auth_debug.contains("openai"));
    assert!(!auth_debug.contains("sk-secret"));

    let header = HeaderSpec {
        name: "Authorization".to_string(),
        value: "Bearer secret".to_string(),
    };
    let header_debug = format!("{header:?}");

    assert!(header_debug.contains("Authorization"));
    assert!(header_debug.contains("(...)"));
    assert!(!header_debug.contains("Bearer secret"));
}

#[test]
fn registry_model_lookup_preserves_model_ids_with_slashes() {
    let registry = ProviderRegistry::with_configured([catalog_provider(
        "together",
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    )]);
    let provider = registry.provider("together").unwrap();

    assert!(
        provider
            .model("meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo")
            .is_some()
    );
    assert!(
        provider
            .model("together/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo")
            .is_some()
    );
}

#[test]
fn configured_providers_follow_builtins_in_name_order() {
    let named = |id: &str, name: &str| ProviderSpec {
        name: name.to_string(),
        ..catalog_provider(id, "model")
    };
    let builtin = ProviderRegistry::builtin()
        .providers()
        .iter()
        .map(|provider| provider.id.clone())
        .collect::<Vec<_>>();

    for supplied in [
        vec![
            named("zeta", "Zeta"),
            named("openai", "OpenAI (API)"),
            named("alpha", "alpha"),
            named("beta", "Beta"),
        ],
        vec![
            named("beta", "Beta"),
            named("alpha", "alpha"),
            named("zeta", "Zeta"),
            named("openai", "OpenAI (API)"),
        ],
    ] {
        let registry = ProviderRegistry::with_configured(supplied);
        let ids = registry
            .providers()
            .iter()
            .map(|provider| provider.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids[..builtin.len()], builtin, "built-ins keep their order");
        assert_eq!(ids[builtin.len()..], ["alpha", "beta", "zeta"]);
    }
}
