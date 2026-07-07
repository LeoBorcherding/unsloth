use super::*;

#[test]
fn builtin_registry_resolves_current_providers() {
    let registry = ProviderRegistry::builtin();
    let mut auth = AuthStore::no_credentials();
    auth.insert_provider_key("openai", "key");
    auth.insert_provider_key("anthropic", "key");
    auth.insert_provider_key("google", "key");

    auth.insert_provider_credential(
        "chatgpt",
        ProviderCredential::oauth(
            "access-token",
            "refresh-token",
            1_800_000_000_000,
            Some("account-123".to_string()),
        ),
    );

    assert_eq!(
        registry
            .resolve_model("openai", "gpt-5.4-2026-03-05", &auth)
            .unwrap()
            .api_format,
        ApiFormat::OpenAiResponses
    );
    assert_eq!(
        registry
            .resolve_model("anthropic", "claude-sonnet-4-6", &auth)
            .unwrap()
            .api_format,
        ApiFormat::AnthropicMessages
    );
    assert_eq!(
        registry
            .resolve_model("google", "gemini-3.1-pro-preview", &auth)
            .unwrap()
            .api_format,
        ApiFormat::GoogleGenerativeAi
    );
    let chatgpt = registry
        .resolve_model("chatgpt", "gpt-5.5", &auth)
        .expect("chatgpt should resolve with OAuth credentials");
    assert_eq!(chatgpt.api_format, ApiFormat::ChatGptResponses);
    assert!(matches!(
        chatgpt.auth,
        ResolvedAuth::OAuth { account_id: Some(ref account_id), .. } if account_id == "account-123"
    ));
}

#[test]
fn builtin_cache_hint_policies_are_conservative() {
    let registry = ProviderRegistry::builtin();

    assert_eq!(
        registry.provider("anthropic").unwrap().cache_hints,
        crate::ProviderCacheHintPolicy::anthropic_messages()
    );
    assert_eq!(
        registry.provider("openai").unwrap().cache_hints,
        crate::ProviderCacheHintPolicy::openai_responses()
    );
    assert_eq!(
        registry.provider("openrouter").unwrap().cache_hints,
        crate::ProviderCacheHintPolicy::sticky_session()
    );
    assert_eq!(
        registry.provider("chatgpt").unwrap().cache_hints,
        crate::ProviderCacheHintPolicy::chatgpt_responses()
    );
    assert_eq!(
        registry.provider("ollama").unwrap().cache_hints,
        crate::ProviderCacheHintPolicy::disabled()
    );
}

#[test]
fn custom_provider_specs_replace_builtin_models() {
    let custom = ProviderSpec {
        id: "openai".to_string(),
        name: "OpenAI Proxy".to_string(),
        base_url: "http://localhost:8080/v1".to_string(),
        api_format: ApiFormat::OpenAiChatCompletions,

        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: crate::ProviderCacheHintPolicy::disabled(),
        default_model: "local-default".to_string(),
        models: vec![ModelSpec {
            id: "local-default".to_string(),
            name: Some("Local Default".to_string()),
            context_window: Some(64_000),
            ..ModelSpec::new("local-default")
        }],
    };

    let registry = ProviderRegistry::with_configured([custom]);
    let provider = registry.provider("openai").unwrap();

    assert_eq!(provider.name, "OpenAI Proxy");
    assert!(provider.model("gpt-4o").is_none());
    assert!(provider.model("local-default").is_some());
}

#[test]
fn auth_resolution_handles_required_optional_and_none() {
    let required = ProviderRegistry::builtin()
        .provider("openai")
        .unwrap()
        .clone();
    let mut optional = required.clone();
    optional.id = "optional".to_string();
    optional.auth = AuthRequirement::Optional;
    let mut none = required.clone();
    none.id = "none".to_string();
    none.auth = AuthRequirement::None;
    let registry = ProviderRegistry::with_configured([optional, none]);
    let empty = AuthStore::no_credentials();

    assert!(registry.resolve_model("openai", "gpt-4o", &empty).is_err());
    assert!(matches!(
        registry
            .resolve_model("optional", "gpt-4o", &empty)
            .unwrap()
            .auth,
        ResolvedAuth::None
    ));
    assert!(matches!(
        registry
            .resolve_model("none", "gpt-4o", &empty)
            .unwrap()
            .auth,
        ResolvedAuth::None
    ));
}

#[test]
fn chatgpt_provider_requires_oauth_credentials() {
    let registry = ProviderRegistry::builtin();
    let mut auth = AuthStore::no_credentials();

    let missing = registry.resolve_model("chatgpt", "gpt-5.5", &auth);
    assert!(missing.unwrap_err().to_string().contains("OAuth"));

    auth.insert_provider_key("chatgpt", "sk-platform-key");
    let api_key = registry.resolve_model("chatgpt", "gpt-5.5", &auth);
    assert!(api_key.unwrap_err().to_string().contains("OAuth"));
}

#[test]
fn api_key_providers_reject_oauth_credentials() {
    let registry = ProviderRegistry::builtin();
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
        .resolve_model("openai", "gpt-5.4-2026-03-05", &auth)
        .unwrap_err()
        .to_string();

    assert!(error.contains("API key"));
    assert!(error.contains("not OAuth"));
}

#[test]
fn chatgpt_catalog_exposes_explicit_chatgpt_models() {
    let registry = ProviderRegistry::builtin();
    let provider = registry.provider("chatgpt").unwrap();
    let models = provider
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect::<Vec<_>>();

    assert_eq!(provider.base_url, "https://chatgpt.com/backend-api");
    assert_eq!(provider.default_model, "gpt-5.5");
    assert_eq!(
        models,
        vec!["gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.3-chatgpt-spark",]
    );
    assert_eq!(provider.context_window("gpt-5.3-chatgpt-spark"), 128_000);
    assert_eq!(provider.context_window("gpt-5.5"), 1_050_000);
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
fn pricing_lookup_accepts_first_party_provider_prefix() {
    let estimate = estimate_cost("openai/gpt-4o", 1_000_000, 1_000_000).unwrap();

    assert_eq!(estimate.pricing.provider, "openai");
    assert_eq!(estimate.pricing.model, "gpt-4o");
    assert!((estimate.total_usd - 12.5).abs() < f64::EPSILON);
}

#[test]
fn registry_model_lookup_preserves_model_ids_with_slashes() {
    let registry = ProviderRegistry::builtin();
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
fn estimate_cost_unknown_model_is_none() {
    assert!(estimate_cost("custom-provider/my-model", 1_000, 1_000).is_none());
    assert!(estimate_cost("llama3.1", 1_000, 1_000).is_none());
    assert!(estimate_cost("openrouter/anthropic/claude-sonnet-4-6", 1_000, 1_000).is_none());
}
