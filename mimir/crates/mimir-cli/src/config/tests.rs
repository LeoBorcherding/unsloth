use super::*;

use super::hooks::project_hooks_path;

use mimir_memory::AGENT_DIR_ENV;
use mimir_tools::web_search::WebSearchProvider;
use std::{fs, sync::Mutex, time::Duration};

use crate::session::ThinkingEffort;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &Path) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: these tests serialize all reads and writes for this env var.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: these tests serialize all reads and writes for this env var.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn load_trusted_settings_for_test(cwd: &Path) -> (MimirSettings, Vec<String>) {
    ConfigStore::from_env().load_settings_with_project(cwd, true)
}

#[test]
fn settings_paths_respect_agent_dir_env() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    assert_eq!(ConfigStore::from_env().agent_dir(), tempdir.path());
    assert_eq!(
        ConfigStore::from_env().settings_path(),
        tempdir.path().join("settings.json")
    );

    assert_eq!(
        ConfigStore::from_env().usage_journal_path(),
        tempdir.path().join("usage.jsonl")
    );
    assert_eq!(
        ConfigStore::from_env().auth_path(),
        tempdir.path().join("auth.json")
    );
    assert_eq!(
        ConfigStore::from_env().models_path(),
        tempdir.path().join("models.json")
    );
    assert_eq!(
        ConfigStore::from_env().hooks_path(),
        tempdir.path().join("hooks.json")
    );
}

#[test]
fn configured_hooks_load_global_and_trusted_project_files() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join("agent");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);
    let store = ConfigStore::from_env();

    fs::write(
        store.hooks_path(),
        r#"{"hooks":{"PreToolUse":[{"name":"global-guard","matcher":"^shell$","command":"echo global"}]}}"#,
    )
    .expect("global hooks should be written");
    fs::write(
        project_hooks_path(&cwd),
        r#"{"hooks":{"PostToolUse":[{"name":"project-audit","command":"echo project"}]}}"#,
    )
    .expect("project hooks should be written");

    let catalog = store.hook_catalog(&cwd, true);
    let hooks = catalog.processes();
    let warnings = catalog.warnings;

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(hooks.len(), 2);
    assert_eq!(hooks[0].name(), "global-guard");
    assert_eq!(hooks[1].name(), "project-audit");
}

#[test]
fn configured_hooks_skip_untrusted_project_file() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join("agent");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);
    fs::write(
        project_hooks_path(&cwd),
        r#"{"hooks":{"PreToolUse":[{"name":"project-guard","command":"echo project"}]}}"#,
    )
    .expect("project hooks should be written");

    let catalog = ConfigStore::from_env().hook_catalog(&cwd, false);
    let hooks = catalog.processes();
    let warnings = catalog.warnings;

    assert!(hooks.is_empty());
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("not trusted"));
}

#[test]
fn malformed_hooks_file_warns_without_hiding_valid_hooks() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join("agent");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);
    let store = ConfigStore::from_env();

    fs::write(store.hooks_path(), r#"{"hooks":[]}"#).expect("bad hooks should be written");
    fs::write(
        project_hooks_path(&cwd),
        r#"{"hooks":{"PreToolUse":[{"name":"project-guard","command":"echo project"}]}}"#,
    )
    .expect("project hooks should be written");

    let catalog = store.hook_catalog(&cwd, true);
    let hooks = catalog.processes();
    let warnings = catalog.warnings;

    assert_eq!(hooks.len(), 1);
    assert_eq!(hooks[0].name(), "project-guard");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("Ignoring hooks file"));
}

#[test]
fn missing_settings_and_auth_load_defaults() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    let (settings, setting_warnings) = load_trusted_settings_for_test(&cwd);
    let (auth, auth_warnings) = ConfigStore::from_env().load_auth();

    assert_eq!(settings, MimirSettings::default());
    assert_eq!(settings.web_search_provider, WebSearchProvider::Parallel);
    assert!(setting_warnings.is_empty());
    assert!(auth.is_empty());
    assert!(auth_warnings.is_empty());
}

#[test]
fn removed_web_search_providers_are_invalid_settings() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();

    for provider in ["keyless", "auto", "perplexity", "brave"] {
        fs::write(
            store.settings_path(),
            json!({"runtime": {"webSearchProvider": provider}}).to_string(),
        )
        .expect("settings should be written");
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);
        assert_eq!(settings.web_search_provider, WebSearchProvider::Parallel);
        assert_eq!(
            warnings,
            vec![format!(
                "Ignoring runtime.webSearchProvider: unknown provider {provider:?}"
            )]
        );
    }
}

#[test]
fn project_settings_override_global_settings() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    let agent_dir = tempdir.path().join("agent");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);

    fs::write(
        ConfigStore::from_env().settings_path(),
        r#"{"runtime":{"webSearchProvider":"exa"}}"#,
    )
    .expect("global settings should be written");
    fs::write(
        project_settings_path(&cwd),
        r#"{"model":{"thinkingEffort":"low"},"runtime":{"webSearchProvider":"firecrawl"}}"#,
    )
    .expect("project settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(settings.thinking_effort, ThinkingEffort::Low);
    assert_eq!(settings.web_search_provider, WebSearchProvider::Firecrawl);
}

#[test]
fn saved_web_search_provider_applies_to_session_config() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();

    store
        .save_global_web_search_provider(WebSearchProvider::Exa)
        .expect("settings should be saved");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    let session = crate::session::SessionConfig::for_cwd(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(settings.web_search_provider, WebSearchProvider::Exa);
    assert_eq!(session.web_search_provider, WebSearchProvider::Exa);
}

#[test]
fn unknown_settings_do_not_change_effective_configuration() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();
    let base = serde_json::json!({
        "defaultProvider": "openai",
        "defaultModel": "main-model",
        "model": {"thinkingEffort": "low"},
        "summaryModel": {"provider": "openai", "model": "summary-model", "thinkingEffort": "medium"}
    });
    fs::write(store.settings_path(), base.to_string()).unwrap();
    let (expected, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty());

    for value in [
        serde_json::Value::Null,
        serde_json::json!(false),
        serde_json::json!("text"),
        serde_json::json!({"nested": [null, 7, true]}),
        serde_json::json!([1, 2, 3]),
    ] {
        let mut document = base.clone();
        document["arbitraryUnknownSetting"] = value;
        let encoded = document.to_string();
        fs::write(store.settings_path(), &encoded).unwrap();
        let (settings, warnings) = load_trusted_settings_for_test(&cwd);
        assert_eq!(settings, expected, "unknown setting changed configuration");
        assert!(warnings.is_empty(), "unknown setting produced {warnings:?}");
        let session = crate::session::SessionConfig::for_cwd(&cwd);
        assert_eq!(session.default_provider, expected.default_provider);
        assert_eq!(session.default_model, expected.default_model);
        assert_eq!(session.thinking_effort, expected.thinking_effort);
        assert_eq!(session.summary_model, expected.summary_model);
        assert_eq!(fs::read_to_string(store.settings_path()).unwrap(), encoded);
    }
}

#[test]
fn summary_model_settings_parse_and_survive_unrelated_save() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();
    fs::write(
        store.settings_path(),
        r#"{"summaryModel":{"provider":"openai","model":"gpt-summary","thinkingEffort":"medium"},"unrelated":{"kept":true}}"#,
    )
    .expect("settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty());
    let summary = settings.summary_model.expect("summary model should parse");
    assert_eq!(summary.provider, "openai");
    assert_eq!(summary.model, "gpt-summary");
    assert_eq!(summary.thinking_effort, Some(ThinkingEffort::Medium));

    store
        .save_global_thinking_effort(ThinkingEffort::Low)
        .expect("unrelated setting should save");
    let saved: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(store.settings_path()).expect("settings should remain readable"),
    )
    .expect("settings should remain valid JSON");
    assert_eq!(
        saved["summaryModel"],
        serde_json::json!({
            "provider":"openai",
            "model":"gpt-summary",
            "thinkingEffort":"medium"
        })
    );
    assert_eq!(saved["unrelated"]["kept"], true);
}

#[test]
fn unknown_settings_survive_unrelated_save() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();
    let document = serde_json::json!({
        "arbitraryUnknownSetting": {"kept": true},
        "futureSetting": false,
        "optionalSetting": null
    });
    fs::write(store.settings_path(), document.to_string()).unwrap();
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert_eq!(settings, MimirSettings::default());
    assert!(warnings.is_empty());

    store
        .save_global_thinking_effort(ThinkingEffort::Low)
        .unwrap();
    let saved: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(store.settings_path()).unwrap()).unwrap();
    for key in [
        "arbitraryUnknownSetting",
        "futureSetting",
        "optionalSetting",
    ] {
        assert_eq!(
            saved[key], document[key],
            "save changed unknown setting {key}"
        );
    }
    assert_eq!(saved["model"]["thinkingEffort"], "low");
}

#[test]
fn malformed_summary_override_preserves_inherited_settings_and_null_clears_it() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(cwd.join(".mimir")).expect("project config dir should be created");
    let agent_dir = tempdir.path().join("agent");
    fs::create_dir_all(&agent_dir).expect("agent config dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, &agent_dir);
    fs::write(
        ConfigStore::from_env().settings_path(),
        r#"{"summaryModel":{"provider":"openai","model":"global-summary","thinkingEffort":"high"}}"#,
    )
    .expect("global settings should be written");
    fs::write(
        project_settings_path(&cwd),
        r#"{"summaryModel":{"provider":"openai"}}"#,
    )
    .expect("project settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    let summary = settings
        .summary_model
        .expect("malformed project override should preserve global summary settings");
    assert_eq!(summary.model, "global-summary");
    assert_eq!(summary.thinking_effort, Some(ThinkingEffort::High));
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("summaryModel.model is required"));

    fs::write(project_settings_path(&cwd), r#"{"summaryModel":null}"#).unwrap();
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(settings.summary_model.is_none());
    assert!(warnings.is_empty());
}

#[test]
fn invalid_summary_model_shape_warns_and_uses_default() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().settings_path(),
        r#"{"summaryModel":{"provider":"openai"}}"#,
    )
    .expect("settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(settings.summary_model.is_none());
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("summaryModel.model is required"));
}

#[test]
fn saved_default_and_models_json_provider_reload() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();

    fs::write(
            ConfigStore::from_env().models_path(),
            r#"{"providers":{"ollama":{"name":"Ollama","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"none","models":{"qwen2.5-coder:7b":{"name":"Qwen","limit":{"context":128000},"input":["text"]}}}}}"#,
        )
        .expect("models should be written");
    store
        .save_global_default_model("ollama", "qwen2.5-coder:7b")
        .expect("default model should save");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(settings.default_provider.as_deref(), Some("ollama"));
    assert_eq!(settings.default_model.as_deref(), Some("qwen2.5-coder:7b"));
    let provider = settings
        .custom_providers
        .get("ollama")
        .expect("provider should load");
    assert_eq!(provider.base_url, "http://localhost:11434/v1");
    assert_eq!(provider.models[0].id, "qwen2.5-coder:7b");
    assert_eq!(provider.models[0].name.as_deref(), Some("Qwen"));
    assert_eq!(provider.models[0].context_window, Some(128_000));
    assert_eq!(
        provider.cache_hints,
        mimir_provider::ProviderCacheHintPolicy::disabled()
    );
}

#[test]
fn models_json_provider_cache_hints_are_explicit_opt_in() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"llama":{"name":"llama.cpp","baseUrl":"http://localhost:8080/v1","api":"openai-chat-completions","auth":"none","cacheHints":{"sessionId":true,"localCachePrompt":true},"models":{"qwen":{}}}}}"#,
    )
    .expect("models should be written");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let provider = settings
        .custom_providers
        .get("llama")
        .expect("provider should load");
    assert_eq!(
        provider.cache_hints,
        mimir_provider::ProviderCacheHintPolicy {
            enabled: true,
            prompt_cache_key: false,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: true,
            prompt_cache_breakpoint: false,
        }
    );
}

#[test]
fn models_json_model_api_override_infers_responses_cache_hints() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"anyllm":{"name":"AnyLLM","baseUrl":"http://localhost:8000/v1","api":"openai-chat-completions","auth":"none","models":{"gpt-5.5":{"api":"openai-responses","reasoning":true}}}}}"#,
    )
    .expect("models should be written");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let provider = settings
        .custom_providers
        .get("anyllm")
        .expect("provider should load");
    let model = provider.model("gpt-5.5").expect("model should load");
    assert!(model.capabilities.caching);

    let registry = mimir_provider::registry::ProviderRegistry::with_configured(
        settings.custom_providers.values().cloned(),
    );
    let resolved = registry
        .resolve_model(
            "anyllm",
            "gpt-5.5",
            &mimir_provider::registry::AuthStore::no_credentials(),
        )
        .expect("model should resolve");
    assert_eq!(
        resolved.cache_hints,
        mimir_provider::ProviderCacheHintPolicy::openai_responses()
    );
}

#[test]
fn models_json_model_body_params_load() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"vllm":{"name":"vLLM","baseUrl":"http://localhost:8111/v1","api":"openai-chat-completions","auth":"none","models":{"qwen3.6-27b-fp8":{"bodyParams":{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.0}}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let model = &settings.custom_providers["vllm"].models[0];
    assert_eq!(model.body_params["temperature"], serde_json::json!(0.6));
    assert_eq!(model.body_params["top_p"], serde_json::json!(0.95));
    assert_eq!(model.body_params["top_k"], serde_json::json!(20));
    assert_eq!(model.body_params["min_p"], serde_json::json!(0.0));
}

#[test]
fn models_json_provider_credential_kind_defaults_and_overrides() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"api":{"name":"API","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"required","models":{"model-a":{}}},"oauth":{"name":"OAuth","baseUrl":"https://example.test","api":"chatgpt-responses","auth":"required","credential":"oauth","models":{"model-b":{}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(
        settings.custom_providers["api"].credential_kind,
        mimir_provider::registry::CredentialKind::ApiKey
    );
    assert_eq!(
        settings.custom_providers["oauth"].credential_kind,
        mimir_provider::registry::CredentialKind::OAuth
    );
}

#[test]
fn models_json_reasoning_toggle_rejects_unencoded_budget_metadata() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"alibaba-cn":{"name":"Alibaba","baseUrl":"https://dashscope.aliyuncs.com/compatible-mode/v1","api":"openai-chat-completions","auth":"required","models":{"qwen3.7-max":{"reasoning":true,"reasoningOptions":[{"type":"toggle"},{"type":"budget_tokens","max":262144}],"toolCall":true,"input":["text"]}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("budget_tokens requires")),
        "{warnings:?}"
    );
    assert!(!settings.custom_providers.contains_key("alibaba-cn"));
}

#[test]
fn models_json_budget_only_reasoning_rejects_unknown_endpoint_encoding() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"vllm":{"name":"vLLM","baseUrl":"http://localhost:8111/v1","api":"openai-chat-completions","auth":"none","models":{"qwen3.6-27b-fp8":{"reasoning":true,"reasoningOptions":[{"type":"budget_tokens","max":262144}],"toolCall":true}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("budget_tokens requires")),
        "{warnings:?}"
    );
    assert!(!settings.custom_providers.contains_key("vllm"));
}

#[test]
fn models_dev_empty_reasoning_options_do_not_invent_request_controls() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();

    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "acme": {
                "id": "acme",
                "name": "Acme",
                "env": ["ACME_API_KEY"],
                "api": "https://api.acme.test/v1",

                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "reasoning-only": {
                        "name": "Reasoning Only",
                        "reasoning": true,
                        "reasoning_options": [],
                        "tool_call": true,
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "limit": { "context": 128_000, "output": 8_192 }
                    }
                }
            }
        }),
        "test models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let model = &settings.custom_providers["acme"].models[0];
    assert!(model.capabilities.thinking);
    assert!(!model.thinking_toggle);
    assert!(model.thinking_level_map.is_none());
}

fn models_dev_reasoning_effort_values_ignore_null_entries() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();

    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "sarvam": {
                "id": "sarvam",
                "name": "Sarvam",
                "env": ["SARVAM_API_KEY"],
                "api": "https://api.sarvam.test/v1",

                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "sarvam-105b": {
                        "name": "Sarvam 105B",
                        "reasoning": true,
                        "reasoning_options": [{ "type": "effort", "values": [null, "low", "medium", "high"] }],
                        "tool_call": true,
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "limit": { "context": 128_000, "output": 8_192 }
                    }
                }
            }
        }),
        "test models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let model = &settings.custom_providers["sarvam"].models[0];
    let map = model
        .thinking_level_map
        .as_ref()
        .expect("effort values should produce a thinking map");
    assert!(!map.supports_effort(mimir_provider::registry::ReasoningEffort::Off));
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Low)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        Some("low")
    );
    assert!(!map.supports_effort(mimir_provider::registry::ReasoningEffort::Minimal));
}

#[expect(
    clippy::too_many_lines,
    reason = "one catalog fixture verifies cross-provider normalization behavior"
)]
fn models_dev_catalog_normalizes_core_providers_and_reasoning_maps() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();
    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "openai": {
                "id": "openai",
                "name": "OpenAI",
                "env": ["OPENAI_API_KEY"],
                "api": null,
                "npm": "@ai-sdk/openai",
                "models": {
                    "gpt-5.5": {
                        "name": "GPT 5.5",

                        "provider": { "npm": "@ai-sdk/anthropic" },
                        "reasoning": true,
                        "reasoning_options": [{ "type": "effort", "values": ["minimal", "low", "medium", "high"] }],
                        "tool_call": true,
                        "modalities": { "input": ["text", "image"], "output": ["text"] },
                        "limit": { "context": 128_000, "output": 8192 }
                    }
                }
            },
            "anthropic": {
                "id": "anthropic",
                "name": "Anthropic",
                "env": ["ANTHROPIC_API_KEY"],
                "api": null,
                "models": {
                    "claude-haiku-4-5": {
                        "name": "Claude Haiku 4.5",
                        "reasoning": true,
                        "reasoning_options": [{ "type": "budget_tokens", "min": 1024 }],
                        "tool_call": true,
                        "modalities": { "input": ["text", "image"], "output": ["text"] },
                        "limit": { "context": 200_000, "output": 8192 }
                    }
                }
            },
            "google": {
                "id": "google",
                "name": "Google",
                "env": ["GEMINI_API_KEY"],
                "api": null,
                "models": {
                    "gemini-3.1-pro-preview": {
                        "name": "Gemini 3.1 Pro Preview",
                        "reasoning": true,
                        "reasoning_options": [{ "type": "effort", "values": ["low", "medium", "high"] }],
                        "tool_call": true,
                        "modalities": { "input": ["text", "image"], "output": ["text"] },
                        "limit": { "context": 1_048_576, "output": 65_536 }
                    }
                }
            },
            "openrouter": {
                "id": "openrouter",
                "name": "OpenRouter",
                "env": ["OPENROUTER_API_KEY"],
                "api": "https://openrouter.ai/api/v1",
                "models": {
                    "z-ai/glm-5.2": {
                        "name": "GLM 5.2",
                        "reasoning": true,
                        "reasoning_options": [{ "type": "effort", "values": ["high", "max"] }],
                        "tool_call": true,
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "limit": { "context": 1_000_000, "output": 131_072 }
                    }
                }
            },
            "minimax": {
                "id": "minimax",
                "name": "MiniMax",
                "env": ["MINIMAX_API_KEY"],
                "api": "https://api.minimax.test/anthropic/v1",
                "npm": "@ai-sdk/anthropic",
                "models": {
                    "minimax-m3": {
                        "name": "MiniMax M3",
                        "reasoning": true,
                        "reasoning_options": [{ "type": "toggle" }],
                        "tool_call": true,
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "limit": { "context": 256_000, "output": 32_000 }
                    }
                }
            }
        }),
        "test models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let openai = &settings.custom_providers["openai"];
    assert_eq!(openai.base_url, "https://api.openai.com/v1");
    assert_eq!(
        openai.api_format,
        mimir_provider::registry::ApiFormat::OpenAiResponses
    );
    assert_eq!(openai.models[0].max_output_tokens, Some(8_192));
    assert!(openai.models[0].supports_image_input());

    assert!(openai.models[0].api_format.is_none());
    assert!(openai.models[0].capabilities.thinking);

    assert!(
        settings.custom_providers["anthropic"].models[0]
            .capabilities
            .thinking
    );
    assert!(
        settings.custom_providers["google"].models[0]
            .capabilities
            .thinking
    );
    assert_eq!(
        settings.custom_providers["minimax"].api_format,
        mimir_provider::registry::ApiFormat::AnthropicMessages
    );

    let openrouter_model = &settings.custom_providers["openrouter"].models[0];
    let map = openrouter_model
        .thinking_level_map
        .as_ref()
        .expect("glm effort map should be derived from catalog values");
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Low)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        None
    );
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Max)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        Some("max")
    );
}

fn models_dev_providers_with_implicit_urls_are_normalized() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();

    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "vercel": {
                "id": "vercel",
                "name": "Vercel AI Gateway",
                "env": ["AI_GATEWAY_API_KEY"],
                "api": null,
                "npm": "@ai-sdk/gateway",
                "models": { "anthropic/claude-sonnet-4.5": {} }
            },
            "venice": {
                "id": "venice",
                "name": "Venice AI",
                "env": ["VENICE_API_KEY"],
                "api": null,
                "npm": "venice-ai-sdk-provider",
                "models": { "venice-uncensored": {} }
            },
            "v0": {
                "id": "v0",
                "name": "v0",
                "env": ["V0_API_KEY"],
                "api": null,
                "npm": "@ai-sdk/vercel",
                "models": { "v0-1.5-md": {} }
            },
            "togetherai": {
                "id": "togetherai",
                "name": "Together AI",
                "env": ["TOGETHER_API_KEY"],
                "api": null,
                "npm": "@ai-sdk/togetherai",
                "models": { "meta-llama/Llama-3.3-70B-Instruct-Turbo": {} }
            }
        }),
        "test models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let vercel = &settings.custom_providers["vercel"];
    assert_eq!(vercel.base_url, "https://ai-gateway.vercel.sh/v1");
    assert_eq!(
        vercel.api_format,
        mimir_provider::registry::ApiFormat::OpenAiChatCompletions
    );
    let venice = &settings.custom_providers["venice"];
    assert_eq!(venice.base_url, "https://api.venice.ai/api/v1");
    assert_eq!(
        venice.api_format,
        mimir_provider::registry::ApiFormat::OpenAiChatCompletions
    );

    let v0 = &settings.custom_providers["v0"];
    assert_eq!(v0.base_url, "https://api.v0.dev/v1");
    assert_eq!(
        v0.api_format,
        mimir_provider::registry::ApiFormat::OpenAiChatCompletions
    );

    let together = &settings.custom_providers["togetherai"];
    assert_eq!(together.base_url, "https://api.together.xyz/v1");
    assert_eq!(
        together.api_format,
        mimir_provider::registry::ApiFormat::OpenAiChatCompletions
    );
}

fn models_dev_names_only_name_providers_mimir_does_not_know() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();
    let model = serde_json::json!({
        "gpt-5.5": {
            "tool_call": true,
            "modalities": { "input": ["text"], "output": ["text"] },
            "limit": { "context": 128_000, "output": 8192 }
        }
    });
    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "openai": { "id": "openai", "name": "OpenAI", "api": null, "models": model },
            "acme": {
                "id": "acme",
                "name": "Acme Cloud",
                "api": "https://acme.example/v1",
                "npm": "@ai-sdk/openai-compatible",
                "models": model
            },
            "togetherai": { "id": "togetherai", "name": "Together AI", "api": null, "models": model }
        }),
        "models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(settings.custom_providers["openai"].name, "OpenAI (API)");
    assert_eq!(settings.custom_providers["acme"].name, "Acme Cloud");
    assert_eq!(
        settings.custom_providers["togetherai"].name, "Together AI",
        "an alias of a built-in provider is a separate row and keeps its own name"
    );
}

fn models_dev_models_are_listed_newest_first() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();
    let model = |release_date: serde_json::Value| {
        serde_json::json!({
            "release_date": release_date,
            "tool_call": true,
            "modalities": { "input": ["text"], "output": ["text"] },
            "limit": { "context": 128_000, "output": 8192 }
        })
    };
    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "openai": {
                "id": "openai",
                "api": null,
                "models": {
                    "gpt-old": model(serde_json::json!("2024-05-13")),
                    "gpt-undated": model(serde_json::Value::Null),
                    "gpt-new": model(serde_json::json!("2026-10-26")),
                    "gpt-mid": model(serde_json::json!("2025-08"))
                }
            }
        }),
        "models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let ids = settings.custom_providers["openai"]
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(ids, ["gpt-new", "gpt-mid", "gpt-old", "gpt-undated"]);
}

fn models_dev_unknown_transport_provider_is_silently_skipped() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();

    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "future-provider": {
                "name": "Future Provider",
                "api": "https://future.example/v1",
                "npm": "@future/unknown-transport",
                "models": { "future-model": {} }
            }
        }),
        "test models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(!settings.custom_providers.contains_key("future-provider"));
    assert!(warnings.is_empty());
}

fn models_dev_catalog_projects_experimental_modes_as_models() {
    let mut settings = MimirSettings::default();
    let mut warnings = Vec::new();
    super::provider_models::apply_models_dev_provider_fixture(
        &serde_json::json!({
            "acme": {
                "id": "acme",
                "name": "Acme",
                "env": ["ACME_API_KEY"],
                "api": "https://api.acme.test/v1",

                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "gpt-5.4": {
                        "name": "GPT 5.4",
                        "reasoning": true,
                        "tool_call": true,
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "limit": { "context": 1_050_000, "output": 128_000 },
                        "experimental": {
                            "modes": {
                                "fast": {
                                    "provider": {
                                        "headers": { "x-mode": "fast" },
                                        "body": { "service_tier": "priority" }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }),
        "test models.dev",
        &mut settings,
        &mut warnings,
    );

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let provider = &settings.custom_providers["acme"];
    assert!(provider.model("gpt-5.4").is_some());
    let fast = provider
        .model("gpt-5.4-fast")
        .expect("mode should be projected as a model");
    assert_eq!(fast.name.as_deref(), Some("GPT 5.4 Fast"));
    assert_eq!(fast.api_model_id.as_deref(), Some("gpt-5.4"));
    assert_eq!(fast.headers[0].name, "x-mode");
    assert_eq!(fast.headers[0].value, "fast");
    assert_eq!(
        fast.body_params.get("service_tier"),
        Some(&serde_json::json!("priority"))
    );
}

#[test]
fn models_dev_normalization_table() {
    let cases: [(&str, fn()); 8] = [
        (
            "models_dev_models_are_listed_newest_first",
            models_dev_models_are_listed_newest_first,
        ),
        (
            "models_dev_names_only_name_providers_mimir_does_not_know",
            models_dev_names_only_name_providers_mimir_does_not_know,
        ),
        (
            "models_dev_empty_reasoning_options_do_not_invent_request_controls",
            models_dev_empty_reasoning_options_do_not_invent_request_controls,
        ),
        (
            "models_dev_reasoning_effort_values_ignore_null_entries",
            models_dev_reasoning_effort_values_ignore_null_entries,
        ),
        (
            "models_dev_catalog_normalizes_core_providers_and_reasoning_maps",
            models_dev_catalog_normalizes_core_providers_and_reasoning_maps,
        ),
        (
            "models_dev_providers_with_implicit_urls_are_normalized",
            models_dev_providers_with_implicit_urls_are_normalized,
        ),
        (
            "models_dev_unknown_transport_provider_is_silently_skipped",
            models_dev_unknown_transport_provider_is_silently_skipped,
        ),
        (
            "models_dev_catalog_projects_experimental_modes_as_models",
            models_dev_catalog_projects_experimental_modes_as_models,
        ),
    ];
    for (label, run) in cases {
        assert!(
            std::panic::catch_unwind(run).is_ok(),
            "models-dev-normalization-table case `{label}` failed"
        );
    }
}

#[test]
fn local_models_json_overrides_catalog_model_metadata() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    fs::create_dir_all(tempdir.path().join("cache")).expect("cache dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_dev_cache_path(),
        r#"{"providers":{"openai":{"id":"openai","name":"OpenAI","env":["OPENAI_API_KEY"],"api":null,"models":{"gpt-5.5":{"name":"GPT 5.5","reasoning":false,"tool_call":false,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":128000,"output":8192}}}}},"models":{}}"#,
    )
    .expect("models.dev cache should be written");
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"openai":{"models":{"gpt-5.5":{"limit":{"context":1050000,"output":65536},"input":["text","image"],"reasoning":true,"reasoningOptions":[{"type":"effort","values":["minimal","low","medium","high","xhigh"]}],"toolCall":true}}}}}"#,
    )
    .expect("models override should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let model = settings.custom_providers["openai"]
        .models
        .iter()
        .find(|model| model.id == "gpt-5.5")
        .expect("model should load");
    assert_eq!(model.context_window, Some(1_050_000));
    assert_eq!(model.max_output_tokens, Some(65_536));
    assert!(model.supports_image_input());
    assert!(model.capabilities.tool_use);
    assert!(model.capabilities.thinking);
    assert_eq!(
        model
            .thinking_level_map
            .as_ref()
            .and_then(|map| map.map(mimir_provider::registry::ReasoningEffort::XHigh))
            .as_ref()
            .and_then(serde_json::Value::as_str),
        Some("xhigh")
    );
}

#[test]
fn local_model_row_patches_only_matching_catalog_model() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"chatgpt":{"models":{"gpt-5.6-luna":{"limit":{"context":300000}}}}}}"#,
    )
    .expect("partial model row should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let chatgpt = &settings.custom_providers["chatgpt"];
    let luna = chatgpt
        .model("gpt-5.6-luna")
        .expect("patched model should remain available");
    assert_eq!(luna.context_window, Some(300_000));
    assert!(luna.capabilities.thinking);
    assert!(luna.thinking_level_map.is_some());
    assert_eq!(
        chatgpt
            .model("gpt-5.6-sol")
            .and_then(|model| model.context_window),
        Some(272_000)
    );
}

#[test]
fn repeated_loads_share_catalog_providers_without_leaking_local_overrides() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    fs::create_dir_all(tempdir.path().join("cache")).expect("cache dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let cache = ConfigStore::from_env().models_dev_cache_path();
    fs::write(
        &cache,
        r#"{"providers":{
            "openai":{"id":"openai","name":"OpenAI","env":["OPENAI_API_KEY"],"api":null,"models":{"gpt-5.5":{"name":"GPT 5.5","reasoning":false,"tool_call":true,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":128000,"output":8192}}}},
            "empty":{"id":"empty","name":"Empty","env":[],"api":"https://empty.test/v1","npm":"@ai-sdk/openai-compatible","models":{}}
        },"models":{}}"#,
    )
    .expect("models.dev cache should be written");
    // A settled stamp lets later loads reuse the parsed document.
    fs::File::options()
        .write(true)
        .open(&cache)
        .and_then(|file| {
            file.set_modified(std::time::SystemTime::now() - std::time::Duration::from_mins(1))
        })
        .expect("cache stamp should settle");
    let context = |settings: &MimirSettings| {
        settings.custom_providers["openai"]
            .model("gpt-5.5")
            .and_then(|model| model.context_window)
    };
    let empty_warning =
        "models.dev cache provider 'empty': models must contain at least one model".to_string();

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"openai":{"models":{"gpt-5.5":{"limit":{"context":300000}}}}}}"#,
    )
    .expect("models override should be written");
    let (overridden, warnings) = load_trusted_settings_for_test(&cwd);
    assert_eq!(warnings, std::slice::from_ref(&empty_warning));
    assert_eq!(context(&overridden), Some(300_000));

    fs::remove_file(ConfigStore::from_env().models_path()).expect("override should be removed");
    let (catalog_only, warnings) = load_trusted_settings_for_test(&cwd);
    assert_eq!(warnings, [empty_warning]);
    assert_eq!(context(&catalog_only), Some(128_000));
    assert_eq!(context(&overridden), Some(300_000));
}

#[test]
fn local_models_json_reasoning_override_preserves_catalog_effort_map() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    fs::create_dir_all(tempdir.path().join("cache")).expect("cache dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_dev_cache_path(),
        r#"{"providers":{"openai":{"id":"openai","name":"OpenAI","env":["OPENAI_API_KEY"],"api":null,"models":{"gpt-5.5":{"name":"GPT 5.5","reasoning":true,"reasoning_options":[{"type":"effort","values":["none","low","medium","high","xhigh"]}],"tool_call":true,"modalities":{"input":["text","image","pdf"],"output":["text"]},"limit":{"context":1050000,"output":128000}}}}},"models":{}}"#,
    )
    .expect("models.dev cache should be written");
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"openai":{"defaultModel":"gpt-5.5","models":{"gpt-5.5":{"limit":{"context":272000},"reasoning":true}}}}}"#,
    )
    .expect("models override should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let provider = &settings.custom_providers["openai"];
    assert_eq!(provider.default_model, "gpt-5.5");
    let model = provider.model("gpt-5.5").expect("model should load");
    assert!(model.api_format.is_none());
    assert_eq!(model.context_window, Some(272_000));
    assert_eq!(model.max_output_tokens, Some(128_000));
    assert!(model.supports_image_input());
    assert!(model.capabilities.tool_use);
    assert!(model.capabilities.thinking);
    let map = model
        .thinking_level_map
        .as_ref()
        .expect("catalog effort values should be inherited");
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Off)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        Some("none")
    );
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::XHigh)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        Some("xhigh")
    );
}

#[test]
fn local_models_json_limit_override_preserves_unspecified_catalog_fields() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    fs::create_dir_all(tempdir.path().join("cache")).expect("cache dir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_dev_cache_path(),
        r#"{"providers":{"openai":{"id":"openai","name":"OpenAI","env":["OPENAI_API_KEY"],"api":null,"models":{"gpt-5.5":{"name":"GPT 5.5","reasoning":false,"tool_call":false,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":128000,"output":8192}}}}},"models":{}}"#,
    )
    .expect("models.dev cache should be written");
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"openai":{"models":{"gpt-5.5":{"limit":{"context":1050000}}}}}}"#,
    )
    .expect("models override should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let model = settings.custom_providers["openai"]
        .models
        .iter()
        .find(|model| model.id == "gpt-5.5")
        .expect("model should load");
    assert_eq!(model.context_window, Some(1_050_000));
    assert_eq!(model.max_output_tokens, Some(8_192));
}

#[test]
fn local_thinking_level_map_uses_exact_declared_values() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"zai":{"name":"Z.ai","baseUrl":"https://api.z.ai/v1","api":"openai-chat-completions","auth":"required","models":{"glm-5.2":{"reasoning":true,"thinkingLevelMap":{"off":null,"minimal":null,"low":"high","medium":"high","high":"high","max":"max"}}}}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let map = settings.custom_providers["zai"].models[0]
        .thinking_level_map
        .as_ref()
        .expect("thinking map should load");
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Off),
        None
    );
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Minimal)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        None
    );
    assert_eq!(
        map.map(mimir_provider::registry::ReasoningEffort::Max)
            .as_ref()
            .and_then(serde_json::Value::as_str),
        Some("max")
    );
}

#[test]
fn models_dev_local_load_accepts_valid_stale_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    fs::write(
        &cache_path,
        r#"{"providers":{"openai":{"name":"cached"}},"models":{}}"#,
    )
    .expect("cache should be written");
    let options =
        super::models_dev::ModelsDevOptions::for_test(cache_path).with_ttl(Duration::ZERO);
    let mut warnings = Vec::new();

    let value = super::models_dev::load_local_catalog(&options, &mut warnings)
        .expect("valid stale cache should load synchronously");

    assert!(warnings.is_empty());
    assert_eq!(value.providers()["openai"]["name"], "cached");
}

#[test]
fn models_dev_local_load_parses_an_unchanged_cache_once() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    let write = |name: &str| {
        fs::write(
            &cache_path,
            format!(r#"{{"providers":{{"openai":{{"name":"{name}"}}}},"models":{{}}}}"#),
        )
        .expect("cache should be written");
    };
    let set_modified = |modified: std::time::SystemTime| {
        fs::File::options()
            .write(true)
            .open(&cache_path)
            .and_then(|file| file.set_modified(modified))
            .expect("cache mtime should be set");
    };
    let load = || {
        let options = super::models_dev::ModelsDevOptions::for_test(cache_path.clone());
        let mut warnings = Vec::new();
        let catalog = super::models_dev::load_local_catalog(&options, &mut warnings)
            .expect("cache should load");
        assert!(warnings.is_empty(), "{warnings:?}");
        catalog.providers()["openai"]["name"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    // A file modified moments ago may be rewritten within the same mtime tick,
    // so it is not remembered: a same-length rewrite with an identical stamp
    // is still seen.
    write("fresh");
    let recent = fs::metadata(&cache_path).unwrap().modified().unwrap();
    assert_eq!(load(), "fresh");
    write("newer");
    set_modified(recent);
    assert_eq!(load(), "newer");

    write("first");
    let modified = std::time::SystemTime::now() - Duration::from_secs(3600);
    set_modified(modified);
    assert_eq!(load(), "first");

    // Same length and restored mtime: the parsed catalog is reused, not re-read.
    write("other");
    set_modified(modified);
    assert_eq!(load(), "first");

    // A changed file is parsed again.
    set_modified(modified + Duration::from_secs(1));
    assert_eq!(load(), "other");
}

#[test]
fn models_dev_local_load_rejects_malformed_and_absent_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let malformed_path = tempdir.path().join("malformed.json");
    fs::write(&malformed_path, r#"{"openai":{"name":"legacy"}}"#).expect("cache should be written");
    let mut malformed_warnings = Vec::new();

    let malformed = super::models_dev::load_local_catalog(
        &super::models_dev::ModelsDevOptions::for_test(malformed_path),
        &mut malformed_warnings,
    );
    let absent = super::models_dev::load_local_catalog(
        &super::models_dev::ModelsDevOptions::for_test(tempdir.path().join("absent.json")),
        &mut Vec::new(),
    );

    assert!(malformed.is_none());
    assert_eq!(malformed_warnings.len(), 1);
    assert!(absent.is_none());
}

#[tokio::test]
async fn models_dev_refresh_atomically_replaces_stale_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    fs::write(
        &cache_path,
        r#"{"providers":{"openai":{"name":"stale"}},"models":{}}"#,
    )
    .expect("cache should be written");
    let options = super::models_dev::ModelsDevOptions::for_test(cache_path.clone())
        .with_url("https://models.example.test/catalog.json")
        .with_ttl(Duration::ZERO);
    let cancellation = tokio_util::sync::CancellationToken::new();

    let snapshot =
        super::models_dev::refresh_models_dev_catalog_with_fetch(&options, &cancellation, |url| {
            assert_eq!(url, "https://models.example.test/catalog.json");
            async { Ok(r#"{"providers":{"openai":{"name":"fresh"}},"models":{}}"#.to_string()) }
        })
        .await
        .expect("refresh should succeed");

    assert!(snapshot.is_some());
    assert!(fs::read_to_string(&cache_path).unwrap().contains("fresh"));
    assert!(fs::read_dir(tempdir.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn models_dev_post_commit_sync_failure_reports_warning_and_keeps_new_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    fs::write(
        &cache_path,
        r#"{"providers":{"openai":{"name":"stale"}},"models":{}}"#,
    )
    .expect("cache should be written");
    let value = serde_json::json!({
        "providers": {"openai": {"name": "fresh"}},
        "models": {}
    });

    let warning = super::json_io::write_atomic_with_parent_sync(&cache_path, &value, |_| {
        Err(std::io::Error::other("injected directory sync failure"))
    })
    .expect("committed replacement should still succeed")
    .expect("directory sync failure should be reported");

    assert!(warning.contains("injected directory sync failure"));
    assert!(fs::read_to_string(&cache_path).unwrap().contains("fresh"));
}

#[test]
fn failed_atomic_replacement_preserves_existing_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    let missing_source = tempdir.path().join("missing.tmp");
    let stale = r#"{"providers":{"openai":{"name":"stale"}},"models":{}}"#;
    fs::write(&cache_path, stale).expect("cache should be written");

    let result = mimir_memory::atomic_file::replace(&missing_source, &cache_path);

    assert!(result.is_err());
    assert_eq!(fs::read_to_string(cache_path).unwrap(), stale);
}

#[tokio::test]
async fn models_dev_refresh_cancels_while_waiting_for_cache_lock() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    let lock_path = cache_path.with_extension("json.lock");
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .expect("lock file should open");
    lock.lock().expect("test should hold cache lock");
    let options =
        super::models_dev::ModelsDevOptions::for_test(cache_path).with_ttl(Duration::ZERO);
    let cancellation = tokio_util::sync::CancellationToken::new();
    let cancellation_trigger = cancellation.clone();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        cancellation_trigger.cancel();
    });

    let result = super::models_dev::refresh_models_dev_catalog_with_fetch(
        &options,
        &cancellation,
        |_| async { panic!("refresh must not fetch while another process holds the lock") },
    )
    .await;
    cancel_task
        .await
        .expect("cancellation task should complete");

    assert_eq!(result.unwrap_err(), "models.dev refresh cancelled");
}

#[tokio::test]
async fn failed_and_timed_out_refreshes_preserve_stale_cache() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cache_path = tempdir.path().join("models.dev.catalog.json");
    let stale = r#"{"providers":{"openai":{"name":"stale"}},"models":{}}"#;
    fs::write(&cache_path, stale).expect("cache should be written");
    let cancellation = tokio_util::sync::CancellationToken::new();
    let failed_options =
        super::models_dev::ModelsDevOptions::for_test(cache_path.clone()).with_ttl(Duration::ZERO);

    let failed = super::models_dev::refresh_models_dev_catalog_with_fetch(
        &failed_options,
        &cancellation,
        |_| async { Err("network down".to_string()) },
    )
    .await;
    assert_eq!(failed.unwrap_err(), "network down");
    assert_eq!(fs::read_to_string(&cache_path).unwrap(), stale);

    let timeout_options = failed_options.with_timeout(Duration::from_millis(5));
    let timed_out = super::models_dev::refresh_models_dev_catalog_with_fetch(
        &timeout_options,
        &cancellation,
        |_| async {
            std::future::pending::<()>().await;
            Ok(String::new())
        },
    )
    .await;
    assert!(timed_out.unwrap_err().contains("timed out"));
    assert_eq!(fs::read_to_string(cache_path).unwrap(), stale);
}

#[tokio::test]
async fn models_dev_fetch_disabled_never_calls_fetcher() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let options = super::models_dev::ModelsDevOptions::for_test(
        tempdir.path().join("missing-models.dev.catalog.json"),
    )
    .with_disable_fetch(true);
    let cancellation = tokio_util::sync::CancellationToken::new();

    let value = super::models_dev::refresh_models_dev_catalog_with_fetch(
        &options,
        &cancellation,
        |_| async { panic!("disabled fetch should not fetch") },
    )
    .await
    .expect("disabled refresh should succeed");

    assert!(value.is_none());
}

#[test]
fn models_json_provider_without_base_url_or_base_spec_is_skipped_quietly() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"ollama-cloud":{"models":{"glm-5.3-flash":{}}},"ollama":{"name":"Ollama","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"none","models":{"qwen":{}}}}}"#,
    )
    .expect("models should be written");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(!settings.custom_providers.contains_key("ollama-cloud"));
    assert!(settings.custom_providers.contains_key("ollama"));
}

#[test]
fn malformed_env_keys_and_headers_reject_provider() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
            ConfigStore::from_env().models_path(),
            r#"{"providers":{"bad-env":{"name":"Bad Env","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"required","env":["GOOD_KEY",7],"models":{"model-a":{}}},"bad-header":{"name":"Bad Header","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"none","headers":{"X-Provider":false},"models":{"model-b":{}}}}}"#,
        )
        .expect("models should be written");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(settings.custom_providers.is_empty());
    assert_eq!(warnings.len(), 2);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("env[1] must be a non-empty string"))
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("header 'X-Provider' must be a non-empty string"))
    );
}

#[test]
fn malformed_settings_fall_back_without_rewriting_file() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let path = ConfigStore::from_env().settings_path();
    fs::write(&path, "{bad json").expect("bad settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert_eq!(settings, MimirSettings::default());
    assert_eq!(fs::read_to_string(path).unwrap(), "{bad json");
    assert_eq!(warnings.len(), 1);
}

#[test]
fn malformed_auth_falls_back_and_is_not_rewritten_on_save() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let path = ConfigStore::from_env().auth_path();
    fs::write(&path, "{bad json").expect("bad auth should be written");

    let (auth, warnings) = ConfigStore::from_env().load_auth();
    let save_error = ConfigStore::from_env()
        .save_provider_api_key("openrouter", "sk-test")
        .unwrap_err();

    assert!(auth.is_empty());
    assert_eq!(warnings.len(), 1);
    assert!(save_error.to_string().contains("failed to parse"));
    assert_eq!(fs::read_to_string(path).unwrap(), "{bad json");
}

#[test]
fn malformed_auth_provider_entry_warns_without_hiding_valid_keys() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().auth_path(),
        r#"{"openrouter":{"type":"api_key","key":"sk-test"},"broken":{"type":"api_key","key":7}}"#,
    )
    .expect("auth should be written");

    let (auth, warnings) = ConfigStore::from_env().load_auth();

    assert!(matches!(
        auth.get("openrouter"),
        Some(ProviderCredential::ApiKey(key)) if key.key() == "sk-test"
    ));
    assert!(!auth.contains_key("broken"));

    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("broken"));
    assert!(warnings[0].contains("invalid"));
}

#[test]
fn xhigh_thinking_effort_loads_from_settings() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().settings_path(),
        r#"{"model":{"thinkingEffort":"xhigh"}}"#,
    )
    .expect("settings should be written");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(settings.thinking_effort, ThinkingEffort::XHigh);
}

#[test]
fn auth_key_persists_and_loads() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");
    let (auth, warnings) = ConfigStore::from_env().load_auth();

    assert!(warnings.is_empty());
    assert!(matches!(
        auth.get("openrouter"),
        Some(ProviderCredential::ApiKey(key)) if key.key() == "sk-test"
    ));
}

#[test]
fn oauth_auth_persists_and_loads() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_provider_credential(
            "chatgpt",
            &ProviderCredential::oauth(
                "access-token",
                "refresh-token",
                1_800_000_000_000,
                Some("account-123".to_string()),
            ),
        )
        .expect("auth should save");

    let (auth, warnings) = ConfigStore::from_env().load_auth();

    assert!(warnings.is_empty());
    assert!(matches!(
        auth.get("chatgpt"),
        Some(ProviderCredential::OAuth(credential))
            if credential.access() == "access-token"
                && credential.refresh() == "refresh-token"
                && credential.expires() == 1_800_000_000_000
                && credential.account_id() == Some("account-123")
    ));
}

#[test]
fn auth_and_default_helpers_update_files() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    let provider_id = "ollama";
    ConfigStore::from_env()
        .save_provider_api_key(provider_id, "sk-test")
        .expect("auth should save");
    ConfigStore::from_env()
        .save_global_default_model(provider_id, "model-a")
        .expect("default should save");

    ConfigStore::from_env()
        .remove_provider_api_key(provider_id)
        .expect("auth should remove");
    ConfigStore::from_env()
        .clear_global_default_model()
        .expect("default should clear");

    let (settings, setting_warnings) = load_trusted_settings_for_test(&cwd);
    let (auth, auth_warnings) = ConfigStore::from_env().load_auth();
    assert!(setting_warnings.is_empty());
    assert!(auth_warnings.is_empty());
    assert!(!auth.contains_key(provider_id));
    assert_eq!(settings.default_provider, None);
    assert_eq!(settings.default_model, None);
}

#[test]
fn hidden_models_toggle_in_settings() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    assert!(
        ConfigStore::from_env()
            .toggle_hidden_model("openrouter", "anthropic/claude-sonnet-4.5")
            .unwrap()
    );
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty());
    assert_eq!(
        settings.hidden_models.get("openrouter"),
        Some(&vec!["anthropic/claude-sonnet-4.5".to_string()])
    );

    assert!(
        !ConfigStore::from_env()
            .toggle_hidden_model("openrouter", "anthropic/claude-sonnet-4.5")
            .unwrap()
    );
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty());
    assert!(settings.hidden_models.is_empty());
}

#[test]
fn save_custom_provider_writes_models_without_api_key() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"custom-local":{"apiKey":"old-key"}}}"#,
    )
    .expect("old models should be written");

    ConfigStore::from_env()
        .save_custom_provider(
            "custom-local",
            "Local",
            "http://localhost:11434/v1",
            AuthRequirement::Required,
            Some("model-a"),
            &[mimir_provider::DiscoveredModel {
                id: "model-a".into(),
                metadata: mimir_provider::DiscoveredModelMetadata::default(),
            }],
        )
        .expect("custom provider should save");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let provider = settings.custom_providers.get("custom-local").unwrap();
    assert_eq!(provider.name, "Local");
    assert_eq!(provider.models[0].id, "model-a");
    assert!(
        !fs::read_to_string(ConfigStore::from_env().models_path())
            .unwrap()
            .contains("apiKey")
    );
}

#[test]
fn canonical_portable_metadata_matches_unique_suffix_and_filters_non_chat_models() {
    let models = serde_json::json!({
        "deepseek/deepseek-v4-pro": {
            "name": "DeepSeek V4 Pro",
            "reasoning": true,
            "tool_call": true,
            "modalities": { "input": ["text"], "output": ["text"] },
            "limit": { "context": 1_000_000, "output": 384_000 }
        },
        "acme/embed": {
            "name": "Embed",
            "tool_call": false,
            "modalities": { "input": ["text"], "output": ["embedding"] }
        }
    });
    let models = super::provider_models::CanonicalModels::new(
        models.as_object().expect("fixture must be an object"),
    );

    let model = models
        .model("deepseek-v4-pro")
        .expect("unique suffix should match");

    assert_eq!(model.id, "deepseek-v4-pro");
    assert_eq!(model.name.as_deref(), Some("DeepSeek V4 Pro"));
    assert_eq!(model.context_window, Some(1_000_000));
    assert_eq!(model.max_output_tokens, Some(384_000));
    assert!(model.capabilities.thinking);
    assert!(model.capabilities.tool_use);
    assert!(model.thinking_level_map.is_none());
    assert!(!model.thinking_toggle);
    for id in [
        "dashscope/deepseek-v4-pro",
        "proxy/deepseek/deepseek-v4-pro",
        "dashscope/DeepSeek-V4-Pro",
    ] {
        let matched = models
            .model(id)
            .expect("unique model name should match through proxy namespaces");
        assert_eq!(matched.id, id, "preserve the proxy's API model ID");
        assert_eq!(matched.context_window, model.context_window);
        assert_eq!(matched.capabilities, model.capabilities);
        assert!(matched.thinking_level_map.is_none());
    }
    for id in [
        "dashscope/deepseek-v4-flash",
        "dashscope/deepseek-v4-pro:free",
        "dashscope/",
    ] {
        assert!(models.model(id).is_none());
    }
    assert!(
        models.model("embed").is_none(),
        "non-text/tool models must not be materialized"
    );

    let ambiguous = serde_json::json!({
        "one/shared": {
            "tool_call": true,
            "modalities": { "output": ["text"] }
        },
        "two/shared": {
            "tool_call": true,
            "modalities": { "output": ["text"] }
        }
    });
    let ambiguous = super::provider_models::CanonicalModels::new(ambiguous.as_object().unwrap());
    assert!(ambiguous.model("proxy/shared").is_none());
    assert!(
        ambiguous.model("one/shared").is_some(),
        "exact identity takes precedence over ambiguous names"
    );
    assert!(ambiguous.model("shared").is_none());
}

#[test]
fn provider_discovery_materializes_safe_canonical_models_and_replaces_listings() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path());
    fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
    fs::write(
        store.models_dev_cache_path(),
        r#"{"providers":{"alibaba":{"id":"alibaba","name":"Alibaba","env":["DASHSCOPE_API_KEY"],"api":"https://dashscope-intl.aliyuncs.com/compatible-mode/v1","npm":"@ai-sdk/openai-compatible","models":{"deepseek-v4-flash-0731":{"name":"Flash","tool_call":true,"modalities":{"input":["text"],"output":["text"]}}}}},"models":{"deepseek/deepseek-v4-pro":{"name":"DeepSeek V4 Pro","reasoning":true,"tool_call":true,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":1000000,"output":384000}},"acme/embed":{"name":"Embed","tool_call":false,"modalities":{"input":["text"],"output":["embedding"]}}}}"#,
    )
    .expect("catalog should be written");
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let provider = settings.custom_providers["alibaba"].clone();

    store
        .replace_discovered_provider_models(
            &provider,
            [
                mimir_provider::DiscoveredModel {
                    id: "deepseek-v4-pro".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
                mimir_provider::DiscoveredModel {
                    id: "embed".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                },
            ],
        )
        .expect("listing should be cached");
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let provider = &settings.custom_providers["alibaba"];
    let discovered = provider
        .model("deepseek-v4-pro")
        .expect("safe canonical model should materialize");
    assert_eq!(discovered.context_window, Some(1_000_000));
    assert!(provider.model("embed").is_none());
    assert!(
        !store.models_path().exists(),
        "discovery must not mutate models.json"
    );

    store
        .replace_discovered_provider_models(provider, Vec::new())
        .expect("successful empty listing should replace the cached set");
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert!(
        settings.custom_providers["alibaba"]
            .model("deepseek-v4-pro")
            .is_none()
    );
}

#[test]
fn local_model_metadata_remains_final_over_canonical_fallback() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path());
    fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
    fs::write(
        store.models_dev_cache_path(),
        r#"{"providers":{"alibaba":{"id":"alibaba","name":"Alibaba","env":[],"api":"https://example.test/v1","npm":"@ai-sdk/openai-compatible","models":{"old":{"tool_call":true,"modalities":{"output":["text"]}}}}},"models":{"deepseek/deepseek-v4-pro":{"name":"DeepSeek V4 Pro","reasoning":true,"tool_call":true,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":1000000,"output":384000}}}}"#,
    )
    .unwrap();
    fs::write(
        store.models_path(),
        r#"{"providers":{"alibaba":{"models":{"deepseek-v4-pro":{"limit":{"context":372000}}}}}}"#,
    )
    .unwrap();

    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let model = settings.custom_providers["alibaba"]
        .model("deepseek-v4-pro")
        .expect("local row should inherit canonical metadata");
    assert_eq!(model.name.as_deref(), Some("DeepSeek V4 Pro"));
    assert_eq!(model.context_window, Some(372_000));
    assert_eq!(model.max_output_tokens, Some(384_000));
}

#[test]
fn malformed_settings_and_auth_are_not_rewritten_by_new_mutators() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(ConfigStore::from_env().settings_path(), "{bad settings")
        .expect("bad settings should be written");
    fs::write(ConfigStore::from_env().auth_path(), "{bad auth")
        .expect("bad auth should be written");

    assert!(
        ConfigStore::from_env()
            .clear_global_default_model()
            .is_err()
    );
    assert!(
        ConfigStore::from_env()
            .toggle_hidden_model("openrouter", "anthropic/claude-sonnet-4.5")
            .is_err()
    );
    assert!(
        ConfigStore::from_env()
            .remove_provider_api_key("openrouter")
            .is_err()
    );

    assert_eq!(
        fs::read_to_string(ConfigStore::from_env().settings_path()).unwrap(),
        "{bad settings"
    );
    assert_eq!(
        fs::read_to_string(ConfigStore::from_env().auth_path()).unwrap(),
        "{bad auth"
    );
}

#[test]
fn malformed_models_warns_without_rewriting_file() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    fs::write(ConfigStore::from_env().models_path(), "{bad models")
        .expect("bad models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    let save_error = ConfigStore::from_env()
        .save_custom_provider(
            "custom-local",
            "Local",
            "http://localhost:11434/v1",
            AuthRequirement::None,
            Some("manual"),
            &[],
        )
        .unwrap_err();

    assert!(settings.custom_providers.is_empty());
    assert_eq!(warnings.len(), 1);
    assert!(save_error.to_string().contains("failed to parse"));
    assert_eq!(
        fs::read_to_string(ConfigStore::from_env().models_path()).unwrap(),
        "{bad models"
    );
}

#[cfg(unix)]
#[test]
fn auth_file_is_user_only_on_unix() {
    use std::os::unix::fs::PermissionsExt;

    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_provider_api_key("openrouter", "sk-test")
        .expect("auth should save");

    let mode = fs::metadata(ConfigStore::from_env().auth_path())
        .expect("auth metadata should load")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
}

#[test]
fn subagent_settings_round_trip_in_global_settings() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path());
    let expected = SubagentSettings {
        enabled: true,
        widget_mode: AgentWidgetMode::Background,
        max_concurrent: 6,
    };

    store
        .save_global_subagent_settings(&expected)
        .expect("subagent settings should save");
    let (settings, warnings) = store.load_global_settings();

    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(settings.subagents, expected);

    let saved: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(store.settings_path()).expect("settings should be readable"),
    )
    .expect("settings should be valid JSON");
    assert!(saved.pointer("/subagents/defaultTimeoutSeconds").is_none());
}

#[test]
fn subagent_and_web_tools_are_off_until_enabled() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path());
    let (settings, _) = store.load_global_settings();
    assert!(!settings.subagents.enabled);
    assert!(!settings.web_tools);

    fs::write(
        store.settings_path(),
        r#"{"subagents":{"enabled":true},"runtime":{"webTools":true}}"#,
    )
    .expect("settings should be written");
    let (settings, warnings) = store.load_global_settings();
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert!(settings.subagents.enabled);
    assert!(settings.web_tools);
}
