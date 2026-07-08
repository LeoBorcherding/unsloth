use super::*;

use super::hooks::project_hooks_path;
use cersei_hooks::Hook as _;

use cersei_tools::web_search::WebSearchProvider;
use std::{fs, sync::Mutex};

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

    let (hooks, warnings) = store.load_configured_hooks(&cwd, true);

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

    let (hooks, warnings) = ConfigStore::from_env().load_configured_hooks(&cwd, false);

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

    let (hooks, warnings) = store.load_configured_hooks(&cwd, true);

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
    assert!(setting_warnings.is_empty());
    assert!(auth.is_empty());
    assert!(auth_warnings.is_empty());
}

#[test]
fn cached_models_dev_catalog_loads_into_settings() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();

    store
        .save_models_dev_catalog(MODELS_DEV_CACHE_FIXTURE)
        .expect("models.dev cache should save");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert!(!store.models_dev_catalog_is_stale());
    let registry = ProviderRegistry::from_models_dev_json(
        settings
            .models_dev_catalog
            .as_deref()
            .expect("cached catalog should load"),
    )
    .expect("cached catalog should parse");
    let model = registry
        .provider("openai")
        .and_then(|provider| provider.model("gpt-5.5"))
        .expect("cached OpenAI model should load");
    assert_eq!(model.context_window, Some(321_000));
    assert!(model.supports_image_input());
}

#[test]
fn malformed_models_dev_cache_warns_without_hiding_models_json() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());
    let store = ConfigStore::from_env();
    let cache_path = store.models_dev_catalog_path();
    fs::create_dir_all(cache_path.parent().expect("cache path should have parent"))
        .expect("cache dir should be created");
    fs::write(&cache_path, "{bad catalog").expect("bad cache should be written");
    fs::write(
        store.models_path(),
        r#"{"providers":{"local":{"name":"Local","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"none","models":[{"id":"local-model"}]}}}"#,
    )
    .expect("models file should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(settings.models_dev_catalog.is_none());
    assert!(settings.custom_providers.contains_key("local"));
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("Ignoring cached models.dev catalog"));
}

const MODELS_DEV_CACHE_FIXTURE: &str = r#"
{
  "openai": {
    "id": "openai",
    "name": "OpenAI",
    "env": ["OPENAI_API_KEY"],
    "api": "https://api.openai.com/v1",
    "models": {
      "gpt-5.5": {
        "id": "gpt-5.5",
        "name": "GPT-5.5",
        "reasoning": true,
        "reasoning_options": [{"type":"effort","values":["low","high"]}],
        "tool_call": true,
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "limit": {"context": 321000, "output": 64000},
        "cost": {"input": 1.0, "output": 2.0}
      }
    }
  }
}
"#;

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
        r#"{"model":{"contextWindowTokens":64000},"runtime":{"webSearchProvider":"exa"}}"#,
    )
    .expect("global settings should be written");
    fs::write(
        project_settings_path(&cwd),
        r#"{"model":{"thinkingEffort":"low"},"runtime":{"webSearchProvider":"perplexity"}}"#,
    )
    .expect("project settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(settings.model.context_window_tokens, Some(64_000));
    assert_eq!(settings.model.thinking_effort, ThinkingEffort::Low);
    assert_eq!(settings.web_search_provider, WebSearchProvider::Perplexity);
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
        .save_global_web_search_provider(WebSearchProvider::Brave)
        .expect("settings should be saved");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    let session = crate::session::SessionConfig::for_cwd(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(settings.web_search_provider, WebSearchProvider::Brave);
    assert_eq!(session.web_search_provider, WebSearchProvider::Brave);
}

#[test]
fn settings_load_brainstorm_mode_gate() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().settings_path(),
        r#"{"brainstormModeEnabled":false}"#,
    )
    .expect("settings should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    let session = crate::session::SessionConfig::for_cwd(&cwd);

    assert!(warnings.is_empty());
    assert!(!settings.brainstorm_mode_enabled);
    assert!(!session.brainstorm_mode_enabled);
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
            r#"{"providers":{"ollama":{"name":"Ollama","baseUrl":"http://localhost:11434/v1","api":"openai-chat-completions","auth":"none","models":[{"id":"qwen2.5-coder:7b","name":"Qwen","limit":{"context":128000},"modalities":{"input":["text"],"output":["text"]}}]}}}"#,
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
        cersei_provider::ProviderCacheHintPolicy::disabled()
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
        r#"{"providers":{"llama":{"name":"llama.cpp","baseUrl":"http://localhost:8080/v1","api":"openai-chat-completions","auth":"none","cacheHints":{"sessionId":true,"localCachePrompt":true},"models":[{"id":"qwen"}]}}}"#,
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
        cersei_provider::ProviderCacheHintPolicy {
            enabled: true,
            prompt_cache_key: false,
            session_id: true,
            system_cache_control: false,
            local_cache_prompt: true,
        }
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
        r#"{"providers":{"vllm":{"name":"vLLM","baseUrl":"http://localhost:8111/v1","api":"openai-chat-completions","auth":"none","models":[{"id":"qwen3.6-27b-fp8","bodyParams":{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.0}}]}}}"#,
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
        r#"{"providers":{"api":{"name":"API","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"required","models":[{"id":"model-a"}]},"oauth":{"name":"OAuth","baseUrl":"https://example.test","api":"chatgpt-responses","auth":"required","credential":"oauth","models":[{"id":"model-b"}]}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    assert_eq!(
        settings.custom_providers["api"].credential_kind,
        cersei_provider::registry::CredentialKind::ApiKey
    );
    assert_eq!(
        settings.custom_providers["oauth"].credential_kind,
        cersei_provider::registry::CredentialKind::OAuth
    );
}

#[test]
fn models_json_reasoning_toggle_accepts_models_dev_budget_metadata() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"alibaba-cn":{"name":"Alibaba","baseUrl":"https://dashscope.aliyuncs.com/compatible-mode/v1","api":"openai-chat-completions","auth":"required","models":[{"id":"qwen3.7-max","reasoning":true,"reasoning_options":[{"type":"toggle"},{"type":"budget_tokens","max":262144}],"tool_call":true,"modalities":{"input":["text"],"output":["text"]}}]}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let model = &settings.custom_providers["alibaba-cn"].models[0];
    assert!(model.capabilities.thinking);
    assert!(model.thinking_toggle);
    assert!(model.thinking_level_map.is_none());
}

#[test]
fn models_json_budget_only_reasoning_omits_request_effort_map() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    fs::write(
        ConfigStore::from_env().models_path(),
        r#"{"providers":{"vllm":{"name":"vLLM","baseUrl":"http://localhost:8111/v1","api":"openai-chat-completions","auth":"none","models":[{"id":"qwen3.6-27b-fp8","reasoning":true,"reasoning_options":[{"type":"budget_tokens","max":262144}],"tool_call":true}]}}}"#,
    )
    .expect("models should be written");

    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(warnings.is_empty());
    let model = &settings.custom_providers["vllm"].models[0];
    assert!(model.capabilities.thinking);
    assert!(!model.thinking_toggle);
    assert!(model.thinking_level_map.is_none());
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
            r#"{"providers":{"bad-env":{"name":"Bad Env","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"required","envKeys":["GOOD_KEY",7],"models":[{"id":"model-a"}]},"bad-header":{"name":"Bad Header","baseUrl":"https://example.test/v1","api":"openai-chat-completions","auth":"none","headers":{"X-Provider":false},"models":[{"id":"model-b"}]}}}"#,
        )
        .expect("models should be written");
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);

    assert!(settings.custom_providers.is_empty());
    assert_eq!(warnings.len(), 2);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("envKeys[1] must be a non-empty string"))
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
fn saved_model_settings_apply_to_session_config() {
    let _lock = ENV_LOCK.lock().expect("env lock should not poison");
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = tempdir.path().join("repo");
    fs::create_dir_all(&cwd).expect("repo should be created");
    let _env = EnvGuard::set(AGENT_DIR_ENV, tempdir.path());

    ConfigStore::from_env()
        .save_global_model_settings(&ModelSettings {
            context_window_tokens: Some(200_000),
            context_window_tokens_manual: true,
            ..Default::default()
        })
        .expect("model settings should save");
    let config = crate::session::SessionConfig::for_cwd(&cwd);

    assert_eq!(config.model.context_window_tokens, Some(200_000));
    assert_eq!(config.model.thinking_effort, ThinkingEffort::High);
    let raw = fs::read_to_string(ConfigStore::from_env().settings_path())
        .expect("settings should be readable");
    assert!(raw.contains(r#""thinkingEffort": "high""#));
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
    assert_eq!(settings.model.thinking_effort, ThinkingEffort::Max);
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
            .toggle_hidden_model("openrouter", "openrouter/auto")
            .unwrap()
    );
    let (settings, warnings) = load_trusted_settings_for_test(&cwd);
    assert!(warnings.is_empty());
    assert_eq!(
        settings.hidden_models.get("openrouter"),
        Some(&vec!["openrouter/auto".to_string()])
    );

    assert!(
        !ConfigStore::from_env()
            .toggle_hidden_model("openrouter", "openrouter/auto")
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
            &["model-a".to_string()],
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
            .toggle_hidden_model("openrouter", "openrouter/auto")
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
