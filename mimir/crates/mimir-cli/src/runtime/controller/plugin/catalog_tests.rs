use std::{
    collections::BTreeSet,
    process::Command,
    sync::{Arc, RwLock},
};

use mimir_plugin::session_control::{self as api, SessionControl};
use mimir_provider::registry::{ProviderCredential, ThinkingLevelMap};
use serde_json::{Value, json};

use crate::{
    config::ConfigStore,
    llm::connection,
    runtime::{RuntimeHost, SessionFrontend},
    session::SessionConfig,
};

const CHILD: &str = "MIMIR_SESSION_CATALOG_TEST_CHILD";
const ENV_KEY: &str = "MIMIR_SESSION_CATALOG_TEST_KEY";
const SECRET: &str = "catalog-regression-private-credential";

struct ContributedFixture {
    models: Arc<RwLock<Vec<mimir_provider::catalog::ModelDescriptor>>>,
}

#[async_trait::async_trait]
impl mimir_provider::catalog::ProviderFactory for ContributedFixture {
    async fn discover(&self) -> mimir_types::Result<Vec<mimir_provider::catalog::ModelDescriptor>> {
        Ok(self.models.read().unwrap().clone())
    }

    async fn start(
        &self,
        _: mimir_provider::CompletionRequest,
        _: mimir_provider::catalog::InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        unreachable!("catalog projection does not invoke the provider")
    }
}

fn contributed_model(
    id: &str,
    name: &str,
    thinking: bool,
    reasoning: ThinkingLevelMap,
) -> mimir_provider::catalog::ModelDescriptor {
    mimir_provider::catalog::ModelDescriptor {
        id: id.into(),
        name: Some(name.into()),
        context_window: Some(16_384),
        max_output_tokens: Some(512),
        capabilities: mimir_provider::ProviderCapabilities {
            thinking,
            ..Default::default()
        },
        thinking_level_map: Some(reasoning),
        thinking_toggle: false,
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
    }
}

#[test]
fn creation_uses_native_default_when_global_effort_is_not_offered() {
    check_reasoning_initialization(false);
}

#[test]
fn reopen_initializes_native_default_before_restoring_saved_selection() {
    check_reasoning_initialization(true);
}

fn check_reasoning_initialization(reopen: bool) {
    if std::env::var_os(CHILD).is_none() {
        let test = if reopen {
            "reopen_initializes_native_default_before_restoring_saved_selection"
        } else {
            "creation_uses_native_default_when_global_effort_is_not_offered"
        };
        let temp = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("runtime::controller::plugin::catalog_tests::{test}"),
                "--nocapture",
            ])
            .env_clear()
            .env("HOME", temp.path())
            .env("USERPROFILE", temp.path())
            .env("MIMIR_CODING_AGENT_DIR", temp.path().join("agent"))
            .env("MIMIR_MODELS_PATH", temp.path().join("catalog.json"))
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env(CHILD, "1")
            .current_dir(temp.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        tokio::time::timeout(
            std::time::Duration::from_secs(30),
            exercise_reasoning_initialization(reopen),
        )
        .await
        .unwrap();
    });
}

async fn reasoning_fixture(
    root: &std::path::Path,
) -> (
    RuntimeHost,
    ConfigStore,
    mimir_provider::catalog::ProviderRegistration,
) {
    let store = ConfigStore::from_agent_dir(root.join("agent"));
    std::fs::create_dir_all(store.agent_dir()).unwrap();
    std::fs::write(
        store.settings_path(),
        json!({
            "defaultProvider": "fixture-low",
            "defaultModel": "limited",
            "model": {"thinkingEffort": "high"}
        })
        .to_string(),
    )
    .unwrap();
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);
    let registration = runtime
        .model_catalog()
        .register(
            "fixture.plugin",
            "fixture-low",
            Arc::new(ContributedFixture {
                models: Arc::new(RwLock::new(vec![
                    contributed_model(
                        "limited",
                        "Limited",
                        true,
                        ThinkingLevelMap::from_effort_values(["low"]),
                    ),
                    contributed_model(
                        "saved",
                        "Saved",
                        true,
                        ThinkingLevelMap::from_effort_values(["low", "high"]),
                    ),
                ])),
            }),
        )
        .await
        .unwrap();
    (runtime, store, registration)
}

#[expect(
    clippy::too_many_lines,
    reason = "the shared scenario keeps setup, reasoning changes and reopen assertions together"
)]
async fn exercise_reasoning_initialization(reopen: bool) {
    let root = std::env::current_dir().unwrap();
    let (runtime, store, _registration) = reasoning_fixture(&root).await;
    let catalog = runtime
        .catalog(root.display().to_string(), Some(true))
        .await
        .unwrap();
    let limited = catalog
        .iter()
        .find(|provider| provider.id == "fixture-low")
        .unwrap()
        .models
        .iter()
        .find(|model| model.id == "limited")
        .unwrap();
    assert_eq!(limited.default_reasoning.as_deref(), Some("low"));
    assert!(
        matches!(&limited.reasoning, api::ReasoningControl::Levels(levels) if levels == &["low"])
    );
    assert!(matches!(
        runtime
            .create(
                root.display().to_string(),
                api::ConfigurationChange {
                    preserve_thinking: None,
                    provider: None,
                    model: None,
                    reasoning: Some("high".into()),
                    mode: None,
                },
                Some(true)
            )
            .await,
        Err(api::SessionError::Invalid(_))
    ));
    let mut change = api::ConfigurationChange {
        preserve_thinking: None,
        provider: None,
        model: None,
        reasoning: None,
        mode: None,
    };
    // Explicit valid effort makes reopening independently exercise implicit initialization.
    if reopen {
        change.reasoning = Some("low".into());
    }
    let session = runtime
        .create(root.display().to_string(), change, Some(true))
        .await
        .expect(
            "implicit selection must use the catalog's native default, not unsupported global high",
        );
    let initial = session.state().await.unwrap();
    assert_eq!(initial.configuration.model.as_deref(), Some("limited"));
    assert_eq!(initial.configuration.reasoning.as_deref(), Some("low"));
    assert!(matches!(
        session
            .configure(api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: None,
                reasoning: Some("high".into()),
                mode: None,
            })
            .await,
        Err(api::SessionError::Invalid(_))
    ));
    assert_eq!(
        session
            .state()
            .await
            .unwrap()
            .configuration
            .reasoning
            .as_deref(),
        Some("low")
    );
    if reopen {
        session
            .configure(api::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: Some("saved".into()),
                reasoning: Some("low".into()),
                mode: Some(api::Mode::Plan),
            })
            .await
            .unwrap();
    }
    session.release().await.unwrap();
    if reopen {
        let restored = runtime.open(initial.info.id, Some(true)).await.expect(
            "reopen must initialize the limited default model before restoring the saved branch",
        );
        let state = restored.state().await.unwrap();
        assert_eq!(state.configuration.model.as_deref(), Some("saved"));
        assert_eq!(state.configuration.reasoning.as_deref(), Some("low"));
        assert_eq!(state.configuration.mode, api::Mode::Plan);
        restored.release().await.unwrap();
    }
    assert_eq!(
        store.load_global_settings().0.thinking_effort,
        crate::session::ThinkingEffort::High
    );
    runtime.shutdown().await.unwrap();
}

#[test]
fn session_catalog_matches_picker_availability_without_exposing_credentials() {
    if std::env::var_os(CHILD).is_none() {
        // Keep HOME, auth, models and ambient keys isolated without mutating the
        // parallel test process, or rebuilding/replacing the CLI executable.
        let temp = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runtime::controller::plugin::catalog_tests::session_catalog_matches_picker_availability_without_exposing_credentials",
                "--nocapture",
            ])
            .env_clear()
            .env("HOME", temp.path())
            .env("USERPROFILE", temp.path())
            .env("MIMIR_CODING_AGENT_DIR", temp.path().join("agent"))
            .env("MIMIR_MODELS_PATH", temp.path().join("catalog.json"))
            .env("MIMIR_DISABLE_MODELS_FETCH", "1")
            .env(CHILD, "1")
            .env(ENV_KEY, SECRET)
            .current_dir(temp.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout).replace(SECRET, "[REDACTED]"),
            String::from_utf8_lossy(&output.stderr).replace(SECRET, "[REDACTED]")
        );
        return;
    }
    tokio::runtime::Runtime::new().unwrap().block_on(exercise());
}

#[expect(
    clippy::too_many_lines,
    reason = "one plugin catalog lifecycle is exercised end to end"
)]
async fn exercise() {
    let root = std::env::current_dir().unwrap();
    let store = ConfigStore::from_agent_dir(root.join("agent"));
    std::fs::create_dir_all(root.join("agent")).unwrap();
    // An unconfigured installation can still open tool-only plugin sessions.
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);

    let contributed_models = Arc::new(RwLock::new(vec![contributed_model(
        "guest-old",
        "Guest old",
        true,
        ThinkingLevelMap::from_effort_values(["high"]),
    )]));
    let registration = runtime
        .model_catalog()
        .register(
            "fixture.plugin",
            "fixture-guest",
            Arc::new(ContributedFixture {
                models: Arc::clone(&contributed_models),
            }),
        )
        .await
        .unwrap();
    let cwd = root.display().to_string();
    let guest = runtime
        .catalog(cwd.clone(), None)
        .await
        .unwrap()
        .into_iter()
        .find(|provider| provider.id == "fixture-guest")
        .expect("Session Control catalog must include contributed providers");
    assert_eq!(guest.models[0].id, "guest-old");
    assert_eq!(guest.models[0].api_model, "guest-old");
    assert_eq!(guest.models[0].default_reasoning.as_deref(), Some("high"));
    assert!(matches!(
        &guest.models[0].reasoning,
        mimir_plugin::session_control::ReasoningControl::Levels(levels)
            if levels.contains(&"high".into())
    ));

    let mut guest_settings = SessionConfig::with_id(&root, "guest-configuration");
    guest_settings.model_catalog.0 = runtime.model_catalog().clone();
    let guest_host = crate::runtime::SessionHost::for_test(guest_settings);
    let mut guest_configuration = crate::runtime::config::SessionConfiguration::from_host(
        &guest_host,
        mimir_agent::SessionMode::Build,
    );
    guest_configuration
        .apply(&crate::runtime::config::SessionConfigChange {
            provider: Some("fixture-guest".into()),
            model: Some("guest-old".into()),
            reasoning: Some(crate::session::ThinkingEffort::High),
            ..Default::default()
        })
        .expect("shared session configuration must accept a contributed model");
    assert_eq!(
        guest_configuration.effective().provider.as_deref(),
        Some("fixture-guest")
    );

    let configured = runtime
        .create(
            root.display().to_string(),
            mimir_plugin::session_control::ConfigurationChange {
                preserve_thinking: None,
                provider: Some("fixture-guest".into()),
                model: Some("guest-old".into()),
                reasoning: Some("high".into()),
                mode: Some(mimir_plugin::session_control::Mode::Build),
            },
            None,
        )
        .await
        .expect("Session Control must create a session with the contributed selection");
    let configured_snapshot = configured.state().await.unwrap();
    assert_eq!(
        configured_snapshot.configuration.provider.as_deref(),
        Some("fixture-guest")
    );
    assert_eq!(
        configured_snapshot.configuration.model.as_deref(),
        Some("guest-old")
    );
    configured.release().await.unwrap();

    // The refreshed fixture explicitly accepts a disabling value, not omission.
    *contributed_models.write().unwrap() = vec![
        contributed_model(
            "guest-new",
            "Guest new",
            false,
            ThinkingLevelMap::from_effort_values(["none"]),
        ),
        contributed_model(
            "guest-plain",
            "Guest plain",
            false,
            ThinkingLevelMap::from_effort_values(Vec::<&str>::new()),
        ),
    ];
    registration.refresh().await.unwrap();
    let refreshed = runtime
        .catalog(cwd.clone(), None)
        .await
        .unwrap()
        .into_iter()
        .find(|provider| provider.id == "fixture-guest")
        .unwrap();
    assert_eq!(refreshed.models[0].id, "guest-new");
    assert!(matches!(
        &refreshed.models[0].reasoning,
        mimir_plugin::session_control::ReasoningControl::Levels(levels) if levels == &["off"]
    ));
    assert_eq!(
        refreshed.models[0].default_reasoning.as_deref(),
        Some("off")
    );
    // A model without reasoning control says so; it never reports an empty list.
    let plain = refreshed
        .models
        .iter()
        .find(|model| model.id == "guest-plain")
        .expect("model without reasoning control is still selectable");
    assert!(matches!(
        plain.reasoning,
        mimir_plugin::session_control::ReasoningControl::Unsupported
    ));
    assert!(plain.default_reasoning.is_none());
    registration.retire().await.unwrap();
    assert!(
        runtime
            .catalog(cwd.clone(), None)
            .await
            .unwrap()
            .iter()
            .all(|provider| provider.id != "fixture-guest")
    );
    let session = runtime
        .create(
            root.display().to_string(),
            mimir_plugin::session_control::ConfigurationChange {
                preserve_thinking: None,
                provider: None,
                model: None,
                reasoning: None,
                mode: None,
            },
            None,
        )
        .await
        .unwrap();
    let snapshot = session.state().await.unwrap();
    assert!(snapshot.configuration.provider.is_none());
    assert!(snapshot.configuration.model.is_none());
    session.release().await.unwrap();
    let listed = runtime
        .list(Some(root.join(".").display().to_string()), None)
        .await
        .unwrap();
    assert!(
        listed
            .sessions
            .iter()
            .any(|info| info.id == snapshot.info.id)
    );
    runtime.shutdown().await.unwrap();
    // The catalog never probes endpoints, so nothing listens on this address.
    let url = "http://127.0.0.1:9/v1".to_string();
    let provider = |auth: &str, env: &[&str]| -> Value {
        json!({
            "name":"Fixture", "api":"openai-chat-completions", "baseUrl":url,
            "auth":auth, "env":env,
            "models":{"fixture-model":{"name":"Fixture model", "input":["text"], "limit":{"context":8192}}}
        })
    };
    let mut offline = provider("none", &[]);
    offline["baseUrl"] = json!("http://127.0.0.1:0/v1");
    std::fs::write(
        root.join("agent/models.json"),
        json!({"providers":{
            "fixture-missing":provider("required", &[]),
            "fixture-stored":provider("required", &[]),
            "fixture-env":provider("required", &[ENV_KEY]),
            "fixture-local":provider("none", &[]),
            "fixture-optional":provider("optional", &[]),
            "fixture-offline":offline,
            "fixture-empty":provider("required", &[]),
            "fixture-wrong-kind":provider("required", &[]),
            "perplexity":provider("required", &[ENV_KEY]),
        }})
        .to_string(),
    )
    .unwrap();
    // Wrong kinds and empty credentials must not be treated as connected.
    store.save_provider_api_key("chatgpt", SECRET).unwrap();
    store.save_provider_api_key("fixture-empty", " ").unwrap();
    store
        .save_provider_credential("fixture-wrong-kind", &oauth())
        .unwrap();
    let runtime = RuntimeHost::new(store.clone(), SessionFrontend::Headless);

    assert_catalog(&runtime, &store, &root, &url, &[]).await;
    store
        .save_provider_api_key("fixture-stored", SECRET)
        .unwrap();
    store.save_provider_credential("chatgpt", &oauth()).unwrap();
    store.save_provider_api_key("perplexity", SECRET).unwrap();
    assert_catalog(
        &runtime,
        &store,
        &root,
        &url,
        &["fixture-stored", "chatgpt", "perplexity"],
    )
    .await;
    // Catalog calls observe updated stored credentials without restarting the host.
    store.remove_provider_api_key("fixture-stored").unwrap();
    store.remove_provider_api_key("chatgpt").unwrap();
    store.remove_provider_api_key("perplexity").unwrap();
    assert_catalog(&runtime, &store, &root, &url, &[]).await;

    // Each checkout's trusted settings shape its own catalog; the process
    // folder plays no part.
    std::fs::write(
        root.join("agent/settings.json"),
        json!({"defaultProjectTrust": "always"}).to_string(),
    )
    .unwrap();
    let hiding = root.join("checkouts/hiding");
    let plain = root.join("checkouts/plain");
    std::fs::create_dir_all(hiding.join(".mimir")).unwrap();
    std::fs::create_dir_all(&plain).unwrap();
    std::fs::write(
        hiding.join(".mimir/settings.json"),
        json!({"hiddenModels": {"fixture-local": ["fixture-model"]}}).to_string(),
    )
    .unwrap();
    let providers = |cwd: std::path::PathBuf| {
        let runtime = &runtime;
        async move {
            runtime
                .catalog(cwd.display().to_string(), None)
                .await
                .unwrap()
                .into_iter()
                .map(|provider| provider.id)
                .collect::<BTreeSet<_>>()
        }
    };
    let (hidden, visible) = (providers(hiding).await, providers(plain).await);
    assert!(!hidden.contains("fixture-local"), "{hidden:?}");
    assert!(visible.contains("fixture-local"), "{visible:?}");
    assert!(matches!(
        runtime
            .catalog(root.join("missing").display().to_string(), None)
            .await,
        Err(mimir_plugin::session_control::SessionError::Invalid(_))
    ));
}

async fn assert_catalog(
    runtime: &RuntimeHost,
    store: &ConfigStore,
    root: &std::path::Path,
    url: &str,
    extra: &[&str],
) {
    let catalog = runtime
        .catalog(root.display().to_string(), None)
        .await
        .unwrap();
    let ids = catalog
        .iter()
        .map(|p| p.id.as_str())
        .collect::<BTreeSet<_>>();
    for id in ["fixture-missing", "fixture-empty", "fixture-wrong-kind"] {
        assert!(
            !ids.contains(id),
            "SDK catalog advertised unavailable provider {id}"
        );
    }
    // Auth-less providers are listed without a reachability probe, offline or not.
    let expected = [
        "fixture-env",
        "fixture-local",
        "fixture-offline",
        "fixture-optional",
    ]
    .into_iter()
    .chain(extra.iter().copied())
    .collect::<BTreeSet<_>>();
    let fixture_ids = ids
        .iter()
        .copied()
        .filter(|id| id.starts_with("fixture-") || *id == "chatgpt" || *id == "perplexity")
        .collect::<BTreeSet<_>>();
    assert_eq!(fixture_ids, expected);
    assert!(catalog.iter().all(|provider| !provider.models.is_empty()));
    assert!(
        catalog
            .iter()
            .flat_map(|p| &p.models)
            .all(|m| !m.id.trim().is_empty())
    );
    let (config, _) = SessionConfig::for_cwd_with_launch_options(
        store,
        root.to_path_buf(),
        None,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    let (credentials, _) = store.load_auth();
    let expected_rows = connection::authenticated_model_rows(&config, &credentials)
        .into_iter()
        .filter(|r| !r.model_id.trim().is_empty())
        .map(|r| (r.provider_id, r.model_id))
        .collect::<BTreeSet<_>>();
    let actual_rows = catalog
        .iter()
        .flat_map(|p| p.models.iter().map(|m| (p.id.clone(), m.id.clone())))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        actual_rows, expected_rows,
        "SDK and native picker availability diverged"
    );
    let exposed = format!("{catalog:?}");
    assert!(!exposed.contains(SECRET));
    assert!(!exposed.contains(url));
    assert!(!exposed.contains("Authorization"));
}

fn oauth() -> ProviderCredential {
    ProviderCredential::oauth(SECRET, SECRET, u64::MAX, Some("fixture-account".into()))
}
