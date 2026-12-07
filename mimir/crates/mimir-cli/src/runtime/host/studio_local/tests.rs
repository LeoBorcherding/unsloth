use super::*;

fn studio() -> StudioLocal {
    StudioLocal::new(
        "http://127.0.0.1:1",
        "private-test-key".into(),
        uuid::Uuid::new_v4().to_string(),
    )
    .unwrap()
}
fn operation(request: &str) -> Protection {
    Protection {
        operation_id: uuid::Uuid::new_v4().to_string(),
        model_id: "stable-model".into(),
        api_model: "studio/actual".into(),
        protected: true,
        request_id: request.into(),
        inferences: Arc::new(Mutex::new(Inferences {
            accepting: true,
            ..Default::default()
        })),
    }
}
#[test]
fn studio_local_setup_rejects_non_loopback_origins_and_secrets_are_not_debugged() {
    for origin in [
        "http://example.com",
        "http://localhost:8000",
        "http://10.0.0.1:8000",
        "https://127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1/path",
        "http://user:pass@127.0.0.1",
        "http://127.0.0.1?key=secret",
    ] {
        assert!(
            StudioLocal::new(
                origin,
                "private-test-key".into(),
                uuid::Uuid::new_v4().to_string()
            )
            .is_err(),
            "{origin}"
        );
    }
    for origin in ["http://127.0.0.1:8000", "http://[::1]:8000"] {
        assert!(
            StudioLocal::new(
                origin,
                "private-test-key".into(),
                uuid::Uuid::new_v4().to_string(),
            )
            .is_ok()
        );
    }
    assert!(!format!("{:?}", studio()).contains("private-test-key"));
}
#[tokio::test(start_paused = true)]
async fn studio_local_unclean_transport_retains_exact_owner_and_independent_users() {
    let studio = studio();
    let first = operation("first");
    let second = operation("second");
    let (sender, receiver) = tokio::sync::mpsc::channel(1);
    let cancel = tokio_util::sync::CancellationToken::new();
    let (stream, completion) = CompletionStream::pending(receiver, cancel.clone());
    first
        .inferences
        .lock()
        .unwrap()
        .transports
        .push((cancel.clone(), stream.settlement().unwrap()));
    studio
        .0
        .operations
        .lock()
        .unwrap()
        .insert("conversation-one".into(), first.clone());
    studio
        .0
        .operations
        .lock()
        .unwrap()
        .insert("conversation-two".into(), second.clone());
    let error = studio.release("conversation-one").await.unwrap_err();
    assert!(error.contains("did not stop in time"));
    assert!(cancel.is_cancelled());
    assert_eq!(
        studio.protection("conversation-one").unwrap().operation_id,
        first.operation_id
    );
    assert_eq!(
        studio.protection("conversation-two").unwrap().operation_id,
        second.operation_id
    );
    assert!(!first.inferences.lock().unwrap().accepting);
    assert!(second.inferences.lock().unwrap().accepting);
    completion.finish(mimir_provider::CompletionOutcome {
        terminal: mimir_provider::CompletionTerminal::Cancelled,
        usage: None,
    });
    studio.settle_inferences(&first).await.unwrap();
    drop(sender);
    drop(stream);
}
#[tokio::test]
async fn studio_local_retired_agent_failure_is_not_request_cleanup() {
    let directory = tempfile::tempdir().unwrap();
    let config = crate::session::SessionConfig::with_id(directory.path(), "retired-studio");
    let mut host = super::super::SessionHost::for_test(config);
    let old = Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .unwrap(),
    );
    host.force_retired_agent_outcomes([
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::Completed,
    ]);
    assert!(!host.retire_agent_generation(old).await);
    let error = host.settle_local_request_producers().await.unwrap_err();
    assert!(error.contains("An earlier request did not stop in time"));
    assert_eq!(host.retired_agent_generation_count(), 1);
    host.settle_local_request_producers().await.unwrap();
    assert_eq!(host.retired_agent_generation_count(), 0);
    host.shutdown().await;
}

struct CatalogServer {
    studio: StudioLocal,
    origin: String,
    behavior: Arc<std::sync::atomic::AtomicU8>,
    catalogs: Arc<std::sync::atomic::AtomicUsize>,
    inferences: Arc<std::sync::atomic::AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for CatalogServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl CatalogServer {
    async fn new() -> Self {
        use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let studio = StudioLocal::new(
            &origin,
            "fixture-key".into(),
            uuid::Uuid::new_v4().to_string(),
        )
        .unwrap();
        let behavior = Arc::new(AtomicU8::new(0));
        let catalogs = Arc::new(AtomicUsize::new(0));
        let inferences = Arc::new(AtomicUsize::new(0));
        let (mode, reads, prompts) = (behavior.clone(), catalogs.clone(), inferences.clone());
        let task = tokio::spawn(async move {
            let mut clients = tokio::task::JoinSet::new();
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (mode, reads, prompts) = (mode.clone(), reads.clone(), prompts.clone());
                clients.spawn(async move {
                    let mut bytes = Vec::new();
                    let header_end = loop {
                        let mut chunk = [0; 8192];
                        let count = socket.read(&mut chunk).await.unwrap();
                        if count == 0 { return; }
                        bytes.extend_from_slice(&chunk[..count]);
                        if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&bytes[..end]);
                            let length = headers.lines().find_map(|line| line.to_ascii_lowercase().strip_prefix("content-length: ").map(|value| value.parse::<usize>().unwrap())).unwrap_or(0);
                            if bytes.len() >= end + 4 + length { break end; }
                        }
                    };
                    let headers = String::from_utf8_lossy(&bytes[..header_end]);
                    let path = headers.lines().next().unwrap().split_whitespace().nth(1).unwrap();
                    let (status, content, body) = match path {
                        "/api/coding/local-models/catalog" => {
                            reads.fetch_add(1, Ordering::SeqCst);
                            match mode.load(Ordering::SeqCst) {
                                1 => std::future::pending::<()>().await,
                                2 => {
                                    let _ = socket.write_all(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
                                    return;
                                }
                                _ => {}
                            }
                            (200, "application/json", json!({"id":"studio-local","name":"Studio local","models":[{"id":"local-model","name":"Local model","api_model":"fixture/local","supports_vision":false,"reasoning":{"thinking":false,"toggle":false,"levels":[]}}]}).to_string())
                        }
                        "/v1/chat/completions" => {
                            prompts.fetch_add(1, Ordering::SeqCst);
                            (200, "text/event-stream", "data: {\"choices\":[{\"delta\":{\"content\":\"HOSTED_OK\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".into())
                        }
                        _ => panic!("unexpected fixture endpoint {path}"),
                    };
                    let response = format!("HTTP/1.1 {status} OK\r\nContent-Type: {content}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        Self {
            studio,
            origin,
            behavior,
            catalogs,
            inferences,
            task,
        }
    }

    fn runtime(&self, directory: &std::path::Path) -> crate::runtime::RuntimeHost {
        let agent = directory.join("agent");
        std::fs::create_dir_all(&agent).unwrap();
        std::fs::write(agent.join("models.json"), json!({"providers":{"hosted-fixture":{"name":"Hosted fixture","baseUrl":format!("{}/v1", self.origin),"api":"openai-chat-completions","auth":"none","models":{"hosted-model":{"name":"Hosted model","limit":{"context":128_000},"input":["text"]}}}}}).to_string()).unwrap();
        std::fs::write(
            agent.join("settings.json"),
            json!({"defaultProvider":"studio-local","defaultModel":"local-model"}).to_string(),
        )
        .unwrap();
        let mut runtime = crate::runtime::RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(agent),
            crate::runtime::SessionFrontend::Headless,
        );
        runtime.studio_local = Some(self.studio.clone());
        runtime
    }
}

#[tokio::test]
async fn studio_local_discovery_does_not_gate_hosted_create_prompt_or_reopen() {
    use mimir_plugin::session_control::{ConfigurationChange, SessionControl};
    use std::sync::atomic::Ordering;
    let server = CatalogServer::new().await;
    let directory = tempfile::tempdir().unwrap();
    let runtime = server.runtime(directory.path());
    for behavior in [1, 2] {
        server.behavior.store(behavior, Ordering::SeqCst);
        let session = tokio::time::timeout(
            Duration::from_secs(5),
            runtime.create(
                directory.path().display().to_string(),
                ConfigurationChange {
                    preserve_thinking: None,
                    provider: Some("hosted-fixture".into()),
                    model: Some("hosted-model".into()),
                    reasoning: None,
                    mode: None,
                },
                Some(true),
            ),
        )
        .await
        .expect("unrelated Studio discovery must not delay hosted creation")
        .unwrap();
        let state = session.state().await.unwrap();
        assert_eq!(
            state.configuration.provider.as_deref(),
            Some("hosted-fixture")
        );
        let id = state.info.id;
        let owner = runtime.sessions.get(&id).unwrap();
        let mut request = owner
            .controller
            .submit(
                mimir_agent::RunInput::new("Return HOSTED_OK."),
                crate::runtime::controller::InputDelivery::Start,
            )
            .await
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_secs(5), request.completion.outcome())
                .await
                .unwrap()
                .unwrap()
                .is_ok()
        );
        drop(owner);
        session.release().await.unwrap();
        let reopened =
            tokio::time::timeout(Duration::from_secs(5), runtime.open(id.clone(), Some(true)))
                .await
                .expect("unrelated Studio discovery must not delay saved hosted opening")
                .unwrap();
        let state = reopened.state().await.unwrap();
        assert_eq!(state.info.id, id);
        assert_eq!(
            state.configuration.provider.as_deref(),
            Some("hosted-fixture")
        );
        assert_eq!(state.configuration.model.as_deref(), Some("hosted-model"));
        assert!(state.selection_unavailable.is_none());
        reopened.release().await.unwrap();
    }
    assert_eq!(server.catalogs.load(Ordering::SeqCst), 0);
    assert_eq!(server.inferences.load(Ordering::SeqCst), 2);
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn studio_local_explicit_discovery_and_selection_report_availability() {
    use mimir_plugin::session_control::{ConfigurationChange, SessionControl};
    use std::sync::atomic::Ordering;
    let server = CatalogServer::new().await;
    let directory = tempfile::tempdir().unwrap();
    let runtime = server.runtime(directory.path());
    let choices = runtime
        .catalog(directory.path().display().to_string(), Some(true))
        .await
        .unwrap();
    assert!(choices.iter().any(|provider| {
        provider.id == "studio-local"
            && provider
                .models
                .iter()
                .any(|model| model.id == "local-model")
    }));
    let change = || ConfigurationChange {
        preserve_thinking: None,
        provider: Some("studio-local".into()),
        model: Some("local-model".into()),
        reasoning: None,
        mode: None,
    };
    let session = runtime
        .create(directory.path().display().to_string(), change(), Some(true))
        .await
        .unwrap();
    let state = session.state().await.unwrap();
    assert_eq!(
        state.configuration.provider.as_deref(),
        Some("studio-local")
    );
    assert_eq!(state.configuration.model.as_deref(), Some("local-model"));
    assert!(state.selection_unavailable.is_none());
    let id = state.info.id;
    session.release().await.unwrap();
    let reopened = runtime.open(id.clone(), Some(true)).await.unwrap();
    let state = reopened.state().await.unwrap();
    assert_eq!(
        state.configuration.provider.as_deref(),
        Some("studio-local")
    );
    assert_eq!(state.configuration.model.as_deref(), Some("local-model"));
    assert!(state.selection_unavailable.is_none());
    reopened.release().await.unwrap();
    server.behavior.store(2, Ordering::SeqCst);
    assert!(
        runtime
            .create(directory.path().display().to_string(), change(), Some(true))
            .await
            .is_err()
    );
    let reopened = runtime.open(id, Some(true)).await.unwrap();
    let state = reopened.state().await.unwrap();
    assert_eq!(
        state.configuration.provider.as_deref(),
        Some("studio-local")
    );
    assert_eq!(state.configuration.model.as_deref(), Some("local-model"));
    assert!(
        state
            .selection_unavailable
            .as_deref()
            .unwrap()
            .contains("Refresh models")
    );
    assert!(state.running_configuration.is_none());
    let owner = runtime.sessions.get(&state.info.id).unwrap();
    let mut unavailable = owner
        .controller
        .submit(
            mimir_agent::RunInput::new("Do not substitute another provider."),
            crate::runtime::controller::InputDelivery::Start,
        )
        .await
        .unwrap();
    assert!(unavailable.completion.outcome().await.unwrap().is_err());
    drop(owner);
    assert_eq!(server.inferences.load(Ordering::SeqCst), 0);
    server.behavior.store(0, Ordering::SeqCst);
    reopened.refresh_models().await.unwrap();
    assert!(
        reopened
            .state()
            .await
            .unwrap()
            .selection_unavailable
            .is_some()
    );
    reopened.configure(change()).await.unwrap();
    let state = reopened.state().await.unwrap();
    assert_eq!(
        state.configuration.provider.as_deref(),
        Some("studio-local")
    );
    assert_eq!(state.configuration.model.as_deref(), Some("local-model"));
    assert!(state.selection_unavailable.is_none());
    assert_eq!(server.inferences.load(Ordering::SeqCst), 0);
    reopened.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn studio_local_catalog_failure_keeps_other_providers() {
    use mimir_plugin::session_control::{ConfigurationChange, SessionControl};
    use std::sync::atomic::Ordering;
    let server = CatalogServer::new().await;
    let directory = tempfile::tempdir().unwrap();
    let runtime = server.runtime(directory.path());
    server.behavior.store(2, Ordering::SeqCst);
    let ids = |choices: Vec<mimir_plugin::session_control::ProviderChoice>| {
        choices
            .into_iter()
            .map(|provider| provider.id)
            .collect::<Vec<_>>()
    };
    let choices = runtime
        .catalog(directory.path().display().to_string(), Some(true))
        .await
        .unwrap();
    let choices = ids(choices);
    assert!(
        choices.iter().any(|id| id == "hosted-fixture"),
        "{choices:?}"
    );
    assert!(
        !choices.iter().any(|id| id == "studio-local"),
        "{choices:?}"
    );

    let session = runtime
        .create(
            directory.path().display().to_string(),
            ConfigurationChange {
                preserve_thinking: None,
                provider: Some("hosted-fixture".into()),
                model: Some("hosted-model".into()),
                reasoning: None,
                mode: None,
            },
            Some(true),
        )
        .await
        .unwrap();
    let choices = ids(session.refresh_models().await.unwrap());
    assert!(
        choices.iter().any(|id| id == "hosted-fixture"),
        "{choices:?}"
    );
    assert!(
        !choices.iter().any(|id| id == "studio-local"),
        "{choices:?}"
    );
    session.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[test]
fn studio_local_catalog_offers_the_thinking_controls_studio_detected() {
    use crate::session::ThinkingEffort;
    use ThinkingEffort::{High, Low, Medium, Off};
    let row = |id: &str, reasoning: serde_json::Value| {
        serde_json::from_value::<super::CatalogModel>(json!({
            "id": id, "name": id, "api_model": format!("org/{id}"), "supports_vision":false,"reasoning": reasoning,
        }))
        .unwrap()
    };
    let models = super::native_models(vec![
        row(
            "plain",
            json!({"thinking": false, "toggle": false, "levels": []}),
        ),
        row(
            "always",
            json!({"thinking": true, "toggle": false, "levels": []}),
        ),
        row(
            "toggle",
            json!({"thinking": true, "toggle": true, "levels": []}),
        ),
        row(
            "effort",
            json!({"thinking": true, "toggle": false, "levels": ["none", "low", "medium", "high"]}),
        ),
        row(
            "both",
            json!({"thinking": true, "toggle": true, "levels": ["low", "high"]}),
        ),
    ])
    .unwrap();
    let offered = |model: &mimir_provider::registry::ModelSpec| {
        ThinkingEffort::supported_for_model(
            model.thinking_toggle,
            model.thinking_level_map.as_ref(),
        )
    };
    assert_eq!(offered(&models[0]), []);
    assert!(!models[0].capabilities.thinking && models[1].capabilities.thinking);
    assert_eq!(offered(&models[1]), []);
    assert_eq!(offered(&models[2]), [Off, High]);
    assert_eq!(offered(&models[3]), [Off, Low, Medium, High]);
    assert_eq!(offered(&models[4]), [Off, Low, High]);
    for invalid in [
        json!({"thinking": false, "toggle": true, "levels": []}),
        json!({"thinking": true, "toggle": false, "levels": ["turbo"]}),
    ] {
        assert!(super::native_models(vec![row("bad", invalid)]).is_err());
    }
}

#[test]
fn studio_local_catalog_preserves_image_capability() {
    for vision in [false, true] {
        let row = serde_json::from_value::<super::CatalogModel>(json!({
            "id": "local", "name": "Local", "api_model": "org/local",
            "supports_vision": vision,
            "reasoning": {"thinking": false, "toggle": false, "levels": []}
        }))
        .unwrap();
        let models = super::native_models(vec![row]).unwrap();
        assert_eq!(models[0].supports_image_input(), vision);
    }
}

#[test]
fn studio_local_preserve_thinking_is_declared_and_strictly_authenticated() {
    let row = serde_json::from_value::<super::CatalogModel>(json!({
        "id":"local", "name":"Local", "api_model":"org/local", "supports_vision":false,
        "reasoning":{"thinking":true,"toggle":true,"levels":[],"preserve":true}
    }))
    .unwrap();
    let model = super::native_models(vec![row]).unwrap().remove(0);
    assert_eq!(model.preserve_thinking_default, Some(true));
    assert_eq!(model.body_params["preserve_thinking"], true);
    let studio = studio();
    studio.0.thinking.lock().unwrap().insert(
        model.id.clone(),
        super::NativeThinking {
            toggle: true,
            levels: None,
            preserve: Some(true),
        },
    );
    let mut provider = ProviderSpec {
        id: PROVIDER.into(),
        name: "Studio local".into(),
        base_url: "http://127.0.0.1:1/v1".into(),
        api_format: ApiFormat::OpenAiChatCompletions,
        credential_kind: CredentialKind::ApiKey,
        auth: AuthRequirement::Required,
        env_keys: vec![],
        headers: vec![],
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: "local".into(),
        models: vec![model].into(),
    };
    let mut auth = mimir_provider::registry::AuthStore::default();
    for value in [true, false] {
        std::sync::Arc::make_mut(&mut provider.models)[0]
            .body_params
            .insert("preserve_thinking".into(), json!(value));
        studio.authenticate_native(&provider, &mut auth).unwrap();
    }
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .body_params
        .insert("temperature".into(), json!(1));
    assert!(studio.authenticate_native(&provider, &mut auth).is_err());
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .body_params
        .remove("temperature");
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .body_params
        .insert("preserve_thinking".into(), json!("false"));
    assert!(studio.authenticate_native(&provider, &mut auth).is_err());
    std::sync::Arc::make_mut(&mut provider.models)[0]
        .body_params
        .insert("preserve_thinking".into(), json!(false));
    studio
        .0
        .thinking
        .lock()
        .unwrap()
        .get_mut("local")
        .unwrap()
        .preserve = None;
    assert!(studio.authenticate_native(&provider, &mut auth).is_err());
}
