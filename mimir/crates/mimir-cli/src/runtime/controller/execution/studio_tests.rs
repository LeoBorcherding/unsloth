//! Deterministic HTTP/lifecycle tests of the real native Studio execution boundary.
use super::*;
use crate::runtime::{
    RuntimeHost, SessionFrontend, SessionHostOpen, controller::InputDelivery,
    studio_local::StudioLocal,
};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Default)]
struct Evidence {
    resident_model: Option<Value>,
    operations: std::collections::HashMap<String, Value>,
    acquires: Vec<Value>,
    releases: Vec<Value>,
    inference: Vec<Value>,
}
struct Server {
    studio: StudioLocal,
    evidence: Arc<Mutex<Evidence>>,
    admission: Arc<tokio::sync::Semaphore>,
    inference: Arc<tokio::sync::Semaphore>,
    entered: tokio::sync::mpsc::UnboundedReceiver<String>,
    fail_release: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
    lost_acquire: Arc<AtomicBool>,
    question: Arc<AtomicBool>,
    changed: Arc<AtomicBool>,
    /// Tool calls the model makes on successive inferences before replying.
    script: Arc<Mutex<std::collections::VecDeque<Value>>>,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
impl Server {
    #[expect(
        clippy::too_many_lines,
        reason = "the fake Studio server keeps every route and its recorded evidence in one fixture"
    )]
    async fn new() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let studio = StudioLocal::new(
            &origin,
            "private-fixture-key".into(),
            uuid::Uuid::new_v4().to_string(),
        )
        .unwrap();
        let evidence = Arc::new(Mutex::new(Evidence::default()));
        let admission = Arc::new(tokio::sync::Semaphore::new(100));
        let inference = Arc::new(tokio::sync::Semaphore::new(0));
        let fail_release = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(false));
        let lost_acquire = Arc::new(AtomicBool::new(false));
        let question = Arc::new(AtomicBool::new(false));
        let changed = Arc::new(AtomicBool::new(false));
        let script = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let (sender, entered) = tokio::sync::mpsc::unbounded_channel();
        let (ev, ad, inf, fail, busy2, lost, ask, change, scripted) = (
            evidence.clone(),
            admission.clone(),
            inference.clone(),
            fail_release.clone(),
            busy.clone(),
            lost_acquire.clone(),
            question.clone(),
            changed.clone(),
            script.clone(),
        );
        let task = tokio::spawn(async move {
            let mut connections = tokio::task::JoinSet::new();
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (ev, ad, inf, fail, busy, lost, ask, change, scripted, sender) = (
                    ev.clone(),
                    ad.clone(),
                    inf.clone(),
                    fail.clone(),
                    busy2.clone(),
                    lost.clone(),
                    ask.clone(),
                    change.clone(),
                    scripted.clone(),
                    sender.clone(),
                );
                connections.spawn(async move {
                    let mut bytes = Vec::new();
                    let (header_end, length) = loop {
                        let mut part = [0; 8192];
                        let count = socket.read(&mut part).await.unwrap();
                        if count == 0 { return; }
                        bytes.extend_from_slice(&part[..count]);
                        if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&bytes[..end]);
                            let length = headers.lines().find_map(|line| line.to_ascii_lowercase().strip_prefix("content-length: ").map(|value| value.parse::<usize>().unwrap())).unwrap_or(0);
                            if bytes.len() >= end + 4 + length { break (end + 4, length); }
                        }
                    };
                    let headers = String::from_utf8_lossy(&bytes[..header_end]).to_ascii_lowercase();
                    let path = headers.lines().next().unwrap().split_whitespace().nth(1).unwrap();
                    if path != "/" {
                        assert!(headers.contains("authorization: bearer private-fixture-key"));
                    }
                    let body: Value = if length == 0 { Value::Null } else { serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap() };
                    let mut status = 200;
                    let mut sse = false;
                    let payload = match path {
                        "/" => { status = 404; "{}".into() }
                        "/api/coding/local-models/catalog" => {
                            let ids: &[&str] = if change.load(Ordering::SeqCst) { &["second"] } else { &["first", "second"] };
                            let resident = ev.lock().unwrap().resident_model.clone();
                            json!({"id":"studio-local","name":"Studio local","models":ids.iter().map(|id| {
                                if *id == "first" && let Some(resident) = &resident { return resident.clone(); }
                                json!({"id":id,"name":"Same local label","api_model":format!("studio/{id}"),"supports_vision":false,"reasoning":{"thinking":false,"toggle":false,"levels":[],"preserve":true}})
                            }).collect::<Vec<_>>()}).to_string()
                        }
                        "/api/coding/local-models/acquire" => {
                            ev.lock().unwrap().acquires.push(body.clone());
                            sender.send("acquire".into()).unwrap();
                            ad.acquire().await.unwrap().forget();
                            let operation = body["operation_id"].as_str().unwrap().to_string();
                            let state = if busy.load(Ordering::SeqCst) { "failed" } else { "protected" };
                            ev.lock().unwrap().operations.insert(operation.clone(), json!({"state":state,"token":operation,"model_id":body["model_id"],"api_model":body["api_model"]}));
                            if lost.load(Ordering::SeqCst) { return; }
                            if state == "failed" { status = 409; json!({"detail":{"error":"coding_model_busy","message":"Studio is loading another model. Retry when it finishes."}}).to_string() }
                            else { json!({"token":operation,"model_id":body["model_id"],"api_model":body["api_model"]}).to_string() }
                        }
                        "/api/coding/local-models/release" => {
                            ev.lock().unwrap().releases.push(body.clone());
                            sender.send("release".into()).unwrap();
                            if fail.load(Ordering::SeqCst) { status = 503; json!({"detail":"private server detail"}).to_string() }
                            else { ev.lock().unwrap().operations.insert(body["operation_id"].as_str().unwrap().into(), json!({"state":"released"})); "{}".into() }
                        }
                        "/api/coding/local-models/inspect" => ev.lock().unwrap().operations.get(body["operation_id"].as_str().unwrap()).cloned().unwrap_or(json!({"state":"missing"})).to_string(),
                        "/v1/chat/completions" => {
                            let call = { let mut ev = ev.lock().unwrap(); ev.inference.push(body.clone()); ev.inference.len() };
                            sender.send("inference".into()).unwrap();
                            inf.acquire().await.unwrap().forget();
                            sse = true;
                            let scripted = scripted.lock().unwrap().pop_front();
                            let event = if let Some(call) = scripted {
                                json!({"id":"completion","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[call]},"finish_reason":"tool_calls"}]})
                            } else if call == 1 && ask.load(Ordering::SeqCst) {
                                json!({"id":"completion","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"question-tool","type":"function","function":{"name":"ask_user","arguments":json!({"questions":[{"id":"path","prompt":"Which path?","allow_multiple":false,"options":[{"label":"src","description":"source"},{"label":"tests","description":"tests"}]}]}).to_string()}}]},"finish_reason":"tool_calls"}]})
                            } else { json!({"id":"completion","choices":[{"index":0,"delta":{"role":"assistant","content":"Done"},"finish_reason":"stop"}]}) };
                            format!("data: {event}\n\ndata: [DONE]\n\n")
                        }
                        _ => panic!("unexpected test endpoint"),
                    };
                    let content = if sse { "text/event-stream" } else { "application/json" };
                    let response = format!("HTTP/1.1 {status} OK\r\nContent-Type: {content}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}", payload.len());
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        Self {
            studio,
            evidence,
            admission,
            inference,
            entered,
            fail_release,
            busy,
            lost_acquire,
            question,
            changed,
            script,
            task,
        }
    }
    /// Makes the next scripted inference call the shell tool with `arguments`.
    fn shell_call(&self, id: &str, arguments: &Value) {
        self.script
            .lock()
            .unwrap()
            .push_back(json!({"index":0,"id":id,"type":"function",
            "function":{"name":"shell","arguments":arguments.to_string()}}));
    }
    /// Lets one blocked inference answer once it has been entered.
    async fn answer(&mut self) {
        self.event("inference").await;
        self.inference.add_permits(1);
    }
    async fn event(&mut self, expected: &str) {
        loop {
            if self.entered.recv().await.unwrap() == expected {
                return;
            }
        }
    }
    async fn controller(
        &self,
        directory: &std::path::Path,
    ) -> (
        RuntimeHost,
        Arc<crate::runtime::session_registry::SessionAttachment>,
    ) {
        let mut config = crate::session::SessionConfig::with_id(directory, "local-boundary");
        config.dir = directory.join("sessions");
        config.agent_dir = directory.join("agent");
        config.default_provider = Some("studio-local".into());
        config.default_model = Some("first".into());
        config.project_trusted = true;
        config.subagents.enabled = true;
        let store = crate::config::ConfigStore::from_agent_dir(&config.agent_dir);
        let mut runtime = RuntimeHost::new(store, SessionFrontend::Headless);
        runtime.studio_local = Some(self.studio.clone());
        let (attachment, _) = runtime
            .open_controller(
                SessionHostOpen {
                    session_config: config,
                    mode: SessionMode::Build,
                    frontend: SessionFrontend::Headless,
                    interactive: true,
                    connection: None,
                    resolve_default: true,
                    mcp_servers: vec![],
                    require_trace: false,
                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .unwrap();
        (runtime, attachment)
    }
}

#[tokio::test]
async fn studio_local_frontend_create_resolves_only_host_owned_credentials() {
    use mimir_plugin::session_control::{ConfigurationChange, SessionControl};
    let server = Server::new().await;
    let directory = tempfile::tempdir().unwrap();
    let store = crate::config::ConfigStore::from_agent_dir(directory.path().join("agent"));
    let mut runtime = RuntimeHost::new(store, SessionFrontend::Headless);
    runtime.studio_local = Some(server.studio.clone());
    let session = runtime
        .create(
            directory.path().display().to_string(),
            ConfigurationChange {
                preserve_thinking: None,
                provider: Some("studio-local".into()),
                model: Some("first".into()),
                reasoning: None,
                mode: None,
            },
            Some(true),
        )
        .await
        .unwrap();
    let state = session.state().await.unwrap();
    assert_eq!(
        state.configuration.provider.as_deref(),
        Some("studio-local")
    );
    assert_eq!(state.configuration.model.as_deref(), Some("first"));
    assert!(server.evidence.lock().unwrap().acquires.is_empty());
    assert!(server.evidence.lock().unwrap().inference.is_empty());
    drop(session);
    runtime.shutdown().await.unwrap();
}

async fn seed_summary_history(
    controller: &crate::runtime::controller::SessionController,
) -> String {
    use mimir_memory::{SessionAppendItem as Item, SessionAppendParent as Parent};
    let mut entries = Vec::new();
    for index in 0..6 {
        entries.push(Item::Message(mimir_types::Message::user(format!(
            "completed task {index}"
        ))));
        entries.push(Item::Message(mimir_types::Message::assistant(
            "observed implementation evidence ".repeat(2000),
        )));
        entries.push(Item::RunLifecycle(mimir_memory::SessionRunLifecycle {
            run_id: format!("completed-{index}"),
            status: mimir_memory::RunLifecycleStatus::Completed,
            prompt_command_id: format!("prior-{index}"),
            budget_source: mimir_types::ExecutionBudgetSource::InteractiveUnbounded,
            budget_limit_ms: None,
            started_at: "2026-07-11T00:00:00Z".into(),
            deadline_at: None,
            finished_at: Some("2026-07-11T00:00:01Z".into()),
            terminal_cause: Some(mimir_types::ExecutionTerminalCause::Completed),
            consumed_ms: 1000,
            model_calls: 1,
            tool_calls: 0,
            auxiliary_usage: mimir_types::Usage::default(),
        }));
    }
    controller
        .memory
        .append_entries("local-boundary", Parent::Active, &entries)
        .await
        .unwrap()
        .entry_ids[0]
        .clone()
}

#[tokio::test]
async fn studio_local_compress_prompt_admits_and_releases_summary_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        seed_summary_history(&attachment.controller).await;
        let mut request = attachment
            .controller
            .submit(
                mimir_agent::RunInput::new("/compress"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        assert!(request.completion.outcome().await.unwrap().is_ok());
        {
            let evidence = server.evidence.lock().unwrap();
            assert_eq!(
                evidence.acquires.len(),
                1,
                "compression must admit exact local configuration"
            );
            assert!(
                !evidence.inference.is_empty(),
                "compression must actually call the summary model"
            );
            assert_eq!(evidence.acquires[0]["model_id"], "first");
            assert_eq!(
                evidence.releases[0]["operation_id"],
                evidence.acquires[0]["operation_id"]
            );
        }
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_compression_api_admits_and_releases_summary_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        seed_summary_history(&attachment.controller).await;
        attachment
            .controller
            .acquire_prompt()
            .unwrap()
            .spawn_compression(CancellationToken::new());
        while attachment.controller.is_busy() {
            tokio::task::yield_now().await;
        }
        {
            let evidence = server.evidence.lock().unwrap();
            assert_eq!(
                evidence.acquires.len(),
                1,
                "compression API must admit local configuration"
            );
            assert!(!evidence.inference.is_empty());
            assert_eq!(
                evidence.releases[0]["operation_id"],
                evidence.acquires[0]["operation_id"]
            );
        }
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_compression_release_failure_publishes_failed_terminal() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.fail_release.store(true, Ordering::SeqCst);
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        seed_summary_history(controller).await;
        let mut updates = controller.subscribe();
        let lease = controller.acquire_prompt().unwrap();
        let request_id = lease.id().to_string();
        let mut completion = controller.observe_request_completion(&request_id);
        lease.spawn_compression(CancellationToken::new());
        let terminal = loop {
            let (id, update) = updates.recv().await.unwrap();
            if let super::super::SessionUpdate::CompressionFinished(result) = update {
                assert_eq!(id.as_deref(), Some(request_id.as_str()));
                break result;
            }
        };
        let state = controller.view_state().await.unwrap();
        assert!(state.requests.iter().any(|request| {
            request.id == request_id
                && request.status == mimir_plugin::session_control::RequestStatus::Failed
        }));
        assert_eq!(
            controller
                .projection()
                .await
                .unwrap()
                .prompt_commands
                .iter()
                .rev()
                .find(|receipt| receipt.command_id == request_id)
                .unwrap()
                .status,
            mimir_memory::PromptCommandStatus::Errored,
        );
        assert!(server.studio.protection("local-boundary").is_some());
        assert_eq!(
            state.execution_preparation.unwrap().phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::CleanupPending,
        );
        assert!(!server.evidence.lock().unwrap().inference.is_empty());
        server.fail_release.store(false, Ordering::SeqCst);
        controller
            .configure(crate::runtime::config::SessionConfigChange::default())
            .await
            .unwrap();
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
        assert!(
            terminal.is_err(),
            "failed release must fail the compression terminal"
        );
        let error = terminal.unwrap_err();
        assert!(error.contains("could not release the local model"));
        assert_eq!(
            completion.outcome().await.unwrap().unwrap_err().to_string(),
            error
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_summary_navigation_admits_and_releases_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let server = Server::new().await;
        server.inference.add_permits(100);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let target = seed_summary_history(&attachment.controller).await;
        let mut updates = attachment.controller.subscribe();
        attachment
            .controller
            .navigate_tree(mimir_agent::TreeNavigationRequest {
                target: mimir_agent::TreeNavigationTarget::Selection(target),
                from: None,
                summary: mimir_agent::TreeSummaryMode::Summarize {
                    custom_instructions: None,
                },
            })
            .unwrap();
        loop {
            if let super::super::SessionUpdate::Event { event, .. } =
                updates.recv().await.unwrap().1
                && let mimir_agent::SessionEvent::Tree(mimir_agent::TreeEvent::NavigationFinished(
                    outcome,
                )) = event.as_ref()
            {
                assert!(
                    matches!(
                        outcome,
                        mimir_agent::TreeNavigationOutcome::Succeeded { .. }
                    ),
                    "{outcome:?}"
                );
                break;
            }
        }
        while attachment.controller.is_busy() {
            tokio::task::yield_now().await;
        }
        {
            let evidence = server.evidence.lock().unwrap();
            assert_eq!(evidence.acquires.len(), 1);
            assert!(!evidence.inference.is_empty());
            assert_eq!(
                evidence.releases[0]["operation_id"],
                evidence.acquires[0]["operation_id"]
            );
        }
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_native_dequeue_and_no_idle_protection() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        assert!(server.evidence.lock().unwrap().acquires.is_empty());
        let mut first = controller
            .submit(mimir_agent::RunInput::new("first"), InputDelivery::Start)
            .await
            .unwrap();
        server.event("inference").await;
        assert!(
            server
                .studio
                .protection("local-boundary")
                .unwrap()
                .protected
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        assert_eq!(
            controller
                .view_state()
                .await
                .unwrap()
                .active_request
                .as_deref(),
            Some(first.id.as_str())
        );
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        let mut second = controller
            .submit(
                mimir_agent::RunInput::new("queued"),
                InputDelivery::FollowUp,
            )
            .await
            .unwrap();
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                model: Some("second".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            controller
                .view_state()
                .await
                .unwrap()
                .running_configuration
                .unwrap()
                .model
                .as_deref(),
            Some("first")
        );
        server.inference.add_permits(1);
        assert!(first.completion.outcome().await.unwrap().is_ok());
        server.event("inference").await;
        {
            let ev = server.evidence.lock().unwrap();
            assert_eq!(ev.acquires.len(), 2);
            assert_eq!(ev.acquires[1]["model_id"], "second");
            assert_eq!(ev.acquires[1]["api_model"], "studio/second");
            assert_eq!(ev.inference[0]["model"], "studio/first");
            assert_eq!(ev.inference[1]["model"], "studio/second");
            assert_eq!(
                ev.releases[0]["operation_id"],
                ev.acquires[0]["operation_id"]
            );
        }
        server.inference.add_permits(1);
        assert!(second.completion.outcome().await.unwrap().is_ok());
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 2);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_preparation_serializes_selection_and_cancel_never_infers() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let admission = server.admission.clone();
        let permit = admission.acquire_many(100).await.unwrap();
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = attachment.controller.clone();
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("cancel preparing"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("acquire").await;
        let state = controller.view_state().await.unwrap();
        assert!(state.running_configuration.is_none());
        assert_eq!(
            state.execution_preparation.unwrap().phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::Loading
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        assert!(!controller.is_retiring());
        let configure_controller = controller.clone();
        let configure = tokio::spawn(async move {
            configure_controller
                .configure(crate::runtime::config::SessionConfigChange {
                    model: Some("second".into()),
                    ..Default::default()
                })
                .await
        });
        tokio::task::yield_now().await;
        assert!(
            !configure.is_finished(),
            "configuration cannot change during admission"
        );
        assert!(controller.cancel_request(&request.id).await.unwrap());
        drop(permit);
        assert!(request.completion.outcome().await.unwrap().is_ok());
        configure.await.unwrap().unwrap();
        assert!(server.evidence.lock().unwrap().inference.is_empty());
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_release_failure_blocks_successor_and_explicit_retry_only_cleans_up() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        server.fail_release.store(true, Ordering::SeqCst);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(mimir_agent::RunInput::new("done"), InputDelivery::Start)
            .await
            .unwrap();
        server.event("inference").await;
        server.inference.add_permits(1);
        assert!(request.completion.outcome().await.unwrap().is_err());
        assert!(server.studio.protection("local-boundary").is_some());
        let state = controller.view_state().await.unwrap();
        assert_eq!(
            state.execution_preparation.unwrap().phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::CleanupPending
        );
        assert!(
            !controller.is_busy(),
            "the root settled but protection cleanup remains owned"
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));
        assert!(!controller.is_retiring());
        let mut successor = controller
            .submit(
                mimir_agent::RunInput::new("must not start"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        assert!(successor.completion.outcome().await.unwrap().is_err());
        assert_eq!(server.evidence.lock().unwrap().acquires.len(), 1);
        server.fail_release.store(false, Ordering::SeqCst);
        controller
            .configure(crate::runtime::config::SessionConfigChange::default())
            .await
            .unwrap();
        assert!(
            controller
                .view_state()
                .await
                .unwrap()
                .execution_preparation
                .is_none()
        );
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(
            server.evidence.lock().unwrap().acquires.len(),
            1,
            "retry never loads or replays"
        );
        assert_eq!(
            runtime.sessions.drain(true).await.unwrap(),
            ["local-boundary"]
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_busy_retry_refresh_and_lost_admission_reply() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        server.busy.store(true, Ordering::SeqCst);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(mimir_agent::RunInput::new("busy"), InputDelivery::Start)
            .await
            .unwrap();
        assert!(request.completion.outcome().await.unwrap().is_err());
        let preparation = controller
            .view_state()
            .await
            .unwrap()
            .execution_preparation
            .unwrap();
        assert_eq!(
            preparation.phase,
            mimir_plugin::session_control::ExecutionPreparationPhase::Busy
        );
        // Studio's own reason reaches the user, not a fixed "busy, retry".
        assert_eq!(
            preparation.message.as_deref(),
            Some("Studio is loading another model. Retry when it finishes.")
        );
        assert!(server.studio.protection("local-boundary").is_none());
        server.changed.store(true, Ordering::SeqCst);
        let choices = controller.refresh_models().await.unwrap();
        let local = choices
            .into_iter()
            .find(|provider| provider.id == "studio-local")
            .unwrap();
        assert_eq!(local.models.len(), 1);
        assert_eq!(local.models[0].api_model, "studio/second");
        assert!(controller.configuration().unavailable.is_some());
        assert_eq!(
            controller.configuration().selected.model.as_deref(),
            Some("first")
        );
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                model: Some("second".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        server.busy.store(false, Ordering::SeqCst);
        server.lost_acquire.store(true, Ordering::SeqCst);
        let mut retried = controller
            .submit(
                mimir_agent::RunInput::new("reconciled"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        server.inference.add_permits(1);
        assert!(retried.completion.outcome().await.unwrap().is_ok());
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(
            server.evidence.lock().unwrap().acquires.len(),
            2,
            "lost reply reconciles without replay"
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_child_inference_and_cleanup_retains_root_protection() {
    use crate::subagents::runs::CleanupBarrier;
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(mimir_agent::RunInput::new("parent"), InputDelivery::Start)
            .await
            .unwrap();
        server.event("inference").await;
        let runs = controller.subagents();
        let catalog = controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .config()
            .model_catalog
            .0
            .clone();
        runs.set_builder(move |request| {
            let catalog = catalog.clone();
            async move {
                mimir_agent::Agent::builder()
                    .model_catalog(catalog)
                    .model("studio-local/first")
                    .session_id(request.run_id)
                    .root_session_id("local-boundary")
                    .build()
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            }
        });
        let barrier = CleanupBarrier::default();
        let _release_on_failure = barrier.release.clone().drop_guard();
        let child = runs.launch_with_cleanup_barrier(barrier.clone());
        server.event("inference").await;
        assert_eq!(
            server.evidence.lock().unwrap().acquires.len(),
            1,
            "child uses exactly root protection"
        );
        assert!(controller.cancel_request(&request.id).await.unwrap());
        barrier.entered.cancelled().await;
        assert!(server.studio.protection("local-boundary").is_some());
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        assert!(!runs.snapshot(&child).unwrap().status.is_terminal());
        let mut drain = Box::pin(runtime.sessions.drain(false));
        assert!(futures::poll!(drain.as_mut()).is_pending());
        assert!(server.studio.protection("local-boundary").is_some());
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        barrier.release.cancel();
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert_eq!(drain.await.unwrap(), ["local-boundary"]);
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_question_gap_keeps_protection_until_cancellation_cleanup() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        server.question.store(true, Ordering::SeqCst);
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("ask a question"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        server.inference.add_permits(1);
        loop {
            if !controller
                .view_state()
                .await
                .unwrap()
                .user_requests
                .is_empty()
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            server
                .studio
                .protection("local-boundary")
                .unwrap()
                .protected
        );
        assert!(server.evidence.lock().unwrap().releases.is_empty());
        assert!(controller.cancel_request(&request.id).await.unwrap());
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert!(
            controller
                .view_state()
                .await
                .unwrap()
                .user_requests
                .is_empty()
        );
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_preserve_thinking_changes_only_the_next_request_generation() {
    let mut server = Server::new().await;
    let directory = tempfile::tempdir().unwrap();
    let (runtime, attachment) = server.controller(directory.path()).await;
    let controller = &attachment.controller;
    let mut first = controller
        .submit(mimir_agent::RunInput::new("first"), InputDelivery::Start)
        .await
        .unwrap();
    server.event("inference").await;
    let before = controller.view_state().await.unwrap();
    assert_eq!(
        before.running_configuration.unwrap().preserve_thinking,
        Some(true)
    );
    controller
        .configure(crate::runtime::config::SessionConfigChange {
            preserve_thinking: Some(false),
            ..Default::default()
        })
        .await
        .unwrap();
    let state = controller.view_state().await.unwrap();
    assert_eq!(state.configuration.preserve_thinking, Some(false));
    assert_eq!(
        state.running_configuration.unwrap().preserve_thinking,
        Some(true)
    );
    let mut next = controller
        .submit(mimir_agent::RunInput::new("next"), InputDelivery::FollowUp)
        .await
        .unwrap();
    server.inference.add_permits(1);
    assert!(first.completion.outcome().await.unwrap().is_ok());
    server.event("inference").await;
    {
        let evidence = server.evidence.lock().unwrap();
        assert_eq!(evidence.inference[0]["preserve_thinking"], true);
        assert_eq!(evidence.inference[1]["preserve_thinking"], false);
    }
    server.inference.add_permits(1);
    assert!(next.completion.outcome().await.unwrap().is_ok());
    drop(attachment);
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn studio_local_first_inference_uses_protected_resident_capabilities() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let admission = server.admission.clone();
        let permit = admission.acquire_many(100).await.unwrap();
        let directory = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(directory.path()).await;
        let controller = &attachment.controller;
        controller
            .configure(crate::runtime::config::SessionConfigChange {
                preserve_thinking: Some(false),
                ..Default::default()
            })
            .await
            .unwrap();
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("during load"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("acquire").await;
        server.evidence.lock().unwrap().resident_model = Some(json!({
            "id":"first", "name":"Same local label", "api_model":"studio/first",
            "supports_vision":true, "context_length":65536,
            "reasoning":{"thinking":true,"toggle":true,"levels":[],"preserve":true}
        }));
        drop(permit);
        tokio::select! {
            () = server.event("inference") => {},
            outcome = request.completion.outcome() => panic!("request ended before inference: {outcome:?}"),
        }
        assert_eq!(controller.context_window(), 65536);
        assert!(
            controller
                .configuration()
                .current_model()
                .unwrap()
                .supports_images
        );
        assert_eq!(
            controller.configuration().selected.preserve_thinking,
            Some(false)
        );
        assert_eq!(
            server.evidence.lock().unwrap().inference[0]["preserve_thinking"],
            false
        );
        assert_eq!(
            server.evidence.lock().unwrap().inference[0]["enable_thinking"],
            true
        );
        let agent = controller
            .host
            .lock()
            .await
            .as_ref()
            .unwrap()
            .session()
            .agent()
            .unwrap();
        server.inference.add_permits(1);
        assert!(request.completion.outcome().await.unwrap().is_ok());

        let mut next = controller
            .submit(
                mimir_agent::RunInput::new("same resident"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        assert!(Arc::ptr_eq(
            &agent,
            &controller
                .host
                .lock()
                .await
                .as_ref()
                .unwrap()
                .session()
                .agent()
                .unwrap()
        ));
        server.inference.add_permits(1);
        assert!(next.completion.outcome().await.unwrap().is_ok());
        assert!(server.studio.protection("local-boundary").is_none());

        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_invalid_resident_catalog_releases_without_inference() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let admission = server.admission.clone();
        let permit = admission.acquire_many(100).await.unwrap();
        let directory = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(directory.path()).await;
        let controller = &attachment.controller;
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("invalid loaded context"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("acquire").await;
        server.evidence.lock().unwrap().resident_model = Some(json!({
            "id":"first", "name":"Same local label", "api_model":"studio/first",
            "supports_vision":false, "context_length":0,
            "reasoning":{"thinking":false,"toggle":false,"levels":[]}
        }));
        drop(permit);
        assert!(request.completion.outcome().await.unwrap().is_err());
        assert!(server.evidence.lock().unwrap().inference.is_empty());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(
            controller.configuration().selected.model.as_deref(),
            Some("first")
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_reloaded_template_withdraws_unsupported_preferences() {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        let mut server = Server::new().await;
        let directory = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(directory.path()).await;
        let controller = &attachment.controller;
        assert_eq!(
            controller.configuration().selected.preserve_thinking,
            Some(true)
        );
        server.evidence.lock().unwrap().resident_model = Some(json!({
            "id":"first", "name":"Same local label", "api_model":"studio/first",
            "supports_vision":false, "context_length":32768,
            "reasoning":{"thinking":false,"toggle":false,"levels":[],"preserve":null}
        }));
        let mut reloaded = controller
            .submit(
                mimir_agent::RunInput::new("changed template"),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        assert_eq!(controller.context_window(), 32768);
        assert!(
            !controller
                .configuration()
                .current_model()
                .unwrap()
                .supports_images
        );
        assert_eq!(controller.configuration().selected.preserve_thinking, None);
        {
            let evidence = server.evidence.lock().unwrap();
            assert!(evidence.inference[0].get("preserve_thinking").is_none());
            assert!(evidence.inference[0].get("enable_thinking").is_none());
        }
        server.inference.add_permits(1);
        assert!(reloaded.completion.outcome().await.unwrap().is_ok());

        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_image_submission_uses_protected_vision_after_loading() {
    use mimir_plugin::session_control::{self as api, SessionControl};

    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        for loaded_vision in [true, false] {
            let mut server = Server::new().await;
            let resident = |vision| {
                json!({
                    "id":"first", "name":"Local", "api_model":"studio/first",
                    "supports_vision":vision, "context_length":65536,
                    "reasoning":{"thinking":false,"toggle":false,"levels":[]}
                })
            };
            server.evidence.lock().unwrap().resident_model = Some(resident(!loaded_vision));
            let admission = server.admission.clone();
            let permit = admission.acquire_many(100).await.unwrap();
            let directory = tempfile::tempdir().unwrap();
            let (runtime, attachment) = server.controller(directory.path()).await;
            let controller = &attachment.controller;
            let session = runtime.current("local-boundary").unwrap();
            assert_eq!(controller.input_context().unwrap().1, !loaded_vision);
            let mut png = std::io::Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(1, 1)
                .write_to(&mut png, image::ImageFormat::Png)
                .unwrap();
            let request = session
                .prompt(
                    api::Input {
                        text: "Describe this image".into(),
                        references: Vec::new(),
                        subagent_mentions: Vec::new(),
                        skills: Vec::new(),
                        images: vec![api::Image {
                            media_type: "image/png".into(),
                            data: png.into_inner(),
                        }],
                    },
                    api::Delivery::Start,
                    None,
                )
                .await
                .unwrap();
            let mut completion = controller.observe_request_completion(&request);
            server.event("acquire").await;
            server.evidence.lock().unwrap().resident_model = Some(resident(loaded_vision));
            drop(permit);
            if loaded_vision {
                server.event("inference").await;
                let contains_image = server.evidence.lock().unwrap().inference[0]["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|message| message["content"].as_array())
                    .flatten()
                    .any(|block| block["type"] == "image_url");
                assert!(contains_image);
                server.inference.add_permits(1);
                completion.outcome().await.unwrap().unwrap();
            } else {
                let error = completion.outcome().await.unwrap().unwrap_err();
                assert!(error.to_string().contains("does not accept image input"));
                assert!(server.evidence.lock().unwrap().inference.is_empty());
            }
            assert_eq!(controller.input_context().unwrap().1, loaded_vision);
            assert!(server.studio.protection("local-boundary").is_none());
            assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
            drop(session);
            attachment.release().await.unwrap();
            runtime.shutdown().await.unwrap();
        }
    })
    .await
    .unwrap();
}

/// A loopback dev server that answers every request with its own PID.
#[cfg(target_os = "linux")]
fn dev_server_command(port: u16) -> String {
    format!(
        "exec python3 -c 'import http.server as h, os; h.HTTPServer((\"127.0.0.1\", {port}), type(\"R\", (h.BaseHTTPRequestHandler,), {{\"do_GET\": lambda s: (s.send_response(200), s.end_headers(), s.wfile.write(str(os.getpid()).encode()))}})).serve_forever()'"
    )
}

#[cfg(target_os = "linux")]
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// The PID that served `GET /`, or `None` when nothing accepts on the port.
#[cfg(target_os = "linux")]
async fn served_pid(port: u16) -> Option<u32> {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .ok()?;
    stream.write_all(b"GET / HTTP/1.0\r\n\r\n").await.ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).await.ok()?;
    response.split("\r\n\r\n").nth(1)?.trim().parse().ok()
}

#[cfg(target_os = "linux")]
async fn wait_served(port: u16) -> u32 {
    loop {
        if let Some(pid) = served_pid(port).await {
            return pid;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// A reaped or zombie process no longer runs.
#[cfg(target_os = "linux")]
fn process_alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
        stat.rsplit(") ")
            .next()
            .is_some_and(|rest| !rest.starts_with('Z'))
    })
}

#[cfg(target_os = "linux")]
fn assert_stopped(port: u16, pid: u32) {
    assert!(
        std::net::TcpStream::connect(("127.0.0.1", port)).is_err(),
        "port {port} still accepts connections"
    );
    assert!(!process_alive(pid), "server {pid} still runs");
}

#[cfg(target_os = "linux")]
fn terminals(controller: &SessionController) -> Vec<mimir_tools::RetainedTerminalSnapshot> {
    controller
        .tool_runtime
        .state()
        .retained_terminal_snapshots(usize::MAX)
}

/// Runs one request that launches a retained dev server and replies, returning
/// the serving PID and its retained session ID once the reply has completed.
#[cfg(target_os = "linux")]
async fn reply_after_starting_dev_server(
    server: &mut Server,
    controller: &Arc<SessionController>,
    port: u16,
) -> (u32, u32) {
    server.shell_call(
        "start-dev-server",
        &json!({"command": dev_server_command(port), "timeout_seconds": 3600, "yield_time_ms": 250}),
    );
    let mut request = controller
        .submit(
            mimir_agent::RunInput::new(
                "Start the dev server and leave it running after you reply.",
            ),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    server.answer().await;
    server.event("inference").await;
    let pid = wait_served(port).await;
    let terminals = terminals(controller);
    assert_eq!(terminals.len(), 1);
    assert_eq!(
        terminals[0].status,
        mimir_tools::RetainedTerminalStatus::Running
    );
    let session = terminals[0].session_id;
    assert!(
        server.evidence.lock().unwrap().inference[1]
            .to_string()
            .contains(&session.to_string()),
        "the model received the retained session ID"
    );
    server.inference.add_permits(1);
    let outcome = request.completion.outcome().await.unwrap().unwrap();
    assert_eq!(outcome.stop_reason, mimir_types::StopReason::EndTurn);
    assert!(server.studio.protection("local-boundary").is_none());
    assert_eq!(server.evidence.lock().unwrap().releases.len(), 1);
    (pid, session)
}

/// A completed reply releases the local model but not the conversation's
/// retained dev server; a later turn still owns, inspects and stops it.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_reply_keeps_retained_dev_server_for_the_next_turn() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let port = free_port();
        let (pid, session) = reply_after_starting_dev_server(&mut server, controller, port).await;

        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        assert_eq!(
            served_pid(port).await,
            Some(pid),
            "same server after the reply"
        );
        assert!(
            !controller.quiescence().unwrap().quiescent,
            "idle retention must not retire a conversation that owns a live server"
        );
        assert!(matches!(
            runtime.sessions.drain(true).await,
            Err(mimir_plugin::session_control::SessionError::Busy(_))
        ));

        server.shell_call(
            "inspect-dev-server",
            &json!({"action": "inspect", "session_id": session, "yield_time_ms": 5000}),
        );
        server.shell_call(
            "stop-dev-server",
            &json!({"action": "terminate", "session_id": session}),
        );
        let mut next = controller
            .submit(
                mimir_agent::RunInput::new("Check the dev server, then stop it."),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.answer().await;
        server.event("inference").await;
        assert_eq!(terminals(controller)[0].session_id, session);
        assert_eq!(
            terminals(controller)[0].status,
            mimir_tools::RetainedTerminalStatus::Running
        );
        assert_eq!(
            served_pid(port).await,
            Some(pid),
            "inspected from the next turn"
        );
        server.inference.add_permits(1);
        server.answer().await;
        assert!(next.completion.outcome().await.unwrap().is_ok());
        let terminal = terminals(controller).remove(0);
        assert_eq!(terminal.session_id, session);
        assert_eq!(
            terminal.status,
            mimir_tools::RetainedTerminalStatus::Terminated
        );
        assert_eq!(
            terminal.termination_reason,
            Some(mimir_tools::TerminationReason::StoppedByAgent)
        );
        assert_stopped(port, pid);
        assert!(server.studio.protection("local-boundary").is_none());
        assert_eq!(server.evidence.lock().unwrap().releases.len(), 2);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Retention covers only a yielded launch: children a finished command left
/// behind are retired before the model sees its result.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_reply_does_not_retain_stray_children_of_finished_commands() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let port = free_port();
        server.shell_call(
            "stray-server",
            &json!({"command": format!(
                "({}) >/dev/null 2>&1 & python3 -c 'import socket, time\nwhile socket.socket().connect_ex((\"127.0.0.1\", {port})): time.sleep(0.05)'; echo served",
                dev_server_command(port)
            )}),
        );
        let mut request = controller
            .submit(mimir_agent::RunInput::new("Start a background server."), InputDelivery::Start)
            .await
            .unwrap();
        server.answer().await;
        server.event("inference").await;
        assert!(
            terminals(controller)
                .iter()
                .all(|terminal| terminal.status != mimir_tools::RetainedTerminalStatus::Running),
            "a finished command leaves no retained session"
        );
        assert_eq!(served_pid(port).await, None, "stray child outlived its command");
        server.inference.add_permits(1);
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert_eq!(served_pid(port).await, None);
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Explicit cancellation of the request still stops its retained server.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_cancel_stops_a_retained_dev_server() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let port = free_port();
        server.shell_call(
            "start-dev-server",
            &json!({"command": dev_server_command(port), "timeout_seconds": 3600, "yield_time_ms": 250}),
        );
        let mut request = controller
            .submit(mimir_agent::RunInput::new("Start the dev server."), InputDelivery::Start)
            .await
            .unwrap();
        server.answer().await;
        server.event("inference").await;
        let pid = wait_served(port).await;
        assert!(controller.cancel_request(&request.id).await.unwrap());
        let outcome = request.completion.outcome().await.unwrap().unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::Cancelled);
        assert_stopped(port, pid);
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Cancelling a later request leaves a server an earlier reply retained.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_cancelling_a_later_turn_keeps_an_earlier_retained_dev_server() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let port = free_port();
        let (pid, session) = reply_after_starting_dev_server(&mut server, controller, port).await;

        let mut later = controller
            .submit(
                mimir_agent::RunInput::new("Just reply."),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.event("inference").await;
        assert!(controller.cancel_request(&later.id).await.unwrap());
        let outcome = later.completion.outcome().await.unwrap().unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::Cancelled);
        assert_eq!(
            served_pid(port).await,
            Some(pid),
            "unrelated cancellation stopped the server"
        );
        let terminal = terminals(controller).remove(0);
        assert_eq!(terminal.session_id, session);
        assert_eq!(
            terminal.status,
            mimir_tools::RetainedTerminalStatus::Running
        );
        assert!(server.studio.protection("local-boundary").is_none());

        assert_eq!(
            runtime.sessions.drain(false).await.unwrap(),
            ["local-boundary"]
        );
        assert_stopped(port, pid);
        drop(attachment);
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Stopping a request while it awaits a background child, after its own reply
/// finished, still stops the server it launched before releasing the model.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_cancel_while_awaiting_a_child_stops_its_dev_server() {
    use crate::subagents::runs::CleanupBarrier;
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let port = free_port();
        server.shell_call(
            "start-dev-server",
            &json!({"command": dev_server_command(port), "timeout_seconds": 3600, "yield_time_ms": 250}),
        );
        let mut request = controller
            .submit(mimir_agent::RunInput::new("Start the dev server and a helper."), InputDelivery::Start)
            .await
            .unwrap();
        server.answer().await;
        server.event("inference").await;
        let pid = wait_served(port).await;

        let runs = controller.subagents();
        let catalog = controller.host.lock().await.as_ref().unwrap().config().model_catalog.0.clone();
        runs.set_builder(move |request| {
            let catalog = catalog.clone();
            async move {
                mimir_agent::Agent::builder()
                    .model_catalog(catalog)
                    .model("studio-local/first")
                    .session_id(request.run_id)
                    .root_session_id("local-boundary")
                    .build()
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            }
        });
        let barrier = CleanupBarrier::default();
        barrier.release.cancel();
        let child = runs.launch_with_cleanup_barrier(barrier);
        server.event("inference").await;
        // The parent's reply was queued first, so it answers before the child.
        server.inference.add_permits(1);
        loop {
            let streaming = controller
                .host
                .lock()
                .await
                .as_ref()
                .unwrap()
                .session()
                .active_stream_kind()
                .is_some();
            if !streaming {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(!runs.snapshot(&child).unwrap().status.is_terminal());
        assert_eq!(served_pid(port).await, Some(pid), "reply alone keeps the server");

        assert!(controller.cancel_request(&request.id).await.unwrap());
        let outcome = request.completion.outcome().await.unwrap().unwrap();
        assert_eq!(outcome.stop_reason, mimir_types::StopReason::Cancelled);
        assert_stopped(port, pid);
        assert_eq!(
            terminals(controller)[0].status,
            mimir_tools::RetainedTerminalStatus::Terminated
        );
        assert!(server.studio.protection("local-boundary").is_none());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Closing the conversation retires a server its earlier reply retained.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_conversation_close_stops_a_retained_dev_server() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = attachment.controller.clone();
        let port = free_port();
        let (pid, _) = reply_after_starting_dev_server(&mut server, &controller, port).await;
        assert_eq!(served_pid(port).await, Some(pid));
        crate::runtime::session_registry::SessionAttachment::release_plugin(attachment)
            .await
            .unwrap();
        assert_stopped(port, pid);
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// Whole-runtime shutdown retires a server an open conversation retained.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn studio_local_runtime_shutdown_stops_a_retained_dev_server() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = attachment.controller.clone();
        let port = free_port();
        let (pid, _) = reply_after_starting_dev_server(&mut server, &controller, port).await;
        assert_eq!(served_pid(port).await, Some(pid));
        assert_eq!(
            runtime.sessions.drain(false).await.unwrap(),
            ["local-boundary"]
        );
        assert_stopped(port, pid);
        drop(attachment);
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// A delegated child whose shell call needs approval, behind an interceptor
/// that asks before every shell call.
async fn child_awaiting_shell_approval(
    server: &mut Server,
    controller: &Arc<SessionController>,
    marker: &std::path::Path,
) -> (
    mimir_agent::InterceptionRegistration,
    crate::runtime::controller::requests::InputReceipt,
) {
    let registration = controller.tool_interception.intercept_tool_pre_execution(
        mimir_agent::InterceptionOwner::native("child-approval-test"),
        mimir_agent::InterceptionPlacement::Normal,
        |input| async move {
            Ok(if input.tool_name() == "shell" {
                mimir_agent::ToolPreExecutionOutcome::Ask(input, "Runs a command".into())
            } else {
                mimir_agent::ToolPreExecutionOutcome::Continue(input)
            })
        },
    );
    server
        .script
        .lock()
        .unwrap()
        .push_back(json!({"index":0,"id":"delegate","type":"function",
        "function":{"name":"agent","arguments":json!({
            "operation":{"kind":"launch","agent":"general-purpose"},
            "brief":{"objective":"Write the marker"},
            "description":"Write the marker",
            "run_in_background":false,
        }).to_string()}}));
    server.shell_call(
        "child-shell",
        &json!({"command": format!("printf approved > '{}'", marker.display())}),
    );
    let request = controller
        .submit(
            mimir_agent::RunInput::new("Delegate the marker."),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    server.answer().await;
    server.answer().await;
    (registration, request)
}

/// The root session's pending requests, once one is pending.
async fn pending_on_root(
    access: &super::super::plugin::SessionAccess,
) -> Vec<mimir_plugin::session_control::PendingUserRequest> {
    use mimir_plugin::session_control::PluginSession as _;
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let pending = access.state().await.unwrap().user_requests;
            if !pending.is_empty() {
                break pending;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the child's approval is pending on the root session")
}

fn child_source(pending: &mimir_plugin::session_control::PendingUserRequest) -> (String, u32) {
    match &pending.source {
        mimir_plugin::session_control::SessionAgent::Child(child) => {
            (child.handle.clone(), child.attempt)
        }
        mimir_plugin::session_control::SessionAgent::Main => {
            panic!("the approval belongs to the child")
        }
    }
}

#[tokio::test]
async fn studio_local_child_approval_reaches_the_root_and_its_answer_unblocks_the_child() {
    use mimir_plugin::session_control::PluginSession as _;
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(controller));
        let marker = temp.path().join("marker");
        let (_registration, mut request) =
            child_awaiting_shell_approval(&mut server, controller, &marker).await;
        let pending = pending_on_root(&access).await;
        assert_eq!(pending.len(), 1);
        let child = controller.subagents().children().remove(0).snapshot;
        assert_eq!(child_source(&pending[0]), (child.id, child.attempt));
        let details = access
            .approval_details(&pending[0].request.id)
            .unwrap()
            .expect("the child's proposed action is readable by its ID");
        assert_eq!(details.tool, "shell");
        assert_eq!(details.reason, "Runs a command");
        assert!(!marker.exists());
        access
            .answer(
                &pending[0].request.id,
                vec![mimir_plugin::session_control::Answer {
                    question_id: "approve_tool_execution".into(),
                    selected_options: vec!["Approve".into()],
                    freeform_text: None,
                    none_of_above: false,
                }],
            )
            .unwrap();
        server.answer().await;
        server.answer().await;
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "approved");
        assert!(access.state().await.unwrap().user_requests.is_empty());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn studio_local_stopping_a_child_withdraws_its_approval() {
    use mimir_plugin::session_control::PluginSession as _;
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(controller));
        let marker = temp.path().join("marker");
        let (_registration, mut request) =
            child_awaiting_shell_approval(&mut server, controller, &marker).await;
        let pending = pending_on_root(&access).await;
        let (handle, attempt) = child_source(&pending[0]);
        assert!(matches!(
            access
                .stop_child(
                    &handle,
                    attempt,
                    mimir_plugin::session_control::ControlSource::User
                )
                .unwrap(),
            mimir_plugin::session_control::ChildControl::Accepted
        ));
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while !access.state().await.unwrap().user_requests.is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("stopping the child withdraws its approval");
        assert!(
            access
                .approval_details(&pending[0].request.id)
                .unwrap()
                .is_none()
        );
        server.answer().await;
        assert!(request.completion.outcome().await.unwrap().is_ok());
        assert!(!marker.exists());
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// A running child's background command is listed with the child as its
/// owner, and the person's Stop reaches the child's next model request.
#[cfg(unix)]
#[tokio::test]
async fn studio_local_a_running_childs_terminal_is_listed_and_stopped_from_the_root() {
    use mimir_plugin::session_control::{self as api, PluginSession as _};
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        let access = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(controller));
        server
            .script
            .lock()
            .unwrap()
            .push_back(json!({"index":0,"id":"delegate","type":"function",
            "function":{"name":"agent","arguments":json!({
                "operation":{"kind":"launch","agent":"general-purpose"},
                "brief":{"objective":"Start the watcher"},
                "description":"Start the watcher",
                "run_in_background":false,
            }).to_string()}}));
        let command = "printf 'watching\\n'; sleep 60";
        server.shell_call(
            "child-watcher",
            &json!({"command": command, "yield_time_ms": 250, "timeout_seconds": 600}),
        );
        server.shell_call("child-next", &json!({"command": "true"}));
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("Delegate the watcher."),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        server.answer().await;
        server.answer().await;
        // The child asks the model again while its watcher keeps running.
        server.event("inference").await;

        let child = controller.subagents().children().remove(0);
        assert_eq!(
            child.can_modify_workspace,
            Some(true),
            "a general-purpose child runs commands"
        );
        let child = child.snapshot;
        let terminals = access.terminals().unwrap();
        let [terminal] = terminals.as_slice() else {
            panic!("the child's terminal is listed: {terminals:?}");
        };
        assert!(matches!(
            &terminal.agent,
            api::SessionAgent::Child(owner) if owner.handle == child.id && owner.attempt == child.attempt
        ));
        assert_eq!(terminal.command, command);
        assert!(matches!(terminal.status, api::TerminalStatus::Running));
        assert_eq!(
            access
                .terminal_tail(&terminal.launch_id, 4096)
                .unwrap()
                .as_deref(),
            Some("watching\n")
        );
        assert!(access.stop_terminal(&terminal.launch_id).await.unwrap());
        assert!(matches!(
            access.terminals().unwrap()[0].termination_reason,
            Some(api::TerminationReason::StoppedByUser)
        ));

        server.inference.add_permits(1);
        server.answer().await;
        server.answer().await;
        assert!(request.completion.outcome().await.unwrap().is_ok());
        let child_next = server.evidence.lock().unwrap().inference[3].to_string();
        let line = format!(
            "- session {} terminated by the user: printf 'watching\\\\n'; sleep 60",
            terminal.session_id
        );
        assert!(
            child_next.contains(&line),
            "the child's next request reads {line}: {child_next}"
        );
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}

/// An explore child is given only tools that read the workspace.
#[tokio::test]
async fn studio_local_an_explore_child_cannot_modify_the_workspace() {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let mut server = Server::new().await;
        let temp = tempfile::tempdir().unwrap();
        let (runtime, attachment) = server.controller(temp.path()).await;
        let controller = &attachment.controller;
        server.script.lock().unwrap().push_back(
            json!({"index":0,"id":"delegate","type":"function",
            "function":{"name":"agent","arguments":json!({
                "operation":{"kind":"launch","agent":"explore"},
                "brief":{"objective":"Find the parser"},
                "description":"Find the parser",
                "run_in_background":false,
            }).to_string()}}),
        );
        let mut request = controller
            .submit(
                mimir_agent::RunInput::new("Delegate the search."),
                InputDelivery::Start,
            )
            .await
            .unwrap();
        for _ in 0..3 {
            server.answer().await;
        }
        assert!(request.completion.outcome().await.unwrap().is_ok());
        let child = controller.subagents().children().remove(0);
        assert_eq!(child.snapshot.agent, "explore");
        assert_eq!(child.can_modify_workspace, Some(false));
        attachment.release().await.unwrap();
        runtime.shutdown().await.unwrap();
    })
    .await
    .unwrap();
}
