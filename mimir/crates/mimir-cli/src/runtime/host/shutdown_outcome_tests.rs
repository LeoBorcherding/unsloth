use super::*;

const SIBLING_SERVICE: ServiceKey<u8> = ServiceKey::new("test.sibling");

struct NoopProvider;

struct HostTarget;

struct HostBlock {
    started: Arc<tokio::sync::Notify>,
}

struct CatalogProbe {
    name: &'static str,
    pause: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
}

#[async_trait]
impl mimir_tools::Tool for CatalogProbe {
    fn name(&self) -> &str {
        self.name
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        if let Some((started, resume)) = &self.pause {
            started.notify_one();
            tokio::select! {
                () = resume.notified() => {},
                () = context.cancel_token.cancelled() => {
                    return mimir_tools::ToolResult::error("catalog probe cancelled");
                }
            }
        }
        mimir_tools::ToolResult::success("replacement-source")
    }
}

#[async_trait]
impl mimir_tools::Tool for HostTarget {
    fn name(&self) -> &'static str {
        "HostTarget"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "additionalProperties": false })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        mimir_tools::ToolResult::success("host-target")
    }
}

#[async_trait]
impl mimir_tools::Tool for HostBlock {
    fn name(&self) -> &'static str {
        "HostBlock"
    }

    fn display_kind(&self) -> mimir_tools::ToolDisplayKind {
        mimir_tools::ToolDisplayKind::Generic
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "additionalProperties": false })
    }

    fn permission_level(&self) -> mimir_tools::PermissionLevel {
        mimir_tools::PermissionLevel::ReadOnly
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        context: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.started.notify_one();
        context.cancel_token.cancelled().await;
        mimir_tools::ToolResult::error("host block cancelled")
    }
}

#[async_trait]
impl mimir_provider::Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        Err(mimir_types::MimirError::Provider(
            "noop provider should not run".to_string(),
        ))
    }
}

struct PendingProvider;

#[async_trait]
impl mimir_provider::Provider for PendingProvider {
    fn name(&self) -> &'static str {
        "pending"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        std::future::pending().await
    }
}

#[derive(Clone, Default)]
struct GuestToolProvider {
    calls: Arc<std::sync::atomic::AtomicUsize>,
    observed_results: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl mimir_provider::Provider for GuestToolProvider {
    fn name(&self) -> &'static str {
        "guest-tool-provider"
    }

    fn context_window(&self, _: &str) -> u64 {
        16_384
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..mimir_provider::ProviderCapabilities::default()
        }
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        use std::sync::atomic::Ordering;

        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = mpsc::channel(8);
        let events = if call.is_multiple_of(2) {
            vec![
                mimir_types::StreamEvent::MessageStart {
                    id: format!("message-{call}"),
                    model: "host-replacement-model".to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "tool_use".to_string(),
                    id: Some(format!("guest-tool-call-{call}")),
                    name: Some("GuestEcho".to_string()),
                    provider_data: serde_json::Value::Null,
                },
                mimir_types::StreamEvent::InputJsonDelta {
                    index: 0,
                    partial_json: r#"{"value":"model"}"#.to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(mimir_types::StopReason::ToolUse),
                    usage: Some(mimir_types::Usage::default()),
                },
                mimir_types::StreamEvent::MessageStop,
            ]
        } else {
            let history = serde_json::to_string(&request.messages)
                .expect("provider request history should serialize");
            if history.contains("guest-echo") {
                self.observed_results.fetch_add(1, Ordering::SeqCst);
            }
            vec![
                mimir_types::StreamEvent::MessageStart {
                    id: format!("message-{call}"),
                    model: "host-replacement-model".to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".to_string(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                },
                mimir_types::StreamEvent::TextDelta {
                    index: 0,
                    text: "guest tool observed".to_string(),
                },
                mimir_types::StreamEvent::ContentBlockStop { index: 0 },
                mimir_types::StreamEvent::MessageDelta {
                    stop_reason: Some(mimir_types::StopReason::EndTurn),
                    usage: Some(mimir_types::Usage::default()),
                },
                mimir_types::StreamEvent::MessageStop,
            ]
        };
        tokio::spawn(async move {
            for event in events {
                if sender.send(event).await.is_err() {
                    break;
                }
            }
        });
        Ok(mimir_provider::CompletionStream::new(receiver))
    }
}

#[tokio::test]
async fn session_trace_observes_parent_and_child_with_broker_lineage() {
    let temp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.dir = temp.path().join("sessions");
    session.trace.enabled = true;
    let trace = AgentTraceRecorder::start(&session)
        .expect("trace should start")
        .expect("trace should be enabled");
    let broker = mimir_agent::SessionObservationBroker::new();
    let registration = register_trace_observer(&broker, trace.clone());
    let parent = mimir_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id("session-a")
        .observation_broker(broker.clone(), "parent", None::<String>)
        .build()
        .unwrap();
    let child = mimir_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id("session-a")
        .observation_broker(broker.clone(), "child", Some("parent".to_string()))
        .build()
        .unwrap();

    parent
        .event_emitter()
        .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
            "parent-event".to_string(),
        )));
    child
        .event_emitter()
        .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
            "child-event".to_string(),
        )));
    broker.drain().await;

    trace
        .record_run_finished(&serde_json::json!({"outcome": "success"}))
        .expect("terminal summary should be recorded after queued observations");
    registration.retire().await;

    let records = std::fs::read_to_string(session.trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 4);
    assert_eq!(records[1]["payload"]["observation_sequence"], 1);
    assert_eq!(records[1]["payload"]["source"]["agent_id"], "parent");
    assert_eq!(
        records[1]["payload"]["source"]["parent_agent_id"],
        serde_json::Value::Null
    );
    assert_eq!(records[2]["payload"]["observation_sequence"], 2);
    assert_eq!(records[2]["payload"]["source"]["agent_id"], "child");
    assert_eq!(records[2]["payload"]["source"]["parent_agent_id"], "parent");

    assert_eq!(records[3]["event"], "run_finished");
}

#[tokio::test]
async fn run_finished_follows_observations_emitted_while_producers_quiesce() {
    let temp = tempfile::tempdir().unwrap();
    let mut session = SessionConfig::with_id(temp.path(), "session-a");
    session.dir = temp.path().join("sessions");
    session.trace.enabled = true;
    let trace = AgentTraceRecorder::start(&session)
        .expect("trace should start")
        .expect("trace should be enabled");
    let mut host = SessionHost::for_test(session.clone(), |_| {});
    host.trace_recorder = Some(trace.clone());
    host.observation_registrations
        .push(register_trace_observer(&host.observation_broker, trace));

    let agent = mimir_agent::Agent::builder()
        .provider(PendingProvider)
        .session_id("session-a")
        .observation_broker(host.observation_broker.clone(), "parent", None::<String>)
        .build()
        .unwrap();
    host.session.attach_agent(Arc::new(agent));
    host.start(RunInput::new("wait for cancellation"), None)
        .unwrap();
    tokio::task::yield_now().await;

    host.record_run_finished(&serde_json::json!({"outcome": "cancelled"}))
        .await
        .expect("terminal trace record should be written");

    assert!(
        !host.session.is_streaming(),
        "terminal trace recording must quiesce the active producer"
    );
    assert!(host.shutdown().await.completed());

    let records = std::fs::read_to_string(session.trace_path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.last().unwrap()["event"], "run_finished");
}

fn test_connection() -> Connection {
    test_connection_for_model("host-replacement-model")
}

fn test_connection_for_model(model: &str) -> Connection {
    let provider = mimir_provider::registry::ProviderSpec {
        id: "host-replacement-provider".to_string(),
        name: "Host replacement provider".to_string(),
        base_url: "http://localhost/v1".to_string(),
        api_format: mimir_provider::registry::ApiFormat::OpenAiChatCompletions,
        credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
        auth: mimir_provider::registry::AuthRequirement::None,
        env_keys: Vec::new(),
        headers: Vec::new(),
        cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        cache_hints_configured: false,
        default_model: model.to_string(),
        models: vec![mimir_provider::registry::ModelSpec::new(model)],
    };
    crate::llm::connection::ConnectionDraft::new(
        provider,
        mimir_provider::registry::AuthStore::no_credentials(),
    )
    .with_model(model)
    .expect("test connection should resolve")
}

struct TuiConsumer(Arc<std::sync::atomic::AtomicBool>);

#[async_trait]
impl Component for TuiConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::TUI_BROKER_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _service = scope.require(mimir_plugin::TUI_BROKER_SERVICE).await?;
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

struct SiblingProvider;

#[async_trait]
impl Component for SiblingProvider {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(SIBLING_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope.provide(SIBLING_SERVICE, 1).await?;
        Ok(())
    }
}

struct SiblingConsumer(Arc<std::sync::atomic::AtomicBool>);

#[async_trait]
impl Component for SiblingConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(SIBLING_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _service = scope.require(SIBLING_SERVICE).await?;
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}
struct ModelRuntimeConsumer(Arc<std::sync::Mutex<Vec<String>>>);

#[async_trait]
impl Component for ModelRuntimeConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::MODEL_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let service = scope.require(mimir_plugin::MODEL_RUNTIME_SERVICE).await?;
        let model = service
            .catalog()
            .into_iter()
            .next()
            .map(|model| model.id)
            .unwrap_or_default();
        self.0
            .lock()
            .expect("model runtime observations are available")
            .push(model);
        Ok(())
    }
}

struct StuckModelRuntimeConsumer;

#[async_trait]
impl Component for StuckModelRuntimeConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::MODEL_RUNTIME_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let _service = scope.require(mimir_plugin::MODEL_RUNTIME_SERVICE).await?;
        scope
            .install(mimir_runtime::Effect::new(move |_| async move {
                Ok::<_, mimir_runtime::BoxError>(mimir_runtime::AppliedEffect::new(
                    (),
                    std::future::pending::<Result<(), mimir_runtime::BoxError>>,
                ))
            }))
            .await?;
        Ok(())
    }
}

struct PromptContextConsumer(Arc<std::sync::Mutex<Option<String>>>);

#[async_trait]
impl Component for PromptContextConsumer {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().require(mimir_plugin::PROMPT_CONTEXT_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        let registry = scope.require(mimir_plugin::PROMPT_CONTEXT_SERVICE).await?;
        *self.0.lock().expect("prompt context observation poisoned") =
            Some(registry.snapshot().cache_identity().clone());
        Ok(())
    }
}

async fn open_test_host(
    runtime: &RuntimeHost,
    root: &std::path::Path,
    id: &str,
    frontend: SessionFrontend,
) -> SessionHost {
    let (host, warnings) = runtime
        .open_session(SessionHostOpen {
            session_config: SessionConfig::with_id(root, id),
            mode: SessionMode::Build,
            frontend,
            interactive: frontend == SessionFrontend::Tui,
            connection: None,
            resolve_default: false,
            completion_callback: None,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await
        .expect("test session host should open");
    assert!(warnings.is_empty(), "{warnings:?}");
    host
}

async fn open_connected_test_host(
    runtime: &RuntimeHost,
    root: &std::path::Path,
    id: &str,
) -> SessionHost {
    runtime
        .open_session(SessionHostOpen {
            session_config: SessionConfig::with_id(root, id),
            mode: SessionMode::Build,
            frontend: SessionFrontend::Headless,
            interactive: false,
            connection: Some(test_connection()),
            resolve_default: false,
            completion_callback: None,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await
        .expect("connected test session host should open")
        .0
}

fn install_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
        ),
    )
    .unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

fn install_observation_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
        ),
    )
    .unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

fn install_tool_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
        ),
    )
    .unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

fn install_command_guest(agent_dir: &std::path::Path, id: &str, artifact: &[u8]) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(
        package.join(mimir_plugin::MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.0.0\"\nartifact = \"plugin.wasm\"\n",
        ),
    )
    .unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

fn install_issue_31_package(
    agent_dir: &std::path::Path,
    id: &str,
    manifest: &str,
    artifact: &[u8],
) {
    let package = agent_dir.join("plugins").join(id);
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join(mimir_plugin::MANIFEST_FILE_NAME), manifest).unwrap();
    std::fs::write(package.join("plugin.wasm"), artifact).unwrap();
}

const ISSUE_31_WORKFLOW: &[u8] =
    include_bytes!("../../../../mimir-plugin/testdata/issue-31-workflow/plugin.wasm");
const ISSUE_31_POLICY: &[u8] =
    include_bytes!("../../../../mimir-plugin/testdata/issue-31-policy/plugin.wasm");

const TOOL_CATALOG_GUEST: &[u8] =
    include_bytes!("../../../../mimir-plugin/src/tool_catalog_guest.wasm");

const HUMAN_COMMAND_GUEST: &[u8] =
    include_bytes!("../../../../mimir-plugin/src/human_command_guest.wasm");

fn plugin_component(source: &str) -> Vec<u8> {
    wat::parse_str(source).expect("component fixture should parse")
}

#[tokio::test]
async fn every_frontend_mounts_selected_guests_and_tears_instances_down() {
    let tempdir = tempfile::tempdir().unwrap();
    let valid = plugin_component(
        r#"(component
            (core module $m
                (func (export "activate"))
                (func (export "observe")))
            (core instance $i (instantiate $m))
            (func $activate (canon lift (core func $i "activate")))
            (func $observe (canon lift (core func $i "observe")))
            (export "activate" (func $activate))
            (export "observe" (func $observe)))"#,
    );
    install_guest(tempdir.path(), "com.example.valid", &valid);
    install_guest(tempdir.path(), "com.example.broken", b"not a component");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

    for (index, frontend) in [
        SessionFrontend::Tui,
        SessionFrontend::Headless,
        SessionFrontend::Acp,
    ]
    .into_iter()
    .enumerate()
    {
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), format!("guest-{index}")),
                mode: SessionMode::Build,
                frontend,
                interactive: frontend == SessionFrontend::Tui,
                connection: None,
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .unwrap();
        assert_eq!(host.plugin_mounts.len(), 1, "{warnings:?}");
        assert_eq!(host.plugin_mounts[0].plugin_id(), "com.example.valid");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("plugin=com.example.broken"));
        assert!(warnings[0].contains("stage=compilation"));
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            1
        );
        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
    assert_eq!(
        runtime.plugin_runtime.as_ref().unwrap().compilation_count(),
        1
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn focused_post_install_plugins_compose_through_every_frontend() {
    let tempdir = tempfile::tempdir().unwrap();
    std::fs::write(
        tempdir.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\n",
    )
    .unwrap();
    std::fs::write(tempdir.path().join("runtime.rs"), "struct RuntimeHost;\n").unwrap();
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.workspace-scout",
        include_str!("../../../../mimir-plugin/testdata/issue-31-workflow/mimir-plugin.toml"),
        ISSUE_31_WORKFLOW,
    );
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.policy-telemetry",
        include_str!("../../../../mimir-plugin/testdata/issue-31-policy/mimir-plugin.toml"),
        ISSUE_31_POLICY,
    );
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

    for (index, frontend) in SessionFrontend::ALL.into_iter().enumerate() {
        use mimir_tools::prompt_context::PromptStability;
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(tempdir.path(), format!("issue-31-{index}")),
                mode: SessionMode::Build,
                frontend,
                interactive: frontend == SessionFrontend::Tui,
                connection: Some(test_connection()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .unwrap();
        assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");
        assert_eq!(
            host.plugin_mounts
                .iter()
                .map(MountedPlugin::plugin_id)
                .collect::<Vec<_>>(),
            vec!["dev.mimir.policy-telemetry", "dev.mimir.workspace-scout"]
        );

        let profile = host
            .subagents
            .types()
            .into_iter()
            .find(|profile| profile.name == "workspace-scout")
            .expect("workspace-scout guest profile should join Agent Runtime");
        assert_eq!(
            profile.effective_tools,
            vec!["read_file", "search_contents_by_grep"]
        );

        let prompt_snapshot = host.prompt_context_snapshot();
        let workflow_section = prompt_snapshot
            .sections(PromptStability::RequestLocal)
            .find(|section| section.name() == "dev.mimir.workspace-scout:workspace-scout")
            .expect("workspace-scout request-local prompt should be registered");
        assert!(
            workflow_section
                .content()
                .contains("workflow-context=workspace-scout-original")
        );
        assert!(
            prompt_snapshot
                .find_skill_named("dev.mimir.workspace-scout:workspace-scout")
                .is_some()
        );
        let command = host
            .command_snapshot()
            .accept("/dev.mimir.workspace-scout:scout RuntimeHost")
            .unwrap()
            .unwrap()
            .dispatch()
            .await
            .unwrap();
        let crate::commands::CommandOutcome::Prompt(prompt) = command else {
            panic!("unexpected command outcome: {command:?}");
        };
        assert!(prompt.contains("workspace-scout"), "{prompt}");
        assert!(
            prompt.contains(&frontend.as_str().to_ascii_lowercase()),
            "{frontend:?}: {prompt}"
        );
        let result = host
            .session
            .agent()
            .unwrap()
            .execute_tool_once(
                "WorkspaceScout",
                serde_json::json!({"query":"RuntimeHost","read_path":"Cargo.toml"}),
            )
            .await
            .unwrap();
        assert!(!result.is_error, "{frontend:?}: {}", result.result);
        assert!(result.result.contains("workspace-scout variant=original"));
        assert!(result.result.contains("policy-reviewed"));

        assert!(
            result.result.contains(&format!("session=issue-31-{index}")),
            "{}",
            result.result
        );

        assert!(runtime.close_session(&mut host).await.completed());

        assert!(
            host.subagents
                .types()
                .iter()
                .all(|profile| profile.name != "workspace-scout"),
            "retired guest profile must leave the live projection"
        );
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn poisoned_guest_instance_withdraws_only_its_mount_after_fatal_reentry_trap() {
    let tempdir = tempfile::tempdir().unwrap();
    std::fs::write(
        tempdir.path().join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\n",
    )
    .unwrap();
    std::fs::write(tempdir.path().join("runtime.rs"), "struct RuntimeHost;\n").unwrap();
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.workspace-scout",
        include_str!("../../../../mimir-plugin/testdata/issue-31-workflow/mimir-plugin.toml"),
        ISSUE_31_WORKFLOW,
    );
    install_issue_31_package(
        tempdir.path(),
        "dev.mimir.policy-telemetry",
        include_str!("../../../../mimir-plugin/testdata/issue-31-policy/mimir-plugin.toml"),
        ISSUE_31_POLICY,
    );
    std::fs::write(
        tempdir.path().join("settings.json"),
        r#"{"plugins":{"dev.mimir.policy-telemetry":{"config":{"trapToolPostOnce":true}}}}"#,
    )
    .unwrap();
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let (mut host, warnings) = runtime
        .open_session(SessionHostOpen {
            session_config: SessionConfig::with_id(tempdir.path(), "poisoned-policy"),
            mode: SessionMode::Build,
            frontend: SessionFrontend::Headless,
            interactive: false,
            connection: Some(test_connection()),
            resolve_default: false,
            completion_callback: None,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");

    let _native = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.native"),
            Arc::new(HostTarget),
        )
        .expect("native survivor should join the catalog");

    let agent = host.session.agent().unwrap();
    let input = serde_json::json!({"query":"RuntimeHost","read_path":"Cargo.toml"});
    let first = agent
        .execute_tool_once("HostTarget", serde_json::json!({}))
        .await
        .unwrap();
    assert!(
        first.is_error,
        "the requested guest panic must fail its operation"
    );
    assert!(
        first.result.contains("guest tool-post-execution trapped"),
        "{}",
        first.result
    );
    let failure = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(failure) = host.plugin_mounts[0].mount().failure().await {
                break failure;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fatal guest trap should fail the owning mount");
    assert!(
        failure.iter().any(|diagnostic| {
            diagnostic.stage() == mimir_runtime::DiagnosticStage::Carrier
                && diagnostic.message().contains("guest tool-post-execution")
        }),
        "{failure:?}"
    );
    assert!(host.plugin_mounts[1].mount().failure().await.is_none());

    let third = agent
        .execute_tool_once("WorkspaceScout", input)
        .await
        .unwrap();
    assert!(!third.is_error, "{}", third.result);
    assert!(third.result.contains("workspace-scout variant=original"));
    assert!(!third.result.contains("policy-reviewed"));
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("HostTarget")
            .is_some()
    );

    assert!(runtime.close_session(&mut host).await.completed());
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        0
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn guest_commands_share_namespaced_routing_and_typed_outcomes_in_every_frontend() {
    let tempdir = tempfile::tempdir().unwrap();
    install_command_guest(tempdir.path(), "com.example.commands", HUMAN_COMMAND_GUEST);
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

    for (index, frontend) in [
        SessionFrontend::Tui,
        SessionFrontend::Headless,
        SessionFrontend::Acp,
    ]
    .into_iter()
    .enumerate()
    {
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(
                    tempdir.path(),
                    format!("human-command-{index}"),
                ),
                mode: SessionMode::Build,
                frontend,
                interactive: frontend == SessionFrontend::Tui,
                connection: None,
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .expect("frontend session with guest commands should open");
        assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");

        let snapshot = host.command_snapshot();
        let names = snapshot
            .descriptors()
            .map(|descriptor| descriptor.name.as_str())
            .collect::<Vec<_>>();
        assert!(names.contains(&"com.example.commands:echo"), "{names:?}");
        assert!(names.contains(&"com.example.commands:ask"), "{names:?}");

        assert!(names.contains(&"com.example.commands:context"), "{names:?}");

        assert!(
            names.contains(&"com.example.commands:operation"),
            "{names:?}"
        );
        for (input, expected) in [
            (
                "/com.example.commands:echo hello",
                crate::commands::CommandOutcome::Display("guest:hello".into()),
            ),
            (
                "/com.example.commands:say alias",
                crate::commands::CommandOutcome::Display("guest:alias".into()),
            ),
            (
                "/com.example.commands:ask task",
                crate::commands::CommandOutcome::Prompt("prompt:task".into()),
            ),
        ] {
            assert_eq!(
                snapshot
                    .accept(input)
                    .expect("guest command should be advertised")
                    .expect("guest command should accept")
                    .dispatch()
                    .await
                    .expect("guest command should execute"),
                expected,
                "{frontend:?}: {input}"
            );
        }

        assert_eq!(
            snapshot
                .accept("/com.example.commands:context")
                .unwrap()
                .unwrap()
                .dispatch()
                .await
                .unwrap(),
            crate::commands::CommandOutcome::Display(format!("frontend:{}", frontend.as_str()))
        );

        let operation = |deadline| {
            snapshot
                .accept("/com.example.commands:operation")
                .unwrap()
                .unwrap()
                .dispatch_with_deadline(deadline)
        };
        let first = operation(Some(
            tokio::time::Instant::now() + std::time::Duration::from_secs(1),
        ))
        .await
        .unwrap();
        let second = operation(Some(
            tokio::time::Instant::now() + std::time::Duration::from_secs(1),
        ))
        .await
        .unwrap();
        let crate::commands::CommandOutcome::Display(first) = first else {
            panic!("operation command should display its context");
        };
        let crate::commands::CommandOutcome::Display(second) = second else {
            panic!("operation command should display its context");
        };
        assert!(first.contains(":deadline:true:cancelled:false"), "{first}");
        assert!(
            second.contains(":deadline:true:cancelled:false"),
            "{second}"
        );
        assert_ne!(
            first, second,
            "each command call needs a distinct operation ID"
        );
        let failure = snapshot
            .accept("/com.example.commands:echo fail")
            .unwrap()
            .unwrap()
            .dispatch()
            .await
            .unwrap_err();
        assert!(failure.contains("requested command failure"), "{failure}");
        assert!(
            snapshot
                .accept("/com.example.commands:echo retry")
                .is_some()
        );

        assert!(runtime.close_session(&mut host).await.completed());

        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
}

#[tokio::test]
async fn guest_tools_join_the_parent_production_catalog_in_every_frontend() {
    let tempdir = tempfile::tempdir().unwrap();
    install_tool_guest(
        tempdir.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST,
    );
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

    for (index, frontend) in [
        SessionFrontend::Tui,
        SessionFrontend::Headless,
        SessionFrontend::Acp,
    ]
    .into_iter()
    .enumerate()
    {
        let (mut host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config: SessionConfig::with_id(
                    tempdir.path(),
                    format!("tool-catalog-{index}"),
                ),
                mode: SessionMode::Build,
                frontend,
                interactive: frontend == SessionFrontend::Tui,
                connection: Some(test_connection()),
                resolve_default: false,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await
            .expect("frontend session with guest tools should open");
        assert!(warnings.is_empty(), "{frontend:?}: {warnings:?}");

        let _host_target = host
            .tool_catalog
            .add(
                mimir_tools::ToolOwner::new("test.native"),
                Arc::new(HostTarget),
            )
            .expect("native target should join the same live catalog");

        let pinned = host
            .tool_catalog
            .view()
            .snapshot()
            .get("GuestEcho")
            .cloned()
            .expect("guest tool should share the session catalog");
        assert!(
            pinned
                .owner()
                .as_str()
                .starts_with("mimir.plugin.com.example.tool-catalog.")
        );

        let result = host
            .session
            .agent()
            .expect("connected frontend should attach a parent agent")
            .execute_tool_once("GuestEcho", serde_json::json!({ "value": "frontend" }))
            .await
            .expect("guest tool should return a structured production result");
        assert!(!result.is_error, "{frontend:?}: {}", result.result);
        assert_eq!(result.result, "guest-echo");

        let nested = host
            .session
            .agent()
            .expect("connected frontend should retain the parent agent")
            .execute_tool_once("GuestNested", serde_json::json!({ "value": "nested" }))
            .await
            .expect("real guest import should invoke through the production broker");
        assert!(!nested.is_error, "{frontend:?}: {}", nested.result);
        assert_eq!(nested.result, "host-target");

        drop(pinned);
        assert!(runtime.close_session(&mut host).await.completed());
    }
}

#[tokio::test(flavor = "multi_thread")]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn two_guest_catalog_calls_pin_receiver_generation_and_cancel_without_losing_sender() {
    let tempdir = tempfile::tempdir().unwrap();
    for id in ["com.example.sender", "com.example.receiver"] {
        install_tool_guest(tempdir.path(), id, TOOL_CATALOG_GUEST);
    }
    std::fs::write(
        tempdir.path().join("settings.json"),
        serde_json::json!({ "plugins": {
            "com.example.sender": { "config": { "role": "sender" } },
            "com.example.receiver": { "config": { "role": "receiver" } }
        }})
        .to_string(),
    )
    .unwrap();
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let (mut host, warnings) = runtime
        .open_session(SessionHostOpen {
            session_config: SessionConfig::with_id(tempdir.path(), "two-guest-catalog"),
            mode: SessionMode::Build,
            frontend: SessionFrontend::Headless,
            interactive: false,
            connection: Some(test_connection()),
            resolve_default: false,
            completion_callback: None,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        2
    );
    let receiver = host
        .tool_catalog
        .view()
        .snapshot()
        .get("SourceSave")
        .unwrap()
        .clone();
    let receiver_generation = receiver.generation();
    assert!(
        receiver
            .owner()
            .as_str()
            .starts_with("mimir.plugin.com.example.receiver.")
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("WebSaveSource")
            .unwrap()
            .owner()
            .as_str()
            .starts_with("mimir.plugin.com.example.sender.")
    );
    drop(receiver);
    let agent = host.session.agent().unwrap();
    let result = agent
        .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "source" }))
        .await
        .unwrap();
    assert!(!result.is_error, "{}", result.result);
    assert_eq!(result.result, "guest-source-saved");

    let started = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::new(tokio::sync::Notify::new());
    let _pause = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.pause"),
            Arc::new(CatalogProbe {
                name: "HostPause",
                pause: Some((started.clone(), resume.clone())),
            }),
        )
        .unwrap();
    let paused_agent = agent.clone();
    let pinned_call = tokio::spawn(async move {
        paused_agent
            .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "pause" }))
            .await
            .unwrap()
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    let replacement = host
        .tool_catalog
        .takeover(
            mimir_tools::ToolOwner::new("test.replacement"),
            receiver_generation,
            Arc::new(CatalogProbe {
                name: "SourceSave",
                pause: None,
            }),
        )
        .unwrap();
    assert_ne!(replacement.generation(), receiver_generation);
    assert_eq!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .unwrap()
            .generation(),
        replacement.generation()
    );
    resume.notify_one();
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), pinned_call)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        result.result, "guest-source-saved",
        "guest snapshot must not retarget to the replacement"
    );
    assert!(!result.is_error);
    host.tool_catalog
        .withdraw(replacement.owner(), replacement.generation())
        .await
        .unwrap();
    assert_eq!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .unwrap()
            .generation(),
        receiver_generation
    );

    let blocked = Arc::new(tokio::sync::Notify::new());
    let _block = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.block"),
            Arc::new(HostBlock {
                started: blocked.clone(),
            }),
        )
        .unwrap();
    let blocked_agent = agent.clone();
    let blocked_call = tokio::spawn(async move {
        blocked_agent
            .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "block" }))
            .await
            .unwrap()
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), blocked.notified())
        .await
        .unwrap();
    let receiver_mount = host
        .plugin_mounts
        .iter()
        .find(|mount| mount.plugin_id() == "com.example.receiver")
        .unwrap();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        receiver_mount.carrier_failed("receiver lost during nested invocation"),
    )
    .await
    .unwrap();
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), blocked_call)
        .await
        .unwrap()
        .unwrap();
    assert!(
        result.is_error,
        "cancelled nested receiver must not report success"
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("SourceSave")
            .is_none()
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("WebSaveSource")
            .is_some()
    );
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        1
    );

    let missing = agent
        .execute_tool_once("WebSaveSource", serde_json::json!({ "value": "absent" }))
        .await
        .unwrap();
    assert!(missing.is_error);
    assert!(
        missing
            .result
            .contains("snapshot does not contain tool `SourceSave`"),
        "{}",
        missing.result
    );
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("WebSaveSource")
            .is_some(),
        "optional catalog membership must not retire the sender"
    );
    drop(agent);
    assert!(runtime.close_session(&mut host).await.completed());
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        0
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn real_guest_tool_is_model_invoked_by_parent_and_subagent() {
    let tempdir = tempfile::tempdir().unwrap();
    install_tool_guest(
        tempdir.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST,
    );
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let connection = test_connection();
    let (mut host, warnings) = runtime
        .open_session(SessionHostOpen {
            session_config: SessionConfig::with_id(tempdir.path(), "tool-catalog-models"),
            mode: SessionMode::Build,
            frontend: SessionFrontend::Headless,
            interactive: false,
            connection: Some(connection.clone()),
            resolve_default: false,
            completion_callback: None,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await
        .expect("session with a real guest tool should open");
    assert!(warnings.is_empty(), "{warnings:?}");

    let credentials = HashMap::new();
    let provider = GuestToolProvider::default();
    let (builder, warning) = crate::agent::MimirAgentBuilder::for_session(
        host.session_config.clone(),
        host.mcp.clone(),
        host.tool_catalog.clone(),
        host.prompt_context.clone(),
        runtime.config_store(),
        &credentials,
    );
    assert!(warning.is_none(), "{warning:?}");
    let builder = builder
        .with_observation_broker(host.observation_broker.clone())
        .with_agent_interception(host.agent_interception.clone())
        .with_provider_override(connection.provider_id(), Arc::new(provider.clone()));
    let parent = builder
        .build_parent(ParentAgentBuild {
            connection: &connection,
            classifier_connection: None,
            mode: SessionMode::Build,
            trace_recorder: None,
            interactive: false,
            session_memory: Arc::clone(&host.memory),
            subagents: None,
        })
        .expect("model-driven parent should build on the live catalog");
    let child = builder
        .build_subagent(crate::subagents::runs::SubagentBuildRequest {
            run_id: "guest-tool-child".to_string(),
            launch: crate::subagents::runs::SubagentLaunch {
                agent: "general-purpose".to_string(),
                role: None,
                _profile: None,
                report_sink: None,
                attempt: crate::subagents::runs::SubagentAttemptInput {
                    brief: mimir_types::SubagentBrief {
                        objective: "Invoke the installed guest tool".to_string(),
                        scope: None,
                        known_findings: Vec::new(),
                        constraints: Vec::new(),
                        acceptance_criteria: Vec::new(),
                        verification: Vec::new(),
                    },
                    parent_context: mimir_agent::DelegationContextSnapshot {
                        current_request: "Invoke the installed guest tool".to_string(),
                        references: Vec::new(),
                        skills: Vec::new(),
                        task_intent: mimir_types::TaskIntent::CodeTask,
                        plan_markdown: None,
                        plan_artifact: None,
                        issue_updates: Vec::new(),
                        parent_session_mode: mimir_types::SessionMode::Build,
                        parent_turn_mode: mimir_types::TurnMode::Build(
                            mimir_types::BuildSubmode::Code,
                        ),
                    },
                    description: "guest tool child".to_string(),
                    operation: crate::subagents::assignment::DelegationOperation::Launch,
                    relations: crate::subagents::assignment::DelegationRelations::default(),
                    handoff: None,
                    execution_window: Some(mimir_agent::ExecutionWindow::new(
                        std::time::Duration::from_mins(1),
                        mimir_agent::ExecutionBudgetSource::SubagentAllocation,
                    )),
                    run_in_background: false,
                    parent_tool_call_id: None,
                },
                role_context: None,
                working_dir: host.session_config.cwd.clone(),
                role_prompt: "Invoke the requested tool.".to_string(),
                mode_selection: mimir_agent::turn_mode::code_task_selection(),
                connection: connection.clone(),
                effective_tools: vec!["GuestEcho".to_string()],
                mcp_servers: crate::subagents::definition::McpServerScope::None,
                preloaded_skills: Vec::new(),
                reasoning_level: None,
                definition_timeout: std::num::NonZeroU64::new(60),
            },
        })
        .expect("model-driven subagent should build on the live catalog");

    for (agent, prompt) in [
        (&parent, "Parent invokes the guest tool"),
        (&child, "Subagent invokes the guest tool"),
    ] {
        let output = agent
            .run(mimir_agent::RunInput::new(prompt))
            .await
            .expect("model-driven guest tool turn should complete");
        assert_eq!(output.text(), "guest tool observed");
    }
    assert_eq!(
        provider
            .observed_results
            .load(std::sync::atomic::Ordering::SeqCst),
        2,
        "both model histories should receive the real guest result"
    );

    drop((parent, child));
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
#[ignore = "requires all five independently built packages and existing memory in MIMIR_LIVE_PLUGIN_AGENT_DIR"]
async fn installed_packages_keep_ponytail_exactly_once_and_preserve_memory() {
    use mimir_tools::prompt_context::PromptStability::Stable;
    let agent_dir = std::env::var_os("MIMIR_LIVE_PLUGIN_AGENT_DIR")
        .map(std::path::PathBuf::from)
        .expect("set MIMIR_LIVE_PLUGIN_AGENT_DIR to the isolated installed-package agent home");
    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(&agent_dir));
    let plugin_runtime = runtime.plugin_runtime.as_ref().unwrap();
    let session = format!(
        "installed-contract-{}",
        temp.path().file_name().unwrap().to_string_lossy()
    );
    let mut host = open_test_host(&runtime, temp.path(), &session, SessionFrontend::Tui).await;
    let mut ids: Vec<_> = host
        .plugin_mounts
        .iter()
        .map(MountedPlugin::plugin_id)
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        [
            "dev.mimir.diagnostics",
            "dev.mimir.memory",
            "dev.mimir.ponytail",
            "dev.mimir.question",
            "dev.mimir.web"
        ]
    );
    assert_eq!(plugin_runtime.live_instance_count(), 5);
    let memory = |host: &SessionHost| {
        let snapshot = host.prompt_context_snapshot();
        let section = snapshot
            .sections(Stable)
            .find(|section| section.name() == "dev.mimir.memory:memory")
            .expect("seed real memory before running the installed-package contract");
        (
            section.owner().id().to_string(),
            section.generation(),
            section.content().to_string(),
        )
    };
    let before = memory(&host);
    assert!(!before.2.is_empty());
    for (command, expected) in [
        ("full", 1),
        ("full", 1),
        ("status", 1),
        ("off", 0),
        ("off", 0),
        ("status", 0),
        ("full", 1),
    ] {
        let outcome = host
            .command_snapshot()
            .accept(&format!("/dev.mimir.ponytail:{command}"))
            .unwrap()
            .unwrap()
            .dispatch()
            .await
            .unwrap();
        let crate::commands::CommandOutcome::Display(status) = outcome else {
            panic!("Ponytail command should return status");
        };
        assert_eq!(
            status,
            format!(
                "Ponytail: {} (this session).",
                if expected == 1 { "full" } else { "off" }
            )
        );
        assert_eq!(
            host.prompt_context_snapshot()
                .sections(Stable)
                .filter(|section| section.name() == "dev.mimir.ponytail:guidance")
                .count(),
            expected
        );
        assert_eq!(
            memory(&host),
            before,
            "Ponytail {command} changed foreign memory"
        );
        eprintln!(
            "installed Ponytail {command}: guidance={expected}, memory owner/generation/content unchanged"
        );
    }
    assert!(runtime.close_session(&mut host).await.completed());
    assert_eq!(plugin_runtime.live_instance_count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn carrier_fatal_loss_interrupts_active_guest_tool_and_withdraws_it() {
    let tempdir = tempfile::tempdir().unwrap();
    install_tool_guest(
        tempdir.path(),
        "com.example.tool-catalog",
        TOOL_CATALOG_GUEST,
    );
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let (mut host, warnings) = runtime
        .open_session(SessionHostOpen {
            session_config: SessionConfig::with_id(tempdir.path(), "tool-catalog-fatal"),
            mode: SessionMode::Build,
            frontend: SessionFrontend::Headless,
            interactive: false,
            connection: Some(test_connection()),
            resolve_default: false,
            completion_callback: None,
            mcp_servers: Vec::new(),
            require_trace: false,
            tool_extensions: mimir_tools::Extensions::default(),
        })
        .await
        .expect("session with blocking guest tool should open");
    assert!(warnings.is_empty(), "{warnings:?}");

    let started = Arc::new(tokio::sync::Notify::new());
    let _host_block = host
        .tool_catalog
        .add(
            mimir_tools::ToolOwner::new("test.native"),
            Arc::new(HostBlock {
                started: Arc::clone(&started),
            }),
        )
        .expect("blocking native target should join the catalog");
    let agent = host
        .session
        .agent()
        .expect("parent agent should be attached");
    let call = tokio::spawn(async move {
        agent
            .execute_tool_once("GuestBlocking", serde_json::json!({ "value": "wait" }))
            .await
            .expect("accepted guest call should settle")
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), started.notified())
        .await
        .expect("nested host target should start");

    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        host.plugin_mounts[0].carrier_failed("guest store became unusable"),
    )
    .await
    .expect("fatal recovery should drain the active guest call");
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), call)
        .await
        .expect("guest call should settle after interruption")
        .expect("guest call task should not panic");
    assert!(result.is_error, "fatal interruption cannot report success");
    assert!(
        host.tool_catalog
            .view()
            .snapshot()
            .get("GuestBlocking")
            .is_none(),
        "fatal recovery must withdraw the guest contribution"
    );
    let failure = host.plugin_mounts[0]
        .mount()
        .failure()
        .await
        .expect("carrier loss should remain diagnosed");
    assert_eq!(failure[0].stage(), mimir_runtime::DiagnosticStage::Carrier);
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .live_instance_count(),
        0
    );
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
async fn every_frontend_delivers_parent_and_child_observations_to_installed_guest() {
    let tempdir = tempfile::tempdir().unwrap();
    let observer = plugin_component(include_str!("../testdata/session_observation_guest.wat"));
    install_observation_guest(tempdir.path(), "com.example.observer", &observer);
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));

    for (index, frontend) in [
        SessionFrontend::Tui,
        SessionFrontend::Headless,
        SessionFrontend::Acp,
    ]
    .into_iter()
    .enumerate()
    {
        let mut host = open_test_host(
            &runtime,
            tempdir.path(),
            &format!("observer-{index}"),
            frontend,
        )
        .await;
        assert_eq!(host.plugin_mounts.len(), 1);

        let delivered_before = runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .delivered_observation_count();
        let broker = host.observation_broker();
        let parent = mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id(format!("observer-{index}"))
            .observation_broker(broker.clone(), "parent", None::<String>)
            .build()
            .unwrap();
        let child = mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id(format!("observer-{index}"))
            .observation_broker(broker.clone(), "child", Some("parent".to_string()))
            .build()
            .unwrap();

        parent.event_emitter().emit(SessionEvent::Stream(
            mimir_agent::events::StreamEvent::TextDelta {
                index: 0,
                text: "parent".to_string(),
            },
        ));
        child.event_emitter().emit(SessionEvent::Tool(
            mimir_agent::events::ToolEvent::Progress {
                id: "tool-1".to_string(),
                text: "building".to_string(),
            },
        ));
        child.event_emitter().emit(SessionEvent::Tool(
            mimir_agent::events::ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
                tool_call_id: "tool-1".to_string(),
                stream: mimir_tools::ShellOutputStream::Stdout,
                bytes: b"chunk".to_vec(),
            }),
        ));
        broker.drain().await;

        let diagnostics = broker.take_diagnostics();
        assert!(diagnostics.is_empty(), "{frontend:?}: {diagnostics:?}");

        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .delivered_observation_count(),
            delivered_before + 3,
            "{frontend:?}: every published observation must cross the Component boundary"
        );

        assert!(runtime.close_session(&mut host).await.completed());
        assert_eq!(
            runtime
                .plugin_runtime
                .as_ref()
                .unwrap()
                .live_instance_count(),
            0
        );
    }
}

#[tokio::test]
async fn guest_failure_is_attributed_diagnostic_and_native_survivor_advances() {
    let tempdir = tempfile::tempdir().unwrap();
    let observer = plugin_component(include_str!("../testdata/session_observation_guest.wat"));
    install_observation_guest(tempdir.path(), "com.example.observer", &observer);
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "observer-failure",
        SessionFrontend::Headless,
    )
    .await;
    let broker = host.observation_broker();
    let native_sequences = Arc::new(std::sync::Mutex::new(Vec::new()));
    let observed_sequences = Arc::clone(&native_sequences);
    let native_registration = broker.observe(
        mimir_agent::ObservationOwner::native("healthy-survivor"),
        move |observation| {
            let observed_sequences = Arc::clone(&observed_sequences);
            async move {
                observed_sequences
                    .lock()
                    .unwrap()
                    .push(observation.sequence);
                Ok(())
            }
        },
    );
    let agent = mimir_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id("observer-failure")
        .observation_broker(broker.clone(), "parent", None::<String>)
        .build()
        .unwrap();
    let delivered_before = runtime
        .plugin_runtime
        .as_ref()
        .unwrap()
        .delivered_observation_count();

    for status in ["first", "second"] {
        agent
            .event_emitter()
            .emit(SessionEvent::Run(mimir_agent::events::RunEvent::Status(
                status.to_string(),
            )));
    }
    broker.drain().await;

    assert_eq!(*native_sequences.lock().unwrap(), vec![1, 2]);
    let diagnostics = broker.take_diagnostics();
    assert_eq!(diagnostics.len(), 2, "{diagnostics:?}");
    assert!(diagnostics.iter().all(|diagnostic| {
        diagnostic
            .owner
            .as_str()
            .starts_with("guest:com.example.observer:")
    }));
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("guest observation trapped"))
    );
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic
            .message
            .contains("guest Activation carrier has failed")
    }));
    assert_eq!(
        runtime
            .plugin_runtime
            .as_ref()
            .unwrap()
            .delivered_observation_count(),
        delivered_before,
        "trapping guest callbacks must not be counted as delivered"
    );

    native_registration.retire().await;
    assert!(runtime.close_session(&mut host).await.completed());
}

#[tokio::test]
#[expect(
    clippy::similar_names,
    reason = "these names distinguish established domain concepts whose spelling is naturally similar"
)]
async fn production_frontends_share_composition_and_settle_shutdown() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut tui = open_test_host(&runtime, tempdir.path(), "tui", SessionFrontend::Tui).await;
    let mut headless = open_test_host(
        &runtime,
        tempdir.path(),
        "headless",
        SessionFrontend::Headless,
    )
    .await;
    let mut acp_a = open_test_host(&runtime, tempdir.path(), "acp-a", SessionFrontend::Acp).await;
    let mut acp_b = open_test_host(&runtime, tempdir.path(), "acp-b", SessionFrontend::Acp).await;

    let tui_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let headless_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let acp_tui_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    tui.context()
        .mount(Arc::new(TuiConsumer(Arc::clone(&tui_active))))
        .await
        .expect("TUI service consumer should mount");
    headless
        .context()
        .mount(Arc::new(TuiConsumer(Arc::clone(&headless_active))))
        .await
        .expect("unsatisfied headless consumer should remain mounted");
    acp_a
        .context()
        .mount(Arc::new(TuiConsumer(Arc::clone(&acp_tui_active))))
        .await
        .expect("unsatisfied ACP consumer should remain mounted");
    assert!(tui_active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!headless_active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!acp_tui_active.load(std::sync::atomic::Ordering::SeqCst));

    acp_a
        .context()
        .mount(Arc::new(SiblingProvider))
        .await
        .expect("first ACP sibling should accept provider");
    let acp_a_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let acp_b_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    acp_a
        .context()
        .mount(Arc::new(SiblingConsumer(Arc::clone(&acp_a_active))))
        .await
        .expect("first ACP sibling consumer should mount");
    acp_b
        .context()
        .mount(Arc::new(SiblingConsumer(Arc::clone(&acp_b_active))))
        .await
        .expect("second ACP sibling consumer should remain mounted");
    assert!(acp_a_active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!acp_b_active.load(std::sync::atomic::Ordering::SeqCst));

    for host in [&mut tui, &mut headless, &mut acp_a, &mut acp_b] {
        assert!(runtime.close_session(host).await.completed());
    }
}

#[tokio::test]
async fn logical_session_replacement_installs_a_fresh_context() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current = open_test_host(&runtime, tempdir.path(), "first", SessionFrontend::Tui).await;
    current
        .context()
        .mount(Arc::new(SiblingProvider))
        .await
        .expect("first logical session should accept marker service");
    let next = open_test_host(&runtime, tempdir.path(), "second", SessionFrontend::Tui).await;

    assert!(
        runtime
            .replace_session(&mut current, next, false)
            .await
            .expect("logical session replacement should succeed")
            .completed()
    );
    let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
    current
        .context()
        .mount(Arc::new(SiblingConsumer(Arc::clone(&active))))
        .await
        .expect("new logical session consumer should remain mounted");
    assert!(!active.load(std::sync::atomic::Ordering::SeqCst));
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn unsettled_replacement_is_retained_and_retried_on_close() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current =
        open_test_host(&runtime, tempdir.path(), "retired", SessionFrontend::Acp).await;
    let incomplete = SessionHostShutdownOutcome {
        parent: mimir_agent::HostCleanupStatus::TimedOut,
        subagents_settled: true,
        mcp_settled: true,
        retired_settled: true,
    };
    current.force_shutdown_outcomes([incomplete.clone(), incomplete]);
    let next = open_test_host(&runtime, tempdir.path(), "active", SessionFrontend::Acp).await;

    let replacement = runtime
        .replace_session(&mut current, next, false)
        .await
        .expect("logical session replacement should succeed");
    assert!(!replacement.completed());
    assert_eq!(runtime.retired_session_count().await, 1);

    assert!(runtime.close_session(&mut current).await.completed());
    assert_eq!(runtime.retired_session_count().await, 0);
}

#[tokio::test]
async fn runtime_retains_host_until_its_retired_agent_generation_settles() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current = open_test_host(
        &runtime,
        tempdir.path(),
        "retiring-agent",
        SessionFrontend::Acp,
    )
    .await;
    let old_agent = Arc::new(
        mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id("retiring-agent")
            .build()
            .expect("agent should build"),
    );
    let old_agent_weak = Arc::downgrade(&old_agent);
    current.force_retired_agent_outcomes([
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::Completed,
    ]);
    assert!(!current.retire_agent_generation(old_agent).await);
    let next = open_test_host(
        &runtime,
        tempdir.path(),
        "active-agent",
        SessionFrontend::Acp,
    )
    .await;

    let replacement = runtime
        .replace_session(&mut current, next, false)
        .await
        .expect("logical session replacement should succeed");

    assert!(!replacement.completed());
    assert_eq!(runtime.retired_session_count().await, 1);
    assert!(old_agent_weak.upgrade().is_some());
    assert!(runtime.close_session(&mut current).await.completed());
    assert_eq!(runtime.retired_session_count().await, 0);
    assert!(old_agent_weak.upgrade().is_none());
}

#[test]
fn staged_subagent_bindings_share_the_live_profile_catalog_until_cutover() {
    let live = SubagentRuns::new("live", 1, |_| {});
    let staged = SubagentRuns::with_profiles("staged", 1, |_| {}, live.profiles());
    let row = |name: &str| crate::subagents::runs::SubagentType {
        name: name.to_string(),
        description: name.to_string(),
        plan_eligible: true,
        built_in: true,
        source: None,
        effective_tools: Vec::new(),
        warning: None,
    };
    live.set_types(vec![row("original")]);
    live.set_catalog_warnings(vec!["original warning".to_string()]);
    staged.set_types(vec![row("candidate")]);
    staged.set_catalog_warnings(vec!["candidate warning".to_string()]);

    let definition = crate::subagents::definition::AgentDefinition::builtins()
        .into_iter()
        .next()
        .expect("built-in profile");
    staged
        .profiles()
        .add(
            mimir_agent::profiles::AgentProfileOwner::built_in("shared-profile"),
            crate::subagents::runtime::descriptor_from_definition(&definition),
        )
        .expect("staged binding should contribute to the sole live catalog");

    assert!(live.profiles().snapshot().find(&definition.name).is_some());
    assert_eq!(live.types()[0].name, "original");
    assert_eq!(live.catalog_warnings(), ["original warning"]);

    live.install_runtime_from(&staged);

    assert_eq!(live.types()[0].name, "candidate");
    assert_eq!(live.catalog_warnings(), ["candidate warning"]);
}

#[tokio::test]
async fn every_frontend_host_replacement_preserves_context() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    for (index, frontend) in [
        SessionFrontend::Tui,
        SessionFrontend::Headless,
        SessionFrontend::Acp,
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("replace-{index}");
        let mut current = open_test_host(&runtime, tempdir.path(), &id, frontend).await;
        current
            .context()
            .mount(Arc::new(SiblingProvider))
            .await
            .expect("generation context should accept marker service");

        let preserved_subagents = current.subagents.clone();
        let preserved_mcp = current.mcp.clone();
        let mut next = open_test_host(&runtime, tempdir.path(), &id, frontend).await;
        next.session_config.subagents.max_concurrent = 2;

        assert!(
            runtime
                .replace_session(&mut current, next, true)
                .await
                .expect("context-preserving replacement should succeed")
                .completed()
        );
        assert!(
            current.subagents.shares_runtime_with(&preserved_subagents),
            "{frontend:?} replacement host must own the runtime bound into preserved native tools"
        );
        assert!(
            current.mcp.shares_runtime_with(&preserved_mcp),
            "{frontend:?} replacement host must own the MCP runtime bound into preserved native tools"
        );
        assert_eq!(current.subagents.max_concurrent(), 2);
        let active = Arc::new(std::sync::atomic::AtomicBool::new(false));
        current
            .context()
            .mount(Arc::new(SiblingConsumer(Arc::clone(&active))))
            .await
            .expect("preserved Context consumer should mount");
        assert!(
            active.load(std::sync::atomic::Ordering::SeqCst),
            "{frontend:?} replacement must preserve Context"
        );
        assert!(runtime.close_session(&mut current).await.completed());
    }
}

#[tokio::test]
async fn context_preserving_replacement_reactivates_model_runtime_consumers() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "model-runtime-replacement").await;
    let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
    current
        .context()
        .mount(Arc::new(ModelRuntimeConsumer(Arc::clone(&observed))))
        .await
        .expect("Model Runtime consumer should mount");

    let mut next =
        open_connected_test_host(&runtime, tempdir.path(), "model-runtime-replacement").await;
    next.connected_provider = Some(test_connection_for_model("replacement-model"));
    assert!(
        runtime
            .replace_session(&mut current, next, true)
            .await
            .expect("context-preserving replacement should succeed")
            .completed()
    );
    assert_eq!(
        *observed
            .lock()
            .expect("model runtime observations are available"),
        ["host-replacement-model", "replacement-model"]
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test(start_paused = true)]
async fn failed_model_runtime_retirement_restores_live_host_ownership() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "model-runtime-stuck").await;
    current
        .context()
        .mount(Arc::new(StuckModelRuntimeConsumer))
        .await
        .expect("stuck Model Runtime consumer should mount");
    let preserved_subagents = current.subagents.clone();
    let preserved_mcp = current.mcp.clone();

    let mut next = open_connected_test_host(&runtime, tempdir.path(), "model-runtime-stuck").await;
    next.connected_provider = Some(test_connection_for_model("replacement-model"));
    let error = runtime
        .replace_session(&mut current, next, true)
        .await
        .expect_err("stuck provider retirement should reject replacement");

    assert!(error.to_string().contains("retirement did not settle"));
    assert!(current.subagents.shares_runtime_with(&preserved_subagents));
    assert!(current.mcp.shares_runtime_with(&preserved_mcp));
    assert_eq!(
        current
            .connected_provider
            .as_ref()
            .expect("original provider should remain attached")
            .model(),
        "host-replacement-model"
    );
}

#[tokio::test]
async fn context_preserving_replacement_rebuilds_agent_on_preserved_interception_service() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "interception-preserved").await;
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let callback_calls = Arc::clone(&calls);
    let registration = current.agent_interception.intercept_tool_pre_execution(
        mimir_agent::InterceptionOwner::native("host-replacement-test"),
        mimir_agent::InterceptionPlacement::Normal,
        move |input| {
            let calls = Arc::clone(&callback_calls);
            async move {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(mimir_agent::ToolPreExecutionOutcome::Deny(
                    input,
                    "preserved interception marker".to_string(),
                ))
            }
        },
    );
    let next = open_connected_test_host(&runtime, tempdir.path(), "interception-preserved").await;

    assert!(
        runtime
            .replace_session(&mut current, next, true)
            .await
            .expect("context-preserving replacement should succeed")
            .completed()
    );
    let result = current
        .session
        .agent()
        .expect("replacement agent should remain attached")
        .execute_tool_once(mimir_tools::tool_names::READ_FILE, serde_json::json!({}))
        .await
        .expect("intercepted explicit tool should return a record");

    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(result.result.contains("preserved interception marker"));
    registration.retire().await;
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn committed_generation_refreshes_native_skills_and_subagent_admission() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let agent_dir = tempdir.path().join(".mimir/agents");
    std::fs::create_dir_all(&agent_dir).expect("agent directory should be created");
    std::fs::write(
        agent_dir.join("live-refresh.md"),
        "---\ndescription: Uses a live skill\nskills: [live-refresh-skill]\n---\nUse the selected skill.\n",
    )
    .expect("agent definition should be written");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current = open_connected_test_host(&runtime, tempdir.path(), "generation-commit").await;
    assert!(
        current
            .subagents
            .catalog_warnings()
            .iter()
            .any(|warning| warning.contains("unknown skills"))
    );

    let connection = current
        .connected_provider
        .clone()
        .expect("connected test host should retain its connection");
    let (credentials, _) = runtime.config_store().load_auth();
    let (agent, _) = current
        .build_agent_generation(
            &runtime,
            &connection,
            &credentials,
            SessionMode::Build,
            false,
        )
        .expect("generation should build before the native refresh commits");
    let skill_dir = tempdir.path().join(".mimir/skills/live-refresh-skill");
    std::fs::create_dir_all(&skill_dir).expect("skill directory should be created");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: live-refresh-skill\ndescription: Live refresh skill\n---\nnew skill body\n",
    )
    .expect("skill should be written");

    let session_config = current.session_config.clone();
    let subagents = current.subagents.clone();
    let warnings = current.commit_agent_generation_context(
        &runtime,
        &session_config,
        Some(&connection),
        false,
        &subagents,
    );
    assert!(
        warnings
            .iter()
            .all(|warning| !warning.contains("unknown skills"))
    );
    assert!(
        current
            .prompt_context_snapshot()
            .find_skill_named("live-refresh-skill")
            .is_some()
    );
    assert!(
        current
            .subagents
            .types()
            .iter()
            .any(|row| row.name == "live-refresh")
    );
    assert!(
        agent
            .prompt_context_snapshot()
            .find_skill_named("live-refresh-skill")
            .is_some()
    );

    let (_replacement, _) = current
        .build_agent_generation(
            &runtime,
            &connection,
            &credentials,
            SessionMode::Build,
            false,
        )
        .expect("replacement should build while the skill is installed");
    std::fs::remove_dir_all(&skill_dir).expect("skill should be removed");
    let session_config = current.session_config.clone();
    let subagents = current.subagents.clone();
    let warnings = current.commit_agent_generation_context(
        &runtime,
        &session_config,
        Some(&connection),
        false,
        &subagents,
    );
    assert!(
        current
            .prompt_context_snapshot()
            .find_skill_named("live-refresh-skill")
            .is_none()
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("unknown skills"))
    );
    assert!(
        current
            .subagents
            .types()
            .iter()
            .all(|row| row.name != "live-refresh")
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn failed_context_preserving_replacement_leaves_native_generations_retryable() {
    use mimir_tools::prompt_context::PromptStability;

    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    std::fs::write(tempdir.path().join("AGENTS.md"), "guideline generation one")
        .expect("initial guideline should be written");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current = open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
    let before = current.prompt_context_snapshot();
    let before_identity = before.cache_identity();
    let before_guideline = before
        .sections(PromptStability::Stable)
        .find(|section| section.owner().id() == "mimir.instructions")
        .expect("initial native guideline should be present");
    let before_generation = before_guideline.generation();
    assert!(
        before_guideline
            .content()
            .contains("guideline generation one")
    );

    let mut rejected = open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
    std::fs::write(tempdir.path().join("AGENTS.md"), "guideline generation two")
        .expect("replacement guideline should be written");
    rejected.session.detach_agent();
    let error = runtime
        .replace_session(&mut current, rejected, true)
        .await
        .expect_err("inconsistent staged ownership should reject replacement");
    assert!(
        error
            .to_string()
            .contains("requires agent and connection ownership to agree")
    );

    let after_rejection = current.prompt_context_snapshot();
    assert_eq!(after_rejection.cache_identity(), before_identity);
    let after_rejection_guideline = after_rejection
        .sections(PromptStability::Stable)
        .find(|section| section.owner().id() == "mimir.instructions")
        .expect("rejected replacement must retain the current guideline");
    assert_eq!(after_rejection_guideline.generation(), before_generation);
    assert!(
        after_rejection_guideline
            .content()
            .contains("guideline generation one")
    );

    let retry = open_connected_test_host(&runtime, tempdir.path(), "registry-retry").await;
    assert!(
        runtime
            .replace_session(&mut current, retry, true)
            .await
            .expect("retry should succeed")
            .completed()
    );
    let refreshed = current.prompt_context_snapshot();
    let refreshed_guideline = refreshed
        .sections(PromptStability::Stable)
        .find(|section| section.owner().id() == "mimir.instructions")
        .expect("successful retry should retain native guidelines");
    assert_ne!(refreshed_guideline.generation(), before_generation);
    assert!(
        refreshed_guideline
            .content()
            .contains("guideline generation two")
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn context_preserving_replacement_keeps_one_prompt_registry() {
    use mimir_tools::prompt_context::{
        PromptLayer, PromptOwner, PromptSectionSpec, PromptStability,
    };

    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut current =
        open_connected_test_host(&runtime, tempdir.path(), "registry-preserved").await;
    let contribution = current
        .prompt_context
        .add_section(
            PromptOwner::native("mimir.test.host-replacement"),
            PromptSectionSpec {
                local_name: "preserved".to_string(),
                content: "preserved registry marker".to_string(),
                stability: PromptStability::Stable,
                layer: PromptLayer::Project,
                order: 99,
            },
        )
        .expect("test prompt contribution should register");
    let expected_identity = current.prompt_context_snapshot().cache_identity().clone();
    let next = open_connected_test_host(&runtime, tempdir.path(), "registry-preserved").await;
    assert!(
        next.prompt_context_snapshot()
            .sections(PromptStability::Stable)
            .all(|section| section.content() != "preserved registry marker")
    );

    assert!(
        runtime
            .replace_session(&mut current, next, true)
            .await
            .expect("context-preserving replacement should succeed")
            .completed()
    );
    let host_snapshot = current.prompt_context_snapshot();
    let preserved = host_snapshot
        .sections(PromptStability::Stable)
        .find(|section| section.content() == "preserved registry marker")
        .expect("host should retain the preserved registry contribution");
    assert_eq!(preserved.generation(), contribution.generation());
    assert_eq!(host_snapshot.cache_identity(), expected_identity);

    let agent_snapshot = current
        .session
        .agent()
        .expect("replacement agent should remain attached")
        .prompt_context_snapshot();
    assert_eq!(agent_snapshot.cache_identity(), expected_identity);
    assert_eq!(
        agent_snapshot
            .sections(PromptStability::Stable)
            .find(|section| section.content() == "preserved registry marker")
            .map(|section| section.generation()),
        Some(contribution.generation())
    );

    let context_identity = Arc::new(std::sync::Mutex::new(None));
    current
        .context()
        .mount(Arc::new(PromptContextConsumer(Arc::clone(
            &context_identity,
        ))))
        .await
        .expect("preserved Context should expose prompt context service");
    assert_eq!(
        context_identity
            .lock()
            .expect("prompt context observation poisoned")
            .as_deref(),
        Some(expected_identity.as_str())
    );
    assert!(runtime.close_session(&mut current).await.completed());
}

#[tokio::test]
async fn replacement_agent_restores_persisted_projection_before_cutover() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "replacement-projection",
        SessionFrontend::Acp,
    )
    .await;
    let persisted = mimir_types::Message::assistant_with_metadata(
        mimir_types::MessageContent::Text("persisted state".to_string()),
        mimir_types::MessageMetadata {
            usage: Some(mimir_types::Usage {
                input_tokens: 37,
                output_tokens: 5,
                ..mimir_types::Usage::default()
            }),
            ..mimir_types::MessageMetadata::default()
        },
    );
    host.memory()
        .checkpoint("replacement-projection", &[persisted], &[])
        .await
        .expect("projection should persist");
    let agent = mimir_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id("replacement-projection")
        .build()
        .expect("agent should build");

    let projection = host
        .restore_agent_generation(&agent, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("replacement projection should restore");

    assert_eq!(agent.messages(), projection.model_messages);
    assert_eq!(agent.usage(), projection.usage);
    assert_eq!(agent.usage().input_tokens, 37);
    assert!(host.shutdown().await.completed());
}

#[tokio::test]
async fn unsettled_agent_generation_remains_owned_until_retry_settles() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let runtime = RuntimeHost::new(ConfigStore::from_agent_dir(tempdir.path()));
    let mut host = open_test_host(
        &runtime,
        tempdir.path(),
        "retired-agent",
        SessionFrontend::Acp,
    )
    .await;
    let old_agent = Arc::new(
        mimir_agent::Agent::builder()
            .provider(NoopProvider)
            .session_id("retired-agent")
            .build()
            .expect("agent should build"),
    );
    let old_agent_weak = Arc::downgrade(&old_agent);
    host.force_retired_agent_outcomes([
        mimir_agent::HostCleanupStatus::TimedOut,
        mimir_agent::HostCleanupStatus::Completed,
    ]);

    assert!(!host.retire_agent_generation(old_agent).await);
    assert_eq!(host.retired_agent_generation_count(), 1);
    assert!(old_agent_weak.upgrade().is_some());

    assert!(
        host.retry_retired_agent_generations(std::time::Duration::ZERO)
            .await
    );
    assert_eq!(host.retired_agent_generation_count(), 0);
    assert!(old_agent_weak.upgrade().is_none());
    assert!(host.shutdown().await.completed());
}

#[test]
fn completion_requires_parent_subagents_and_mcp_to_settle() {
    let completed = SessionHostShutdownOutcome::already_completed();
    assert!(completed.completed());
    for outcome in [
        SessionHostShutdownOutcome {
            parent: mimir_agent::HostCleanupStatus::TimedOut,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            parent: mimir_agent::HostCleanupStatus::Failed("failed".into()),
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            subagents_settled: false,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            mcp_settled: false,
            ..completed.clone()
        },
        SessionHostShutdownOutcome {
            retired_settled: false,
            ..completed.clone()
        },
    ] {
        assert!(!outcome.completed());
    }
}

#[tokio::test]
async fn shared_headless_and_acp_resolver_discovers_live_explicit_default() {
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test server should bind");
    let address = listener.local_addr().expect("test server address");
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("listing request");
        let mut request = [0_u8; 2048];
        let read = stream
            .read(&mut request)
            .await
            .expect("request should be readable");
        assert!(String::from_utf8_lossy(&request[..read]).starts_with("GET /v1/models "));
        let body = r#"{"data":[{"id":"live-explicit"}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(response.as_bytes())
            .await
            .expect("response should be written");
    });

    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let store = ConfigStore::from_agent_dir(tempdir.path());
    std::fs::create_dir_all(store.models_dev_cache_path().parent().unwrap())
        .expect("cache directory should be created");
    std::fs::write(
        store.models_dev_cache_path(),
        format!(
            r#"{{"providers":{{"host-provider":{{"id":"host-provider","name":"Host Provider","env":["HOST_PROVIDER_KEY"],"api":"http://{address}/v1","npm":"@ai-sdk/openai-compatible","models":{{"catalog-only":{{"name":"Catalog Only","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}}}}}}}}}},"models":{{"vendor/live-explicit":{{"name":"Live Explicit","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":131072,"output":8192}}}}}}}}"#
        ),
    )
    .expect("combined catalog should be written");
    store
        .save_global_default_model("host-provider", "live-explicit")
        .expect("saved default should be written");
    let (settings, warnings) = store.load_global_settings();
    assert!(
        warnings.is_empty(),
        "unexpected settings warnings: {warnings:?}"
    );
    let mut session = SessionConfig::with_id(tempdir.path(), "shared-host-resolution");
    session.apply_settings(settings);
    let credentials = HashMap::from([(
        "host-provider".to_string(),
        ProviderCredential::api_key("test-key"),
    )]);

    let (connection, warnings) = resolve_default_connection(&store, &mut session, &credentials)
        .await
        .expect("shared host resolver should discover the explicit default");

    assert!(
        warnings.is_empty(),
        "unexpected resolution warnings: {warnings:?}"
    );
    assert_eq!(connection.provider_id(), "host-provider");
    assert_eq!(connection.model(), "live-explicit");
    assert_eq!(connection.context_window(), 131_072);
    assert_eq!(connection.max_output_tokens(), Some(8192));
    server.await.expect("test server should finish");
}
