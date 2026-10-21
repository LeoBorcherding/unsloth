use super::super::*;

use super::support::*;

#[tokio::test]
async fn startup_splash_projects_real_plugins_of_both_lifetimes_without_mcp() {
    use crate::runtime::{RuntimeHost, SessionFrontend, SessionHostOpen};

    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Tui,
    );
    // The splash lists manifest names, and the id when a package has none.
    for (id, lifetime, name) in [
        ("example.session", "session", "name = \"Session example\"\n"),
        ("example.runtime", "runtime", ""),
    ] {
        let package = temp.path().join("plugins").join(id);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(
            package.join("mimir-plugin.toml"),
            format!("manifest_version = 1\nid = \"{id}\"\n{name}version = \"0.0.0\"\nartifact = \"plugin.wasm\"\nlifetime = \"{lifetime}\"\n"),
        )
        .unwrap();
        std::fs::write(
            package.join("plugin.wasm"),
            mimir_test_support::guest("sdk_lifecycle"),
        )
        .unwrap();
    }
    runtime.start_plugins(temp.path()).await.unwrap();
    let (host, warnings) = runtime
        .open_session(
            SessionHostOpen {
                session_config: SessionConfig::with_id(temp.path(), "splash-plugins"),
                mode: mimir_agent::SessionMode::Build,
                frontend: SessionFrontend::Tui,
                interactive: true,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            None,
        )
        .await
        .unwrap();
    let mut app = App::new_with_host(
        EventHandler::new_for_test(),
        host,
        runtime.clone(),
        warnings,
    );
    assert_eq!(app.session.plugin_names, ["Session example"]);
    assert_eq!(runtime.process_plugin_names(), ["example.runtime"]);
    assert_eq!(
        app.startup_splash.plugin_names(),
        ["Session example", "example.runtime"]
    );
    assert!(app.startup_splash.mcp_server_names().is_empty());

    // A standalone MCP name resembling a plugin is not evidence of ownership.
    std::fs::write(
        temp.path().join("mcp.json"),
        r#"{"mcpServers":{"example-session":{"transport":"http","url":"http://127.0.0.1:1/mcp"}}}"#,
    )
    .unwrap();
    assert!(app.controller().mcp.reload().await.is_empty());
    app.apply_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert_eq!(app.startup_splash.mcp_server_names(), ["example-session"]);
    assert_eq!(
        app.startup_splash.plugin_names(),
        ["Session example", "example.runtime"]
    );

    std::fs::write(temp.path().join("mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    assert!(app.controller().mcp.reload().await.is_empty());
    app.submit_prompt(prompt_submission("/extensions")).await;
    let Event::App(completion @ AppEvent::ExtensionsFinished { .. }) =
        app.events.next().await.unwrap()
    else {
        panic!("expected extension completion event");
    };
    app.handle_app_event(completion).await.unwrap();
    assert!(app.startup_splash.mcp_server_names().is_empty());
    assert_eq!(
        app.startup_splash.plugin_names(),
        ["Session example", "example.runtime"]
    );
    app.controller().detach_tui().await;
    app.attachment.clone().release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

async fn open_offline_native_controller(
    root: &std::path::Path,
    address: std::net::SocketAddr,
) -> (
    crate::runtime::RuntimeHost,
    std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
) {
    use crate::runtime::{RuntimeHost, SessionFrontend, SessionHostOpen};

    let store = crate::config::ConfigStore::from_agent_dir(root);
    std::fs::write(
        root.join("models.json"),
        json!({
            "providers": {"bench": {
                "baseUrl": format!("http://{address}/v1"),
                "api": "openai-chat-completions", "auth": "none",
                "models": {"offline": {"limit": {"context": 128_000}, "reasoning": true}}
            }}
        })
        .to_string(),
    )
    .unwrap();
    let (settings, _) = store.load_settings_with_project(root, false);
    let mut config = SessionConfig::with_id(root, "offline-initial");
    config.dir = root.join("sessions");
    config.custom_providers = settings.custom_providers;
    config.default_provider = Some("bench".into());
    config.default_model = Some("offline".into());
    let connection = crate::llm::connection::connection_for_saved_model(
        "bench",
        "offline",
        &config,
        &std::collections::HashMap::new(),
    )
    .unwrap();
    let runtime = RuntimeHost::new(store, SessionFrontend::Tui);
    let (attachment, _) = runtime
        .open_controller(
            SessionHostOpen {
                session_config: config,
                mode: mimir_agent::SessionMode::Build,
                frontend: SessionFrontend::Tui,
                interactive: true,
                connection: Some(connection),
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            false,
        )
        .await
        .unwrap();
    (runtime, attachment)
}

#[tokio::test]
async fn offline_native_model_survives_session_switch_and_new_session() {
    let temp = tempfile::tempdir().unwrap();
    // Reserve an address without listening: no discovery or inference can succeed.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let (runtime, attachment) =
        open_offline_native_controller(temp.path(), socket.local_addr().unwrap()).await;
    let initial = attachment.controller.presentation();
    assert!(
        initial.connection.as_ref().unwrap().resolved().is_none(),
        "carry the catalog-backed connection, not a Native draft"
    );
    let initial_catalog = initial.config.model_catalog.0.clone();
    let initial_generation = initial_catalog.model("bench/offline").unwrap().generation;
    let config = initial.config.clone();
    let memory = mimir_memory::JsonlSessionStore::with_cwd(&config.dir, &config.cwd);
    memory
        .append_entries(
            "offline-restored",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(Message::user(
                "offline restored sentinel",
            ))],
        )
        .await
        .unwrap();
    let broker = attachment.controller.attach_tui().await.unwrap();
    let mut app = App::new_with_session(
        EventHandler::new_for_test(),
        attachment,
        broker,
        runtime.clone(),
        Vec::new(),
    );
    let mut destination = config.clone();
    destination.id = "offline-restored".into();
    // Carried selection, not an unrelated default, governs the destination.
    destination.default_model = Some("not-selected".into());
    app.open_session_in_background(destination, true, None, "Saved session".into());
    finish_loading(&mut app).await;
    assert_eq!(app.session.config.id, "offline-restored");
    assert_eq!(app.state.transcript.turns.len(), 1);
    assert_eq!(
        app.state.transcript.turns[0].text_content(),
        "offline restored sentinel"
    );
    assert_eq!(
        app.session.connection.as_ref().unwrap().display_label(),
        "bench/offline"
    );
    assert_eq!(
        app.session.connection.as_ref().unwrap().context_window(),
        128_000
    );
    assert!(
        app.session
            .connection
            .as_ref()
            .unwrap()
            .capabilities()
            .thinking
    );
    let restored_catalog = app.session.config.model_catalog.0.clone();
    // Destination composition owns its registration independently of source recovery.
    assert_ne!(
        initial_generation,
        restored_catalog.model("bench/offline").unwrap().generation
    );
    let mut fresh = app.session.config.clone();
    fresh.id = "offline-fresh".into();
    fresh.default_model = Some("not-selected".into());
    app.open_session_in_background(fresh, false, None, "New session".into());
    finish_loading(&mut app).await;
    assert_eq!(app.session.config.id, "offline-fresh");
    assert!(app.state.transcript.turns.is_empty());
    assert_eq!(
        app.session.connection.as_ref().unwrap().display_label(),
        "bench/offline"
    );
    app.controller().detach_tui().await;
    app.attachment.clone().release().await.unwrap();
    runtime.shutdown().await.unwrap();
    assert!(initial_catalog.models().is_empty());
    assert!(restored_catalog.models().is_empty());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the startup resolution needs a fully opened controller before the assertion"
)]
async fn opened_controller_config_retains_contributed_models_for_startup_resolution() {
    use crate::runtime::{RuntimeHost, SessionFrontend, SessionHostOpen};
    use mimir_provider::catalog::NativeProviderFactory;

    let temp = tempfile::tempdir().unwrap();
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(temp.path()),
        SessionFrontend::Tui,
    );
    let _registration = runtime
        .model_catalog()
        .register(
            "startup-fixture",
            "contributed",
            Arc::new(NativeProviderFactory::new(
                Arc::new(mimir_test_support::NoopProvider::new()),
                vec!["only-model".to_string()],
            )),
        )
        .await
        .unwrap();
    let mut initial = SessionConfig::with_id(temp.path(), "startup-contributed-model");
    initial.default_provider = Some("contributed".to_string());
    initial.default_model = Some("only-model".to_string());
    assert!(initial.model_catalog.0.models().is_empty());

    let (attachment, _) = runtime
        .open_controller(
            SessionHostOpen {
                session_config: initial,
                mode: mimir_agent::SessionMode::Build,
                frontend: SessionFrontend::Tui,
                interactive: true,
                connection: None,
                resolve_default: false,
                mcp_servers: Vec::new(),
                require_trace: false,
                tool_extensions: mimir_tools::Extensions::default(),
            },
            false,
        )
        .await
        .unwrap();
    let startup_config = attachment.controller.presentation().config.clone();
    assert!(
        startup_config
            .model_catalog
            .0
            .models()
            .iter()
            .any(|model| { model.provider_id == "contributed" && model.model.id == "only-model" })
    );
    let connected = crate::app::resolve_and_configure_connection(
        attachment.controller.clone(),
        runtime.config_store().clone(),
        startup_config,
        None,
    )
    .await
    .unwrap()
    .expect("post-open startup config should resolve the contributed model");
    assert_eq!(connected.display_label(), "contributed/only-model");

    let config = attachment.controller.presentation().config.clone();
    let memory = mimir_memory::JsonlSessionStore::with_cwd(&config.dir, &config.cwd);
    memory
        .append_entries(
            "resumed-contributed-model",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(Message::user(
                "persisted request",
            ))],
        )
        .await
        .unwrap();
    let broker = attachment.controller.attach_tui().await.unwrap();
    let mut app = App::new_with_session(
        EventHandler::new_for_test(),
        attachment,
        broker,
        runtime,
        Vec::new(),
    );
    app.resume_session(mimir_types::SessionInfo {
        id: "resumed-contributed-model".to_string(),
        path: Some(config.dir.join("resumed-contributed-model.jsonl")),
        cwd: Some(config.cwd),
        created_at: chrono::Utc::now(),
        last_request_tokens: None,
        updated_at: chrono::Utc::now(),
        title: "persisted request".to_string(),
        message_count: 1,
        model: Some("contributed/only-model".to_string()),
    });
    finish_loading(&mut app).await;

    assert_eq!(app.session.config.id, "resumed-contributed-model");
    assert_eq!(
        app.session
            .connection
            .as_ref()
            .map(Connection::display_label),
        Some("contributed/only-model".to_string())
    );
    assert_eq!(
        app.state.transcript.turns[0].text_content(),
        "persisted request"
    );
}

#[tokio::test]
async fn startup_context_label_is_short_for_single_project_agents_md() {
    let cwd = PathBuf::from("workspace").join("project");
    let instructions = vec![instruction_file(
        cwd.join("AGENTS.md"),
        InstructionScope::Project,
    )];

    let labels = context_labels_for_instructions(&instructions, &cwd);

    assert_eq!(labels, vec!["AGENTS.md".to_string()]);
}

#[tokio::test]
async fn startup_context_labels_use_paths_when_multiple_agents_files_exist() {
    let cwd = PathBuf::from("workspace").join("project");
    let instructions = vec![
        instruction_file(
            PathBuf::from("home").join(".mimir").join("AGENTS.md"),
            InstructionScope::User,
        ),
        instruction_file(cwd.join("AGENTS.md"), InstructionScope::Project),
        instruction_file(
            cwd.join(".mimir").join("AGENTS.md"),
            InstructionScope::Local,
        ),
    ];

    let labels = context_labels_for_instructions(&instructions, &cwd);

    assert_eq!(
        labels,
        vec![
            PathBuf::from("home")
                .join(".mimir")
                .join("AGENTS.md")
                .display()
                .to_string(),
            "AGENTS.md".to_string(),
            PathBuf::from(".mimir")
                .join("AGENTS.md")
                .display()
                .to_string(),
        ]
    );
}

#[tokio::test]
async fn startup_context_label_uses_home_relative_path() {
    let cwd = PathBuf::from("workspace").join("project");
    let home = PathBuf::from("home");
    let path = home.join(".mimir").join("AGENTS.md");
    let expected = format!(
        "~{}{}",
        std::path::MAIN_SEPARATOR,
        PathBuf::from(".mimir").join("AGENTS.md").display()
    );

    let label = context_path_label(&path, &cwd, Some(&home));

    assert_eq!(label, expected);
}

#[tokio::test]
async fn git_branch_event_updates_footer_state_only_on_change() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.state.mark_clean();
    app.handle_app_event(AppEvent::GitBranchResolved {
        branch: Some("main".to_string()),
    })
    .await
    .unwrap();
    assert_eq!(app.footer_git_branch(), Some("main"));
    assert!(app.state.view.dirty);

    app.state.mark_clean();
    app.handle_app_event(AppEvent::GitBranchResolved {
        branch: Some("main".to_string()),
    })
    .await
    .unwrap();
    assert!(!app.state.view.dirty);

    app.handle_app_event(AppEvent::GitBranchResolved { branch: None })
        .await
        .unwrap();
    assert_eq!(app.footer_git_branch(), None);
    assert!(app.state.view.dirty);
}
