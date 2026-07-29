use super::super::*;

use super::support::*;

#[test]
fn execution_started_refreshes_status_from_the_session_agent() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let agent = app.session.agent().expect("agent should be attached");
    agent.restore_session_messages(&[Message::tool_result_with_details(
        "status-1",
        cersei_tools::tool_names::UPDATE_STATUS,
        cersei_types::ToolResultContent::Text("Status updated".to_string()),
        false,
        json!({
            "tool": cersei_tools::tool_names::UPDATE_STATUS,
            "items": [{"step": "Fresh session status", "active_form": "Refreshing session status", "status": "in_progress", "blocked_by": []}],
            "completed": 0,
            "total": 1
        }),
    )]);
    app.state
        .set_status_items(vec![in_progress_status("Stale UI status")]);

    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::ExecutionStarted(
        cersei_agent::ExecutionController::new(None).snapshot(),
    ))));

    assert_eq!(app.state.status.items()[0].step, "Fresh session status");
}

#[tokio::test]
async fn stale_mcp_completion_does_not_update_a_new_session() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/mcp"));
    let Event::App(completion @ AppEvent::McpCommandFinished { .. }) =
        app.events.next().await.unwrap()
    else {
        panic!("expected MCP completion event");
    };
    app.start_new_session().unwrap();
    let status = app.state.view.status.clone();

    app.handle_app_event(completion).await.unwrap();

    assert_eq!(app.state.view.status, status);
    assert!(app.state.transcript.turns.is_empty());
}

#[tokio::test]
async fn resume_alias_opens_sessions_overlay() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/resume"));

    assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
}

#[tokio::test]
async fn inline_sessions_command_opens_sessions_overlay() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "fresh-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['s', 'e', 's', 's'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
}

#[test]
fn new_session_invalidates_pending_clipboard_completion() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.pending_clipboard_paste = Some(7);

    app.start_new_session().expect("new session should start");
    let status = app.state.view.status.clone();
    app.handle_clipboard_paste_finished(7, Err("no image on clipboard".to_string()));

    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.prompt.image_count(), 0);
    assert_eq!(app.state.view.status, status);
}

#[tokio::test]
async fn enter_on_session_resumes_active_branch_projection() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "fresh-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let content = [
        json!({
            "type": "session",
            "version": 7,
            "id": "session-a",
            "timestamp": "2026-06-08T10:00:00Z",
            "cwd": "/workspace/app"
        }),
        json!({
            "type": "message",
            "id": "root",
            "parentId": null,
            "timestamp": "2026-06-08T10:01:00Z",
            "payload": Message::user("root prompt")
        }),
        json!({
            "type": "message",
            "id": "old-leaf",
            "parentId": "root",
            "timestamp": "2026-06-08T10:02:00Z",
            "payload": Message::assistant("old answer")
        }),
        json!({
            "type": "message",
            "id": "new-leaf",
            "parentId": "root",
            "timestamp": "2026-06-08T10:03:00Z",
            "payload": Message::assistant("new answer")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(
        tempdir.path().join("session-a.jsonl"),
        format!("{content}\n"),
    )
    .expect("session file should be written");

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    open_sessions_and_wait(&mut app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.view.status, "Resuming session...");
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert_eq!(app.session_config.id, "session-a");
    assert!(matches!(app.state.view.overlay, Overlay::None));
    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(contents, ["root prompt", "new answer"]);
    assert_eq!(app.state.plan.session_id(), Some("session-a"));
    assert_eq!(app.state.view.status, "Session selected · connect a model");
}

#[tokio::test]
async fn enter_on_session_resumes_persisted_active_leaf() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "fresh-session".to_string(),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: cersei_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let root = memory
        .append_entries(
            "session-a",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::Message(Message::user(
                "root prompt",
            ))],
        )
        .await
        .expect("root should append")
        .entry_ids[0]
        .clone();
    let old_leaf = memory
        .append_entries(
            "session-a",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::Message(
                Message::assistant("old answer"),
            )],
        )
        .await
        .expect("old branch should append")
        .entry_ids[0]
        .clone();
    memory
        .append_entries(
            "session-a",
            cersei_memory::SessionAppendParent::Target(cersei_memory::SessionLeafTarget::Entry(
                root,
            )),
            &[cersei_memory::SessionAppendItem::Message(
                Message::assistant("new answer"),
            )],
        )
        .await
        .expect("new branch should append");
    memory
        .set_active_leaf_target(
            "session-a",
            cersei_memory::SessionLeafTarget::Entry(old_leaf.clone()),
        )
        .await
        .expect("active leaf should persist");

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    open_sessions_and_wait(&mut app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(contents, ["root prompt", "old answer"]);
    assert_eq!(
        app.session_active_leaf,
        cersei_memory::SessionLeafTarget::Entry(old_leaf)
    );
}

#[tokio::test]
async fn fork_tree_session_retains_selected_assistant() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "source-session");
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    memory
        .checkpoint(
            &session_config.id,
            &[
                Message::user("earlier prompt"),
                Message::assistant("earlier answer"),
                Message::user("root prompt\nwith details"),
                Message::assistant("root answer"),
                Message::user("later prompt"),
                Message::assistant("later answer"),
            ],
            &[],
        )
        .await
        .expect("source session should checkpoint");
    let transcript = memory
        .load_transcript(&session_config.id)
        .await
        .expect("source transcript should load");
    let selected_entry_id = transcript.entries[3].id().to_string();

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.fork_tree_session(crate::state::TreeActionTarget { selected_entry_id })
        .await
        .expect("fork should create a new session");

    assert_ne!(app.session_config.id, "source-session");
    assert_eq!(
        app.state.plan.session_id(),
        Some(app.session_config.id.as_str())
    );
    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(
        contents,
        [
            "earlier prompt",
            "earlier answer",
            "root prompt\nwith details",
            "root answer"
        ]
    );
    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.view.status, "Forked session · connect a model");
}

#[tokio::test]
async fn fork_tree_session_rewinds_selected_user_and_preserves_exact_text() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "source-session");
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    memory
        .checkpoint(
            &session_config.id,
            &[
                Message::user("earlier prompt"),
                Message::assistant("earlier answer"),
                Message::user("root prompt\n\nwith details"),
                Message::assistant("root answer"),
            ],
            &[],
        )
        .await
        .expect("source session should checkpoint");
    let transcript = memory
        .load_transcript(&session_config.id)
        .await
        .expect("source transcript should load");
    let selected_entry_id = transcript.entries[2].id().to_string();

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.fork_tree_session(crate::state::TreeActionTarget { selected_entry_id })
        .await
        .expect("fork should create a new session");

    let contents = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<Vec<_>>();
    assert_eq!(contents, ["earlier prompt", "earlier answer"]);
    assert_eq!(app.state.prompt.text(), "root prompt\n\nwith details");
}

#[tokio::test]
async fn fork_tree_session_retains_selected_tool_result() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "source-session");
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    memory
        .checkpoint(
            &session_config.id,
            &[
                Message::user("run the checks"),
                Message::assistant("running them now"),
                Message::tool_result("call-1", "shell", "all tests passed", false),
                Message::user("later prompt"),
                Message::assistant("later answer"),
            ],
            &[],
        )
        .await
        .expect("source session should checkpoint");
    let transcript = memory
        .load_transcript(&session_config.id)
        .await
        .expect("source transcript should load");
    let selected_entry_id = transcript.entries[2].id().to_string();

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.fork_tree_session(crate::state::TreeActionTarget { selected_entry_id })
        .await
        .expect("fork should create a new session");

    let messages = memory
        .load(&app.session_config.id)
        .await
        .expect("forked session should load");
    assert_eq!(
        messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["run the checks", "running them now", "all tests passed"]
    );
    assert!(app.state.prompt.is_empty());
}
