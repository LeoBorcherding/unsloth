use super::super::*;

use super::support::*;

#[tokio::test]
async fn stale_extensions_completion_does_not_update_a_new_session() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/extensions")).await;
    let Event::App(completion @ AppEvent::ExtensionsFinished { .. }) =
        app.events.next().await.unwrap()
    else {
        panic!("expected extension completion event");
    };
    app.start_new_session();
    finish_loading(&mut app).await;

    app.handle_app_event(completion).await.unwrap();

    assert!(!matches!(app.state.view.overlay, Overlay::Extensions(_)));
    assert!(app.state.transcript.turns.is_empty());
}

#[tokio::test]
async fn resuming_a_session_from_another_folder_quits_with_its_resume_command() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let mut session_config =
        SessionConfig::with_id(PathBuf::from("/workspace/app"), "fresh-session");
    session_config.agent_dir = tempdir.path().join("agent");
    session_config.dir = tempdir.path().to_path_buf();
    session_config.trace = crate::observability::AgentTraceSettings::disabled();
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let now = chrono::Utc::now();

    app.resume_session(crate::session::SessionListItem {
        id: "elsewhere-session".to_string(),
        path: None,
        cwd: Some(PathBuf::from("/workspace/other")),
        created_at: now,
        last_request_tokens: None,
        updated_at: now,
        title: "Other project".to_string(),
        message_count: 2,
        model: None,
    });

    assert!(app.state.view.should_quit);
    assert!(
        !app.transition_pending(),
        "nothing is opened in this folder"
    );
    let notice = app
        .exit_notice
        .as_deref()
        .expect("the resume command is printed");
    assert!(notice.contains("/workspace/other"), "{notice}");
    assert!(
        notice.contains("mimir --resume elsewhere-session"),
        "{notice}"
    );
}

#[tokio::test]
async fn resume_search_opens_the_picker_across_every_folder() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let picker = |app: &App| {
        let Overlay::Sessions(sessions) = &app.state.view.overlay else {
            panic!("the session picker should open");
        };
        (sessions.all_folders, sessions.filter.text())
    };

    app.open_startup_session(crate::session::StartupSession::Pick(None));
    assert_eq!(picker(&app), (false, String::new()));

    app.open_startup_session(crate::session::StartupSession::Pick(Some("parser".into())));
    assert_eq!(picker(&app), (true, "parser".to_string()));
}

#[tokio::test]
async fn new_session_invalidates_pending_clipboard_completion() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.pending_clipboard_paste = Some(7);

    app.start_new_session();
    finish_loading(&mut app).await;
    app.handle_clipboard_paste_finished(7, Err("no image on clipboard".to_string()));

    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.prompt.image_count(), 0);
}

#[tokio::test]
async fn enter_on_session_resumes_active_branch_projection() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = std::env::current_dir().expect("current directory should be available");
    let mut session_config = SessionConfig::with_id(cwd.clone(), "fresh-session");
    session_config.agent_dir = tempdir.path().join("agent");
    session_config.dir = tempdir.path().to_path_buf();
    session_config.trace = crate::observability::AgentTraceSettings::disabled();
    let content = [
        json!({
            "type": "session",
            "version": 11,
            "id": "session-a",
            "timestamp": "2026-06-08T10:00:00Z",
            "cwd": cwd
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
    assert!(app.pending_session_open.is_some());
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert!(app.pending_session_open.is_none());
    assert_eq!(app.session.config.id, "session-a");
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
}

#[tokio::test]
async fn enter_on_session_resumes_persisted_active_leaf() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = std::env::current_dir().expect("current directory should be available");
    let mut session_config = SessionConfig::with_id(cwd, "fresh-session");
    session_config.agent_dir = tempdir.path().join("agent");
    session_config.dir = tempdir.path().to_path_buf();
    session_config.trace = crate::observability::AgentTraceSettings::disabled();
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let root = memory
        .append_entries(
            "session-a",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(Message::user(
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
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(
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
            mimir_memory::SessionAppendParent::Target(mimir_memory::SessionLeafTarget::Entry(root)),
            &[mimir_memory::SessionAppendItem::Message(
                Message::assistant("new answer"),
            )],
        )
        .await
        .expect("new branch should append");
    memory
        .move_active_leaf(
            "session-a",
            mimir_memory::SessionLeafTarget::Entry(old_leaf.clone()),
            None,
        )
        .await
        .expect("active leaf should persist");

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
}

#[tokio::test]
async fn manual_tree_summary_reads_the_durable_leaf_not_stale_app_state() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "tree-session");
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let initial = memory
        .append_entries(
            &session_config.id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user("root prompt")),
                mimir_memory::SessionAppendItem::Message(Message::assistant("selected answer")),
            ],
        )
        .await
        .expect("initial branch should append");
    let selected_entry_id = initial.entry_ids[1].clone();
    let stale_projection = memory
        .project_session(
            &session_config.id,
            mimir_memory::SessionLeafTarget::Entry(selected_entry_id.clone()),
        )
        .await
        .expect("stale UI projection should load");

    let captured = Arc::new(std::sync::Mutex::new(None));
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_recording_agent_with_memory(&mut app, Arc::clone(&captured), memory.clone());
    app.apply_session_projection(&stale_projection);
    assert_eq!(
        app.state
            .transcript
            .turns
            .iter()
            .map(crate::state::Turn::text_content)
            .collect::<Vec<_>>(),
        ["root prompt", "selected answer"]
    );

    let durable_tail = memory
        .append_entries(
            &app.session.config.id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user(
                    "durable descendant prompt",
                )),
                mimir_memory::SessionAppendItem::Message(Message::assistant(
                    "durable descendant answer",
                )),
            ],
        )
        .await
        .expect("durable descendant should append");
    let durable_leaf_id = durable_tail.entry_ids[1].clone();

    app.start_tree_navigation(crate::state::TreeNavigationSelection {
        selected_entry_id,
        summary: mimir_agent::TreeSummaryMode::Summarize {
            custom_instructions: None,
        },
    });
    drain_until_idle(&mut app).await;

    let request = captured
        .lock()
        .expect("request mutex should not be poisoned")
        .take()
        .expect("durable abandoned branch should be sent for summarization");
    let summary_input = request
        .messages
        .iter()
        .map(Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(summary_input.contains("durable descendant prompt"));
    assert!(summary_input.contains("durable descendant answer"));
    assert_eq!(
        memory
            .active_leaf_target(&app.session.config.id)
            .await
            .unwrap(),
        mimir_memory::SessionLeafTarget::Entry(durable_leaf_id),
        "failed summarization must not move the durable leaf"
    );
}

#[tokio::test]
async fn closing_sessions_cancels_but_shutdown_still_awaits_the_owned_query() {
    use std::{future::Future as _, task::Poll};
    let temp = tempfile::tempdir().unwrap();
    let config = SessionConfig::with_id(temp.path(), "query-owner");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
    let id = app.next_background_request_id();
    let cancellation = tokio_util::sync::CancellationToken::new();
    let (release, settling) = tokio::sync::oneshot::channel();
    app.sessions_tasks.insert(
        id,
        (
            cancellation.clone(),
            tokio::spawn(async move {
                settling.await.unwrap();
            }),
        ),
    );
    app.pending_sessions_request = Some(id);
    app.state.view.overlay = Overlay::Sessions(Box::new(crate::state::SessionsOverlay::loading(
        id, "current",
    )));
    app.close_overlay();
    assert!(cancellation.is_cancelled());
    assert!(app.pending_sessions_request.is_none());
    assert!(
        app.sessions_tasks.contains_key(&id),
        "cancellation is not settlement"
    );
    {
        let mut drain = std::pin::pin!(app.drain_sessions_tasks());
        std::future::poll_fn(|cx| {
            assert!(drain.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        release.send(()).unwrap();
        drain.await;
    }
    assert!(app.sessions_tasks.is_empty());
}

#[tokio::test]
async fn reopened_sessions_ignore_the_closed_query_result() {
    let temp = tempfile::tempdir().unwrap();
    let config = SessionConfig::with_id(temp.path(), "query-owner");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
    app.open_sessions();
    let stale_id = app.pending_sessions_request.unwrap();
    let cancellation = app.sessions_tasks[&stale_id].0.clone();
    app.close_overlay();
    app.open_sessions();
    let current_id = app.pending_sessions_request.unwrap();
    assert_ne!(current_id, stale_id);
    assert!(cancellation.is_cancelled());
    app.handle_sessions_loaded(stale_id, Err("stale query error".into()))
        .await;
    assert!(!app.sessions_tasks.contains_key(&stale_id));
    assert_eq!(app.pending_sessions_request, Some(current_id));
    let Overlay::Sessions(overlay) = &app.state.view.overlay else {
        panic!("new sessions overlay should remain open");
    };
    assert_eq!(overlay.request_id, Some(current_id));
    assert!(overlay.loading);
    assert!(overlay.error.is_none());
    app.drain_sessions_tasks().await;
}

#[tokio::test]
async fn leaving_sessions_by_palette_back_or_global_shortcut_cancels_its_query() {
    for exit in [
        KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE),
        KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let config = SessionConfig::with_id(temp.path(), "query-owner");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
        app.handle_key_events(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL))
            .await
            .unwrap();
        for character in "sessions".chars() {
            app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
                .await
                .unwrap();
        }
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();
        assert!(matches!(app.state.view.overlay, Overlay::Sessions(_)));
        assert!(app.state.view.command_palette_return.is_some());
        let id = app.pending_sessions_request.unwrap();
        let cancellation = app.sessions_tasks[&id].0.clone();
        app.handle_key_events(exit).await.unwrap();
        assert!(matches!(app.state.view.overlay, Overlay::Commands(_)));
        assert!(cancellation.is_cancelled());
        assert!(app.pending_sessions_request.is_none());
        assert!(
            app.sessions_tasks.contains_key(&id),
            "retirement still owns settlement"
        );
        app.drain_sessions_tasks().await;
        assert!(app.sessions_tasks.is_empty());
    }
}

#[tokio::test]
async fn resuming_a_conversation_owned_by_another_process_waits_for_its_release() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let cwd = std::env::current_dir().expect("current directory should be available");
    let mut session_config = SessionConfig::with_id(cwd.clone(), "fresh-session");
    session_config.agent_dir = tempdir.path().join("agent");
    session_config.dir = tempdir.path().to_path_buf();
    session_config.trace = crate::observability::AgentTraceSettings::disabled();
    let content = [
        json!({
            "type": "session",
            "version": 11,
            "id": "session-a",
            "timestamp": "2026-06-08T10:00:00Z",
            "cwd": cwd
        }),
        json!({
            "type": "message",
            "id": "root",
            "parentId": null,
            "timestamp": "2026-06-08T10:01:00Z",
            "payload": Message::user("saved elsewhere")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let journal = tempdir.path().join("session-a.jsonl");
    std::fs::write(&journal, format!("{content}\n")).expect("session file should be written");
    // Another Mimir process, such as an external frontend, owns the conversation.
    let other_process = mimir_memory::SessionLease::try_acquire(tempdir.path(), "session-a")
        .unwrap()
        .expect("the lease is free");

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let resume = |app: &mut App| {
        let now = chrono::Utc::now();
        app.resume_session(crate::session::SessionListItem {
            id: "session-a".to_string(),
            path: None,
            cwd: None,
            created_at: now,
            last_request_tokens: None,
            updated_at: now,
            title: "saved elsewhere".to_string(),
            message_count: 1,
            model: None,
        });
    };
    resume(&mut app);
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();
    assert_eq!(app.session.config.id, "fresh-session");
    let shown = app
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .collect::<String>();
    assert!(
        shown.contains("open in another Mimir process"),
        "the TUI explains the conflict instead of opening: {shown}"
    );

    drop(other_process);
    resume(&mut app);
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();
    assert_eq!(app.session.config.id, "session-a");
    assert!(
        mimir_memory::SessionLease::try_acquire(tempdir.path(), "session-a")
            .unwrap()
            .is_none(),
        "the TUI now holds the conversation's lease"
    );
    assert!(
        std::fs::read_to_string(&journal)
            .unwrap()
            .contains("saved elsewhere")
    );
}

async fn next_switch_result(app: &mut App) -> Event {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let event = app.events.next().await.unwrap();
            if matches!(event, Event::App(AppEvent::TransitionFinished { .. })) {
                return event;
            }
            app.handle_event(event).await.unwrap();
        }
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn escape_revokes_ready_session_switch_and_preserves_old_conversation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let original = app.session_id().to_string();
    app.state.push_system("old conversation remains");
    app.start_new_session();
    let ready = next_switch_result(&mut app).await;
    let (loaded_id, dir) = match &ready {
        Event::App(AppEvent::TransitionFinished { result, .. }) => match result.as_ref() {
            Ok(transition::TransitionResult::Session {
                projection,
                attachment,
                ..
            }) => {
                let config = &attachment.controller.presentation().config;
                (projection.session_id.clone(), config.dir.clone())
            }
            other => panic!("session result expected: {other:?}"),
        },
        _ => unreachable!(),
    };
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_event(ready).await.unwrap();
    assert_eq!(app.session_id(), original);
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content() == "old conversation remains")
    );
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if mimir_memory::SessionLease::try_acquire(&dir, &loaded_id)
                .unwrap()
                .is_some()
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("revoked result must release its execution lease");
}

#[tokio::test]
async fn navigation_escape_closes_newer_overlay_before_revoking_and_never_cancels_agent_work() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.start_new_session();
    let ready = next_switch_result(&mut app).await;
    let controller = app.controller().clone();
    let lease = controller.acquire_prompt().unwrap();
    app.state.begin_stream();
    app.open_sessions();
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(!app.state.view.overlay.is_open());
    assert!(app.stream_cancellation_tasks.is_empty());
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(
        app.stream_cancellation_tasks.is_empty(),
        "navigation Escape is not agent cancellation"
    );
    assert!(controller.is_busy());
    app.handle_event(ready).await.unwrap();
    assert!(Arc::ptr_eq(app.controller(), &controller));
    drop(lease);
    app.drain_session_transitions().await.unwrap();
    app.drain_sessions_tasks().await;
}

#[tokio::test]
async fn quit_during_open_drains_the_queued_result_and_releases_its_broker_and_lease() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let original = app.session_id().to_string();
    let mut config = app.session.config.clone();
    config.id = mimir_memory::new_session_id();
    let target = config.id.clone();
    let dir = config.dir.clone();
    app.open_session_in_background(config, false, None, "Target session".into());
    app.drain_session_transitions().await.unwrap();
    assert_eq!(app.session_id(), original);
    assert!(app.pending_session_open.is_none());
    assert!(app.session_retirements.is_empty());
    assert!(
        mimir_memory::SessionLease::try_acquire(&dir, &target)
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn revoked_ready_result_waiting_for_agent_recovery_is_explicitly_released() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.start_new_session();
    let ready = next_switch_result(&mut app).await;
    let loaded = match &ready {
        Event::App(AppEvent::TransitionFinished { result, .. }) => match result.as_ref() {
            Ok(transition::TransitionResult::Session { attachment, .. }) => {
                attachment.controller.clone()
            }
            _ => panic!(),
        },
        _ => panic!(),
    };
    let original = app.controller().clone();
    let lease = original.acquire_prompt().unwrap();
    app.state.begin_stream();
    let host = original.host_for_test_async().await;
    app.handle_stream_escape();
    app.handle_event(ready).await.unwrap();
    assert!(
        app.pending_session_open
            .as_ref()
            .unwrap()
            .ready_result
            .is_some()
    );
    assert!(app.revoke_session_navigation());
    drop(host);
    drop(lease);
    finish_loading(&mut app).await;
    app.drain_session_transitions().await.unwrap();
    assert!(Arc::ptr_eq(app.controller(), &original));
    assert!(
        loaded.attach_tui().await.is_err(),
        "unused broker is detached and controller retired"
    );
    let config = &loaded.presentation().config;
    assert!(
        mimir_memory::SessionLease::try_acquire(&config.dir, &config.id)
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn cleanup_failure_does_not_replace_the_active_session_or_block_another_pick() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let original = app.session_id().to_string();
    let mut config = app.session.config.clone();
    config.id = "failed-cleanup-target".into();
    app.session_retirements.insert(
        config.id.clone(),
        tokio::spawn(async { Err("retirement failed".into()) }),
    );
    app.open_session_in_background(config, false, None, "Target session".into());
    finish_loading(&mut app).await;
    assert_eq!(app.session_id(), original);
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content().contains("retirement failed"))
    );
    app.start_new_session();
    finish_loading(&mut app).await;
    assert_ne!(app.session_id(), original);
    app.drain_session_transitions().await.unwrap();
}

#[tokio::test]
async fn switching_back_waits_for_the_previous_sessions_owned_retirement() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let previous = app.controller().clone();
    let config = app.session.config.clone();
    let host = previous.host_for_test_async().await;
    app.start_new_session();
    finish_loading(&mut app).await;
    assert_ne!(app.session_id(), config.id);
    app.open_session_in_background(config.clone(), false, None, "Previous session".into());
    tokio::task::yield_now().await;
    assert!(app.pending_session_open.is_some());
    assert_ne!(app.session_id(), config.id);
    drop(host);
    finish_loading(&mut app).await;
    assert_eq!(app.session_id(), config.id);
    app.drain_session_transitions().await.unwrap();
}

#[tokio::test]
async fn navigation_review_retirement_owns_extensions_started_after_revoke() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let original = app.controller().clone();
    app.start_new_session();
    let ready = next_switch_result(&mut app).await;
    let target = match &ready {
        Event::App(AppEvent::TransitionFinished { result, .. }) => match result.as_ref() {
            Ok(transition::TransitionResult::Session { attachment, .. }) => {
                attachment.controller.presentation().config.clone()
            }
            other => panic!("prepared session expected: {other:?}"),
        },
        _ => unreachable!(),
    };
    assert!(app.revoke_session_navigation());
    let (release, held) = tokio::sync::oneshot::channel::<()>();
    let controller = original.clone();
    let (finished, outcome) = tokio::sync::oneshot::channel();
    app.extension_tasks.insert(
        901,
        tokio::spawn(async move {
            let _ = held.await;
            let active = controller.attach_tui().await.is_ok();
            let _ = finished.send(active);
        }),
    );
    app.open_session_in_background(target, false, None, "Same target".into());
    app.handle_event(ready).await.unwrap();
    let transferred = app.extension_tasks.is_empty();
    let retirement_owned = app
        .session_retirements
        .contains_key(&original.presentation().config.id);
    release.send(()).unwrap();
    app.drain_extension_tasks().await;
    app.drain_session_transitions().await.unwrap();
    let extension_saw_active_controller = outcome.await.unwrap();
    assert!(
        transferred,
        "late extension work belongs to the previous session's retirement"
    );
    assert!(retirement_owned);
    assert!(
        extension_saw_active_controller,
        "retirement must await the extension before detaching"
    );
    assert!(original.attach_tui().await.is_err());
}

#[tokio::test]
async fn navigation_review_closed_overlay_drops_its_palette_return() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.start_new_session();
    let ready = next_switch_result(&mut app).await;
    let snapshot = app.controller().command_snapshot().unwrap();
    app.state.view.command_palette_return =
        Some(Box::new(crate::commands::CommandPalette::dialog(snapshot)));
    app.state.view.overlay =
        Overlay::Extensions(Box::new(crate::state::ExtensionsOverlay::loading()));
    app.handle_event(ready).await.unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.state.view.command_palette_return.is_none());
    app.drain_session_transitions().await.unwrap();
}
