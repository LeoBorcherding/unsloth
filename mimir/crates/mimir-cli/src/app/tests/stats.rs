use super::super::*;
use super::support::*;

#[tokio::test]
async fn typed_stats_opens_and_loads_while_agent_is_streaming() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::CommandMenu(_)));
    let area = ratatui::layout::Rect::new(0, 0, 120, 40);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    crate::ui::render_app_for_test(&mut app, area, &mut buffer);
    let rendered: String = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert!(rendered.contains("/stats"));

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.controller().is_busy());
    assert!(!app.state.view.is_cancelling_stream());
    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::CommandMenu(_)));

    for character in "stats".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Stats(_)));

    let Event::App(completion @ AppEvent::StatsLoaded { .. }) =
        tokio::time::timeout(Duration::from_secs(2), app.events.next())
            .await
            .expect("stats should load without waiting for the active turn")
            .unwrap()
    else {
        panic!("expected stats completion event");
    };
    app.handle_app_event(completion).await.unwrap();
    let Overlay::Stats(stats) = &app.state.view.overlay else {
        panic!("stats overlay should remain open");
    };
    assert!(stats.snapshot.is_some());
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);

    for text in ["Still working", " while statistics are open"] {
        app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
            index: 0,
            text: text.to_string(),
        })));
        let area = ratatui::layout::Rect::new(0, 0, 120, 40);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut buffer);
        let rendered: String = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(rendered.contains("Usage statistics · all sessions"));
        assert!(!rendered.contains("Loading usage…"));
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
}

#[tokio::test]
async fn stats_completion_ignores_stale_requests_and_reports_active_errors() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_stats();
    let request_id = app
        .pending_stats_request
        .expect("stats request should be pending");

    let session_id = app.session_id().to_string();
    app.handle_stats_loaded(
        request_id.wrapping_add(1),
        &session_id,
        Err("stale".to_string()),
    )
    .await;
    let Overlay::Stats(stats) = &app.state.view.overlay else {
        panic!("stats overlay should be open");
    };
    assert!(stats.error.is_none());

    app.handle_stats_loaded(
        request_id,
        &session_id,
        Err("journal unavailable".to_string()),
    )
    .await;
    let Overlay::Stats(stats) = &app.state.view.overlay else {
        panic!("stats overlay should remain open");
    };
    assert_eq!(stats.error.as_deref(), Some("journal unavailable"));
}

#[tokio::test]
async fn opening_stats_cancels_and_retains_the_replaced_sessions_scan() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_sessions();
    let sessions_request = app.pending_sessions_request.unwrap();
    let cancellation = app.sessions_tasks[&sessions_request].0.clone();
    app.open_stats();
    assert!(cancellation.is_cancelled());
    assert!(app.pending_sessions_request.is_none());
    assert!(app.sessions_tasks.contains_key(&sessions_request));
    assert!(matches!(app.state.view.overlay, Overlay::Stats(_)));
    app.drain_sessions_tasks().await;
    app.drain_stats_tasks().await;
    assert!(app.sessions_tasks.is_empty());
    assert!(app.stats_tasks.is_empty());
}

#[tokio::test]
async fn stats_shutdown_cancels_and_awaits_retained_work() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let (release, wait) = tokio::sync::oneshot::channel::<()>();
    let cancellation = tokio_util::sync::CancellationToken::new();
    let request_id = app.next_background_request_id();
    let session_id = app.session_id().to_string();
    app.pending_stats_request = Some(request_id);
    app.stats_tasks.insert(
        request_id,
        super::super::stats_flow::StatsTask {
            session_id,
            cancellation: cancellation.clone(),
            handle: tokio::spawn(async move {
                let _ = wait.await;
            }),
        },
    );
    let mut cleanup = Box::pin(app.drain_stats_tasks());
    assert!(futures::poll!(cleanup.as_mut()).is_pending());
    assert!(cancellation.is_cancelled());
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(2), cleanup)
        .await
        .expect("owned work must settle");
    assert!(app.stats_tasks.is_empty());
    assert!(app.pending_stats_request.is_none());
}
