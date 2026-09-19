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
    let rendered: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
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
        let rendered: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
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
async fn inline_stats_loads_the_configured_usage_journal() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let journal = mimir_memory::UsageJournal::new(app.config_store().usage_journal_path());
    journal
        .append(&mimir_memory::UsageRecord::new(
            chrono::Utc::now(),
            "root-session",
            "concrete-session",
            "chatgpt",
            "gpt-5.6-sol",
            mimir_memory::UsageSource::Main,
            mimir_types::Usage {
                input_tokens: 120,
                output_tokens: 30,
                ..mimir_types::Usage::default()
            },
        ))
        .await
        .expect("usage record should append");

    app.submit_prompt(prompt_submission("/stats")).await;
    assert!(matches!(app.state.view.overlay, Overlay::Stats(_)));

    let Event::App(completion @ AppEvent::StatsLoaded { .. }) =
        app.events.next().await.expect("stats event should arrive")
    else {
        panic!("expected stats completion event");
    };
    app.handle_app_event(completion)
        .await
        .expect("stats completion should apply");

    let Overlay::Stats(stats) = &app.state.view.overlay else {
        panic!("stats overlay should remain open");
    };
    let snapshot = stats.snapshot.as_ref().expect("stats should be loaded");
    assert_eq!(snapshot.overview.overall.requests, 1);
    assert_eq!(snapshot.overview.overall.input_tokens, 120);
    assert_eq!(snapshot.models[0].model, "gpt-5.6-sol");
}

#[tokio::test]
async fn stats_completion_ignores_stale_requests_and_reports_active_errors() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_stats();
    let request_id = app
        .pending_stats_request
        .expect("stats request should be pending");

    app.handle_stats_loaded(request_id.wrapping_add(1), Err("stale".to_string()));
    let Overlay::Stats(stats) = &app.state.view.overlay else {
        panic!("stats overlay should be open");
    };
    assert!(stats.error.is_none());

    app.handle_stats_loaded(request_id, Err("journal unavailable".to_string()));
    let Overlay::Stats(stats) = &app.state.view.overlay else {
        panic!("stats overlay should remain open");
    };
    assert_eq!(stats.error.as_deref(), Some("journal unavailable"));
    assert_eq!(app.state.view.status, "Usage statistics unavailable");
}

#[tokio::test]
async fn stats_refresh_burst_has_one_inflight_and_one_followup() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_stats();
    let first = app.pending_stats_request.unwrap();
    for _ in 0..20 {
        app.refresh_open_stats();
    }
    assert_eq!(app.pending_stats_request, Some(first));
    assert!(app.stats_refresh_dirty);
    app.handle_stats_loaded(first, Err("first".into()));
    let second = app.pending_stats_request.unwrap();
    assert_eq!(second, first + 1);
    assert!(!app.stats_refresh_dirty);
    app.handle_stats_loaded(second, Err("second".into()));
    assert_eq!(app.pending_stats_request, None);
    assert!(!app.stats_refresh_dirty);
}
