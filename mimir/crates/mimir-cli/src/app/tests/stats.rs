use super::super::*;
use super::support::*;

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
