use super::super::*;

use super::support::*;

#[tokio::test]
async fn compression_blocks_submit_without_clearing_the_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.set_compressing_context_for_test();
    app.state.insert_str("send after compression");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "send after compression");
    assert_eq!(app.state.view.status, "Compressing… · message not sent");
}

#[tokio::test]
async fn manual_compression_runs_immediately_while_idle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    let session_id = app.session.config.id.clone();
    memory
        .append_entries(
            &session_id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user("completed task")),
                mimir_memory::SessionAppendItem::Message(Message::assistant("completed answer")),
                mimir_memory::SessionAppendItem::RunLifecycle(mimir_memory::SessionRunLifecycle {
                    run_id: "completed-run".to_string(),
                    status: mimir_memory::RunLifecycleStatus::Completed,
                    prompt_command_id: "prompt-test".to_string(),
                    budget_source: mimir_types::ExecutionBudgetSource::InteractiveUnbounded,
                    budget_limit_ms: None,
                    started_at: "2026-07-11T00:00:00.000Z".to_string(),
                    deadline_at: None,
                    finished_at: Some("2026-07-11T00:00:01.000Z".to_string()),

                    terminal_cause: Some(mimir_types::ExecutionTerminalCause::Completed),
                    consumed_ms: 1_000,
                    model_calls: 1,
                    tool_calls: 0,
                    auxiliary_usage: mimir_types::Usage::default(),
                }),
            ],
        )
        .await
        .expect("completed history should persist");
    attach_noop_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("/compress")).await;
    assert!(app.pending_compression.is_some());
    assert_eq!(app.state.view.status, "Compressing…");
    while app.pending_compression.is_some() {
        handle_next_session_event(&mut app, "compression should settle").await;
    }

    assert!(app.state.stats.context_usage.used_prompt_tokens > 0);

    assert!(app.pending_compression.is_none());
    assert_eq!(app.state.view.status, "The context has been compressed!");
    assert!(app.state.transcript.turns.iter().any(|turn| matches!(
        turn.parts.as_slice(),
        [TurnPart::Checkpoint(notice)]
            if notice.trigger == mimir_memory::SessionCompactionTrigger::Manual
                && notice.phase == mimir_agent::HistoryCheckpointPhase::Applied
    )));
}

#[tokio::test]
async fn manual_compression_failure_is_visible() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let agent = mimir_agent::Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .session_id(app.session.config.id.clone())
        .build()
        .expect("agent without a session store should build");
    app.controller().attach_test_agent(Arc::new(agent));
    app.session = app.controller().presentation().as_ref().clone();

    app.submit_prompt(prompt_submission("/compress")).await;
    while app.pending_compression.is_some() {
        handle_next_session_event(&mut app, "compression should settle").await;
    }

    assert!(app.pending_compression.is_none());
    assert_eq!(app.state.view.status, "Compression failed");
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| { turn.text_content().contains("Error compressing context") })
    );
}

#[tokio::test]
async fn completed_manual_compression_admits_a_queued_plugin_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/compress")).await;
    app.controller()
        .submit(
            mimir_agent::RunInput::new("after compression"),
            crate::runtime::controller::InputDelivery::FollowUp,
        )
        .await
        .unwrap();
    while app.pending_compression.is_some()
        || app
            .state
            .transcript
            .turns
            .iter()
            .all(|turn| turn.text_content() != "after compression")
    {
        handle_next_session_event(&mut app, "queued prompt should follow compression").await;
    }
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn stale_manual_compression_completion_preserves_pending_request_and_reports_revision_change()
{
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let session_id = app.session.config.id.clone();
    app.pending_compression = Some(PendingCompression {
        request_id: "42".into(),
        session_id: session_id.clone(),
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });
    app.state.set_status("Compressing…");

    app.handle_compression_finished(
        "41",
        &session_id,
        Ok(mimir_agent::HistoryCompressionOutcome::SessionChanged),
    );
    assert!(app.pending_compression.is_some());
    assert_eq!(app.state.view.status, "Compressing…");

    app.handle_compression_finished(
        "42",
        &session_id,
        Ok(mimir_agent::HistoryCompressionOutcome::SessionChanged),
    );
    assert!(app.pending_compression.is_none());
    assert_eq!(
        app.state.view.status,
        "Session changed while compressing context"
    );
}

#[tokio::test]
async fn manual_compression_after_saved_plan_keeps_chat_input_mode() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session_id = "session-a";
    let session_config = SessionConfig::with_id(temp.path(), session_id);
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let memory = app.memory.clone();
    let document = app
        .plan_store
        .save(
            session_id,
            "streaming-markdown-performance-followup",
            "# Requirements\nKeep Chat active after saving.\n",
        )
        .expect("saved plan should write");
    let lifecycle = document.lifecycle(
        mimir_memory::PlanLifecycleStatus::SavedStopped,
        mimir_memory::PlanNoticeKind::Submitted,
        None,
    );
    memory
        .append_entries(
            session_id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::SelectedMode(mimir_types::SelectedMode::new(
                    mimir_types::TurnMode::Plan,
                    mimir_types::ModeSelectionOrigin::Requested,
                )),
                mimir_memory::SessionAppendItem::PlanLifecycle(lifecycle.clone()),
            ],
        )
        .await
        .expect("stale Plan mode and saved lifecycle should persist");
    let projection = memory
        .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");
    let usage = mimir_agent::context_analyzer::reconcile_projected_prompt_tokens(
        &projection.model_messages,
    );

    app.restore_plan_for_session(Some(lifecycle));
    app.set_input_mode(crate::state::InputMode::Chat).await;
    app.pending_compression = Some(PendingCompression {
        request_id: "42".into(),
        session_id: session_id.to_string(),
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });
    app.handle_compression_finished(
        "42",
        session_id,
        Ok(mimir_agent::HistoryCompressionOutcome::Applied {
            projection,
            used_prompt_tokens: usage.used_prompt_tokens,
        }),
    );

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(app.state.plan.is_idle());
}

#[tokio::test]
async fn new_session_cancels_manual_compression_and_ignores_late_completion() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old_session_id = app.session.config.id.clone();
    let cancellation = CancellationToken::new();
    app.pending_compression = Some(PendingCompression {
        request_id: "42".into(),
        session_id: old_session_id.clone(),
        cancellation: cancellation.clone(),
        started_at: Instant::now(),
    });

    app.start_new_session();
    finish_loading(&mut app).await;

    assert!(cancellation.is_cancelled());
    let new_session_id = app.session.config.id.clone();
    app.handle_compression_finished(
        "42",
        &old_session_id,
        Ok(mimir_agent::HistoryCompressionOutcome::SessionChanged),
    );
    assert_eq!(app.session.config.id, new_session_id);
    assert_eq!(app.state.view.status, "New session · connect a model");
}
