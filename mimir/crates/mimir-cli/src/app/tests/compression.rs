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
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let session_id = app.session_config.id.clone();
    memory
        .append_entries(
            &session_id,
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("completed task")),
                cersei_memory::SessionAppendItem::Message(Message::assistant("completed answer")),
                cersei_memory::SessionAppendItem::RunLifecycle(
                    cersei_memory::SessionRunLifecycle {
                        run_id: "completed-run".to_string(),
                        status: cersei_memory::RunLifecycleStatus::Completed,
                        prompt_command_id: "prompt-test".to_string(),
                        budget_source: cersei_types::ExecutionBudgetSource::InteractiveUnbounded,
                        budget_limit_ms: None,
                        started_at: "2026-07-11T00:00:00.000Z".to_string(),
                        deadline_at: None,
                        finished_at: Some("2026-07-11T00:00:01.000Z".to_string()),

                        terminal_cause: Some(cersei_types::ExecutionTerminalCause::Completed),
                        final_phase: Some(cersei_types::ExecutionPhase::Unbounded),
                        consumed_ms: 1_000,
                        model_calls: 1,
                        tool_calls: 0,
                        auxiliary_usage: cersei_types::Usage::default(),
                    },
                ),
            ],
        )
        .await
        .expect("completed history should persist");
    attach_noop_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("/compress"));
    assert!(app.pending_compression.is_some());
    assert_eq!(app.state.view.status, "Compressing…");
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression completion event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event)
        .await
        .expect("completion should apply");

    assert!(app.state.stats.context_usage.used_prompt_tokens > 0);

    assert!(app.pending_compression.is_none());
    assert_eq!(app.state.view.status, "The context has been compressed!");
    assert!(app.state.transcript.turns.iter().any(|turn| matches!(
        turn.parts.as_slice(),
        [TurnPart::Checkpoint(notice)]
            if notice.trigger == cersei_memory::SessionCompactionTrigger::Manual
                && notice.phase == cersei_agent::HistoryCheckpointPhase::Applied
    )));
}

#[tokio::test]
async fn manual_compression_failure_is_visible() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let agent = cersei_agent::Agent::builder()
        .provider(NoopProvider)
        .session_id(app.session_config.id.clone())
        .build()
        .expect("agent without a session store should build");
    app.session.attach_agent(Arc::new(agent));

    app.submit_prompt(prompt_submission("/compress"));
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("compression completion event should arrive")
        .expect("event channel should remain open");
    app.handle_event(event).await.expect("event should apply");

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
async fn completed_manual_compression_releases_pending_subagent_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot("agent-later", "Inspect auth"));
    app.handle_subagent_completed(&app.session_config.id.clone(), "agent-later");
    assert_eq!(app.pending_subagent_completions.len(), 1);

    let session_id = app.session_config.id.clone();
    app.pending_compression = Some(PendingCompression {
        request_id: 42,
        session_id: session_id.clone(),
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });
    app.handle_compression_finished(
        42,
        &session_id,
        Ok(cersei_agent::HistoryCompressionOutcome::NoCompletedHistory),
    );

    assert!(app.pending_subagent_completions.is_empty());
    assert!(app.session.is_streaming());
}

#[test]
fn stale_manual_compression_completion_preserves_pending_request_and_reports_revision_change() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let session_id = app.session_config.id.clone();
    app.pending_compression = Some(PendingCompression {
        request_id: 42,
        session_id: session_id.clone(),
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });
    app.state.set_status("Compressing…");

    app.handle_compression_finished(
        41,
        &session_id,
        Ok(cersei_agent::HistoryCompressionOutcome::SessionChanged),
    );
    assert!(app.pending_compression.is_some());
    assert_eq!(app.state.view.status, "Compressing…");

    app.handle_compression_finished(
        42,
        &session_id,
        Ok(cersei_agent::HistoryCompressionOutcome::SessionChanged),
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
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let document = app
        .plan_store
        .save(
            session_id,
            "streaming-markdown-performance-followup",
            "# Requirements\nKeep Chat active after saving.\n",
        )
        .expect("saved plan should write");
    let lifecycle = document.lifecycle(cersei_memory::PlanLifecycleStatus::SavedStopped, None);
    memory
        .append_entries(
            session_id,
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::SelectedMode(cersei_types::SelectedMode::new(
                    cersei_types::TurnMode::Plan,
                    cersei_types::ModeSelectionOrigin::Requested,
                )),
                cersei_memory::SessionAppendItem::PlanLifecycle(lifecycle.clone()),
            ],
        )
        .await
        .expect("stale Plan mode and saved lifecycle should persist");
    let projection = memory
        .project_session(session_id, cersei_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");
    let usage = cersei_agent::context_analyzer::reconcile_projected_prompt_tokens(
        &projection.model_messages,
    );

    app.restore_plan_for_session(Some(lifecycle));
    app.set_input_mode(crate::state::InputMode::Chat);
    app.pending_compression = Some(PendingCompression {
        request_id: 42,
        session_id: session_id.to_string(),
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });
    app.handle_compression_finished(
        42,
        session_id,
        Ok(cersei_agent::HistoryCompressionOutcome::Applied {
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
    let old_session_id = app.session_config.id.clone();
    let cancellation = CancellationToken::new();
    app.pending_compression = Some(PendingCompression {
        request_id: 42,
        session_id: old_session_id.clone(),
        cancellation: cancellation.clone(),
        started_at: Instant::now(),
    });

    app.start_new_session().expect("new session should start");

    assert!(cancellation.is_cancelled());
    let new_session_id = app.session_config.id.clone();
    app.handle_compression_finished(
        42,
        &old_session_id,
        Ok(cersei_agent::HistoryCompressionOutcome::SessionChanged),
    );
    assert_eq!(app.session_config.id, new_session_id);
    assert_eq!(app.state.view.status, "New session · connect a model");
}
