use super::*;
use crate::runtime::controller::SessionUpdate;

async fn recover_lag(app: &mut App) {
    let lag = app.updates.recv().await;
    assert!(matches!(
        lag,
        Err(tokio::sync::broadcast::error::RecvError::Lagged(_))
    ));
    app.apply_session_update(lag).await;
}

fn overflow(app: &App) {
    for _ in 0..400 {
        app.controller().display("delivery pressure");
    }
}

async fn await_terminal(barrier: &mut crate::runtime::controller::delivery::DeliveryReceiver) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match barrier.recv().await {
                Ok((_, SessionUpdate::Checkpoint(_))) => {
                    unreachable!("non-recovering cursor skips checkpoints")
                }
                Ok((
                    _,
                    SessionUpdate::ShellFinished(_) | SessionUpdate::CompressionFinished(_),
                )) => break,
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(error) => panic!("barrier closed: {error}"),
            }
        }
    })
    .await
    .unwrap();
}

async fn shell_overflow(recover_while_busy: bool) {
    let temp = tempfile::tempdir().unwrap();
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), mimir_memory::new_session_id()),
    );
    attach_noop_agent(&mut app);
    let entered = temp.path().join("entered");
    let release = temp.path().join("release");
    let mut barrier = app.controller().subscribe();
    app.run_user_shell(&format!("printf started > '{}'; while [ ! -f '{}' ]; do sleep 0.01; done; printf 'settled shell output'", entered.display(), release.display()));
    tokio::time::timeout(Duration::from_secs(5), async {
        while !entered.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let request = app
        .pending_shell_command
        .as_ref()
        .unwrap()
        .completion
        .id()
        .to_owned();
    overflow(&app);
    if recover_while_busy {
        recover_lag(&mut app).await;
        assert_eq!(
            app.pending_shell_command.as_ref().unwrap().completion.id(),
            request
        );
        assert!(app.controller().is_busy());
        assert!(app.state.view.is_streaming);
    }
    std::fs::write(&release, "release").unwrap();
    await_terminal(&mut barrier).await;
    if !recover_while_busy {
        recover_lag(&mut app).await;
    }
    drain_available(&mut app).await;
    assert!(
        app.pending_shell_command.is_none(),
        "the exact shell request must settle at the cut"
    );
    assert!(!app.state.view.is_streaming);
    let shells = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| {
            if let TurnPart::Shell(shell) = part {
                Some(shell)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(shells.len(), 1, "canonical shell row must not be replayed");
    assert!(shells[0].output().contains("settled shell output"));
    app.state.insert_str("next input");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(
        app.state.input_is_empty(),
        "settled shell must not block Enter"
    );
    drain_until_idle(&mut app).await;
    app.config_store.shutdown().await.unwrap();
}

#[tokio::test]
async fn foreground_shell_busy_overflow_reconciles_exact_settlement() {
    Box::pin(shell_overflow(true)).await;
}

#[tokio::test]
async fn foreground_shell_completed_overflow_reconciles_exact_settlement() {
    Box::pin(shell_overflow(false)).await;
}

async fn compression_overflow(recover_while_busy: bool) {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let broker = app.controller().host_for_test().observation_broker();
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let (e, r) = (entered.clone(), release.clone());
    let observer = broker.observe(mimir_agent::ObservationOwner::native("compression-gate"), move |observation| {
        let (entered, release) = (e.clone(), r.clone());
        async move {
            if matches!(observation.event, SessionEvent::Run(mimir_agent::RunEvent::Status(ref text)) if text == "pause compression settlement") {
                entered.notify_one();
                release.notified().await;
            }
            Ok(())
        }
    });
    mimir_agent::SessionEventEmitter::activity(
        broker.clone(),
        app.session.config.id.clone(),
        "compression-gate".into(),
    )
    .emit(SessionEvent::Run(mimir_agent::RunEvent::Status(
        "pause compression settlement".into(),
    )));
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    let mut barrier = app.controller().subscribe();
    app.submit_prompt(prompt_submission("/compress")).await;
    let request = app
        .pending_compression
        .as_ref()
        .unwrap()
        .completion
        .id()
        .to_owned();
    overflow(&app);
    if recover_while_busy {
        recover_lag(&mut app).await;
        assert_eq!(
            app.pending_compression.as_ref().unwrap().completion.id(),
            request
        );
        assert!(app.controller().is_busy());
    }
    release.notify_one();
    await_terminal(&mut barrier).await;
    if !recover_while_busy {
        recover_lag(&mut app).await;
    }
    drain_available(&mut app).await;
    assert!(
        app.pending_compression.is_none(),
        "the exact compression request must settle at the cut"
    );
    app.state.insert_str("next input");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(
        app.state.input_is_empty(),
        "settled compression must not block Enter"
    );
    drain_until_idle(&mut app).await;
    observer.retire().await;
    app.config_store.shutdown().await.unwrap();
}

#[tokio::test]
async fn compression_busy_overflow_reconciles_exact_settlement() {
    Box::pin(compression_overflow(true)).await;
}

#[tokio::test]
async fn compression_completed_overflow_reconciles_exact_settlement() {
    Box::pin(compression_overflow(false)).await;
}

async fn failed_overflow(recover_while_busy: bool) {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let [sender] = attach_streams(&mut app);
    let mut receipt = app
        .controller()
        .submit(
            mimir_agent::RunInput::new("failing request"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    start_text(&sender).await;
    let mut barrier = app.controller().subscribe();
    for _ in 0..400 {
        sender
            .send(mimir_types::StreamEvent::TextDelta {
                index: 0,
                text: "prefix.".into(),
            })
            .await
            .unwrap();
    }
    sender
        .send(mimir_types::StreamEvent::TextDelta {
            index: 0,
            text: "failure gate".into(),
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match barrier.recv().await {
                Ok((_, SessionUpdate::Event { event, .. })) if matches!(event.as_ref(), SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if text == "failure gate") => break,
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {},
                Err(error) => panic!("barrier closed: {error}"),
            }
        }
    }).await.unwrap();
    if recover_while_busy {
        recover_lag(&mut app).await;
        assert!(app.controller().is_busy());
    }
    sender
        .send(mimir_types::StreamEvent::Error {
            failure: mimir_types::ProviderFailure::fatal("delivery failure marker", None),
        })
        .await
        .unwrap();
    drop(sender);
    let result = tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome())
        .await
        .unwrap()
        .unwrap();
    assert!(result.is_err());
    if !recover_while_busy {
        recover_lag(&mut app).await;
    }
    drain_available(&mut app).await;
    let diagnostics = app
        .state
        .transcript
        .turns
        .iter()
        .filter(|turn| {
            let text = turn.text_content();
            text.starts_with("Error:") && text.contains("delivery failure marker")
        })
        .count();
    assert_eq!(
        diagnostics, 1,
        "terminal diagnostic survives canonical replacement exactly once"
    );
    assert!(!app.state.view.is_streaming);
    app.config_store.shutdown().await.unwrap();
}

#[tokio::test]
async fn busy_failure_survives_canonical_recovery() {
    failed_overflow(true).await;
}

#[tokio::test]
async fn completed_failure_survives_canonical_recovery() {
    failed_overflow(false).await;
}

#[tokio::test]
async fn child_tool_cuts_never_replace_idle_parent_journal() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let [sender] = attach_streams(&mut app);
    let mut receipt = app
        .controller()
        .submit(
            mimir_agent::RunInput::new("parent history"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    start_text(&sender).await;
    sender
        .send(mimir_types::StreamEvent::TextDelta {
            index: 0,
            text: "parent answer".into(),
        })
        .await
        .unwrap();
    finish_text(&sender).await;
    drop(sender);
    tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    drain_available(&mut app).await;
    let broker = app.controller().host_for_test().observation_broker();
    let temp = tempfile::tempdir().unwrap();
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(temp.path().join("child-history"), temp.path());
    let (catalog, tool) = DeliveryTool::register("child-tool");
    let child = mimir_agent::Agent::builder()
        .provider(mimir_test_support::NoopProvider::new())
        .tool_catalog(catalog.view())
        .shared_memory(Arc::new(memory.clone()))
        .session_id("child-session")
        .root_session_id(app.session.config.id.clone())
        .observation_broker(
            broker.clone(),
            "child-agent",
            Some(app.session.config.id.clone()),
        )
        .working_dir(temp.path())
        .build()
        .unwrap();
    let before = app.controller().delivery_snapshot().await.unwrap().0;
    let worker = tokio::spawn(async move {
        child
            .execute_tool_once("delivery_tool", json!({}))
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(5), tool.entered.notified())
        .await
        .unwrap();
    assert!(
        !app.controller().is_busy(),
        "parent remains idle while child owns its journal"
    );
    let child_projection = memory
        .project_session("child-session", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_ne!(
        child_projection.active_leaf,
        mimir_memory::SessionLeafTarget::Root,
        "child admission is durable"
    );
    let during = app.controller().delivery_snapshot().await;
    tool.release.notify_one();
    tokio::time::timeout(Duration::from_secs(5), worker)
        .await
        .unwrap()
        .unwrap();
    let after = app.controller().delivery_snapshot().await;
    broker.drain().await;
    assert!(
        during.is_ok(),
        "child admission must not publish a foreign cut: {during:?}"
    );
    assert!(
        after.is_ok(),
        "child completion must not publish a foreign cut: {after:?}"
    );
    assert_eq!(during.unwrap().0.active_leaf, before.active_leaf);
    assert_eq!(after.unwrap().0.active_leaf, before.active_leaf);
    drain_available(&mut app).await;
    assert_eq!(app.state.transcript.turns.len(), 2);
    assert_eq!(
        app.state.transcript.turns[1].text_content(),
        "parent answer"
    );
    app.config_store.shutdown().await.unwrap();
}

async fn controller_failure_overflow(recover_while_busy: bool) {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let lease = app.controller().acquire_prompt().unwrap();
    overflow(&app);
    if recover_while_busy {
        recover_lag(&mut app).await;
    }
    let completed = lease
        .run(mimir_agent::RunInput::new("no connected model"))
        .await
        .unwrap();
    assert!(completed.outcome.is_err());
    let message = completed.outcome.as_ref().unwrap_err().to_string();
    drop(completed);
    if !recover_while_busy {
        recover_lag(&mut app).await;
    }
    drain_available(&mut app).await;
    assert_eq!(
        app.state
            .transcript
            .turns
            .iter()
            .filter(|turn| turn.text_content().contains(&message))
            .count(),
        1,
        "controller terminal diagnostic survives canonical restore"
    );
    app.config_store.shutdown().await.unwrap();
}

#[tokio::test]
async fn busy_controller_failure_survives_canonical_recovery() {
    controller_failure_overflow(true).await;
}

#[tokio::test]
async fn completed_controller_failure_survives_canonical_recovery() {
    controller_failure_overflow(false).await;
}

#[tokio::test]
async fn checkpoint_settlement_matches_request_and_covered_sequence() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let first = app.controller().acquire_prompt().unwrap();
    let first_receipt = app.controller().observe_request_completion(first.id());
    drop(
        first
            .run(mimir_agent::RunInput::new("first"))
            .await
            .unwrap(),
    );
    let (_, first_updates) = app.controller().delivery_snapshot().await.unwrap();
    let first_cut = first_updates.checkpoint();

    let second = app.controller().acquire_prompt().unwrap();
    let second_receipt = app.controller().observe_request_completion(second.id());
    let second_id = second.id().to_owned();
    app.pending_compression = Some(PendingCompression {
        completion: second_receipt,
        session_id: app.session.config.id.clone(),
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });
    app.apply_session_update(Ok((None, SessionUpdate::Checkpoint(first_cut.clone()))))
        .await;
    assert_eq!(
        app.pending_compression.as_ref().unwrap().completion.id(),
        second_id
    );
    drop(
        second
            .run(mimir_agent::RunInput::new("second"))
            .await
            .unwrap(),
    );
    // Even an already settled successor is not covered by the older snapshot.
    app.apply_session_update(Ok((None, SessionUpdate::Checkpoint(first_cut))))
        .await;
    assert_eq!(
        app.pending_compression.as_ref().unwrap().completion.id(),
        second_id
    );
    let (_, second_updates) = app.controller().delivery_snapshot().await.unwrap();
    let second_cut = second_updates.checkpoint();
    app.apply_session_update(Ok((None, SessionUpdate::Checkpoint(second_cut.clone()))))
        .await;
    assert!(app.pending_compression.is_none());
    // A delayed foreground owner also settles through a later request's cut;
    // checking only the last completed request's ID would strand it.
    app.pending_shell_command = Some(PendingShellCommand {
        completion: first_receipt,
        command: "earlier shell".into(),
    });
    app.apply_session_update(Ok((None, SessionUpdate::Checkpoint(second_cut))))
        .await;
    assert!(app.pending_shell_command.is_none());
    app.config_store.shutdown().await.unwrap();
}
