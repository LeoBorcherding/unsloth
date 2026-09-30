use super::super::*;

use super::support::*;

#[tokio::test]
async fn empty_bang_enters_shell_and_empty_enter_returns_to_chat() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Shell);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
}

#[tokio::test]
async fn foreground_shell_submit_can_be_cancelled_from_key_events() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "shell-cancel-session");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    let marker = tmp.path().join("cancelled-child-finished");
    let started = tmp.path().join("child-started");
    let command = if cfg!(windows) {
        format!(
            "echo started > {} & ping -n 6 127.0.0.1 >NUL",
            started.display()
        )
    } else {
        format!(
            "printf started > {}; sleep 1; printf finished > {}",
            started.display(),
            marker.display()
        )
    };

    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.state.insert_str(&command);
    tokio::time::timeout(
        Duration::from_millis(200),
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
    )
    .await
    .expect("shell submit should not block the event loop")
    .unwrap();

    assert!(app.pending_shell_command.is_some());
    assert!(app.state.view.is_streaming);

    tokio::time::timeout(Duration::from_secs(2), async {
        while !started.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("shell process should start");
    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Cancel) => {}
        event => panic!("expected cancel app event, got {event:?}"),
    }
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    assert!(app.state.view.is_cancelling_stream());

    while app.pending_shell_command.is_some() {
        handle_next_session_event(&mut app, "shell should settle promptly").await;
    }

    assert!(app.pending_shell_command.is_none());
    assert!(!app.state.view.is_streaming);

    let agent = app
        .controller()
        .host_for_test()
        .session
        .agent()
        .expect("agent remains attached");
    assert!(agent.messages().last().is_some_and(|message| {
        message
            .display_text()
            .contains("<user_shell_command status=\"cancelled\">")
    }));

    let last = agent
        .messages()
        .last()
        .cloned()
        .expect("shell context persisted");
    let canonical = last.display_text();
    let Message::User(user) = last else {
        panic!("user shell context must remain a user message");
    };
    assert!(
        user.details
            .get(mimir_agent::ToolOutputProjection::DETAILS_KEY)
            .is_some(),
        "user shell history must retain typed projection details"
    );

    let direct_shell = &user.details["direct_shell"];
    assert_eq!(direct_shell["command"], command);
    assert!(direct_shell["duration_ms"].as_u64().is_some());
    assert!(direct_shell["bounded_output"].as_str().is_some());
    assert!(
        user.details[mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY]
            .as_str()
            .is_some()
    );
    assert!(canonical.contains("<terminal_status>"));
    let crate::state::TurnPart::Shell(shell) = &app.state.transcript.turns[0].parts[0] else {
        panic!("cancelled shell row");
    };
    assert!(shell.is_error);
    assert!(!shell.output().contains("Retained terminal status:"));
    if cfg!(unix) {
        tokio::time::sleep(Duration::from_millis(1_250)).await;
        assert!(
            !marker.exists(),
            "cancelled foreground child must not complete its delayed side effect"
        );
    }
}

#[tokio::test]
async fn direct_shell_disk_restore_uses_artifact_then_bounded_model_output() {
    let temp = tempfile::tempdir().unwrap();
    let session_id = "direct-shell-disk";
    let session_config = SessionConfig::with_id(temp.path(), session_id);
    let app = App::new_with_session_config(EventHandler::new_for_test(), session_config.clone());
    let raw = "rich line\n".repeat(3_000);
    let bounded = "bounded shell history";
    let digest = mimir_tools::file_context::sha256_hex(raw.as_bytes());
    let relative = format!("artifacts/tool-output/{}/{}.txt", &digest[..2], digest);
    let artifact_path = session_config
        .tool_output_artifact_dir()
        .expect("valid session id should derive artifact root")
        .join(&relative);
    std::fs::create_dir_all(artifact_path.parent().unwrap()).unwrap();
    std::fs::write(&artifact_path, &raw).unwrap();

    let mut details = serde_json::json!({
        mimir_types::TOOL_RESULT_MODEL_GUIDANCE_KEY: "MODEL ONLY DIAGNOSTICS"
    });
    mimir_agent::ToolOutputProjection {
        display: mimir_agent::ToolDisplayProjection {
            text: raw.clone(),
            availability: mimir_agent::ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text: bounded.to_string(),
        raw_artifact: Some(mimir_agent::RawOutputArtifact {
            path: relative,
            sha256: digest,
            bytes: u64::try_from(raw.len()).unwrap(),
            publication_id: String::new(),
        }),
        reductions: Vec::new(),
        retention: mimir_agent::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: mimir_agent::ToolFailureFacts {
                is_error: false,
                retry_policy: "none".to_string(),
                critical_lines: Vec::new(),
            },
        },
    }
    .write_to_details(&mut details);
    crate::state::DirectShellMessageDetails::new("produce output", false, Some(77), bounded, None)
        .write_to_details(&mut details);
    let canonical = format!(
        "<user_shell_command status=\"succeeded\">\ncommand: produce output\n\n{bounded}\n<terminal_status>\nMODEL ONLY DIAGNOSTICS\n</terminal_status>\n</user_shell_command>"
    );
    app.memory
        .checkpoint(
            session_id,
            &[Message::user_with_details(&canonical, details)],
            &[],
        )
        .await
        .unwrap();

    let projection = app
        .memory
        .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(projection.model_messages[0].display_text(), canonical);
    assert!(projection.model_messages[0].display_text().len() < raw.len());

    let mut restored = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), session_id),
    );
    restored.apply_session_projection(&projection);
    let shell = match &restored.state.transcript.turns[0].parts[0] {
        crate::state::TurnPart::Shell(shell) => shell,
        other => panic!("expected restored shell transcript, got {other:?}"),
    };
    assert_eq!(shell.output(), raw);
    assert_eq!(shell.duration_ms, Some(77));

    std::fs::write(&artifact_path, "corrupt").unwrap();
    restored.apply_session_projection(&projection);
    let shell = match &restored.state.transcript.turns[0].parts[0] {
        crate::state::TurnPart::Shell(shell) => shell,
        other => panic!("expected restored shell transcript, got {other:?}"),
    };
    assert_eq!(shell.output(), bounded);
    std::fs::remove_file(&artifact_path).unwrap();
    restored.apply_session_projection(&projection);
    let crate::state::TurnPart::Shell(shell) = &restored.state.transcript.turns[0].parts[0] else {
        panic!("shell without artifact");
    };
    assert_eq!(shell.output(), bounded);
}

#[tokio::test]
async fn stale_shell_completion_does_not_restore_cancelled_ui_state() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "stale-shell-session");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    let command = if cfg!(windows) {
        "ping -n 6 127.0.0.1 >NUL"
    } else {
        "sleep 5"
    };

    app.run_user_shell(command);
    assert!(app.pending_shell_command.is_some());
    app.controller().cancel();
    app.state.abort_stream();
    let transcript_parts = app.state.transcript.progressing_parts().len();
    let history_messages = app
        .controller()
        .host_for_test()
        .session
        .agent()
        .expect("agent remains attached")
        .messages()
        .len();

    while app.pending_shell_command.is_some() {
        handle_next_session_event(&mut app, "shell should settle promptly").await;
    }

    assert!(app.pending_shell_command.is_none());
    assert!(!app.state.view.is_streaming);

    assert_eq!(
        app.state.transcript.progressing_parts().len(),
        transcript_parts,
        "stale completion must not mutate the transcript"
    );
    assert_eq!(
        app.controller()
            .host_for_test()
            .session
            .agent()
            .expect("agent remains attached")
            .messages()
            .len(),
        history_messages,
        "stale completion must not append model-visible history"
    );
}

#[tokio::test]
async fn shell_mode_returns_to_previous_plan_mode() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();
    finish_loading(&mut app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Shell);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
}

#[tokio::test]
async fn empty_escape_or_backspace_exits_shell_and_plan_modes() {
    for key in [KeyCode::Escape, KeyCode::Backspace] {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(key, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);

        app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
            .await
            .unwrap();
        finish_loading(&mut app).await;
        app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(KeyEvent::new(key, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);

        app.handle_key_events(KeyEvent::new(key, KeyModifiers::NONE))
            .await
            .unwrap();

        assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    }
}

#[tokio::test]
async fn inline_init_command_from_shell_mode_returns_to_chat() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.input_mode(), crate::state::InputMode::Shell);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['i', 'n', 'i', 't'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    handle_next_app_event(&mut app).await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .is_some_and(|text| text.contains("## [INIT] Project Guidelines"))
    );
}

#[tokio::test]
async fn image_submit_blocks_shell_mode_slash_commands_and_too_many_images() {
    let mut shell_app = App::new_with_events(EventHandler::new_for_test());
    shell_app
        .set_input_mode(crate::state::InputMode::Shell)
        .await;
    shell_app.state.insert_image(test_image_source("abc123"));
    shell_app
        .handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(shell_app.state.prompt.text(), "[Image #1]");

    let mut slash_app = App::new_with_events(EventHandler::new_for_test());
    slash_app.state.insert_str("/plan ");
    slash_app.state.insert_image(test_image_source("abc123"));
    slash_app
        .handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(slash_app.state.prompt.text(), "/plan [Image #1]");

    let mut count_app = App::new_with_events(EventHandler::new_for_test());
    for _ in 0..5 {
        count_app.state.insert_image(test_image_source("abc123"));
        count_app.state.insert_str(" ");
    }
    count_app
        .handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(count_app.state.prompt.image_count(), 5);
}
