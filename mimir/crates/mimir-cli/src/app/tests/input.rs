use super::super::*;

use super::support::*;

#[tokio::test]
async fn keymaps_is_inline_help_and_keeps_composer_input_literal() {
    for mode in [crate::state::InputMode::Chat, crate::state::InputMode::Plan] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.state.set_input_mode(mode);
        let question = KeyEvent::new(KeyCode::Char('?'), KeyModifiers::NONE);
        app.handle_key_events(question).await.unwrap();
        assert!(!app.state.view.overlay.is_open());
        assert!(app.state.input_is_empty());
        assert_eq!(app.state.input_mode(), mode);
        assert_eq!(app.state.transcript.turns[0].parts, [TurnPart::Keymaps]);
        app.handle_key_events(question).await.unwrap();
        assert_eq!(app.state.transcript.turns.len(), 1);
        app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
            .await
            .unwrap();
        app.handle_key_events(question).await.unwrap();
        assert_eq!(app.state.prompt.text(), "x?");
        app.state.clear_input();
        app.handle_paste("?").await;
        assert_eq!(app.state.prompt.text(), "?");
        app.state.clear_input();
        app.state.enter_shell_mode();
        app.handle_key_events(question).await.unwrap();
        assert_eq!(app.state.prompt.text(), "?");
        assert_eq!(app.state.transcript.turns.len(), 1);
    }
}

#[tokio::test]
async fn a_first_slash_opens_the_menu_and_redraws() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.state.mark_clean();

    app.handle_event(Event::Terminal(
        TerminalEvent::Key(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE)),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::CommandMenu(_)));
    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn resize_event_requests_redraw() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.mark_clean();

    app.handle_event(Event::Terminal(
        TerminalEvent::WindowResized(WindowSize {
            cols: 120,
            rows: 40,
            pixel_width: None,
            pixel_height: None,
        }),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn resize_burst_defers_repeated_redraws_until_the_rate_limit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let resize = || {
        Event::Terminal(
            TerminalEvent::WindowResized(WindowSize {
                cols: 120,
                rows: 40,
                pixel_width: None,
                pixel_height: None,
            }),
            Instant::now(),
        )
    };

    app.handle_event(resize()).await.unwrap();
    app.state.mark_clean();
    app.resize_redraw.mark_rendered(Instant::now());
    app.handle_event(resize()).await.unwrap();

    assert!(!app.state.view.dirty);
    assert!(app.resize_redraw.blocks_draw());
    assert!(app.resize_redraw.deadline().is_some());
}

#[tokio::test]
async fn ctrl_c_empty_prompt_requires_second_press_to_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.view.quit_armed);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn ctrl_c_twice_quits_even_when_overlay_is_open() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_command_menu();
    assert!(app.state.view.overlay.is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.view.overlay.is_open());
    assert!(app.state.view.quit_armed);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn slash_quit_exits_after_shutdown_event() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/quit")).await;
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
    app.handle_app_event(AppEvent::Quit).await.unwrap();

    assert!(app.state.view.should_quit);
}

#[tokio::test]
async fn slash_extensions_delivers_a_terminal_app_event() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.submit_prompt(prompt_submission("/extensions")).await;
    let Event::App(completion @ AppEvent::ExtensionsFinished { .. }) =
        app.events.next().await.unwrap()
    else {
        panic!("expected extension completion event");
    };
    app.handle_app_event(completion).await.unwrap();
    let Overlay::Extensions(manager) = &app.state.view.overlay else {
        panic!("extensions dialog");
    };
    assert!(manager.inventory.is_some());
    assert!(manager.error.is_none());
}

#[tokio::test]
async fn selected_mentions_stay_closed_during_cursor_navigation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.prompt.insert_str("before @code");
    let first_token = app
        .state
        .prompt
        .active_reference_token()
        .expect("first skill token should be active");
    app.state.prompt.insert_skill_mention(
        &first_token,
        "code-review",
        &mimir_tools::skills::SkillMeta {
            name: "code-review".to_string(),
            description: "Review code".to_string(),
            path: None,

            bundled: false,
        },
    );
    app.state.prompt.insert_str("middle @play");
    let second_token = app
        .state
        .prompt
        .active_reference_token()
        .expect("second skill token should be active");
    app.state.prompt.insert_skill_mention(
        &second_token,
        "playwright-cli",
        &mimir_tools::skills::SkillMeta {
            name: "playwright-cli".to_string(),
            description: "Automate browsers".to_string(),
            path: None,

            bundled: false,
        },
    );
    app.state.mentions.close();

    let prompt_len = app
        .state
        .prompt
        .cursor_byte_offset()
        .expect("prompt should have a cursor");
    for expected in (0..prompt_len).rev() {
        app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE))
            .await
            .unwrap();
        assert_eq!(app.state.prompt.cursor_byte_offset(), Some(expected));
        assert!(!app.state.mentions.is_active());
    }
    for expected in 1..=prompt_len {
        app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE))
            .await
            .unwrap();
        assert_eq!(app.state.prompt.cursor_byte_offset(), Some(expected));
        assert!(!app.state.mentions.is_active());
    }
}

#[tokio::test]
async fn inline_quit_command_uses_the_shutdown_event() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut running = completed_subagent_snapshot("agent-on-quit", "Inspect shutdown");
    running.status = crate::subagents::runs::SubagentRunStatus::Running;
    app.subagents.insert_snapshot_for_test(running);
    let mut commands =
        crate::commands::CommandPalette::inline(crate::commands::test_command_snapshot());
    commands.filter.insert_str("quit");
    app.state.view.overlay = Overlay::CommandMenu(Box::new(commands));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(!app.state.view.should_quit);
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Quit) => {}
        event => panic!("expected quit app event, got {event:?}"),
    }
    app.handle_app_event(AppEvent::Quit).await.unwrap();

    assert!(app.state.view.should_quit);
    assert!(
        !app.subagents.snapshots().is_empty(),
        "session owner retains children until shutdown"
    );
}

#[tokio::test]
async fn q_inserts_text_instead_of_quitting() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "q");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_idle_does_not_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(!app.state.view.should_quit);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn expired_user_request_submit_exits_question_ui() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: "ask-invocation-1".into(),
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
}

#[tokio::test]
async fn answered_user_request_becomes_tool_transcript_and_resumes_agent() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, calls.clone());
    app.submit_prompt(prompt_submission("ask me")).await;

    for _ in 0..32 {
        if app.state.transcript.active_user_request().is_some() {
            break;
        }
        handle_next_session_event(&mut app, "ask_user should emit a start event").await;
    }
    assert!(app.state.transcript.active_user_request().is_some());
    let user_turns_before = app
        .state
        .transcript
        .turns
        .iter()
        .filter(|turn| turn.role == crate::state::TurnRole::User)
        .count();

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();
    let note = "  Keep commas, exactly,\nand trailing text  ";
    app.state.insert_str(note);
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert!(app.state.input_is_empty());
    assert_eq!(
        app.state
            .transcript
            .turns
            .iter()
            .filter(|turn| turn.role == crate::state::TurnRole::User)
            .count(),
        user_turns_before
    );
    let answered = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .find_map(|part| match part {
            TurnPart::Tool(tool) => tool.ask_user_response.as_ref(),
            _ => None,
        })
        .expect("answered request should remain as a tool transcript row");
    assert_eq!(answered.answers[0].selected_options, ["Both"]);
    assert_eq!(answered.answers[0].freeform_text.as_deref(), Some(note));

    tokio::time::timeout(Duration::from_secs(1), async {
        while calls.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("agent should resume after the answer");
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_stream_cancelled(&mut app).await;
}

#[tokio::test]
async fn attaching_during_a_question_restores_it_and_observes_an_external_answer() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, calls.clone());
    app.submit_prompt(prompt_submission("ask me")).await;
    let runtime = app.session.runtime_state.clone().unwrap();
    let request = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(request) = runtime.user_requests().pending().pop() {
                break request;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // Attach after ToolStarted and UserRequestReady, as an existing-session UI does.
    app.updates = app.controller().subscribe();
    app.reconcile_live_session();
    assert_eq!(
        app.state
            .transcript
            .active_user_request()
            .unwrap()
            .request_id(),
        Some(request.id.as_str())
    );
    assert!(app.state.view.is_streaming);
    assert!(runtime.user_requests().answer(
        &request.id,
        None,
        mimir_tools::ask_user::AskUserResponse {
            answers: vec![mimir_tools::ask_user::AskUserAnswer {
                question_id: "provider".into(),
                selected_options: vec!["Both".into()],
                freeform_text: None,
                none_of_above: false,
            }],
        }
    ));
    while app.state.transcript.active_user_request().is_some() {
        handle_next_session_event(
            &mut app,
            "external answer should close the restored question",
        )
        .await;
    }
    assert!(
        app.controller().is_busy(),
        "answer resumes the same owned request"
    );
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn an_approval_answered_elsewhere_leaves_each_shown_request_with_its_own_prompt() {
    use mimir_tools::ask_user::{
        AskUserAnswer, AskUserOption, AskUserQuestion, AskUserResponse, ToolApprovalDetails,
    };
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    let runtime = app.session.runtime_state.clone().unwrap();
    let approval = |path: &str| {
        let prompt = format!("Allow `edit_file` on {path}?");
        let wait = runtime.begin_tool_approval(
            vec![AskUserQuestion {
                id: "approve_tool_execution".into(),
                prompt: prompt.clone(),
                allow_multiple: false,
                options: ["Approve", "Deny"]
                    .map(|label| AskUserOption {
                        label: label.into(),
                        description: String::new(),
                    })
                    .into(),
            }],
            ToolApprovalDetails {
                tool: "edit_file".into(),
                cwd: "/project".into(),
                reason: "Edits a file".into(),
                input_json: None,
            },
        );
        let id = runtime.user_requests().pending().pop().unwrap().id;
        (id, prompt, wait)
    };
    let (first, first_prompt, _first_wait) = approval("a.rs");
    let (second, second_prompt, _second_wait) = approval("b.rs");
    app.submit_prompt(prompt_submission("ask me")).await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while runtime.user_requests().pending().len() < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    app.updates = app.controller().subscribe();
    for (id, prompt) in [(&first, &first_prompt), (&second, &second_prompt)] {
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::ApprovalRequested {
            id: id.clone(),
            name: "edit_file".into(),
            questions: vec![AskUserQuestion {
                id: "approve_tool_execution".into(),
                prompt: prompt.clone(),
                allow_multiple: false,
                options: Vec::new(),
            }],
        })));
    }

    assert!(runtime.user_requests().answer(
        &first,
        None,
        AskUserResponse {
            answers: vec![AskUserAnswer {
                question_id: "approve_tool_execution".into(),
                selected_options: vec!["Approve".into()],
                freeform_text: None,
                none_of_above: false,
            }],
        }
    ));
    app.reconcile_live_session();

    let pending = runtime.user_requests().pending();
    for shown in app.state.transcript.active_requests() {
        let request = pending
            .iter()
            .find(|request| shown.request_id() == Some(request.id.as_str()))
            .expect("every shown request is still pending");
        assert_eq!(
            shown.current_question_prompt(),
            Some(request.questions[0].prompt.as_str()),
            "a shown request shows the prompt of the request its answer goes to"
        );
    }
    let current = app.state.transcript.active_user_request().unwrap();
    assert_eq!(current.request_id(), Some(second.as_str()));
    assert_eq!(
        current.current_question_prompt(),
        Some(second_prompt.as_str())
    );

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn user_request_notes_accept_text_after_tab() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: "ask-invocation-2".into(),
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [{
                "id": "provider",
                "prompt": "Which provider?",
                "options": [
                    {"label": "Both", "description": "Cover both providers."},
                    {"label": "RunPod", "description": "RunPod only."}
                ]
            }]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE))
        .await
        .unwrap();
    for digit in ['1', '2', '3', '4', '5'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(digit), KeyModifiers::NONE))
            .await
            .unwrap();
    }

    assert_eq!(app.state.prompt.text(), "a b12345");
    assert!(
        app.state
            .transcript
            .active_user_request()
            .is_some_and(crate::state::ActiveRequest::notes_visible)
    );
    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "a yxb12345");
}

#[tokio::test]
async fn inactive_user_request_notes_keep_left_right_question_navigation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: "ask-invocation-3".into(),
        name: "ask_user".to_string(),
        id: "ask-navigation".to_string(),
        input: json!({
            "questions": [
                {"id": "first", "prompt": "First?", "options": [{"label": "A", "description": "A"}]},
                {"id": "second", "prompt": "Second?", "options": [{"label": "B", "description": "B"}]}
            ]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
    })));

    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(
        app.state
            .transcript
            .active_user_request()
            .map(crate::state::ActiveRequest::current_question_index),
        Some(1)
    );
    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(
        app.state
            .transcript
            .active_user_request()
            .map(crate::state::ActiveRequest::current_question_index),
        Some(0)
    );
}

#[tokio::test]
async fn user_request_large_paste_is_restored_as_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: "ask-invocation-4".into(),
        name: "ask_user".to_string(),
        id: "ask-1".to_string(),
        input: json!({
            "questions": [
                {"id": "first", "prompt": "First answer?"},
                {"id": "second", "prompt": "Second answer?"}
            ]
        }),
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
    })));
    let pasted = "12345".repeat(crate::state::LARGE_PASTE_CHAR_THRESHOLD / 5 + 1);

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste(pasted.clone()),
        Instant::now(),
    ))
    .await
    .unwrap();
    assert!(app.state.prompt.text().starts_with("[Pasted Content "));

    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(app.state.prompt.text().starts_with("[Pasted Content "));
    assert_eq!(app.state.prompt.expanded_text(), pasted);
    assert_eq!(
        app.state
            .transcript
            .active_user_request()
            .map(crate::state::ActiveRequest::current_question_index),
        Some(0)
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), pasted);
    assert_eq!(
        app.state
            .transcript
            .active_user_request()
            .map(crate::state::ActiveRequest::current_freeform_answer),
        Some(pasted.as_str())
    );
}

#[tokio::test]
async fn enter_submits_buffered_input() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("hello agent");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt.text(), "hello agent"),
        event => panic!("expected submit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn conflicting_goal_and_plan_commands_are_rejected_while_streaming() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/goal keep working"))
        .await;
    wait_for_active_session_entry(&mut app).await;

    for command in ["/goal another objective", "/plan replace the goal"] {
        app.state.insert_str(command);
        app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .await
            .unwrap();
        assert!(app.has_active_goal());
        assert!(app.controller().is_busy());
    }
    assert!(app.state.input_is_empty());
}

#[tokio::test]
async fn failed_goal_start_does_not_commit_active_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/goal 30t work without an agent"))
        .await;

    assert!(!app.controller().host_for_test().session.has_active_goal());
}

#[tokio::test]
async fn active_goal_guidance_is_durable_and_queued_without_cancellation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/goal 30t finish cleanly"))
        .await;
    wait_for_active_session_entry(&mut app).await;
    assert!(
        app.controller()
            .presentation()
            .goal
            .as_ref()
            .is_some_and(|goal| goal
                .controller
                .snapshot()
                .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active))
    );

    enqueue_realtime_follow_up(&mut app, prompt_submission("also check the edge case")).await;

    assert_eq!(app.controller().follow_ups.pending_count(), 1);
    assert!(app.controller().is_busy());
    assert!(
        app.controller()
            .presentation()
            .goal
            .as_ref()
            .is_some_and(|goal| goal
                .controller
                .snapshot()
                .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active))
    );
    assert!(!app.state.view.is_cancelling_stream());
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn rejected_goal_steering_queues_an_ordinary_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let crate::goal::GoalAction::Start(goal) = app
        .controller()
        .host_for_test()
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "finish cleanly".to_string(),
                done_when: Vec::new(),
                max_rounds: None,
            },
            Some(mimir_agent::RunInput::new("finish cleanly")),
            None,
            None,
        )
        .expect("goal should prepare")
    else {
        panic!("goal should start");
    };
    app.controller().host_for_test().session.commit_goal(goal);
    assert!(app.controller().host_for_test().session.has_active_goal());
    assert!(!app.controller().is_busy());

    let _admission = app.controller().acquire_prompt().unwrap();
    enqueue_realtime_follow_up(&mut app, prompt_submission("start the next request")).await;

    let queued = app
        .controller()
        .follow_ups
        .front()
        .expect("rejected steering should queue the prompt");
    assert!(!matches!(
        queued.input().task_intent(),
        mimir_types::TaskIntent::Goal { .. }
    ));
    assert_eq!(app.controller().follow_ups.pending_count(), 1);
    assert_eq!(
        app.controller()
            .follow_ups
            .front()
            .unwrap()
            .input()
            .visible_text(),
        "start the next request"
    );
}

#[tokio::test]
async fn goal_controls_leave_an_unrelated_root_running() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.start_agent_input(mimir_agent::RunInput::new("ordinary work"));
    wait_for_active_session_entry(&mut app).await;
    let controller = app.controller().clone();
    let crate::goal::GoalAction::Start(goal) = controller
        .host_for_test_async()
        .await
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "separate goal".into(),
                done_when: Vec::new(),
                max_rounds: None,
            },
            Some(mimir_agent::RunInput::new("separate goal")),
            None,
            None,
        )
        .unwrap()
    else {
        panic!("goal should prepare");
    };
    controller
        .host_for_test_async()
        .await
        .session
        .commit_goal(goal);
    for command in [
        crate::commands::GoalCommand::Start {
            objective: "conflict".into(),
            done_when: Vec::new(),
            max_rounds: None,
        },
        crate::commands::GoalCommand::Resume { guidance: None },
    ] {
        assert!(
            controller
                .execute_goal(command, Some(mimir_agent::RunInput::new("conflict")), None)
                .await
                .is_err(),
            "start/resume keep busy refusal"
        );
    }
    for command in [
        crate::commands::GoalCommand::Edit {
            objective: Some("separate edited goal".into()),
            max_rounds: None,
        },
        crate::commands::GoalCommand::Pause,
        crate::commands::GoalCommand::Edit {
            objective: Some("separate paused goal".into()),
            max_rounds: None,
        },
        crate::commands::GoalCommand::Clear,
    ] {
        controller.execute_goal(command, None, None).await.unwrap();
        assert!(controller.is_busy());
        assert!(
            !controller
                .host_for_test_async()
                .await
                .session
                .is_cancelling_stream()
        );
    }
    controller.cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn goal_edit_steers_and_pause_cancels_the_matching_root() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("/goal old objective"))
        .await;
    wait_for_active_session_entry(&mut app).await;
    let controller = app.controller().clone();
    let record = controller
        .host_for_test_async()
        .await
        .session
        .goal_record()
        .unwrap();
    assert_eq!(
        controller.presentation().stream_goal.as_ref(),
        Some(&record.id)
    );
    controller
        .execute_goal(
            crate::commands::GoalCommand::Edit {
                objective: Some("new objective".into()),
                max_rounds: None,
            },
            None,
            None,
        )
        .await
        .unwrap();
    let guidance_id = controller
        .follow_ups
        .front()
        .expect("goal edit admits guidance")
        .command_id()
        .to_string();
    let mut guidance = controller.observe_request_completion(&guidance_id);
    loop {
        let update = app.updates.recv().await.unwrap();
        let accepted = matches!(&update.1, crate::runtime::controller::SessionUpdate::FollowUpAccepted { input } if input.prompt_command_id() == Some(guidance_id.as_str()));
        app.apply_session_update(Ok(update)).await;
        if accepted {
            break;
        }
    }
    assert_eq!(app.state.transcript.pending_inputs().len(), 1);
    assert_eq!(
        controller
            .host_for_test_async()
            .await
            .session
            .goal_record()
            .unwrap()
            .objective,
        "new objective"
    );
    assert!(
        !controller
            .host_for_test_async()
            .await
            .session
            .is_cancelling_stream()
    );
    controller
        .execute_goal(crate::commands::GoalCommand::Pause, None, None)
        .await
        .unwrap();
    app.apply_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert!(app.state.transcript.pending_inputs().is_empty());
    drain_until_idle(&mut app).await;
    assert_eq!(
        guidance.outcome().await.unwrap().unwrap().stop_reason,
        mimir_types::StopReason::Cancelled
    );
    assert!(!controller.has_queued_inputs());
    assert_eq!(
        controller
            .host_for_test_async()
            .await
            .session
            .goal_record()
            .unwrap()
            .phase,
        mimir_types::GoalPhase::Paused
    );
}

#[tokio::test]
async fn blocked_submission_does_not_overwrite_newer_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_image(test_image_source("abc123"));
    let submitted = app
        .state
        .prepare_input_submission()
        .expect("image prompt should prepare");
    app.state.commit_input_submission(&submitted);
    app.state.insert_str("newer draft");
    let session_id = app.session.config.id.clone();
    app.pending_compression = Some(PendingCompression {
        completion: app.controller().observe_request_completion("42"),
        session_id,
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });

    app.submit_prompt(submitted).await;

    assert_eq!(app.state.prompt.text(), "newer draft");
    assert_eq!(app.state.prompt.image_count(), 0);
    app.state.clear_input();
    app.state.history_previous();
    let recovered = app
        .state
        .prepare_input_submission()
        .unwrap()
        .into_agent_input();
    assert_eq!(recovered.images().len(), 1);
    assert_eq!(recovered.images()[0].source(), &test_image_source("abc123"));
}

#[tokio::test]
async fn blocked_submission_restores_image_attachment() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_image(test_image_source("abc123"));
    let submitted = app
        .state
        .prepare_input_submission()
        .expect("image prompt should prepare");
    app.state.commit_input_submission(&submitted);
    let session_id = app.session.config.id.clone();
    app.pending_compression = Some(PendingCompression {
        completion: app.controller().observe_request_completion("42"),
        session_id,
        cancellation: CancellationToken::new(),
        started_at: Instant::now(),
    });

    app.submit_prompt(submitted).await;

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
}

#[tokio::test]
async fn slash_opens_inline_command_menu() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();

    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    assert_eq!(commands.filter.text(), "/");
    assert!(app.state.prompt.is_empty());
}

fn assert_selected_mention_echo(app: &App, mention: &str, literal: &str) {
    let turn = app
        .state
        .transcript
        .turns
        .iter()
        .rev()
        .find(|turn| turn.role == crate::state::TurnRole::User)
        .expect("user command echo");
    let [crate::state::TurnPart::Text(content)] = turn.parts.as_slice() else {
        panic!("structured user text");
    };
    let [range] = content.selected_mention_ranges() else {
        panic!("one selected mention range");
    };
    assert_eq!(content.content().get(range.clone()), Some(mention));
    assert!(content.content().contains(literal));
}

#[tokio::test]
async fn argument_commands_preserve_selected_mentions() {
    let mut init = App::new_with_events(EventHandler::new_for_test());
    init.state
        .prompt
        .insert_str("/init leave @missing literal then @dep");
    let token = init
        .state
        .prompt
        .active_reference_token()
        .expect("skill token");
    init.state.prompt.insert_skill_mention(
        &token,
        "deploy",
        &mimir_tools::skills::SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );
    let prompt = init.state.submit_input().expect("init submission");
    init.submit_prompt(prompt).await;
    assert_selected_mention_echo(&init, "@deploy", "@missing");

    let mut plan = App::new_with_events(EventHandler::new_for_test());
    plan.state
        .prompt
        .insert_str("/plan leave @missing literal then @xpl");
    let token = plan
        .state
        .prompt
        .active_reference_token()
        .expect("subagent token");
    plan.state.prompt.insert_subagent_mention(
        &token,
        &crate::file_reference::SubagentMention::new("explore", "Search the codebase"),
    );
    let prompt = plan.state.submit_input().expect("plan submission");
    plan.submit_prompt(prompt).await;
    assert_selected_mention_echo(&plan, "@explore", "@missing");

    let mut goal = App::new_with_events(EventHandler::new_for_test());
    goal.state
        .prompt
        .insert_str("/goal 30t leave @missing literal then @dep");
    let token = goal
        .state
        .prompt
        .active_reference_token()
        .expect("skill token");
    goal.state.prompt.insert_skill_mention(
        &token,
        "deploy",
        &mimir_tools::skills::SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );
    let prompt = goal.state.submit_input().expect("goal submission");
    goal.submit_prompt(prompt).await;
    assert_selected_mention_echo(&goal, "@deploy", "@missing");
}

#[tokio::test]
async fn slash_init_submits_bundled_prompt_without_agent() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/init api docs")).await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    let text = app
        .state
        .transcript
        .turns
        .first()
        .map(crate::state::Turn::text_content)
        .expect("init prompt should be submitted");
    assert!(text.contains("## [INIT] Project Guidelines"));
    assert!(text.contains("Create a project-root `AGENTS.md`"));
    assert!(text.contains("## User Focus\napi docs"));
    assert!(!text.contains(".mimir"));
    assert!(!text.contains("playbook"));
    assert!(!text.contains("@include"));
    assert!(!text.to_ascii_lowercase().contains("global"));
}

#[tokio::test]
async fn slash_init_exact_matching_rejects_longer_commands() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/initx")).await;

    assert_eq!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .as_deref(),
        Some("/initx")
    );
}

#[tokio::test]
async fn inline_command_menu_filters_live() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .await
        .unwrap();

    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    let filtered = commands.filtered_commands();
    assert_eq!(commands.filter.text(), "/se");
    assert!(filtered.len() >= 2);
    assert_eq!(filtered[0].name, "sessions");
}

#[tokio::test]
async fn inline_argument_commands_handoff_to_prompt_mentions() {
    for command in ["/init", "/plan", "/goal"] {
        let mut app = App::new_with_events(EventHandler::new_for_test());

        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        for character in command.trim_start_matches('/').chars() {
            app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
                .await
                .unwrap();
        }

        assert!(matches!(app.state.view.overlay, Overlay::None), "{command}");
        assert_eq!(app.state.prompt.text(), command);

        for character in [' ', '@'] {
            app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
                .await
                .unwrap();
        }
        assert!(app.state.mentions.is_active(), "{command}");
        assert_eq!(app.state.prompt.text(), format!("{command} @"));
    }
}

#[tokio::test]
async fn inline_argument_command_handoff_preserves_cursor() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in "pan".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    let Overlay::CommandMenu(commands) = &mut app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    for _ in 0..2 {
        commands.filter.apply_edit(crate::state::TextEdit::new(
            crate::state::TextEditKey::Left,
            crate::state::TextEditModifiers::new(false, false, false),
        ));
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "/plan");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "/plxan");
}

#[tokio::test]
async fn pasted_inline_argument_command_handoffs_to_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_command_menu();

    app.handle_paste("plan @src").await;

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "/plan @src");
}

#[tokio::test]
async fn inline_command_menu_image_path_paste_hands_off_and_attaches() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in "mcp reconnect".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("a non-handoff command should keep the inline menu focused");
    };
    assert_eq!(commands.filter.text(), "/mcp reconnect");

    app.handle_paste(&path.display().to_string()).await;

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "/mcp reconnect [Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
}

#[tokio::test]
async fn inline_command_menu_image_path_paste_preserves_moved_cursor() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in "mcp reconnect".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    let Overlay::CommandMenu(commands) = &mut app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    for _ in 0.."reconnect".len() {
        commands.filter.apply_edit(crate::state::TextEdit::new(
            crate::state::TextEditKey::Left,
            crate::state::TextEditModifiers::new(false, false, false),
        ));
    }

    app.handle_paste(&path.display().to_string()).await;

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "/mcp [Image #1]reconnect");
}

#[tokio::test]
async fn ctrl_v_in_inline_command_menu_hands_off_before_requesting_clipboard_image() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);

    for modifiers in [
        KeyModifiers::CONTROL,
        KeyModifiers::CONTROL | KeyModifiers::ALT,
    ] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
            .await
            .unwrap();
        for character in "mcp reconnect".chars() {
            app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
                .await
                .unwrap();
        }

        app.handle_key_events(KeyEvent::new(KeyCode::Char('v'), modifiers))
            .await
            .unwrap();

        assert!(
            matches!(app.state.view.overlay, Overlay::None),
            "{modifiers:?}"
        );
        assert_eq!(app.state.prompt.text(), "/mcp reconnect ", "{modifiers:?}");
        let request_id = app
            .pending_clipboard_paste
            .expect("clipboard read should be pending");

        let image = crate::ui::clipboard::read_image_path(&path)
            .map_err(|error| error.to_string())
            .expect("test png should decode");
        app.handle_clipboard_paste_finished(request_id, Ok(image));

        assert_eq!(app.state.prompt.text(), "/mcp reconnect [Image #1]");
        assert_eq!(app.state.prompt.image_count(), 1);
    }
}

#[tokio::test]
async fn inline_handoff_preserves_clipboard_image_received_while_menu_open() {
    let tempdir = tempfile::tempdir().unwrap();
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_key_events(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    let request_id = app.pending_clipboard_paste.unwrap();
    for character in "/mcp reconnect".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    let image = crate::ui::clipboard::read_image_path(&path).unwrap();
    let source = image.clone().into_source();
    app.handle_clipboard_paste_finished(request_id, Ok(image));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "/mcp reconnect [Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
    let input = app
        .state
        .prepare_input_submission()
        .unwrap()
        .into_agent_input();
    assert_eq!(input.images()[0].source(), &source);
}

#[tokio::test]
async fn full_dialog_commands_overlay_pastes_image_path_as_literal_text() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_commands();

    app.handle_paste(&path.display().to_string()).await;

    let Overlay::Commands(commands) = &app.state.view.overlay else {
        panic!("expected full dialog commands overlay to stay open");
    };
    assert_eq!(commands.filter.text(), path.display().to_string());
    assert_eq!(app.state.prompt.image_count(), 0);
}

#[tokio::test]
async fn manual_shell_mode_image_paste_is_unaffected_and_blocked_at_submission() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.enter_shell_mode();

    app.handle_paste(&path.display().to_string()).await;

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.image_count(), 1);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.image_count(), 1);
}

#[tokio::test]
async fn inline_non_argument_command_stays_in_menu() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in "compress".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }

    let Overlay::CommandMenu(commands) = &app.state.view.overlay else {
        panic!("expected inline command menu");
    };
    assert_eq!(commands.filter.text(), "/compress");
}

#[tokio::test]
async fn tab_completes_inline_command_into_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    for character in "/mo".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "/model ");
}

#[tokio::test]
async fn inline_init_command_submits_expanded_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    for character in ['i', 'n', 'i', 't', ' ', 'a', 'p', 'i'] {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    handle_next_app_event(&mut app).await;

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .is_some_and(|text| text.contains("## User Focus\napi"))
    );
}

#[tokio::test]
async fn backspace_on_bare_slash_closes_inline_command_menu() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn escape_closes_open_overlay() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_commands();

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
}

#[tokio::test]
async fn modified_enter_and_ctrl_j_insert_prompt_newline() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("first");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT))
        .await
        .unwrap();
    app.state.insert_str("second");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT))
        .await
        .unwrap();
    app.state.insert_str("third");
    app.handle_key_events(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    app.state.insert_str("fourth");

    assert_eq!(app.state.prompt.text(), "first\nsecond\nthird\nfourth");
}

#[tokio::test]
async fn ctrl_u_clears_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("draft");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.prompt.is_empty());
}

#[tokio::test]
async fn up_keeps_non_empty_multiline_prompt_in_editor() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("history");
    app.state.submit_input();
    app.state.insert_str("draft");

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "draft");
}

#[tokio::test]
async fn up_and_down_move_multiline_prompt_cursor() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("abc");
    app.state.insert_prompt_newline();
    app.state.insert_str("de");

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 2));

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(1, 2));
}

#[tokio::test]
async fn up_and_down_move_within_recalled_multiline_history() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("abc");
    app.state.insert_prompt_newline();
    app.state.insert_str("de");
    app.state.submit_input();

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "abc\nde");
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 0));

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "abc\nde");
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(1, 0));

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 0));
}

#[tokio::test]
async fn modified_arrows_move_prompt_cursor_by_word() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("alpha beta gamma");

    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 11));

    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 6));

    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::ALT))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 11));

    app.handle_key_events(KeyEvent::new(KeyCode::Right, KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.textarea().cursor(), DataCursor(0, 16));
}

#[tokio::test]
async fn page_up_scrolls_chat_with_non_empty_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("draft");
    app.state.update_transcript_scroll_dimensions(20, 5);

    app.handle_key_events(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "draft");
    assert!(!app.state.is_sticky_bottom());
    assert_eq!(app.state.transcript.transcript_scroll_offset(), 5);
}

#[tokio::test]
async fn mouse_wheel_scrolls_chat() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.update_transcript_scroll_dimensions(20, 5);

    app.handle_mouse_event(
        MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        },
        Instant::now(),
    )
    .await;

    // A single notch moves one row; only a fast fling accelerates.
    assert!(!app.state.is_sticky_bottom());
    assert_eq!(app.state.transcript.transcript_scroll_offset(), 14);
}

#[tokio::test]
async fn mouse_wheel_does_not_scroll_behind_overlay() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.update_transcript_scroll_dimensions(20, 5);
    app.open_commands();

    app.handle_mouse_event(
        MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        },
        Instant::now(),
    )
    .await;

    assert!(app.state.is_sticky_bottom());
    assert_eq!(app.state.transcript.transcript_scroll_offset(), 15);
}

#[tokio::test]
async fn paste_inserts_multiline_prompt_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste("first\nsecond".to_string()),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), "first\nsecond");
}

#[tokio::test]
async fn paste_normalizes_carriage_return_newlines() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste("first\rsecond\r\nthird".to_string()),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), "first\nsecond\nthird");
}

#[tokio::test]
async fn ctrl_v_requests_a_native_clipboard_image() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(
        TerminalEvent::Key(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::CONTROL)),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert!(app.pending_clipboard_paste.is_some());
    assert!(app.state.prompt.is_empty());
}

#[tokio::test]
async fn paste_file_url_image_survives_source_deletion() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let url = url::Url::from_file_path(&path).expect("file URL should be built");
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste(url.to_string()),
        Instant::now(),
    ))
    .await
    .unwrap();
    std::fs::remove_file(&path).expect("transient source should be removable");
    let submitted = app
        .state
        .prepare_input_submission()
        .expect("attached image should prepare for submission")
        .into_agent_input();
    let owned = PathBuf::from(
        submitted.images()[0]
            .source()
            .local_source_path()
            .expect("submitted image should have an owned path"),
    );

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
    assert_ne!(owned, path);
    image::open(&owned).expect("submitted image should remain readable");
    std::fs::remove_file(owned).expect("test-owned PNG should be removable");
}

#[tokio::test]
async fn paste_quoted_image_path_attaches_prompt_image() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen shot.png");
    write_test_png(&path);
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste(format!("\"{}\"", path.display())),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
}

#[tokio::test]
async fn paste_non_image_path_remains_prompt_text() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("notes.txt");
    std::fs::write(&path, "not an image").expect("test text file should be written");
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste(path.display().to_string()),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), path.display().to_string());
    assert_eq!(app.state.prompt.image_count(), 0);
}

#[tokio::test]
async fn clipboard_paste_error_is_visible_and_actionable() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.pending_clipboard_paste = Some(7);

    app.handle_clipboard_paste_finished(7, Err("no image on clipboard".to_string()));

    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| { turn.text_content().contains("try Ctrl+Alt+V") })
    );
}

#[tokio::test]
async fn pasted_image_path_invalidates_stale_clipboard_completion() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let path = tempdir.path().join("screen.png");
    write_test_png(&path);
    let url = url::Url::from_file_path(&path).expect("file URL should be built");
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.pending_clipboard_paste = Some(7);

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste(url.to_string()),
        Instant::now(),
    ))
    .await
    .unwrap();
    app.handle_clipboard_paste_finished(7, Err("no image on clipboard".to_string()));

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
}

#[tokio::test]
async fn repeated_space_key_inserts_prompt_spaces() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut repeated_space = KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE);
    repeated_space.kind = KeyEventKind::Repeat;

    app.handle_event(Event::Terminal(
        TerminalEvent::Key(repeated_space),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), " ");
}

#[tokio::test]
async fn image_submit_blocks_no_agent_and_preserves_draft() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_image(test_image_source("abc123"));

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "[Image #1]");
    assert!(app.state.prompt.history().is_empty());
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.text_content()
            .contains("Connect a model before submitting images.")
    }));
}

#[tokio::test]
async fn repeated_ctrl_c_does_not_arm_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut repeated_ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
    repeated_ctrl_c.kind = KeyEventKind::Repeat;

    app.handle_event(Event::Terminal(
        TerminalEvent::Key(repeated_ctrl_c),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert!(!app.state.view.quit_armed);
    assert!(!app.state.view.should_quit);
}

#[tokio::test]
async fn large_paste_displays_placeholder_and_submits_full_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let large = "x".repeat(crate::state::LARGE_PASTE_CHAR_THRESHOLD + 10);
    let placeholder = format!("[Pasted Content {} chars]", large.chars().count());

    app.handle_event(Event::Terminal(
        TerminalEvent::Paste(large.clone()),
        Instant::now(),
    ))
    .await
    .unwrap();

    assert_eq!(app.state.prompt.text(), placeholder);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => assert_eq!(prompt.text(), large),
        event => panic!("expected submit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn ordinary_prompts_do_not_reconfigure_the_session() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let request = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, request.clone());
    let agent = app.controller().host_for_test().session.agent().unwrap();
    for text in ["Investigate the parser", "Now check the edge case"] {
        app.start_agent_input(mimir_agent::RunInput::new(text));
        drain_until_idle(&mut app).await;
        assert!(request.lock().unwrap().take().is_some());
    }
    assert!(
        Arc::ptr_eq(
            &agent,
            &app.controller().host_for_test().session.agent().unwrap()
        ),
        "ordinary input must retain the configured agent and its provider connections"
    );
}

#[tokio::test]
async fn live_steering_submission_leaves_the_ui_responsive_while_host_is_busy() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let controller = app.controller().clone();
    let occupied = controller.acquire_prompt().unwrap();
    let locked = controller.host_for_test();
    tokio::time::timeout(
        Duration::from_millis(100),
        app.submit_prompt(prompt_submission("follow-up")),
    )
    .await
    .expect("submitting must not wait for the host or disk on the UI loop");
    app.state.insert_str("next draft");
    assert_eq!(app.state.prompt.text(), "next draft");
    drop(locked);
    handle_next_session_event(&mut app, "follow-up should be accepted").await;
    drop(occupied);
    drain_until_idle(&mut app).await;
    assert_eq!(app.state.prompt.text(), "next draft");
}

#[tokio::test]
async fn composer_completion_results_are_revision_and_request_scoped() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str(":old");
    let revision = app.state.prompt.revision();
    let candidate = mimir_plugin::CompletionCandidate {
        label: "issue 42".into(),
        description: Some("Fix the parser".into()),
        replacement: "#42".into(),
        range: 0..4,
        cursor: 3,
    };

    app.pending_composer_completion = Some(PendingComposerCompletion {
        request_id: 2,
        revision,
        cancellation: CancellationToken::new(),
    });
    app.handle_composer_completions_finished(
        1,
        &app.session.config.id.clone(),
        revision,
        Some(Ok(vec![candidate.clone()])),
    );
    assert!(
        !app.state.mentions.is_active(),
        "older request must be ignored"
    );

    app.handle_composer_completions_finished(
        2,
        &app.session.config.id.clone(),
        revision,
        Some(Ok(vec![candidate])),
    );
    assert!(app.state.mentions.is_completion());

    app.state
        .apply_prompt_edit(crate::state::TextEdit::plain_char('x'));
    let current = app.state.prompt.revision();
    app.pending_composer_completion = Some(PendingComposerCompletion {
        request_id: 3,
        revision,
        cancellation: CancellationToken::new(),
    });
    app.handle_composer_completions_finished(
        3,
        &app.session.config.id.clone(),
        revision,
        Some(Ok(Vec::new())),
    );
    assert_eq!(app.state.prompt.revision(), current);
    assert!(
        app.state.mentions.is_completion(),
        "stale reply must not replace current UI state"
    );
}

#[tokio::test]
async fn replacing_a_completion_request_cancels_the_obsolete_callback() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let cancellation = CancellationToken::new();
    app.pending_composer_completion = Some(PendingComposerCompletion {
        request_id: 1,
        revision: app.state.prompt.revision(),
        cancellation: cancellation.clone(),
    });

    app.cancel_composer_completion();

    assert!(cancellation.is_cancelled());
    assert!(app.pending_composer_completion.is_none());
}

#[tokio::test]
async fn f2_and_the_footer_notice_open_the_warnings_viewer() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.add_warning("com.example.plugin · settings: bad");

    app.handle_key_events(KeyEvent::new(KeyCode::Function(2), KeyModifiers::NONE))
        .await
        .unwrap();
    let Overlay::Warnings(warnings) = &app.state.view.overlay else {
        panic!("F2 should open the warnings viewer");
    };
    assert_eq!(warnings.warnings, ["com.example.plugin · settings: bad"]);
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(!app.state.view.overlay.is_open());

    let area = ratatui::layout::Rect::new(0, 0, 100, 30);
    crate::ui::render_app_for_test(&mut app, area, &mut ratatui::buffer::Buffer::empty(area));
    let notice = app
        .state
        .view
        .warnings_notice_area
        .expect("the footer draws the notice");
    app.handle_mouse_event(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: notice.x,
            row: notice.y,
            modifiers: KeyModifiers::NONE,
        },
        Instant::now(),
    )
    .await;
    assert!(matches!(app.state.view.overlay, Overlay::Warnings(_)));
}

#[tokio::test]
async fn a_subagents_approval_is_named_and_answered_from_the_terminal_ui() {
    use mimir_tools::ask_user::{
        AskUserOption, AskUserQuestion, AskUserResponse, ToolApprovalDetails,
    };
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    let root = app.session.runtime_state.clone().unwrap();
    let child = mimir_tools::ToolRuntimeState::new().with_child_requests(
        root.user_requests().clone(),
        "agent-7".into(),
        Arc::new(|| 2),
    );
    let option = |label: &str| AskUserOption {
        label: label.into(),
        description: String::new(),
    };
    let wait = child.begin_tool_approval(
        vec![AskUserQuestion {
            id: "approve_tool_execution".into(),
            prompt: "Allow `shell` to run? command: make test — Runs a command".into(),
            allow_multiple: false,
            options: vec![option("Approve"), option("Deny")],
        }],
        ToolApprovalDetails {
            tool: "shell".into(),
            cwd: "/project".into(),
            reason: "Runs a command".into(),
            input_json: None,
        },
    );

    app.refresh_scheduled_state();
    let shown = app
        .state
        .transcript
        .active_user_request()
        .expect("the subagent's approval is shown");
    assert_eq!(shown.child(), Some("Subagent agent-7, attempt 2"));
    assert_eq!(
        shown.current_question_prompt(),
        Some("Allow `shell` to run? command: make test — Runs a command")
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    let AskUserResponse { answers } = tokio::time::timeout(Duration::from_secs(2), wait)
        .await
        .expect("the subagent receives the answer")
        .expect("the approval was answered");
    assert_eq!(answers[0].selected_options, ["Approve"]);
    assert!(app.state.transcript.active_user_request().is_none());
    app.refresh_scheduled_state();
    assert!(
        app.state.transcript.active_user_request().is_none(),
        "an answered request is not shown again"
    );
}

#[tokio::test]
async fn a_subagents_withdrawn_approval_leaves_the_terminal_ui() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_ask_user_agent(&mut app, Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    let root = app.session.runtime_state.clone().unwrap();
    let child = mimir_tools::ToolRuntimeState::new().with_child_requests(
        root.user_requests().clone(),
        "agent-7".into(),
        Arc::new(|| 1),
    );
    let wait = child.begin_tool_approval(
        vec![mimir_tools::ask_user::AskUserQuestion {
            id: "approve_tool_execution".into(),
            prompt: "Allow `shell` to run?".into(),
            allow_multiple: false,
            options: Vec::new(),
        }],
        mimir_tools::ask_user::ToolApprovalDetails {
            tool: "shell".into(),
            cwd: "/project".into(),
            reason: "Runs a command".into(),
            input_json: None,
        },
    );
    app.refresh_scheduled_state();
    assert!(app.state.transcript.active_user_request().is_some());
    drop(wait);
    app.refresh_scheduled_state();
    assert!(
        app.state.transcript.active_user_request().is_none(),
        "a request the subagent no longer waits on is withdrawn"
    );
}
