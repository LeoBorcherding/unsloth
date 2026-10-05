use super::super::*;

use super::support::*;

#[tokio::test]
async fn configuration_during_prompt_admission_does_not_start_a_chat_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let controller = app.controller().clone();
    let admission = controller.acquire_prompt().unwrap();
    controller
        .configure(crate::runtime::config::SessionConfigChange {
            mode: Some(mimir_agent::SessionMode::Build),
            ..Default::default()
        })
        .await
        .unwrap();

    assert!(controller.is_busy());
    assert!(controller.presentation().stream_kind.is_none());
    app.handle_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert!(!app.state.view.is_streaming);
    assert!(app.state.view.stream_started_at.is_none());
    drop(admission);
}

#[tokio::test]
async fn state_refresh_during_a_real_stream_preserves_cancellation_and_start_time() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep timer")).await;
    wait_for_active_session_entry(&mut app).await;
    assert!(app.state.view.is_streaming);

    app.state.view.mark_cancelling_stream();
    let started_at = app.state.view.stream_started_at;

    app.handle_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;

    assert!(app.state.view.is_streaming);
    assert!(app.state.view.is_cancelling_stream());
    assert_eq!(app.state.view.stream_started_at, started_at);
}

#[tokio::test]
async fn only_parent_agent_runs_activate_task_metrics() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.state
        .set_status_items(vec![in_progress_status("Continue implementation")]);

    app.start_agent_input(mimir_agent::RunInput::new("keep working"));
    let metrics = app
        .state
        .active_task_metrics()
        .expect("parent agent run should activate task metrics");
    assert_eq!(metrics.task_index, 1);
    assert_eq!(metrics.step, "Continue implementation");

    app.handle_agent_event(Some(SessionEvent::Usage(UsageEvent::Cumulative {
        request: mimir_types::Usage::default(),
        cumulative: mimir_types::Usage {
            input_tokens: 110,
            output_tokens: 25,
            ..Default::default()
        },
    })));
    let metrics = app
        .state
        .active_task_metrics()
        .expect("usage updates should keep task metrics active");
    assert_eq!(metrics.input_tokens, 110);
    assert_eq!(metrics.output_tokens, 25);

    let finished = mimir_agent::ExecutionController::new(None)
        .finish(mimir_agent::ExecutionTerminalCause::Completed);
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::ExecutionFinished(
        finished,
    ))));
    assert!(app.state.active_task_metrics().is_none());
    assert_eq!(
        app.state.status.items()[0].status,
        mimir_tools::status_update::StatusItemStatus::InProgress
    );
    app.controller().cancel();

    app.state.begin_stream();
    assert!(app.state.active_task_metrics().is_none());
    app.state.begin_tree_navigation();
    assert!(app.state.active_task_metrics().is_none());
}

#[tokio::test]
async fn user_echo_preserves_selected_skill_and_subagent_mentions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let input =
        mimir_agent::RunInput::new("review @code-review with @explore but leave @missing literal")
            .with_skills(vec![mimir_agent::RunSkill::new(
                "@code-review",
                "code-review",
                None,
                Some(7..19),
            )])
            .with_subagent_mentions(vec![mimir_agent::RunSubagentMention::new(
                "@explore",
                "explore",
                "Read-only codebase exploration",
                Some(25..33),
            )]);

    assert!(!app.start_agent_input(input));

    let user_turn = app
        .state
        .transcript
        .turns
        .iter()
        .find(|turn| turn.role == crate::state::TurnRole::User)
        .expect("user echo");
    let [crate::state::TurnPart::Text(content)] = user_turn.parts.as_slice() else {
        panic!("selected mention metadata");
    };
    assert_eq!(
        content.content(),
        "review @code-review with @explore but leave @missing literal"
    );
    assert_eq!(content.selected_mention_ranges(), &[7..19, 25..33]);
}

#[tokio::test]
async fn live_compaction_projection_does_not_clear_the_agent_status_snapshot() {
    let temp = tempfile::tempdir().expect("tempdir should open");
    let session_id = "live-status-projection";
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), session_id),
    );
    attach_noop_agent(&mut app);
    let agent = app
        .controller()
        .host_for_test()
        .session
        .agent()
        .expect("agent should be attached");
    agent.restore_session_messages(&[Message::tool_result_with_details(
        "status-live",
        mimir_tools::tool_names::UPDATE_STATUS,
        mimir_types::ToolResultContent::Text("Status updated".to_string()),
        false,
        json!({
            "tool": mimir_tools::tool_names::UPDATE_STATUS,
            "items": [{"step": "Preserve live status", "active_form": "Preserving live status", "status": "in_progress", "blocked_by": []}],
            "completed": 0,
            "total": 1
        }),
    )]);
    app.memory
        .checkpoint(session_id, &[Message::user("compacted history")], &[])
        .await
        .expect("projection history should checkpoint");
    let projection = app
        .memory
        .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");

    app.handle_agent_event(Some(SessionEvent::Context(
        mimir_agent::events::ContextEvent::Projection {
            projection,
            usage: mimir_agent::context_analyzer::PromptTokenUsage {
                used_prompt_tokens: 44_000,
                confirmed_prompt_tokens: 40_000,
                estimated_tail_tokens: 4_000,
                provider_confirmed: true,
            },
            context_window: 128_000,
        },
    )));

    assert_eq!(agent.status_items()[0].step, "Preserve live status");
    assert_eq!(app.state.status.items()[0].step, "Preserve live status");

    assert_eq!(app.state.stats.context_usage.used_prompt_tokens, 44_000);
}

#[tokio::test]
async fn ctrl_c_while_streaming_queues_cancel() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Cancel) => {}
        event => panic!("expected cancel app event, got {event:?}"),
    }
}

#[tokio::test]
async fn ctrl_c_with_prompt_text_clears_before_cancel_or_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    app.state.insert_str("draft follow-up");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.input_is_empty());
    assert!(!app.state.view.quit_armed);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_while_non_agent_streaming_queues_cancel() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    match app.events.next().await.unwrap() {
        Event::App(AppEvent::Cancel) => {}
        event => panic!("expected cancel app event, got {event:?}"),
    }
}

#[tokio::test]
async fn rapid_double_escape_rewinds_after_cancel_barrier() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session.config.id.clone();

    app.submit_prompt(prompt_submission("cancel me")).await;
    wait_for_active_session_entry(&mut app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(app.state.view.is_cancelling_stream());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(
        app.stream_control,
        StreamControl::RewindPending(_)
    ));
    assert!(app.controller().is_busy());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "cancel me");
    assert!(!app.state.view.is_streaming);
    let target = memory.active_leaf_target(&session_id).await.unwrap();
    assert!(
        memory
            .project_session(&session_id, target)
            .await
            .unwrap()
            .model_messages
            .is_empty()
    );
}

#[tokio::test]
async fn double_escape_rewinds_stream_to_submitted_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session.config.id.clone();

    app.submit_prompt(prompt_submission("rewrite this")).await;
    wait_for_active_session_entry(&mut app).await;
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    });

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rewrite this");
    assert!(!app.state.view.is_streaming);
    assert!(app.state.transcript.turns.is_empty());
    let target = memory.active_leaf_target(&session_id).await.unwrap();
    assert!(
        memory
            .project_session(&session_id, target)
            .await
            .unwrap()
            .model_messages
            .is_empty()
    );
}

#[tokio::test]
async fn double_escape_after_persisted_tool_result_rewinds_the_entire_run() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = &app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session.config.id.clone();

    app.submit_prompt(prompt_submission("rerun the checks"))
        .await;
    wait_for_active_session_entry(&mut app).await;

    let lifecycle_deadline = std::time::Instant::now() + Duration::from_secs(1);
    loop {
        let projection = memory
            .project_session(&session_id, mimir_memory::SessionLeafTarget::Default)
            .await
            .expect("active run projection should load");
        if projection
            .run_lifecycle
            .as_ref()
            .is_some_and(|lifecycle| lifecycle.status == mimir_memory::RunLifecycleStatus::Started)
        {
            break;
        }
        assert!(
            std::time::Instant::now() < lifecycle_deadline,
            "run lifecycle should start before appending tool-loop output"
        );
        tokio::task::yield_now().await;
    }
    let persisted = memory
        .append_entries(
            &session_id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::assistant("running checks")),
                mimir_memory::SessionAppendItem::Message(Message::tool_result(
                    "call-1",
                    "shell",
                    "tests passed",
                    false,
                )),
            ],
        )
        .await
        .expect("active tool-loop output should persist");
    assert_eq!(
        memory.active_leaf_target(&session_id).await.unwrap(),
        mimir_memory::SessionLeafTarget::Entry(persisted.entry_ids[1].clone())
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rerun the checks");
    assert!(app.state.transcript.turns.is_empty());
    let target = memory.active_leaf_target(&session_id).await.unwrap();
    assert!(
        memory
            .project_session(&session_id, target)
            .await
            .unwrap()
            .model_messages
            .is_empty()
    );
}

#[tokio::test]
async fn rewind_requires_a_rapid_uninterrupted_pair_even_when_input_was_queued() {
    for (elapsed_ms, cancellation_finished, intervening_key) in [
        (299, false, false),
        (300, true, false),
        (301, false, false),
        (1_000, true, false),
        (100, false, true),
        (100, true, true),
    ] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        let memory = app.memory.clone();
        attach_pending_agent_with_memory(&mut app, memory.clone());
        let session_id = app.session.config.id.clone();
        app.submit_prompt(prompt_submission("rewrite this")).await;
        wait_for_active_session_entry(&mut app).await;
        app.state.apply_stream_event(&StreamEvent::TextDelta {
            index: 0,
            text: "partial".to_string(),
        });

        // Both events can be processed long after their arrival. The gesture uses arrival time.
        let first = Instant::now().checked_sub(Duration::from_secs(5)).unwrap();
        let escape = KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE);
        app.handle_event(Event::Terminal(ratatui::termina::Event::Key(escape), first))
            .await
            .unwrap();
        if cancellation_finished {
            drain_until_stream_cancelled(&mut app).await;
        }
        if intervening_key {
            app.handle_key_events_at(
                KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
                first + Duration::from_millis(50),
            )
            .await
            .unwrap();
        }
        app.handle_event(Event::Terminal(
            ratatui::termina::Event::Key(escape),
            first + Duration::from_millis(elapsed_ms),
        ))
        .await
        .unwrap();
        drain_until_idle(&mut app).await;

        let rewound = elapsed_ms <= 300 && !intervening_key;
        let target = memory.active_leaf_target(&session_id).await.unwrap();
        let projection = memory.project_session(&session_id, target).await.unwrap();
        assert_eq!(
            projection.model_messages.is_empty(),
            rewound,
            "{elapsed_ms}ms, finished={cancellation_finished}, intervening={intervening_key}"
        );
        assert_eq!(
            app.state.prompt.text(),
            if rewound {
                "rewrite this"
            } else if intervening_key {
                "x"
            } else {
                ""
            }
        );
    }
}

#[tokio::test]
async fn escape_closes_transcript_expansion_without_cancelling_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep control")).await;
    wait_for_active_session_entry(&mut app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.transcript_expansion_is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(!app.state.transcript_expansion_is_open());
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_closes_inline_command_menu_without_cancelling_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep overlay")).await;
    wait_for_active_session_entry(&mut app).await;
    app.open_command_menu();
    assert!(app.state.view.overlay.is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_closes_ctrl_k_dialog_without_cancelling_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep streaming")).await;
    wait_for_active_session_entry(&mut app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Commands(_)));

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn slash_while_streaming_opens_inline_command_menu() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.prompt.text().is_empty());
    assert!(matches!(app.state.view.overlay, Overlay::CommandMenu(_)));
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn cancel_app_event_marks_stream_as_cancelling() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    assert!(app.state.view.is_cancelling_stream());
    assert!(app.state.transcript.turns.is_empty());
}

#[tokio::test]
async fn cancel_drains_owned_stream_and_preserves_partial_output() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("cancel me")).await;
    wait_for_active_session_entry(&mut app).await;
    assert!(app.controller().is_busy());

    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    })));
    app.state.view.set_model_retry(1, 3, Duration::from_secs(1));
    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    drain_until_idle(&mut app).await;
    assert!(!app.controller().is_busy());
    assert!(!app.state.view.is_streaming);
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .expect("partial assistant turn should remain visible")
            .text_content(),
        "partial"
    );
}

#[tokio::test]
async fn cancel_app_event_clears_active_user_request() {
    for parent_stream in [false, true] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        if parent_stream {
            app.state.begin_stream();
        }
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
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
        app.state.insert_str("draft notes");

        assert_eq!(
            app.state.input_surface(),
            crate::state::InputSurface::UserRequest
        );

        app.handle_app_event(AppEvent::Cancel).await.unwrap();

        assert!(app.state.transcript.active_user_request().is_none());
        assert_eq!(
            app.state.input_surface(),
            crate::state::InputSurface::Prompt
        );
        assert!(app.state.prompt.is_empty());
        assert_eq!(app.state.view.is_streaming, parent_stream);
        assert_eq!(app.state.view.is_cancelling_stream(), parent_stream);
    }
}

#[tokio::test]
async fn ctrl_c_after_cancelled_user_request_arms_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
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

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(
        cancelled_output(),
    ))));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.view.quit_armed);
}

#[tokio::test]
async fn escape_leaves_user_request_notes_before_cancelling_question() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("ask a question")).await;
    wait_for_active_session_entry(&mut app).await;
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        invocation_id: "ask-invocation-3".into(),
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
    app.state.insert_str("draft notes");

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    let request = app
        .state
        .transcript
        .active_user_request()
        .expect("question should remain active after leaving notes");
    assert!(!request.notes_visible());
    assert_eq!(request.current_freeform_answer(), "draft notes");
    assert_eq!(app.state.prompt.text(), "draft notes");
    assert!(app.controller().is_busy());
    assert!(!app.state.view.is_cancelling_stream());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert!(app.state.prompt.is_empty());
    assert!(app.state.view.is_cancelling_stream());
}

#[tokio::test]
async fn streaming_tick_requests_redraw_for_working_status() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    app.state.mark_clean();

    app.refresh_scheduled_state();

    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn streamed_shell_bytes_keep_utf8_and_finished_output_is_authoritative() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Run command");
    app.state
        .start_tool(crate::state::ToolStartedUpdate::from_arguments(
            "shell-1",
            "shell",
            &serde_json::json!({"command": "printf"}),
            presentation.clone(),
        ));
    let generation = app.state.progressing_generation();
    let finished = crate::state::finished_tool_for_test(
        "shell-1",
        "shell",
        "final tail\nline two",
        false,
        ToolOutputProfile::default(),
        presentation,
        None,
    );
    for bytes in [vec![0xe2], vec![0x82, 0xac, b' ', b'l', b'i', b'v', b'e']] {
        app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::OutputDelta(
            mimir_tools::ShellOutputDelta {
                tool_call_id: "shell-1".into(),
                stream: mimir_tools::ShellOutputStream::Stdout,
                bytes,
            },
        ))));
    }
    assert!(app.state.progressing_generation() > generation);
    let live = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .find_map(|part| match part {
            TurnPart::Tool(tool) => tool.output(),
            _ => None,
        });
    assert_eq!(live, Some("€ live".into()));

    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(finished))));
    let tool = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .find_map(|part| match part {
            TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .expect("shell tool should remain visible");
    assert_eq!(tool.status, crate::state::ToolStatus::Done);
    assert_eq!(tool.output(), Some("final tail\nline two".into()));
}

#[tokio::test]
async fn deadline_schedule_is_idle_for_static_ui_and_active_for_streaming() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.git_branch_refresh_in_flight = true;
    app.open_agents();
    let mut schedule = frame_schedule::FrameSchedule::default();
    app.schedule_visual_deadline(&mut schedule);
    assert_eq!(schedule.deadline(), None);

    app.state.begin_stream();
    app.schedule_visual_deadline(&mut schedule);
    assert!(schedule.deadline().is_some());
}

#[tokio::test]
async fn long_parent_shell_ticks_keep_transcript_generations_stable() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.git_branch_refresh_in_flight = true;
    app.state.transcript.turns = (0..10_000)
        .map(|index| crate::state::Turn {
            role: if index % 2 == 0 {
                crate::state::TurnRole::User
            } else {
                crate::state::TurnRole::Assistant
            },
            parts: vec![crate::state::TurnPart::Text(format!("turn {index}").into())],
        })
        .collect();
    app.state
        .start_tool(crate::state::ToolStartedUpdate::from_arguments(
            "long-shell",
            "shell",
            &serde_json::json!({"command": "sleep 600"}),
            ToolPresentation::new(ToolDisplayKind::Shell, "Run command"),
        ));
    app.state.begin_stream();
    let transcript_generation = app.state.transcript_generation();
    let progressing_generation = app.state.progressing_generation();
    let mut boundary_delays = Vec::new();

    for tick in 0..10_000_u64 {
        app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(tick));
        app.state.mark_clean();
        app.refresh_scheduled_state();
        assert!(app.state.view.dirty);

        let before = Instant::now();
        let mut schedule = frame_schedule::FrameSchedule::default();
        app.schedule_visual_deadline(&mut schedule);
        let delay = schedule
            .deadline()
            .expect("streaming parent should retain one status deadline")
            .saturating_duration_since(before);
        assert!(delay >= Duration::from_millis(90), "{delay:?}");
        assert!(delay <= Duration::from_millis(110), "{delay:?}");
        if tick == 0 || tick == 9_999 {
            boundary_delays.push(delay);
        }
    }

    assert_eq!(boundary_delays.len(), 2);
    assert_eq!(app.state.transcript_generation(), transcript_generation);
    assert_eq!(app.state.progressing_generation(), progressing_generation);
}

#[tokio::test]
async fn active_thinking_keeps_visual_frame_cadence() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.git_branch_refresh_in_flight = true;
    app.state.apply_stream_event(&StreamEvent::ThinkingDelta {
        index: 0,
        thinking: "working".to_string(),
        kind: mimir_types::ThinkingKind::Hidden,
    });

    let before = Instant::now();
    let mut schedule = frame_schedule::FrameSchedule::default();
    app.schedule_visual_deadline(&mut schedule);
    let delay = schedule
        .deadline()
        .expect("active thinking should retain one visual frame deadline")
        .saturating_duration_since(before);
    assert!(delay >= Duration::from_millis(15), "{delay:?}");
    assert!(delay <= Duration::from_millis(25), "{delay:?}");
}

#[tokio::test]
async fn hidden_continuation_start_echoes_no_empty_user_row() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    // `/goal resume` continues the goal without user text.
    app.handle_session_update(Ok((
        Some("goal-resume".into()),
        crate::runtime::controller::SessionUpdate::Started(Arc::new(
            mimir_agent::RunInput::continue_task(""),
        )),
    )))
    .await;
    assert!(
        !app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.role == crate::state::TurnRole::User),
        "{:?}",
        app.state.transcript.turns
    );

    app.handle_session_update(Ok((
        Some("typed".into()),
        crate::runtime::controller::SessionUpdate::Started(Arc::new(mimir_agent::RunInput::new(
            "next step",
        ))),
    )))
    .await;
    assert_eq!(
        app.state
            .transcript
            .turns
            .iter()
            .filter(|turn| turn.role == crate::state::TurnRole::User)
            .map(crate::state::Turn::text_content)
            .collect::<Vec<_>>(),
        ["next step"]
    );
}
