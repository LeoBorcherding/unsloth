use super::super::*;

use super::support::*;

#[tokio::test]
async fn only_parent_agent_runs_activate_task_metrics() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, mimir_memory::JsonlSessionStore::temporary());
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
    app.host.session.hard_cancel();

    app.state.begin_stream();
    assert!(app.state.active_task_metrics().is_none());
    app.state.begin_tree_navigation();
    assert!(app.state.active_task_metrics().is_none());
}

#[test]
fn user_echo_preserves_selected_skill_and_subagent_mentions() {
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
    let agent = app.host.session.agent().expect("agent should be attached");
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
    app.host
        .memory
        .checkpoint(session_id, &[Message::user("compacted history")], &[])
        .await
        .expect("projection history should checkpoint");
    let projection = app
        .host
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
    assert!(!app.quit_armed);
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
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.host.session_config.id.clone();

    app.submit_prompt(prompt_submission("cancel me")).await;
    wait_for_active_session_entry(&app).await;

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.view.status, "Cancelling");

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.view.status, "Rewinding stream");
    assert!(app.host.session.is_streaming());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );

    drain_until_tree_navigation_starts(&mut app).await;
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "cancel me");
    assert_eq!(app.state.view.status, "Stream rewound");
    assert!(!app.state.view.is_streaming);
    assert_eq!(
        memory.active_leaf_target(&session_id).await.unwrap(),
        mimir_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn double_escape_rewinds_stream_to_submitted_prompt() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.host.session_config.id.clone();

    app.submit_prompt(prompt_submission("rewrite this")).await;
    wait_for_active_session_entry(&app).await;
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

    drain_until_tree_navigation_starts(&mut app).await;
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rewrite this");
    assert_eq!(app.state.view.status, "Stream rewound");
    assert!(!app.state.view.is_streaming);
    assert!(app.state.transcript.turns.is_empty());
    assert_eq!(
        memory.active_leaf_target(&session_id).await.unwrap(),
        mimir_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn double_escape_after_persisted_tool_result_rewinds_the_entire_run() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.host.memory.as_ref().clone();
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.host.session_config.id.clone();

    app.submit_prompt(prompt_submission("rerun the checks"))
        .await;
    wait_for_active_session_entry(&app).await;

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
    drain_until_tree_navigation_starts(&mut app).await;
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rerun the checks");
    assert!(app.state.transcript.turns.is_empty());
    assert_eq!(
        memory.active_leaf_target(&session_id).await.unwrap(),
        mimir_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn escape_after_cancel_completes_still_rewinds_stream() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory.clone());
    let session_id = app.host.session_config.id.clone();

    app.submit_prompt(prompt_submission("rewrite this")).await;
    wait_for_active_session_entry(&app).await;
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    });

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    drain_until_stream_cancelled(&mut app).await;
    assert_eq!(app.state.view.status, "Operation aborted");
    assert!(!app.host.session.is_streaming());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(
        app.host.session.active_stream_kind(),
        Some(ActiveStreamKind::TreeNavigation)
    );
    drain_until_idle(&mut app).await;

    assert_eq!(app.state.prompt.text(), "rewrite this");
    assert_eq!(
        memory.active_leaf_target(&session_id).await.unwrap(),
        mimir_memory::SessionLeafTarget::Root
    );
}

#[tokio::test]
async fn escape_closes_transcript_expansion_without_cancelling_stream() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep control")).await;
    wait_for_active_session_entry(&app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.transcript_expansion_is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(!app.state.transcript_expansion_is_open());
    assert!(app.host.session.is_streaming());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_during_overlay_routes_to_stream_control() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep overlay")).await;
    wait_for_active_session_entry(&app).await;
    app.open_command_menu();
    assert!(app.state.view.overlay.is_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.view.overlay.is_open());
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn escape_closes_ctrl_k_dialog_without_cancelling_stream() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("keep streaming")).await;
    wait_for_active_session_entry(&app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Commands(_)));

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.host.session.is_streaming());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
    assert!(
        tokio::time::timeout(Duration::from_millis(10), app.events.next())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn slash_while_streaming_inserts_literal_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();

    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "/");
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

    assert!(app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(app.state.transcript.turns.is_empty());
}

#[tokio::test]
async fn first_cancel_hard_aborts_active_agent_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    app.submit_prompt(prompt_submission("cancel me")).await;
    assert!(app.host.session.is_streaming());

    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "partial".to_string(),
    })));
    app.state.view.set_model_retry(1, 3, Duration::from_secs(1));
    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    assert!(!app.host.session.is_streaming());
    assert!(!app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Operation aborted");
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
async fn cancel_flushes_pending_settings_rebuild_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    let request_id = app.next_background_request_id();
    app.pending_agent_rebuild = Some(AgentRebuildState::Scheduled(request_id));

    app.handle_app_event(AppEvent::Cancel).await.unwrap();

    assert!(app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "Cancelling");
    assert!(app.pending_agent_rebuild.is_none());
}

#[tokio::test]
async fn cancel_app_event_clears_active_user_request() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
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
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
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
    assert_eq!(app.state.view.status, "Cancelling");
}

#[tokio::test]
async fn ctrl_c_after_cancelled_user_request_arms_quit() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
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
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
    })));

    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    app.handle_agent_event(Some(SessionEvent::Run(RunEvent::Complete(
        cancelled_output(),
    ))));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.quit_armed);
    assert_eq!(app.state.view.status, QUIT_CONFIRM_STATUS);
}

#[tokio::test]
async fn escape_leaves_user_request_notes_before_cancelling_question() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_pending_agent_with_memory(&mut app, memory);

    app.submit_prompt(prompt_submission("ask a question")).await;
    wait_for_active_session_entry(&app).await;
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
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
        presentation: ToolPresentation::new(ToolDisplayKind::UserRequest),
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
    assert!(app.host.session.is_streaming());
    assert!(!app.state.view.is_cancelling_stream());

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.transcript.active_user_request().is_none());
    assert!(app.state.prompt.is_empty());
    assert!(app.state.view.is_cancelling_stream());
}

#[test]
fn streaming_tick_requests_redraw_for_working_status() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.begin_stream();
    app.state.mark_clean();

    app.refresh_scheduled_state();

    assert!(app.state.view.dirty);
}

#[test]
fn stream_coalescing_accepts_only_safe_consecutive_deltas() {
    let safe = [
        SessionEvent::Stream(StreamEvent::TextDelta {
            index: 0,
            text: "a".to_string(),
        }),
        SessionEvent::Stream(StreamEvent::ThinkingDelta {
            index: 1,
            thinking: "b".to_string(),
            kind: mimir_types::ThinkingKind::Hidden,
        }),
        SessionEvent::Tool(ToolEvent::Progress {
            id: "tool-1".to_string(),
            text: "working".to_string(),
        }),
        SessionEvent::Tool(ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
            tool_call_id: "tool-1".to_string(),
            stream: mimir_tools::ShellOutputStream::Stdout,
            bytes: b"output".to_vec(),
        })),
    ];
    assert!(safe.iter().all(is_coalescible_stream_event));

    let boundaries = [
        SessionEvent::Stream(StreamEvent::InputJsonDelta {
            index: 2,
            partial_json: "{}".to_string(),
        }),
        SessionEvent::Stream(StreamEvent::ContentBlockStop { index: 2 }),
        SessionEvent::Run(RunEvent::Status("boundary".to_string())),
    ];
    assert!(
        boundaries
            .iter()
            .all(|event| !is_coalescible_stream_event(event))
    );
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the fixture constructs the optional event shape consumed directly by the stream coalescer"
)]
fn shell_delta(
    id: &str,
    stream: mimir_tools::ShellOutputStream,
    bytes: impl Into<Vec<u8>>,
) -> Option<Box<SessionEvent>> {
    Some(Box::new(SessionEvent::Tool(ToolEvent::OutputDelta(
        mimir_tools::ShellOutputDelta {
            tool_call_id: id.to_string(),
            stream,
            bytes: bytes.into(),
        },
    ))))
}

fn delta_bytes(event: Option<&SessionEvent>) -> Option<&[u8]> {
    match event {
        Some(SessionEvent::Tool(ToolEvent::OutputDelta(delta))) => Some(&delta.bytes),
        _ => None,
    }
}

#[test]
fn adjacent_shell_deltas_coalesce_raw_bytes_before_utf8_decode() {
    let events = coalesce_shell_output_deltas(vec![
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            vec![b'a', 0xe2],
        ),
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            vec![0x82],
        ),
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            vec![0xac, b'b'],
        ),
    ]);

    assert_eq!(events.len(), 1);
    let bytes = delta_bytes(events[0].as_deref()).expect("merged output delta should remain typed");
    assert_eq!(bytes, "a€b".as_bytes());
    assert_eq!(String::from_utf8_lossy(bytes), "a€b");
}

#[test]
fn shell_delta_coalescing_respects_ids_streams_and_all_event_barriers() {
    let final_tool = crate::state::finished_tool_for_test(
        "shell-1",
        "shell",
        "authoritative",
        false,
        ToolOutputProfile::default(),
        ToolPresentation::new(ToolDisplayKind::Shell),
        None,
    );
    let events = coalesce_shell_output_deltas(vec![
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            b"a".to_vec(),
        ),
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            b"b".to_vec(),
        ),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stdout,
            b"c".to_vec(),
        ),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"d".to_vec(),
        ),
        Some(Box::new(SessionEvent::Tool(ToolEvent::Progress {
            id: "shell-2".to_string(),
            text: "progress".to_string(),
        }))),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"e".to_vec(),
        ),
        Some(Box::new(SessionEvent::Stream(StreamEvent::TextDelta {
            index: 1,
            text: "text barrier".to_string(),
        }))),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"f".to_vec(),
        ),
        Some(Box::new(SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-1".to_string(),
            plan: submitted_plan("plan barrier"),
        }))),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"g".to_vec(),
        ),
        Some(Box::new(SessionEvent::Tool(ToolEvent::CompletionStatus {
            id: "shell-2".to_string(),
            is_error: false,
        }))),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"h".to_vec(),
        ),
        Some(Box::new(SessionEvent::Tool(ToolEvent::Finished(
            final_tool,
        )))),
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"i".to_vec(),
        ),
        None,
        shell_delta(
            "shell-2",
            mimir_tools::ShellOutputStream::Stderr,
            b"j".to_vec(),
        ),
    ]);

    assert_eq!(events.len(), 15);
    assert_eq!(delta_bytes(events[0].as_deref()), Some(b"ab".as_slice()));
    assert_eq!(delta_bytes(events[1].as_deref()), Some(b"c".as_slice()));
    assert_eq!(delta_bytes(events[2].as_deref()), Some(b"d".as_slice()));
    assert!(events[13].is_none());
}

#[test]
fn merged_shell_delta_invalidates_once_and_finished_output_is_authoritative() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let presentation = ToolPresentation::new(ToolDisplayKind::Shell);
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
    let events = coalesce_shell_output_deltas(vec![
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            vec![0xe2],
        ),
        shell_delta(
            "shell-1",
            mimir_tools::ShellOutputStream::Stdout,
            vec![0x82, 0xac, b' ', b'l', b'i', b'v', b'e'],
        ),
        Some(Box::new(SessionEvent::Tool(ToolEvent::Finished(finished)))),
    ]);

    assert_eq!(
        events.len(),
        2,
        "Finished must remain behind one merged delta"
    );
    app.handle_agent_event(events[0].clone().map(|event| *event));
    assert_eq!(app.state.progressing_generation(), generation + 1);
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

    app.handle_agent_event(events[1].clone().map(|event| *event));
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

#[test]
fn deadline_schedule_is_idle_for_static_ui_and_active_for_streaming() {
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

#[test]
fn long_parent_shell_ticks_keep_transcript_generations_stable() {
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
            ToolPresentation::new(ToolDisplayKind::Shell),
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

#[test]
fn active_thinking_keeps_visual_frame_cadence() {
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
