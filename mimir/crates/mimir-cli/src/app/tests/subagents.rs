use super::super::*;

use super::support::*;

#[tokio::test]
async fn new_session_ignores_old_controller_updates() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    let old_id = app.session.config.id.clone();
    let old_controller = app.controller().clone();
    app.submit_prompt(prompt_submission("old work")).await;
    app.enqueue_realtime_follow_up(prompt_submission("steer this"))
        .await;
    app.start_new_session().await.unwrap();
    assert_ne!(app.session.config.id, old_id);
    assert!(!old_controller.is_busy());
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert!(app.state.prompt.is_empty());
    assert_eq!(app.state.view.status, "New session · connect a model");
}

#[tokio::test]
async fn realtime_follow_up_is_durable_before_the_current_request_releases() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let occupied = app.controller().acquire_prompt().unwrap();
    app.enqueue_realtime_follow_up(prompt_submission("continue"))
        .await;
    let queued = app.controller().follow_ups.front().unwrap();
    assert!(queued.persisted());
    assert_eq!(queued.input().visible_text(), "continue");
    let projection = app.controller().projection().await.unwrap();
    assert!(
        projection
            .prompt_commands
            .iter()
            .any(|command| command.command_id == queued.command_id()
                && command.status == mimir_memory::PromptCommandStatus::Queued)
    );
    drop(occupied);
    drain_until_idle(&mut app).await;
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content() == "continue")
    );
}

#[tokio::test]
async fn explicit_follow_up_runs_before_pending_subagent_completions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let captured = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, captured.clone());
    let occupied = app.controller().acquire_prompt().unwrap();
    app.enqueue_realtime_follow_up(prompt_submission("use the corrected scope"))
        .await;
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "agent-later",
            "Background findings",
        ));
    app.handle_subagent_completed("agent-later");
    drop(occupied);
    drain_until_idle(&mut app).await;
    let request = captured.lock().unwrap().take().unwrap();
    assert!(
        request
            .messages
            .iter()
            .any(|message| message.display_text() == "use the corrected scope")
    );
    assert!(app.subagents.completion_is_pending("agent-later"));
}

#[tokio::test]
async fn automatic_completion_follow_up_keeps_goal_context_and_status() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let captured = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&captured));
    let action = app
        .controller()
        .host_for_test()
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "integrate delegated work".to_string(),
                duration: mimir_types::GoalDuration::from_seconds(1_800),
            },
            Some(mimir_agent::RunInput::new("integrate delegated work")),
            None,
        )
        .expect("goal should prepare");
    let crate::goal::GoalAction::Start(goal) = action else {
        panic!("expected goal start");
    };
    app.controller().host_for_test().session.commit_goal(goal);
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot("agent-ready", "Inspect auth"));
    app.handle_subagent_completed("agent-ready");

    let outcome = app.subagents.outcome("agent-ready").unwrap().unwrap();
    let completion = crate::subagents::runs::completion_context(&outcome, 256).unwrap();
    app.start_agent_input(mimir_agent::RunInput::subagent_completion_follow_up(vec![
        completion,
    ]));
    drain_until_idle(&mut app).await;
    let request = captured
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .expect("completion follow-up should reach the provider");
    for tool in [
        mimir_tools::tool_names::UPDATE_GOAL,
        mimir_tools::tool_names::FINISH_GOAL,
    ] {
        assert!(request.tool_names.iter().any(|name| name == tool), "{tool}");
    }
}

#[tokio::test]
async fn paused_goal_never_auto_starts_a_subagent_completion_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let captured = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&captured));
    let crate::goal::GoalAction::Start(goal) = app
        .controller()
        .host_for_test()
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "integrate safely".to_string(),
                duration: None,
            },
            Some(mimir_agent::RunInput::new("integrate safely")),
            None,
        )
        .unwrap()
    else {
        panic!("goal should start");
    };
    app.controller().host_for_test().session.commit_goal(goal);
    app.controller()
        .host_for_test()
        .session
        .lower_goal(crate::commands::GoalCommand::Pause, None, None)
        .unwrap();
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot("agent-paused", "Inspect auth"));
    app.handle_subagent_completed("agent-paused");

    assert!(!app.controller().is_busy());
    assert!(app.subagents.completion_is_pending("agent-paused"));
    assert!(captured.lock().unwrap().is_none());
}

#[tokio::test]
async fn simultaneous_subagent_completions_leave_overflow_for_the_next_follow_up() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let captured = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&captured));
    let mut active_sibling =
        completed_subagent_snapshot("agent-still-running", "Inspect sibling work");
    active_sibling.status = crate::subagents::runs::SubagentStatus::Running;
    app.subagents.insert_snapshot_for_test(active_sibling);
    for (id, description) in [
        ("agent-one", "Find auth files"),
        ("agent-two", "Trace auth callers"),
        ("agent-three", "Inspect auth tests"),
        ("agent-four", "Map auth state"),
        ("agent-five", "Check auth config"),
        ("agent-six", "Review auth docs"),
    ] {
        app.subagents
            .insert_snapshot_for_test(completed_subagent_snapshot(id, description));
        app.handle_subagent_completed(id);
    }

    let completions: Vec<_> = ["agent-one", "agent-two", "agent-three", "agent-four"]
        .into_iter()
        .map(|id| {
            assert!(app.subagents.claim_completion(id));
            crate::subagents::runs::completion_context(
                &app.subagents.outcome(id).unwrap().unwrap(),
                256,
            )
            .unwrap()
        })
        .collect();
    app.controller().acquire_prompt().unwrap().spawn(
        mimir_agent::RunInput::subagent_completion_follow_up(completions),
        None,
        None,
    );
    drain_until_idle(&mut app).await;
    assert!(app.subagents.completion_is_pending("agent-five"));
    assert!(app.subagents.completion_is_pending("agent-six"));

    let request = captured
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .expect("completion follow-up should reach the provider");
    let display_text = request
        .messages
        .iter()
        .map(Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    let model_text = request
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(display_text.is_empty(), "{display_text:?}");
    assert_eq!(
        model_text.matches("<subagent_completion>").count(),
        crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
    );
    assert!(model_text.contains("agent-one"));
    assert!(model_text.contains("agent-four"));
    assert!(
        !model_text
            .split("<session_workers_snapshot>")
            .next()
            .unwrap()
            .contains("agent-five")
    );
    assert!(model_text.contains("<session_workers_snapshot>"));
    assert!(model_text.contains("agent-still-running"));
    assert!(model_text.contains("continue the current task"));
    assert!(!model_text.contains("[SUBAGENT_COMPLETION]"));
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .all(|turn| turn.role != crate::state::TurnRole::User)
    );

    let mut restored = App::new_with_events(EventHandler::new_for_test());
    restored.state.replace_history(&request.messages);
    assert!(
        restored
            .state
            .transcript
            .turns
            .iter()
            .all(|turn| turn.role != crate::state::TurnRole::User)
    );
}

#[tokio::test]
async fn foreground_agent_inline_progress_matches_actual_widget_visibility() {
    for (widget_mode, terminal_height, overlay_open, detailed) in [
        (crate::config::AgentWidgetMode::Background, 24, false, true),
        (crate::config::AgentWidgetMode::Off, 24, false, true),
        (crate::config::AgentWidgetMode::Background, 11, false, true),
        (crate::config::AgentWidgetMode::Background, 24, true, true),
    ] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.session.config.subagents.widget_mode = widget_mode;
        app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, terminal_height));
        if overlay_open {
            app.open_command_menu();
        }
        app.state
            .start_tool(crate::state::ToolStartedUpdate::from_arguments(
                "parent-agent-call",
                "agent",
                &serde_json::json!({
                    "agent": "explore",
                    "brief": {"objective": "Inspect auth"},
                    "description": "Find auth files"
                }),
                ToolPresentation::new(ToolDisplayKind::Agent),
            ));
        let mut snapshot = completed_subagent_snapshot("foreground-agent", "Find auth files");
        snapshot.status = crate::subagents::runs::SubagentStatus::Running;
        snapshot.background = false;
        snapshot.turns = 4;
        snapshot.tool_uses = 3;
        snapshot.activity = "searching".to_string();
        snapshot.parent_tool_call_id = Some("parent-agent-call".to_string());
        app.subagents.insert_snapshot_for_test(snapshot);

        app.refresh_scheduled_state();

        let tool = app
            .state
            .transcript
            .progressing_parts()
            .iter()
            .find_map(|part| match part {
                crate::state::TurnPart::Tool(tool) => Some(tool),
                _ => None,
            })
            .expect("foreground Agent tool should remain inline");
        let output = tool.output().expect("live Agent progress should render");
        assert!(output.contains("searching…"));
        assert!(!output.contains("left"));
        assert_eq!(
            output.contains("3 tools"),
            detailed,
            "mode={widget_mode:?} height={terminal_height} overlay={overlay_open} output={output:?}"
        );
    }
}

#[tokio::test]
async fn terminal_foreground_refresh_uses_retained_result_instead_of_completed_activity() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.session.config.subagents.widget_mode = crate::config::AgentWidgetMode::Background;
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, 24));
    app.state
        .start_tool(crate::state::ToolStartedUpdate::from_arguments(
            "parent-agent-call",
            "agent",
            &serde_json::json!({
                "agent": "explore",
                "brief": {"objective": "Inspect auth"},
                "description": "Research subscription flow",
                "run_in_background": false
            }),
            ToolPresentation::new(ToolDisplayKind::Agent),
        ));
    let mut snapshot =
        completed_subagent_snapshot("foreground-agent", "Research subscription flow");
    snapshot.background = false;
    snapshot.parent_tool_call_id = Some("parent-agent-call".to_string());
    snapshot.activity = "completed".to_string();
    app.subagents.insert_snapshot_for_test(snapshot);
    let result = "First finding\nSecond finding\nThird finding\nFourth finding";
    app.subagents
        .set_outcome_for_test("foreground-agent", Some(result.to_string()), None);

    app.refresh_scheduled_state();

    let output = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .find_map(|part| match part {
            crate::state::TurnPart::Tool(tool) => tool.output(),
            _ => None,
        });
    assert_eq!(output, Some(result.into()));
}

#[tokio::test]
async fn terminal_background_outcome_updates_the_committed_task_card() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state
        .start_tool(crate::state::ToolStartedUpdate::from_arguments(
            "parent-agent-call",
            "agent",
            &serde_json::json!({
                "agent": "explore",
                "brief": {"objective": "Inspect auth"},
                "description": "Find auth files",
                "run_in_background": true
            }),
            ToolPresentation::new(ToolDisplayKind::Agent),
        ));
    let mut launch = mimir_types::SubagentRunPresentation::new(
        "agent-terminal",
        "explore",
        "Find auth files",
        mimir_types::SubagentRunStatus::Running,
    );
    launch.background = true;
    app.state.finish_tool(&crate::state::finished_tool_for_test(
        "parent-agent-call",
        "agent",
        "Subagent started in background.",
        false,
        ToolOutputProfile::default(),
        ToolPresentation::new(ToolDisplayKind::Agent).with_subagent(launch),
        None,
    ));
    assert!(app.state.commit_assistant());

    let mut snapshot = completed_subagent_snapshot("agent-terminal", "Find auth files");
    snapshot.parent_tool_call_id = Some("parent-agent-call".to_string());
    snapshot.turns = 8;
    snapshot.tool_uses = 5;
    app.subagents.insert_snapshot_for_test(snapshot);
    app.handle_subagent_completed("agent-terminal");

    let tool = app.state.transcript.turns[0]
        .parts
        .iter()
        .find_map(|part| match part {
            crate::state::TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .expect("committed launch row should remain present");
    assert_eq!(tool.status, crate::state::ToolStatus::Done);
    let run = tool
        .presentation
        .subagent
        .as_ref()
        .expect("launch receipt should retain its presentation");
    assert_eq!(run.status, mimir_types::SubagentRunStatus::Completed);
    assert_eq!(run.turns, 8);
    assert_eq!(run.tool_uses, 5);
}

#[tokio::test]
async fn background_completion_never_interrupts_the_active_parent_turn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.start_agent_input(mimir_agent::RunInput::new("keep working"));
    assert!(app.controller().is_busy());

    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot("agent-later", "Read module"));
    app.handle_subagent_completed("agent-later");

    assert!(app.controller().is_busy());
    assert!(app.subagents.completion_is_pending("agent-later"));
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn terminal_result_claim_suppresses_the_redundant_automatic_turn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "agent-consumed",
            "Consumed result",
        ));
    app.handle_subagent_completed("agent-consumed");

    assert!(app.subagents.completion_is_pending("agent-consumed"));
    assert!(app.subagents.claim_completion("agent-consumed"));

    assert!(!app.subagents.completion_is_pending("agent-consumed"));
    assert!(!app.controller().is_busy());
}

#[tokio::test]
async fn failed_session_resume_preserves_the_current_worker_result() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let request_id = 41;
    let target_session_id = "unavailable-session".to_string();
    app.pending_session_resume = Some(PendingSessionResume {
        request_id,
        target_session_id: target_session_id.clone(),
    });
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "agent-during-resume",
            "Inspect resume",
        ));
    app.handle_subagent_completed("agent-during-resume");
    assert!(!app.controller().is_busy());

    app.handle_session_resumed(
        request_id,
        &mimir_types::SessionInfo {
            id: target_session_id,
            path: None,
            cwd: Some(app.session.config.cwd.clone()),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            title: "Unavailable".to_string(),
            message_count: 0,
            model: None,
        },
        Err("session unavailable".to_string()),
    )
    .await
    .unwrap();

    assert!(app.subagents.completion_is_pending("agent-during-resume"));
    assert!(!app.controller().is_busy());
}

fn assert_realtime_follow_up_schedule_owner() {
    let first_id = "prompt-first".to_string();
    let second_id = "prompt-second".to_string();
    let first = mimir_agent::RunInput::new("first steering")
        .realtime_follow_up()
        .with_prompt_command_id(first_id.clone());
    let second = mimir_agent::RunInput::new("second steering")
        .realtime_follow_up()
        .with_prompt_command_id(second_id.clone());
    let queue = crate::session::FollowUpQueue::default();
    queue.push(QueuedFollowUp::new(first_id.clone(), first));
    queue.push(QueuedFollowUp::new(second_id.clone(), second));

    assert!(
        queue.pop_ready().is_none(),
        "the scheduler must not run an unpersisted prompt"
    );
    assert!(queue.mark_persisted(&second_id).is_some());
    assert!(
        queue.pop_ready().is_none(),
        "a persisted later prompt must not overtake the queue head"
    );
    assert!(queue.mark_persisted(&first_id).is_some());
    let first = queue
        .pop_ready()
        .expect("persisted head should schedule first");
    assert_eq!(first.command_id(), first_id);
    assert_eq!(first.input().visible_text(), "first steering");
    let second = queue
        .pop_ready()
        .expect("persisted successor should schedule second");
    assert_eq!(second.command_id(), second_id);
    assert_eq!(second.input().visible_text(), "second steering");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "single chronological integration scenario verifies cancellation, persistence, tree shape, restoration, and rendering"
)]
async fn realtime_follow_up_persists_chronology_after_thin_schedule() {
    assert_realtime_follow_up_schedule_owner();

    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory.clone());

    app.submit_prompt(prompt_submission("long task")).await;
    wait_for_active_session_entry(&mut app).await;
    assert!(app.controller().is_busy());
    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "partial answer".to_string(),
    });
    app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(121));

    let mut observed = app.controller().subscribe();
    app.enqueue_realtime_follow_up(prompt_submission("steer this"))
        .await;

    assert!(app.state.view.is_cancelling_stream());
    assert_eq!(
        app.state
            .transcript
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("steer this".to_string())
    );

    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let (_, update) = observed.recv().await.unwrap();
            if matches!(update, crate::runtime::controller::SessionUpdate::Finished(Ok(outcome)) if outcome.stop_reason == StopReason::Cancelled) { break; }
        }
    }).await.expect("old request should finish as cancelled");
    while !app.state.transcript.optimistic_user_turns().is_empty() {
        handle_next_session_event(&mut app, "follow-up should start").await;
    }
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .all(|turn| !turn.text_content().contains("Error: Cancelled"))
    );
    let steered_turn = app
        .state
        .transcript
        .turns
        .iter()
        .find(|turn| turn.text_content().contains("partial answer"))
        .expect("cancelled steered turn should keep visible partial progress");
    assert!(
        !steered_turn
            .parts
            .iter()
            .any(|part| matches!(part, crate::state::TurnPart::WorkDuration(_)))
    );
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("steer this".to_string())
    );
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);

    let session_id = app.session.config.id.clone();
    let deadline = Instant::now() + Duration::from_secs(1);
    let transcript = loop {
        assert!(
            Instant::now() < deadline,
            "follow-up user message should reach session persistence"
        );
        let transcript = memory
            .load_transcript(&session_id)
            .await
            .expect("persisted transcript should load");
        if transcript
            .entries
            .iter()
            .filter_map(mimir_memory::SessionEntry::message)
            .any(|message| message.display_text() == "steer this")
        {
            break transcript;
        }
        tokio::task::yield_now().await;
    };
    let active_leaf = mimir_memory::SessionLeafTarget::from_entry_id(transcript.default_leaf_id());
    let projection = memory
        .project_session(&session_id, active_leaf.clone())
        .await
        .expect("persisted follow-up should project");
    let tree = memory
        .tree_snapshot(&session_id)
        .await
        .expect("persisted follow-up should produce a tree");

    let follow_up_rows = tree
        .rows
        .iter()
        .filter(|row| {
            matches!(
                &row.content,
                mimir_memory::SessionTreeRowContent::User { text } if text == "steer this"
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(follow_up_rows.len(), 1);
    let follow_up_row = follow_up_rows[0];
    let root_row = tree
        .rows
        .iter()
        .find(|row| {
            matches!(
                &row.content,
                mimir_memory::SessionTreeRowContent::User { text } if text == "long task"
            )
        })
        .expect("prior prompt should remain in the tree");
    assert_eq!(
        tree.rows
            .iter()
            .filter(|row| row.parent_id.is_none())
            .count(),
        1,
        "no synthetic root should appear"
    );
    assert!(
        tree.rows
            .iter()
            .all(|row| row.content.kind() != mimir_memory::SessionTreeRowKind::BranchSummary),
        "live steering should not create a branch summary"
    );
    assert_eq!(root_row.parent_id, None);
    let follow_up_index = tree
        .rows
        .iter()
        .position(|row| row.entry_id == follow_up_row.entry_id)
        .unwrap();
    let parent_index = tree
        .rows
        .iter()
        .position(|row| Some(row.entry_id.as_str()) == follow_up_row.parent_id.as_deref())
        .expect("follow-up should retain its chronological parent");
    assert!(parent_index < follow_up_index);
    assert!(follow_up_row.on_active_path);
    let selected_row = tree
        .rows
        .iter()
        .find(|row| Some(row.entry_id.as_str()) == tree.selected_entry_id.as_deref())
        .expect("selected active row should exist");
    assert!(selected_row.on_active_path);
    let selected_index = tree
        .rows
        .iter()
        .position(|row| row.entry_id == selected_row.entry_id)
        .expect("selected active row should be ordered");
    assert!(follow_up_index <= selected_index);

    let mut restored = App::new_with_events(EventHandler::new_for_test());
    restored.session.config.id.clone_from(&session_id);
    restored.state.replace_history_projection(&projection);
    let visible_turns = restored
        .state
        .transcript
        .turns
        .iter()
        .map(crate::state::Turn::text_content)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(visible_turns.first().map(String::as_str), Some("long task"));
    assert_eq!(visible_turns.last().map(String::as_str), Some("steer this"));
    assert_eq!(
        visible_turns
            .iter()
            .filter(|text| text.as_str() == "steer this")
            .count(),
        1
    );

    let area = ratatui::layout::Rect::new(0, 0, 80, 20);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    ratatui::widgets::Widget::render(&restored, area, &mut buffer);
    let mut rendered = String::new();
    for row in area.top()..area.bottom() {
        for column in area.left()..area.right() {
            rendered.push_str(buffer[(column, row)].symbol());
        }
    }
    assert_eq!(rendered.matches("steer this").count(), 1);
    assert!(rendered.contains("long task"));
    assert!(!rendered.contains("<real_time_follow_up>"));
}

#[tokio::test]
async fn fresh_interactive_input_includes_fresh_active_background_subagents() {
    let request = Arc::new(std::sync::Mutex::new(None));
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_recording_agent(&mut app, Arc::clone(&request));
    let mut active = completed_subagent_snapshot("agent-live", "Inspect the router");
    active.status = crate::subagents::runs::SubagentStatus::Running;
    active.remaining = None;
    app.subagents.insert_snapshot_for_test(active);

    app.start_agent_input(mimir_agent::RunInput::new("also inspect mode continuity"));
    drain_until_idle(&mut app).await;

    let request = request
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .expect("provider request should be captured");
    let model_text = request
        .messages
        .last()
        .expect("request should contain the follow-up")
        .model_text();

    assert!(model_text.contains("<session_workers_snapshot>"));
    assert!(model_text.contains("<agent_id>agent-live</agent_id>"));
    assert!(model_text.contains("send_subagent_message"));
    assert!(!model_text.contains("remaining_ms"));
}

#[tokio::test]
async fn session_picker_does_not_own_accepted_follow_up_execution() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let occupied = app.controller().acquire_prompt().unwrap();
    app.enqueue_realtime_follow_up(prompt_submission("continue"))
        .await;
    app.pending_session_resume = Some(PendingSessionResume {
        request_id: 1,
        target_session_id: "next-session".into(),
    });
    drop(occupied);
    drain_until_idle(&mut app).await;
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content() == "continue")
    );
}

#[tokio::test]
async fn queued_prompt_lifecycle_restores_exact_realtime_run_input() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let session_id = app.session.config.id.clone();
    app.state.plan.start_session(&session_id);
    assert!(app.state.plan.set_document(PlanDocument::new(
        session_id,
        "ship-feature".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nNeed it\n# Delivery Plan\n1. [*] Ship it".to_string(),
    )));
    set_plan_lifecycle(&mut app, mimir_memory::PlanLifecycleStatus::Implementing);

    let artifact =
        mimir_agent::PlanArtifactIdentity::new("ship-feature", "ship-feature", "Ship Feature");
    let reference = mimir_agent::RunReference::new(
        "@src/lib.rs:2-4",
        "src/lib.rs",
        mimir_agent::RunReferenceKind::File,
    )
    .with_line_range(mimir_agent::LineRange::new(2, 4));
    let skill = mimir_agent::RunSkill::new(
        "@deploy",
        "deploy",
        Some(PathBuf::from("/skills/deploy/SKILL.md")),
        None,
    );
    let input = mimir_agent::RunInput::plan_implementation_artifact(
        "tighten scope",
        "# stale markdown should be replaced from active plan",
        mimir_agent::AcceptedPlanContext::CurrentSession,
        artifact,
    )
    .with_reference(reference.clone())
    .with_skill(skill.clone())
    .with_image(mimir_agent::RunImage::new(
        "[Image #1]",
        test_image_source("abc123"),
    ))
    .realtime_follow_up()
    .with_prompt_command_id("prompt-1");

    let transcript = mimir_memory::SessionTranscript {
        header: None,
        entries: vec![
            mimir_memory::SessionEntry::new_message(
                "root".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                Message::user("root"),
            ),
            mimir_memory::SessionEntry::new_prompt_command(
                "prompt-entry".to_string(),
                Some("root".to_string()),
                "2026-06-24T12:00:01.000Z".to_string(),
                input.prompt_command("prompt-1", mimir_memory::PromptCommandStatus::Queued),
            ),
        ],
        path: None,
    };

    let commands = transcript
        .pending_prompt_commands(&mimir_memory::SessionLeafTarget::Entry(
            "prompt-entry".to_string(),
        ))
        .expect("queued follow-up should restore");
    let restored = mimir_agent::RunInput::from_prompt_command(commands[0].clone());
    assert_eq!(restored.visible_text(), "tighten scope");
    assert_eq!(restored.prompt_command_id(), Some("prompt-1"));
    assert_eq!(
        restored.prompt_intent(),
        mimir_agent::PromptIntent::RealtimeFollowUp
    );
    assert_eq!(restored.references(), &[reference]);
    assert_eq!(restored.skills(), &[skill]);

    assert_eq!(restored.images().len(), 1);
    assert_eq!(restored.images()[0].placeholder(), "[Image #1]");
    assert_eq!(restored.images()[0].source(), &test_image_source("abc123"));
    assert!(matches!(
        restored.task_intent(),
        mimir_agent::TaskIntent::PlanImplement { .. }
    ));
}

#[tokio::test]
async fn cancelling_pending_follow_up_persists_cancelled_lifecycle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let occupied = app.controller().acquire_prompt().unwrap();
    app.enqueue_realtime_follow_up(prompt_submission("ignore this"))
        .await;
    let id = app
        .controller()
        .follow_ups
        .front()
        .unwrap()
        .command_id()
        .to_string();
    app.cancel_pending_follow_ups().await;
    let projection = app.controller().projection().await.unwrap();
    assert!(
        projection
            .prompt_commands
            .iter()
            .any(|command| command.command_id == id
                && command.status == mimir_memory::PromptCommandStatus::Cancelled)
    );
    assert!(app.state.transcript.optimistic_user_turns().is_empty());
    drop(occupied);
    assert!(!app.controller().is_busy());
}

#[tokio::test]
async fn cancelling_unpersisted_follow_up_cancels_after_late_persistence() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let queue = app.controller().follow_ups.clone();
    let input = mimir_agent::RunInput::new("ignore this").with_prompt_command_id("late");
    queue.push(QueuedFollowUp::new("late".into(), input));
    app.cancel_pending_follow_ups().await;
    assert_eq!(queue.pending_count(), 0);
    assert_eq!(queue.late_cancelled_count(), 1);
    let Some(crate::session::QueuedFollowUpPersistence::CancelAfterPersist) =
        queue.mark_persisted("late")
    else {
        panic!("late persistence must retain cancellation");
    };
    assert_eq!(queue.late_cancelled_count(), 1);
    app.controller().flush_cancelled_requests().await.unwrap();
    assert_eq!(queue.late_cancelled_count(), 0);
    let projection = app.controller().projection().await.unwrap();
    assert!(
        projection
            .prompt_commands
            .iter()
            .any(|command| command.command_id == "late"
                && command.status == mimir_memory::PromptCommandStatus::Cancelled)
    );
}

#[tokio::test]
async fn projection_refresh_does_not_replace_the_live_input_queue() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let occupied = app.controller().acquire_prompt().unwrap();
    app.enqueue_realtime_follow_up(prompt_submission("continue"))
        .await;
    let projection = app.controller().projection().await.unwrap();
    app.apply_session_projection(&projection);
    assert_eq!(app.controller().follow_ups.pending_count(), 1);
    app.cancel_pending_follow_ups().await;
    drop(occupied);
}

fn assert_cancelled_transcript_owner(
    transcript: &mimir_memory::SessionTranscript,
) -> Vec<mimir_memory::SessionPromptCommand> {
    let durable_messages = transcript
        .entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::message)
        .map(Message::display_text)
        .collect::<Vec<_>>();
    assert_eq!(
        durable_messages,
        ["active root", "partial answer before cancel"],
        "cold history owner must preserve pre-cancel chronology"
    );
    let commands = transcript
        .pending_prompt_commands(&mimir_memory::SessionLeafTarget::Default)
        .expect("queued follow-up should restore");
    assert_eq!(commands.len(), 1);
    let durable_input = mimir_agent::RunInput::from_prompt_command(commands[0].clone());
    assert_eq!(durable_input.visible_text(), "resume follow-up");
    assert_eq!(
        durable_input.prompt_intent(),
        mimir_agent::PromptIntent::RealtimeFollowUp
    );
    commands
}

#[tokio::test]
async fn cold_projection_preserves_history_without_restarting_queued_work() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let id = app.session.config.id.clone();
    app.memory
        .append_entries(
            &id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user("active root")),
                mimir_memory::SessionAppendItem::Message(Message::assistant(
                    "partial answer before cancel",
                )),
                mimir_memory::SessionAppendItem::PromptCommand(
                    mimir_agent::RunInput::new("resume follow-up")
                        .realtime_follow_up()
                        .prompt_command("follow-up", mimir_memory::PromptCommandStatus::Queued),
                ),
            ],
        )
        .await
        .unwrap();
    let transcript = app.memory.load_transcript(&id).await.unwrap();
    let commands = assert_cancelled_transcript_owner(&transcript);
    let projection = app
        .memory
        .project_session(&id, mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    app.apply_session_projection(&projection);
    assert!(!app.controller().is_busy());
    assert!(!app.controller().has_queued_inputs());
    assert_eq!(commands[0].text, "resume follow-up");
    assert_eq!(
        app.state.transcript.turns.first().unwrap().text_content(),
        "active root"
    );
}

#[tokio::test]
async fn active_agents_widget_ticks_while_parent_is_idle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, 24));
    let mut snapshot = completed_subagent_snapshot("background-agent", "Animate widget");
    snapshot.status = crate::subagents::runs::SubagentStatus::Running;
    app.subagents.insert_snapshot_for_test(snapshot);
    app.state.mark_clean();

    app.refresh_scheduled_state();

    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn foreground_inline_agent_ticks_while_parent_is_idle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.git_branch_refresh_in_flight = true;
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, 24));
    let mut snapshot = completed_subagent_snapshot("foreground-agent", "Animate inline row");
    snapshot.status = crate::subagents::runs::SubagentStatus::Running;
    snapshot.background = false;
    app.subagents.insert_snapshot_for_test(snapshot);

    app.refresh_scheduled_state();
    assert!(!app.subagent_animation_active);
    let before = Instant::now();
    let mut schedule = frame_schedule::FrameSchedule::default();
    app.schedule_visual_deadline(&mut schedule);
    let delay = schedule
        .deadline()
        .expect("hidden active run should be polled")
        .saturating_duration_since(before);
    assert!(delay >= Duration::from_millis(900), "{delay:?}");
    assert!(delay <= Duration::from_millis(1_100), "{delay:?}");

    app.state.view.inline_subagent_animation_visible = true;
    app.state.mark_clean();
    app.refresh_scheduled_state();
    assert!(app.state.view.dirty);
    let before = Instant::now();
    let mut schedule = frame_schedule::FrameSchedule::default();
    app.schedule_visual_deadline(&mut schedule);
    let delay = schedule
        .deadline()
        .expect("visible inline animation should request a frame")
        .saturating_duration_since(before);
    assert!(delay <= Duration::from_millis(25), "{delay:?}");
}

#[tokio::test]
async fn terminal_foreground_snapshot_updates_inline_launch_when_widget_is_off() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.session.config.subagents.widget_mode = crate::config::AgentWidgetMode::Off;
    app.state
        .start_tool(crate::state::ToolStartedUpdate::from_arguments(
            "parent-agent-call",
            "agent",
            &serde_json::json!({
                "agent": "explore",
                "brief": {"objective": "Inspect auth"},
                "description": "Find auth files",
                "run_in_background": false
            }),
            ToolPresentation::new(ToolDisplayKind::Agent),
        ));
    let mut snapshot = completed_subagent_snapshot("foreground-agent", "Find auth files");
    snapshot.background = false;
    snapshot.parent_tool_call_id = Some("parent-agent-call".to_string());
    app.subagents.insert_snapshot_for_test(snapshot);

    app.refresh_scheduled_state();

    let tool = app
        .state
        .transcript
        .progressing_parts()
        .iter()
        .find_map(|part| match part {
            crate::state::TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .expect("foreground launch should remain live");
    let run = tool
        .presentation
        .subagent
        .as_ref()
        .expect("terminal snapshot should be projected");
    assert_eq!(run.status, mimir_types::SubagentRunStatus::Completed);
}

#[tokio::test]
async fn terminal_background_widget_does_not_animate_or_retain_results() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.view.root_area = Some(ratatui::layout::Rect::new(0, 0, 100, 24));
    app.session.config.subagents.widget_mode = crate::config::AgentWidgetMode::Background;
    app.git_branch_refresh_in_flight = true;
    app.subagents
        .insert_snapshot_for_test(completed_subagent_snapshot(
            "background-agent",
            "Show completion",
        ));
    app.refresh_scheduled_state();
    assert!(!app.subagent_animation_active);
    assert!(crate::ui::subagents::rendered_text_for_test(&app, 100, 24).is_empty());
}

#[tokio::test]
async fn failed_background_session_resume_keeps_current_session_and_prompt() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig {
        id: "current-session".to_string(),
        agent_dir: tempdir.path().join("agent"),
        dir: tempdir.path().to_path_buf(),
        cwd: PathBuf::from("/workspace/app"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: mimir_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    assert!(app.state.plan.set_document(PlanDocument::new(
        "current-session".to_string(),
        "current-plan".to_string(),
        "plan.md".into(),
        None,
        "# Requirements\nKeep current plan".to_string(),
    )));
    std::fs::write(
        tempdir.path().join("broken-session.jsonl"),
        format!(
            "{}\n",
            json!({
                "type": "session",
                "version": 8,
                "id": "other-session",
                "timestamp": "2026-06-08T10:00:00Z",
                "cwd": "/workspace/app"
            })
        ),
    )
    .expect("broken session file should be written");

    app.resume_session(mimir_types::SessionInfo {
        id: "broken-session".to_string(),
        path: Some(tempdir.path().join("broken-session.jsonl")),
        cwd: Some(PathBuf::from("/workspace/app")),
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        title: "Missing".to_string(),
        message_count: 0,
        model: None,
    });
    assert_eq!(app.session.config.id, "current-session");
    assert_eq!(app.state.plan.session_id(), Some("current-session"));

    app.state.insert_str("keep this draft");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "keep this draft");
    assert_eq!(app.state.view.status, "Resuming session...");

    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("resume event should arrive")
        .expect("event channel should stay open");
    app.handle_event(event).await.unwrap();

    assert_eq!(app.session.config.id, "current-session");
    assert_eq!(app.state.plan.session_id(), Some("current-session"));
    assert!(app.state.plan.document().is_some());
    assert_eq!(app.state.prompt.text(), "keep this draft");
    assert_eq!(app.state.view.status, "Session resume failed");
}

#[tokio::test]
async fn subagent_wait_counts_only_active_background_workers() {
    use crate::state::{SubagentNotice, TurnPart};
    use crate::subagents::runs::SubagentStatus;
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let _admission = app.controller().acquire_prompt().unwrap();
    app.subagent_wait_eligible = true;
    for (id, status, background) in [
        ("finished", SubagentStatus::Completed, true),
        ("interrupted", SubagentStatus::Interrupted, false),
        ("foreground", SubagentStatus::Running, false),
        ("queued", SubagentStatus::Queued, true),
        ("running", SubagentStatus::Running, true),
    ] {
        let mut snapshot = completed_subagent_snapshot(id, "Inspect");
        snapshot.status = status;
        snapshot.background = background;
        app.subagents.insert_snapshot_for_test(snapshot);
    }
    app.refresh_subagent_waiting();
    assert!(matches!(
        app.state.transcript.progressing_parts(),
        [TurnPart::SubagentNotice(SubagentNotice::Waiting(2))]
    ));
    for id in ["queued", "running"] {
        app.subagents
            .insert_snapshot_for_test(completed_subagent_snapshot(id, "Inspect"));
    }
    app.refresh_subagent_waiting();
    assert!(!app.state.transcript.has_progressing_parts());
}

#[tokio::test]
async fn subagent_idle_wait_requires_eligible_parent_and_resumes_without_scrolling() {
    use crate::state::{SubagentNotice, TurnPart};
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let _admission = app.controller().acquire_prompt().unwrap();
    app.session.config.subagents.widget_mode = crate::config::AgentWidgetMode::Off;
    let mut snapshot = completed_subagent_snapshot("waiting-child", "Inspect");
    snapshot.status = crate::subagents::runs::SubagentStatus::Running;
    app.subagents.insert_snapshot_for_test(snapshot.clone());
    app.refresh_subagent_waiting();
    assert!(!app.state.transcript.has_progressing_parts());
    app.subagent_wait_eligible = true;
    app.refresh_subagent_waiting();
    app.refresh_subagent_waiting();
    assert!(matches!(
        app.state.transcript.progressing_parts(),
        [TurnPart::SubagentNotice(SubagentNotice::Waiting(1))]
    ));
    app.state
        .transcript
        .transcript_scroll
        .update_dimensions(300, 20);
    app.state.transcript.transcript_scroll.scroll_up(60);
    let offset = app.state.transcript.transcript_scroll.offset();
    snapshot.status = crate::subagents::runs::SubagentStatus::Completed;
    app.subagents.insert_snapshot_for_test(snapshot);
    app.handle_subagent_completed("waiting-child");
    let completion = crate::subagents::runs::completion_context(
        &app.subagents.outcome("waiting-child").unwrap().unwrap(),
        256,
    )
    .unwrap();
    app.handle_session_update(Ok((
        Some("integration".into()),
        crate::runtime::controller::SessionUpdate::Started(Arc::new(
            mimir_agent::RunInput::subagent_completion_follow_up(vec![completion]),
        )),
    )))
    .await;
    let parts = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .chain(app.state.transcript.progressing_parts())
        .collect::<Vec<_>>();
    assert_eq!(
        parts
            .iter()
            .filter(|part| matches!(part, TurnPart::SubagentNotice(SubagentNotice::Resuming(_))))
            .count(),
        1
    );
    assert!(
        !parts
            .iter()
            .any(|part| matches!(part, TurnPart::SubagentNotice(SubagentNotice::Waiting(_))))
    );
    assert_eq!(app.state.transcript.transcript_scroll.offset(), offset);
}

#[tokio::test]
async fn subagent_wait_clears_for_plan_review_and_paused_goal() {
    for plan_review in [true, false] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        attach_noop_agent(&mut app);
        let admission = app.controller().acquire_prompt().unwrap();
        let mut child = completed_subagent_snapshot("child", "Inspect");
        child.status = crate::subagents::runs::SubagentStatus::Running;
        app.subagents.insert_snapshot_for_test(child);
        app.subagent_wait_eligible = true;
        app.refresh_subagent_waiting();
        assert!(app.state.transcript.has_progressing_parts());
        if plan_review {
            open_plan_review(&mut app);
        } else {
            app.controller()
                .host_for_test()
                .session
                .restore_goal_projection(Some(mimir_types::GoalRecord {
                    id: mimir_types::GoalId::new("paused-goal"),
                    revision: 1,
                    objective: "Inspect".into(),
                    phase: mimir_types::GoalPhase::Paused,
                    cause: mimir_types::GoalCause::UserPaused,
                    reason: None,
                    check_feedback: None,
                    work_rounds_started: 1,
                    proposal: None,
                    completion: None,
                    requested_duration: None,
                }));
        }
        let goal = app.controller().host_for_test().session.goal_context();
        app.session.goal = goal;
        app.refresh_subagent_waiting();
        assert!(!app.state.transcript.has_progressing_parts());
        drop(admission);
        assert!(!app.controller().is_busy());
    }
}

#[tokio::test]
async fn a_new_attachment_receives_pending_child_completion_from_the_session() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.updates = app.controller().subscribe();
    app.subagents
        .complete_snapshot_for_test(completed_subagent_snapshot(
            "late-child",
            "Attached child findings",
        ));
    handle_next_session_event(&mut app, "session must publish child completion").await;
    assert!(app.subagents.completion_is_pending("late-child"));
    assert!(app.state.transcript.turns.iter().flat_map(|turn| &turn.parts).chain(app.state.transcript.progressing_parts()).any(|part| matches!(part,
        crate::state::TurnPart::SubagentNotice(crate::state::SubagentNotice::Completion { completion, delivered: false, .. })
            if completion.run.agent_id == "late-child")));
}
