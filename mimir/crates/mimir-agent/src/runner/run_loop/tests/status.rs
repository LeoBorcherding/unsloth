#[test]
fn status_reminder_cadence_is_one_shot_until_a_successful_update() {
    let mut cadence = StatusReminderCadence::default();

    cadence.record_tool_batch(false, true);
    assert!(!cadence.should_attach(StatusSnapshotKind::Absent));
    cadence.record_tool_batch(false, true);
    assert!(cadence.should_attach(StatusSnapshotKind::Absent));

    cadence.reminded = true;
    cadence.record_tool_batch(false, true);
    assert!(!cadence.should_attach(StatusSnapshotKind::Absent));

    cadence.record_tool_batch(true, false);
    assert!(!cadence.reminded);
    assert!(!cadence.should_attach(StatusSnapshotKind::Absent));
}

#[test]
fn status_reminder_uses_the_longer_active_snapshot_cadence() {
    let mut cadence = StatusReminderCadence::default();

    for _ in 0..3 {
        cadence.record_tool_batch(false, true);
    }
    assert!(!cadence.should_attach(StatusSnapshotKind::Active));
    cadence.record_tool_batch(false, true);
    assert!(cadence.should_attach(StatusSnapshotKind::Active));
    assert!(!cadence.should_attach(StatusSnapshotKind::Terminal));
}

#[test]
fn status_reminder_excludes_control_only_tools_from_substantive_work() {
    for name in [
        mimir_tools::tool_names::UPDATE_STATUS,
        mimir_tools::tool_names::ASK_USER,
    ] {
        assert!(!is_substantive_tool_name(name), "{name}");
    }
    assert!(is_substantive_tool_name(mimir_tools::tool_names::SHELL));
}

#[test]
fn terminal_status_boundary_preserves_snapshot_until_run() {
    use mimir_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};

    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let terminal = StatusSnapshot {
        analysis: None,
        items: vec![StatusItem {
            step: "Done".to_string(),
            active_form: "Finishing work".to_string(),
            status: StatusItemStatus::Completed,
            blocked_by: vec![],
        }],
        next_step: None,
    };

    agent
        .runtime.tools
        .tool_runtime
        .set_status_update(terminal.clone());
    assert!(!status_boundary_for_run(
        &agent,
        &RunInput::new(""),
        SessionMode::Build,
    ));
    assert!(!status_boundary_for_run(
        &agent,
        &RunInput::new("Draft a plan").with_task_intent(TaskIntent::PlanDraft),
        SessionMode::Plan,
    ));
    assert!(status_boundary_for_run(
        &agent,
        &RunInput::new("Start the next task"),
        SessionMode::Build,
    ));
    assert_eq!(
        agent.runtime.tools.tool_runtime.get_status_update(),
        Some(terminal)
    );
}

#[tokio::test]
async fn non_empty_build_run_clears_terminal_status_restored_from_cold_history() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "cold-terminal-status",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user("finish old work")),
                mimir_memory::SessionAppendItem::Message(checkpoint_tool_call(
                    "status-old",
                    mimir_tools::tool_names::UPDATE_STATUS,
                )),
                mimir_memory::SessionAppendItem::Message(Message::tool_result_with_details(
                    "status-old",
                    mimir_tools::tool_names::UPDATE_STATUS,
                    mimir_types::ToolResultContent::Text("Status updated".to_string()),
                    false,
                    serde_json::json!({
                        "tool": mimir_tools::tool_names::UPDATE_STATUS,
                        "items": [{"step": "Old work", "active_form": "Finishing old work", "status": "completed", "blocked_by": []}],
                        "completed": 1,
                        "total": 1
                    }),
                )),
            ],
        )
        .await
        .expect("terminal status history should append");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory.clone())
        .session_id("cold-terminal-status")
        .model("model")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("start the next task"))
        .await
        .expect("new build run should complete");

    assert!(agent.runtime.tools.tool_runtime.get_status_update().is_none());

    let restored_history = memory
        .load("cold-terminal-status")
        .await
        .expect("updated history should load");
    let restored_agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("restored agent should build");
    restored_agent.restore_status_state(&restored_history);
    assert!(
        restored_agent
            .runtime.tools
            .tool_runtime
            .get_status_update()
            .is_none()
    );
}

#[tokio::test]
async fn status_reminder_joins_the_existing_request_after_two_substantive_batches() {
    let provider = TwoFastToolsThenEndProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(FastTool)
        .tool(mimir_tools::status_update::StatusUpdateTool)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("complete a multi-step task"))
        .await
        .expect("agent should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 3, "the reminder must not create a request");
    assert_eq!(output.turns, 3);
    let reminders = requests
        .iter()
        .filter(|request| {
            crate::runner::retained_context::text(request).contains("Never replace an otherwise-ready final response")
        })
        .count();
    assert_eq!(reminders, 1);
    assert!(Some(crate::runner::retained_context::text(&requests[2])).is_some_and(|system| {
        system.contains("Never replace an otherwise-ready final response")
    }));
}

#[test]
fn goal_status_boundary_clears_only_new_goals() {
    use mimir_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};

    let agent = goal_agent(GoalScriptProvider::new([]));
    for status in [StatusItemStatus::InProgress, StatusItemStatus::Completed] {
        agent
            .runtime.tools
            .tool_runtime
            .set_status_update(StatusSnapshot {
                items: vec![StatusItem {
                    step: "Existing progress".into(),
                    active_form: "Working".into(),
                    status,
                    blocked_by: vec![],
                }],
                ..Default::default()
            });
        let (input, controller) = goal_input();
        assert!(status_boundary_for_run(&agent, &input, SessionMode::Build));
        assert!(!status_boundary_for_run(
            &agent,
            &input
                .clone()
                .with_prompt_intent(mimir_types::PromptIntent::Continue),
            SessionMode::Build,
        ));
        assert!(!status_boundary_for_run(
            &agent,
            &input
                .clone()
                .with_prompt_intent(mimir_types::PromptIntent::RealtimeFollowUp),
            SessionMode::Build,
        ));
        controller.start_round(1).unwrap();
        assert!(!status_boundary_for_run(&agent, &input, SessionMode::Build));
        controller
            .pause(2, mimir_types::GoalCause::Manual, Some("pause".into()))
            .unwrap();
        controller.resume(3, None).unwrap();
        assert!(!status_boundary_for_run(&agent, &input, SessionMode::Build));
    }
}
