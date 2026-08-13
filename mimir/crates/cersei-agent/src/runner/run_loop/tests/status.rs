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
        cersei_tools::tool_names::UPDATE_STATUS,
        cersei_tools::tool_names::ASK_USER,
        cersei_tools::tool_names::SUBMIT,
        cersei_tools::tool_names::INTERMEDIATE_ANSWER,
    ] {
        assert!(!is_substantive_tool_name(name), "{name}");
    }
    assert!(is_substantive_tool_name(cersei_tools::tool_names::SHELL));
}

#[test]
fn terminal_status_boundary_preserves_snapshot_until_routing() {
    use cersei_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};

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
        .runtime
        .tool_runtime
        .set_status_update(terminal.clone());
    assert!(!terminal_status_boundary_for_run(
        &agent,
        &RunInput::new("")
    ));
    assert!(!terminal_status_boundary_for_run(
        &agent,
        &RunInput::new("Draft a plan").with_task_intent(TaskIntent::PlanDraft),
    ));
    assert!(terminal_status_boundary_for_run(
        &agent,
        &RunInput::new("Start the next task")
    ));
    assert_eq!(
        agent.runtime.tool_runtime.get_status_update(),
        Some(terminal)
    );
}

#[tokio::test]
async fn non_empty_build_run_clears_terminal_status_restored_from_cold_history() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "cold-terminal-status",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("finish old work")),
                cersei_memory::SessionAppendItem::Message(checkpoint_tool_call(
                    "status-old",
                    cersei_tools::tool_names::UPDATE_STATUS,
                )),
                cersei_memory::SessionAppendItem::Message(Message::tool_result_with_details(
                    "status-old",
                    cersei_tools::tool_names::UPDATE_STATUS,
                    cersei_types::ToolResultContent::Text("Status updated".to_string()),
                    false,
                    serde_json::json!({
                        "tool": cersei_tools::tool_names::UPDATE_STATUS,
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

    assert!(agent.runtime.tool_runtime.get_status_update().is_none());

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
            .runtime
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
        .tool(cersei_tools::status_update::StatusUpdateTool)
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
            request.instructions.request_local.as_deref().is_some_and(|system| {
                system.contains("Never replace an otherwise-ready final response")
            })
        })
        .count();
    assert_eq!(reminders, 1);
    assert!(requests[2].instructions.request_local.as_deref().is_some_and(|system| {
        system.contains("Never replace an otherwise-ready final response")
    }));
}
