//! Child progress remains observable while launch tools and queued attempts wait.

use super::*;
use crate::subagents::tools::AgentTool;

#[tokio::test]
async fn foreground_and_background_launch_expose_progress_before_result() {
    for background in [false, true] {
        let (runs, mut starts) = controlled_runs(1);
        runs.set_resolver(|request| {
            let mut resolved = launch(&request.attempt.description, false, 60);
            resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
            Ok(resolved)
        });
        let extensions = Extensions::default();
        extensions.insert(launch("parent", false, 60).attempt.parent_context);
        let context = ToolContext {
            working_dir: std::env::current_dir().unwrap(),
            session_id: "session-a".to_string(),
            cancel_token: CancellationToken::new(),
            tool_call_id: Some("reused-provider-id".to_string()),
            invocation_id: Some("parent-launch".to_string()),
            invocation_deadline: None,
            session_mode: SessionMode::Build,
            tool_runtime: ToolRuntimeState::new(),
            extensions,
        };
        let tool = AgentTool::new(runs.clone());
        let invocation = tokio::spawn(async move {
            tool.execute(
                serde_json::json!({
                    "operation": {"kind": "launch", "agent": "general-purpose"},
                    "brief": {"objective": "Observe child-driven progress"},
                    "description": "Progress probe",
                    "run_in_background": background
                }),
                &context,
            )
            .await
        });
        let (_, _, release) = next_build_start(&mut starts).await;
        let snapshot = runs
            .snapshots()
            .into_iter()
            .next()
            .expect("launch is already correlated");
        assert_eq!(
            snapshot.parent_invocation_id.as_deref(),
            Some("parent-launch")
        );
        assert_eq!(snapshot.attempt, 1);
        assert_eq!(snapshot.background, background);
        assert!(!snapshot.status.is_terminal());
        if !background {
            assert!(
                !invocation.is_finished(),
                "foreground tool must still be waiting"
            );
        }
        runs.observe_event(&snapshot.id, &model_request_started());
        assert_eq!(
            runs.snapshot(&snapshot.id).unwrap().activity,
            "waiting for model"
        );
        assert!(runs.outcome(&snapshot.id).unwrap().is_none());
        release.send(()).unwrap();
        let terminal = wait_outcome(&runs, &snapshot.id).await;
        assert_eq!(terminal.snapshot.status, SubagentRunStatus::Failed);
        invocation.await.unwrap();
    }
}

#[tokio::test]
async fn steering_silent_children_updates_activity_without_child_events() {
    let (runs, mut starts) = controlled_runs(1);
    let running = runs.launch(launch("silent", true, 60)).unwrap().id;
    let (_, _, release_running) = next_build_start(&mut starts).await;
    let queued = runs.launch(launch("queued", true, 60)).unwrap().id;
    assert_eq!(
        runs.snapshot(&running).unwrap().status,
        SubagentRunStatus::Running
    );
    assert_eq!(
        runs.snapshot(&queued).unwrap().status,
        SubagentRunStatus::Queued
    );

    for id in [&running, &queued] {
        runs.steer(id, 1, "Inspect the failing test", ControlSource::Parent)
            .unwrap();
        assert_eq!(runs.snapshot(id).unwrap().activity, "guidance queued");
        runs.steer(id, 1, "Inspect the failing test", ControlSource::Parent)
            .unwrap();
        assert_eq!(runs.snapshot(id).unwrap().activity, "guidance queued");
        runs.observe_event(
            id,
            &SessionEvent::Run(RunEvent::Status("guidance queued".to_string())),
        );
        assert_eq!(runs.snapshot(id).unwrap().activity, "guidance queued");
    }

    release_running.send(()).unwrap();
    wait_outcome(&runs, &running).await;
    let (_, _, release_queued) = next_build_start(&mut starts).await;
    release_queued.send(()).unwrap();
    wait_outcome(&runs, &queued).await;
}

#[tokio::test(start_paused = true)]
async fn snapshots_reflect_latest_activity_and_reject_late_events() {
    let runs = model_activity_runs();
    runs.observe_event("model-activity", &model_request_started());
    assert_eq!(
        runs.snapshot("model-activity").unwrap().activity,
        "waiting for model"
    );
    tokio::time::advance(Duration::from_secs(2)).await;
    runs.observe_event("model-activity", &model_request_started());
    assert_eq!(
        runs.snapshot("model-activity").unwrap().activity,
        "waiting for model"
    );

    for status in ["inspecting", "testing", "testing"] {
        runs.observe_event(
            "model-activity",
            &SessionEvent::Run(RunEvent::Status(status.to_string())),
        );
    }
    let latest = runs.snapshot("model-activity").unwrap();
    assert_eq!(latest.activity, "testing");
    runs.observe_event("missing", &model_response_started());
    assert_eq!(runs.snapshots(), vec![latest]);

    runs.finish_failed(
        "model-activity",
        "test failure".to_string(),
        true,
        "model-activity-session",
    );
    let terminal = runs.snapshot("model-activity").unwrap();
    runs.observe_event("model-activity", &model_response_started());
    runs.finish_stopped("model-activity", true, "model-activity-session");
    assert_eq!(runs.snapshot("model-activity").unwrap(), terminal);
}

#[tokio::test]
async fn queued_admission_and_continuation_expose_new_attempt_identity() {
    let (runs, mut starts) = controlled_runs(1);
    let a = runs.launch(launch("occupant", false, 60)).unwrap().id;
    let (_, _, release_a) = next_build_start(&mut starts).await;
    let b = runs.launch(launch("queued", true, 60)).unwrap().id;
    assert_eq!(runs.snapshot(&b).unwrap().status, SubagentRunStatus::Queued);
    release_a.send(()).unwrap();
    wait_outcome(&runs, &a).await;
    let (_, _, release_b) = next_build_start(&mut starts).await;
    assert_eq!(
        runs.snapshot(&b).unwrap().status,
        SubagentRunStatus::Running
    );
    release_b.send(()).unwrap();
    wait_outcome(&runs, &b).await;

    let mut request = continuation_request(launch("continued", false, 60));
    request.parent_invocation_id = Some("continue-launch".to_string());
    runs.continue_handle(&b, request).unwrap();
    let snapshot = runs.snapshot(&b).unwrap();
    assert_eq!(snapshot.attempt, 2);
    assert!(snapshot.continued);
    assert_eq!(
        snapshot.parent_invocation_id.as_deref(),
        Some("continue-launch")
    );
    assert!(!snapshot.background);
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&runs, &b).await;
}

#[test]
fn activity_changes_are_announced_and_streamed_text_at_most_once_a_second() {
    let runs = SubagentRuns::new("activity-session", 1, |_| {});
    let announced = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&announced);
    runs.observe_changes(move |runs, handle| {
        observed
            .lock()
            .unwrap()
            .push(runs.child(handle).unwrap().snapshot.activity);
    });
    runs.insert_snapshot_for_test(running_snapshot("worker", true));
    let text = |delta: &str| {
        SessionEvent::Stream(mimir_agent::StreamEvent::TextDelta {
            index: 0,
            text: delta.to_string(),
        })
    };

    runs.observe_event("worker", &text("Reading the fixture"));
    runs.observe_event("worker", &text("Reading the fixture again"));
    runs.observe_event("worker", &model_request_started());
    runs.observe_event("worker", &model_request_started());
    runs.observe_event(
        "worker",
        &SessionEvent::Run(RunEvent::Status("compacting history".to_string())),
    );

    assert_eq!(
        *announced.lock().unwrap(),
        [
            "Reading the fixture",
            "waiting for model",
            "compacting history"
        ],
        "unchanged activity is not announced and streamed text waits its interval"
    );
    assert_eq!(
        runs.child("worker").unwrap().snapshot.activity,
        "compacting history"
    );
}
