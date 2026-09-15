//! Session progress is driven by children, including a blocked foreground launch.

use super::*;
use crate::subagents::tools::AgentTool;

#[tokio::test]
async fn foreground_and_background_launch_publish_before_result() {
    for background in [false, true] {
        let (runs, mut starts) = controlled_runs(1);
        runs.set_resolver(|request| {
            let mut resolved = launch(&request.attempt.description, false, 60);
            resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
            Ok(resolved)
        });
        let mut changes = runs.subscribe();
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
        tokio::time::timeout(TEST_TIMEOUT, changes.changed())
            .await
            .unwrap()
            .unwrap();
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
        let (_, _, release) = next_build_start(&mut starts).await;
        if !background {
            assert!(
                !invocation.is_finished(),
                "foreground tool must still be waiting"
            );
        }
        changes.borrow_and_update();
        runs.observe_event(&snapshot.id, &model_request_started());
        tokio::time::timeout(TEST_TIMEOUT, changes.changed())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            runs.snapshot(&snapshot.id).unwrap().activity,
            "waiting for model"
        );
        assert!(runs.outcome(&snapshot.id).unwrap().is_none());
        release.send(()).unwrap();
        wait_outcome(&runs, &snapshot.id).await;
        tokio::time::timeout(TEST_TIMEOUT, changes.changed())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            runs.snapshot(&snapshot.id).unwrap().status,
            SubagentRunStatus::Failed
        );
        invocation.await.unwrap();
    }
}

#[tokio::test]
async fn steering_silent_children_publishes_once_per_activity_change() {
    let (runs, mut starts) = controlled_runs(1);
    let mut changes = runs.subscribe();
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
    changes.borrow_and_update();

    for id in [&running, &queued] {
        assert!(!changes.has_changed().unwrap());
        runs.steer(id, 1, "Inspect the failing test").unwrap();
        assert!(
            changes.has_changed().unwrap(),
            "accepted guidance must invalidate even without child events"
        );
        changes.changed().await.unwrap();
        assert_eq!(runs.snapshot(id).unwrap().activity, "guidance queued");
        assert!(!changes.has_changed().unwrap());

        runs.steer(id, 1, "Inspect the failing test").unwrap();
        assert!(
            !changes.has_changed().unwrap(),
            "identical activity must not publish another invalidation"
        );
        runs.observe_event(
            id,
            &SessionEvent::Run(RunEvent::Status("guidance queued".to_string())),
        );
        assert!(
            !changes.has_changed().unwrap(),
            "later child activity must not duplicate the acceptance notification"
        );
    }

    release_running.send(()).unwrap();
    wait_outcome(&runs, &running).await;
    let (_, _, release_queued) = next_build_start(&mut starts).await;
    release_queued.send(()).unwrap();
    wait_outcome(&runs, &queued).await;
}

#[tokio::test(start_paused = true)]
async fn semantic_subscription_coalesces_and_rejects_late_events() {
    let runs = model_activity_runs();
    let mut changes = runs.subscribe();
    runs.observe_event("model-activity", &model_request_started());
    assert!(changes.has_changed().unwrap());
    changes.borrow_and_update();
    tokio::time::advance(Duration::from_secs(2)).await;
    runs.observe_event("model-activity", &model_request_started());
    assert!(
        !changes.has_changed().unwrap(),
        "elapsed time is not progress"
    );

    for status in ["inspecting", "testing", "testing"] {
        runs.observe_event(
            "model-activity",
            &SessionEvent::Run(RunEvent::Status(status.to_string())),
        );
    }
    changes.changed().await.unwrap();
    assert_eq!(runs.snapshot("model-activity").unwrap().activity, "testing");
    assert!(
        !changes.has_changed().unwrap(),
        "one watch wake covers the burst"
    );
    runs.observe_event("missing", &model_response_started());
    assert!(!changes.has_changed().unwrap());

    runs.finish_failed(
        "model-activity",
        "test failure".to_string(),
        true,
        "model-activity-session",
    );
    changes.changed().await.unwrap();
    let terminal = runs.snapshot("model-activity").unwrap();
    runs.observe_event("model-activity", &model_response_started());
    runs.finish_stopped("model-activity", true, "model-activity-session");
    assert_eq!(runs.snapshot("model-activity").unwrap(), terminal);
    assert!(
        !changes.has_changed().unwrap(),
        "terminal cards reject late progress"
    );
}

#[tokio::test]
async fn queued_admission_and_continuation_publish_new_attempt_identity() {
    let (runs, mut starts) = controlled_runs(1);
    let a = runs.launch(launch("occupant", false, 60)).unwrap().id;
    let (_, _, release_a) = next_build_start(&mut starts).await;
    let mut changes = runs.subscribe();
    let b = runs.launch(launch("queued", true, 60)).unwrap().id;
    changes.changed().await.unwrap();
    assert_eq!(runs.snapshot(&b).unwrap().status, SubagentRunStatus::Queued);
    release_a.send(()).unwrap();
    wait_outcome(&runs, &a).await;
    let (_, _, release_b) = next_build_start(&mut starts).await;
    changes.changed().await.unwrap();
    assert_eq!(
        runs.snapshot(&b).unwrap().status,
        SubagentRunStatus::Running
    );
    release_b.send(()).unwrap();
    wait_outcome(&runs, &b).await;
    changes.borrow_and_update();

    let mut request = continuation_request(launch("continued", false, 60));
    request.parent_invocation_id = Some("continue-launch".to_string());
    runs.continue_handle(&b, request).unwrap();
    changes.changed().await.unwrap();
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
