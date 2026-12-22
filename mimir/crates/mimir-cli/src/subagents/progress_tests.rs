//! Child progress remains observable while launch tools and queued attempts wait.

use super::*;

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
