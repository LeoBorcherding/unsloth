//! Quiescent configuration admission is reversible and never cancels children.

use super::*;

#[tokio::test]
async fn permanently_closed_admission_survives_guard_drop_before_runtime_cleanup() {
    let (runs, mut starts) = controlled_runs(1);
    let id = runs
        .launch(launch("completed attempt", true, 60))
        .unwrap()
        .id;
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&runs, &id).await;
    let guard = runs.try_configuration_guard().unwrap();
    runs.close_admission();
    drop(guard);
    assert!(
        runs.try_configuration_guard()
            .unwrap_err()
            .contains("retiring")
    );
    assert!(
        runs.launch(launch("late launch", false, 60))
            .unwrap_err()
            .contains("retiring")
    );
    assert!(
        runs.continue_handle(
            &id,
            continuation_request(launch("late continuation", false, 60))
        )
        .unwrap_err()
        .contains("retiring")
    );
    assert!(matches!(
        starts.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    runs.retire_session_runtime().await.unwrap();
}

#[tokio::test]
async fn idle_retirement_refuses_owed_completions_and_tracks_entire_between_poll_child() {
    let (runs, mut starts) = controlled_runs(1);
    let initial = runs.activity_epoch();
    let id = runs.launch(launch("owed completion", true, 60)).unwrap().id;
    assert!(!runs.is_quiescent());
    assert!(runs.try_retirement_guard().is_err());
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&runs, &id).await;
    assert!(!runs.has_active_work());
    assert!(runs.completion_is_pending(&id));
    assert!(!runs.is_quiescent());
    assert!(runs.try_retirement_guard().is_err());
    assert!(runs.claim_completion_context(&id).is_some());
    assert!(runs.activity_epoch() > initial);
    assert!(runs.is_quiescent());
    let guard = runs.try_retirement_guard().unwrap();
    assert!(runs.launch(launch("expiry race", false, 60)).is_err());
    runs.close_admission();
    drop(guard);
    assert!(runs.launch(launch("escaped owner", false, 60)).is_err());
}

#[tokio::test]
async fn guard_blocks_launch_and_continuation_until_drop() {
    let (runs, mut starts) = controlled_runs(1);
    let id = runs.launch(launch("first attempt", true, 60)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    let before = wait_outcome(&runs, &id).await;
    assert!(runs.completion_is_pending(&id));

    let guard = runs.try_configuration_guard().unwrap();
    let shared = runs.clone();
    assert!(shared.try_configuration_guard().is_err());
    assert!(!shared.has_active_work());
    assert!(
        shared
            .launch(launch("blocked launch", false, 60))
            .unwrap_err()
            .contains("admission is closed")
    );
    assert!(
        shared
            .continue_handle(
                &id,
                continuation_request(launch("blocked continuation", false, 60))
            )
            .unwrap_err()
            .contains("admission is closed")
    );
    assert_eq!(shared.snapshot(&id).unwrap(), before.snapshot);
    assert!(shared.completion_is_pending(&id));
    assert!(matches!(
        starts.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    // Moving across an await also checks that the owned guard is Send.
    tokio::spawn(async move {
        tokio::task::yield_now().await;
        drop(guard);
    })
    .await
    .unwrap();

    let continued = shared
        .continue_handle(&id, continuation_request(launch("continued", false, 60)))
        .unwrap();
    assert_eq!(continued.attempt, before.snapshot.attempt + 1);
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&shared, &id).await;
    let new_id = shared.launch(launch("reopened", false, 60)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&shared, &new_id).await;
    drop(shared.try_configuration_guard().unwrap());
}

#[tokio::test]
async fn guard_refuses_running_and_queued_work_without_cancellation() {
    let (runs, mut starts) = controlled_runs(1);
    let first = runs.launch(launch("running", false, 60)).unwrap().id;
    let (_, _, release_first) = next_build_start(&mut starts).await;
    assert!(runs.try_configuration_guard().is_err());
    let second = runs.launch(launch("queued", false, 60)).unwrap().id;
    assert_eq!(
        runs.snapshot(&second).unwrap().status,
        SubagentRunStatus::Queued
    );
    assert!(runs.try_configuration_guard().is_err());
    assert_eq!(
        runs.snapshot(&first).unwrap().status,
        SubagentRunStatus::Running
    );

    release_first.send(()).unwrap();
    wait_outcome(&runs, &first).await;
    let (_, _, release_second) = next_build_start(&mut starts).await;
    assert!(runs.try_configuration_guard().is_err());
    release_second.send(()).unwrap();
    wait_outcome(&runs, &second).await;
    drop(runs.try_configuration_guard().unwrap());
}

#[test]
fn guard_refuses_queued_work_without_a_running_child() {
    let runs = SubagentRuns::new("queued-only", 1, |_| {});
    let mut queued = running_snapshot("queued", true);
    queued.status = SubagentRunStatus::Queued;
    runs.insert_snapshot_for_test(queued);
    assert!(runs.has_active_work());
    assert!(runs.try_configuration_guard().is_err());
}

#[tokio::test]
async fn guard_refuses_finalizing_child_until_awaited_cleanup_finishes() {
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    runs.set_builder(|_| async {
        build_test_agent(RepeatingTextProvider::new("done", StopReason::EndTurn))
    });
    let cleanup = CleanupBarrier::default();
    let _release_on_failure = cleanup.release.clone().drop_guard();
    let id = runs.launch_with_cleanup_barrier(cleanup.clone());
    tokio::time::timeout(TEST_TIMEOUT, cleanup.entered.cancelled())
        .await
        .expect("child must reach actual driver cleanup");
    assert_eq!(
        runs.snapshot(&id).unwrap().status,
        SubagentRunStatus::Running
    );
    assert!(runs.try_configuration_guard().is_err());
    assert!(runs.outcome(&id).unwrap().is_none());
    cleanup.release.cancel();
    let outcome = wait_outcome(&runs, &id).await;
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    drop(runs.try_configuration_guard().unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn guard_and_launch_cannot_both_win_admission() {
    for _ in 0..32 {
        let (runs, mut starts) = controlled_runs(1);
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let launch_runs = runs.clone();
        let launch_barrier = Arc::clone(&barrier);
        let launched = tokio::spawn(async move {
            launch_barrier.wait().await;
            launch_runs.launch(launch("racing launch", false, 60))
        });
        barrier.wait().await;
        let guard = runs.try_configuration_guard();
        let launched = launched.await.unwrap();
        assert_ne!(guard.is_ok(), launched.is_ok());
        if let Ok(snapshot) = launched {
            let (_, _, release) = next_build_start(&mut starts).await;
            release.send(()).unwrap();
            wait_outcome(&runs, &snapshot.id).await;
        }
        drop(guard);
        drop(runs.try_configuration_guard().unwrap());
    }
}
