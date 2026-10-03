//! Completion notifications are hints; retrieval may already have consumed them.

use super::*;
use crate::runtime::{SessionHostFollowUp, next_subagent_follow_up_for};
use crate::subagents::tools::GetSubagentResultTool;

async fn retrieve(runs: &SubagentRuns, run_id: &str) {
    let context = ToolContext {
        working_dir: std::env::current_dir().unwrap(),
        session_id: "session-a".to_string(),
        cancel_token: CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: SessionMode::Build,
        tool_runtime: ToolRuntimeState::new(),
        extensions: Extensions::default(),
    };
    GetSubagentResultTool::new(runs.clone())
        .execute(serde_json::json!({"agent_id": run_id}), &context)
        .await;
    assert!(!runs.completion_is_pending(run_id));
    assert!(runs.outcome(run_id).unwrap().is_some());
}

#[tokio::test(start_paused = true)]
async fn completed_child_survives_cleanup_timeout() {
    let tools = Arc::new(
        mimir_agent::ToolExecutionRuntime::new(
            std::env::current_dir().unwrap(),
            "cleanup-timeout-child",
            None,
            None,
        )
        .unwrap(),
    );
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    let child_tools = Arc::clone(&tools);
    runs.set_builder(move |_| {
        let tools = Arc::clone(&child_tools);
        async move {
            Agent::builder()
                .provider(RepeatingTextProvider::new(
                    "child output",
                    StopReason::EndTurn,
                ))
                .model("test-model")
                .tool_runtime(tools)
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let cleanup = CleanupBarrier::default();
    let _release_on_failure = cleanup.release.clone().drop_guard();
    let id = runs.launch_with_cleanup_barrier(cleanup.clone());
    tokio::time::timeout(TEST_TIMEOUT, cleanup.entered.cancelled())
        .await
        .expect("child must reach actual driver cleanup");
    // Holding tool admission stalls shutdown like a call that never returns.
    let stuck_call = tools.try_configuration_guard().unwrap();
    cleanup.release.cancel();

    let outcome = tokio::time::timeout(Duration::from_mins(1), runs.wait(&id))
        .await
        .expect("both bounded cleanup attempts must expire")
        .unwrap();
    assert_eq!(outcome.snapshot.status, SubagentRunStatus::Completed);
    assert_eq!(outcome.result.as_deref(), Some("child output"));
    assert!(outcome.error.is_none());
    assert!(
        warm_handles(&runs).is_empty(),
        "a child whose cleanup failed must not be reused"
    );
    drop(stuck_call);
    assert!(
        tools.try_configuration_guard().is_err(),
        "failed cleanup retires admission permanently"
    );
    runs.retire_session_runtime().await.unwrap();
    assert!(runs.session_runtime_is_retired());
}

async fn assert_pending(mut future: Pin<&mut impl Future>) {
    assert!(
        std::future::poll_fn(|cx| std::task::Poll::Ready(future.as_mut().poll(cx)))
            .await
            .is_pending(),
        "a consumed notification must not end the wait for another child"
    );
}

#[tokio::test]
async fn retrieved_a_does_not_finish_running_b() {
    let (sent, mut received) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(2, move |completion| {
        sent.send(completion).unwrap();
    });
    let a = runs.launch(launch("A", true, 60)).unwrap().id;
    let (_, _, release_a) = next_build_start(&mut starts).await;
    let b = runs.launch(launch("B", true, 60)).unwrap().id;
    let (_, _, release_b) = next_build_start(&mut starts).await;
    release_a.send(()).unwrap();
    wait_outcome(&runs, &a).await;
    retrieve(&runs, &a).await;

    let waiting = next_subagent_follow_up_for(&runs, &mut received, "session-a", None);
    tokio::pin!(waiting);
    assert_pending(waiting.as_mut()).await;
    assert_eq!(
        runs.snapshot(&b).unwrap().status,
        SubagentRunStatus::Running
    );
    release_b.send(()).unwrap();
    let SessionHostFollowUp::Ready(completions) = waiting.await else {
        panic!("B still requires delivery");
    };
    assert_eq!(completions.len(), 1);
    assert_eq!(completions[0].agent_id(), b);
    assert!(!runs.claim_completion(&b), "B was delivered exactly once");
}

#[tokio::test]
async fn more_than_one_stale_batch_does_not_hide_ready_completion() {
    let (sent, mut received) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        sent.send(completion).unwrap();
    });
    for _ in 0..=(COMPLETION_FOLLOW_UP_MAX_ITEMS * 2) {
        let id = runs.launch(launch("retrieved", true, 60)).unwrap().id;
        let (_, _, release) = next_build_start(&mut starts).await;
        release.send(()).unwrap();
        wait_outcome(&runs, &id).await;
        retrieve(&runs, &id).await;
    }
    let b = runs.launch(launch("deliver B", true, 60)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&runs, &b).await;

    let SessionHostFollowUp::Ready(completions) =
        next_subagent_follow_up_for(&runs, &mut received, "session-a", None).await
    else {
        panic!("B still requires delivery");
    };
    assert_eq!(
        completions.len(),
        1,
        "stale items must not consume the batch"
    );
    assert_eq!(completions[0].agent_id(), b);
    assert!(!runs.claim_completion(&b));
    assert!(matches!(
        next_subagent_follow_up_for(&runs, &mut received, "session-a", None).await,
        SessionHostFollowUp::Finished
    ));
}

#[tokio::test(start_paused = true)]
async fn stale_drain_preserves_parent_deadline() {
    let (sent, mut received) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        sent.send(completion).unwrap();
    });
    let b = runs.launch(launch("B", true, 60)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    // Foreign-session notifications cannot claim B, even when the run ID matches.
    for _ in 0..(COMPLETION_FOLLOW_UP_MAX_ITEMS * 3) {
        runs.notify_completions(vec![SubagentCompletion {
            session_id: "previous-session".to_string(),
            run_id: b.clone(),
        }]);
    }
    let window = ExecutionWindow::ending_at(
        Instant::now() + Duration::from_secs(5),
        ExecutionBudgetSource::SubagentAllocation,
    )
    .unwrap();
    let waiting = next_subagent_follow_up_for(&runs, &mut received, "session-a", Some(&window));
    tokio::pin!(waiting);
    assert_pending(waiting.as_mut()).await;
    tokio::time::advance(Duration::from_secs(5)).await;
    assert!(matches!(waiting.await, SessionHostFollowUp::Finished));
    assert_eq!(
        runs.snapshot(&b).unwrap().status,
        SubagentRunStatus::Running
    );
    release.send(()).unwrap();
    wait_outcome(&runs, &b).await;
    assert!(
        runs.completion_is_pending(&b),
        "deadline must not consume B"
    );
}

#[tokio::test]
async fn stale_drain_is_cancellable_without_consuming_pending_results() {
    let (sent, mut received) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        sent.send(completion).unwrap();
    });
    let b = runs.launch(launch("B", true, 60)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    for _ in 0..(COMPLETION_FOLLOW_UP_MAX_ITEMS * 3) {
        runs.notify_completions(vec![SubagentCompletion {
            session_id: "previous-session".to_string(),
            run_id: b.clone(),
        }]);
    }
    let cancelled = CancellationToken::new();
    {
        let waiting = async {
            tokio::select! {
                biased;
                () = cancelled.cancelled() => {},
                result = next_subagent_follow_up_for(&runs, &mut received, "session-a", None) => {
                    panic!("required B must not finish before cancellation: {result:?}");
                }
            }
        };
        tokio::pin!(waiting);
        assert_pending(waiting.as_mut()).await;
        cancelled.cancel();
        waiting.await;
    }
    runs.stop_all();
    assert_eq!(
        wait_outcome(&runs, &b).await.snapshot.status,
        SubagentRunStatus::Stopped
    );
    assert!(release.send(()).is_err());
    let SessionHostFollowUp::Ready(completions) =
        next_subagent_follow_up_for(&runs, &mut received, "session-a", None).await
    else {
        panic!("cancelled child still needs exactly-once settlement");
    };
    assert_eq!(completions.len(), 1);
    assert_eq!(completions[0].agent_id(), b);
    assert!(!runs.claim_completion(&b));
}

#[tokio::test]
async fn stale_notifications_finish_only_when_no_background_work_remains() {
    let (sent, mut received) = mpsc::unbounded_channel();
    let (runs, mut starts) = controlled_runs_with_sink(1, move |completion| {
        sent.send(completion).unwrap();
    });
    let a = runs.launch(launch("A", true, 60)).unwrap().id;
    let (_, _, release) = next_build_start(&mut starts).await;
    release.send(()).unwrap();
    wait_outcome(&runs, &a).await;
    retrieve(&runs, &a).await;
    assert!(matches!(
        next_subagent_follow_up_for(&runs, &mut received, "session-a", None).await,
        SessionHostFollowUp::Finished
    ));
}

#[tokio::test]
async fn an_attempts_outcome_stays_readable_after_its_child_is_continued() {
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let first = runs.launch(launch("first attempt", true, 30)).unwrap();
    observed.release(1);
    wait_outcome(&runs, &first.id).await;
    runs.set_outcome_for_test(&first.id, Some("first result".into()), None);
    let second = runs
        .continue_handle(
            &first.id,
            continuation_request(launch("second attempt", true, 30)),
        )
        .unwrap();
    assert_eq!(second.attempt, 2);

    // Attempt 2 runs; attempt 1's announcement is read only now.
    let read = |attempt| {
        runs.attempt_outcome(&first.id, attempt)
            .unwrap()
            .map(|record| (record.attempt, record.status, record.result))
    };
    assert_eq!(
        read(1),
        Some((
            1,
            SubagentRunStatus::Completed,
            Some("first result".to_string())
        ))
    );
    assert_eq!(read(2), None, "attempt 2 still runs");
    assert!(runs.attempt_outcome(&first.id, 3).is_err());
    assert!(runs.attempt_outcome("agent-missing", 1).is_err());

    observed.release(1);
    wait_outcome(&runs, &first.id).await;
    assert!(runs.completion_is_pending(&first.id));
    assert_eq!(
        read(1),
        Some((
            1,
            SubagentRunStatus::Completed,
            Some("first result".to_string())
        )),
        "a later attempt never replaces an earlier outcome"
    );
    assert_eq!(
        read(2),
        Some((
            2,
            SubagentRunStatus::Completed,
            Some("captured child result".to_string())
        ))
    );
    assert!(
        runs.completion_is_pending(&first.id),
        "reading never claims the completion the parent is owed"
    );
}
