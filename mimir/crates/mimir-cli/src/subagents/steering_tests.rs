//! Guidance is bound to an admitted attempt, not a reusable worker handle.

use super::*;
use crate::subagents::tools::{AgentTool, SendSubagentMessageTool};
use serde_json::{Value, json};

fn context() -> ToolContext {
    let extensions = Extensions::default();
    extensions.insert(launch("parent", false, 60).attempt.parent_context);
    ToolContext {
        working_dir: std::env::current_dir().unwrap(),
        session_id: "session-a".to_string(),
        cancel_token: CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: SessionMode::Build,
        tool_runtime: ToolRuntimeState::new(),
        extensions,
    }
}

async fn send(runs: &SubagentRuns, id: &str, attempt: u32, message: &str) -> Value {
    let result = SendSubagentMessageTool::new(runs.clone())
        .execute(
            json!({"agent_id": id, "attempt": attempt, "message": message}),
            &context(),
        )
        .await;
    assert!(!result.is_error, "{}", result.content);
    serde_json::from_str(&result.content).expect("structured guidance outcome")
}

async fn wait_for_calls(provider: &ReleasingCaptureProvider, count: usize) {
    tokio::time::timeout(TEST_TIMEOUT, async {
        while provider.call_count() < count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn guidance_is_not_delivered_while_the_real_driver_is_cleaning_up() {
    for stopped in [false, true] {
        let runs = SubagentRuns::new("session-a", 1, |_| {});
        let provider = ReleasingCaptureProvider::default();
        let observed = provider.clone();
        runs.set_builder(move |_| {
            let provider = provider.clone();
            async move { build_test_agent(provider) }
        });
        let cleanup = CleanupBarrier::default();
        let _release_on_failure = cleanup.release.clone().drop_guard();
        let id = runs.launch_with_cleanup_barrier(cleanup.clone());
        wait_for_calls(&observed, 1).await;
        if stopped {
            runs.stop(&id, 1, ControlSource::Parent).unwrap();
        } else {
            observed.release(1);
        }
        tokio::time::timeout(TEST_TIMEOUT, cleanup.entered.cancelled())
            .await
            .expect("real driver must reach cleanup");
        let before = runs.snapshot(&id).unwrap();
        assert_eq!(before.status, SubagentRunStatus::Running);

        let result = send(&runs, &id, before.attempt, "guidance during cleanup").await;
        assert_eq!(result["status"], "not_delivered");
        assert_eq!(result["reason"], "finalizing");
        assert_eq!(result["current_attempt"], before.attempt);
        assert_eq!(result["current_status"], "running");
        assert!(result["action"].as_str().unwrap().contains("Do not retry"));
        assert_eq!(runs.snapshot(&id).unwrap().activity, before.activity);

        cleanup.release.cancel();
        let outcome = wait_outcome(&runs, &id).await;
        assert_eq!(
            outcome.snapshot.status,
            if stopped {
                SubagentRunStatus::Stopped
            } else {
                SubagentRunStatus::Completed
            }
        );
    }
}

#[tokio::test]
async fn stale_guidance_cannot_enter_a_continued_attempt() {
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });

    let first = runs.launch(launch("first attempt", true, 30)).unwrap();
    assert_eq!(first.attempt, 1);
    wait_for_calls(&observed, 1).await;
    observed.release(1);
    wait_outcome(&runs, &first.id).await;

    // Occupy capacity so guidance can be checked before attempt 2's first request.
    let blocker = runs.launch(launch("blocker", true, 30)).unwrap();
    wait_for_calls(&observed, 2).await;
    let second = runs
        .continue_handle(
            &first.id,
            continuation_request(launch("second attempt", true, 30)),
        )
        .unwrap();
    assert_eq!(second.id, first.id);
    assert_eq!(second.attempt, 2);
    assert_eq!(second.status, SubagentRunStatus::Queued);
    assert_eq!(first.attempt, 1, "admission receipt must remain immutable");

    let rejected = send(&runs, &first.id, first.attempt, "STALE_FIRST_ATTEMPT_ONLY").await;
    assert_eq!(rejected["status"], "not_delivered");
    assert_eq!(rejected["reason"], "attempt_changed");
    assert_eq!(rejected["attempt"], 1);
    assert_eq!(rejected["current_attempt"], 2);
    assert_eq!(rejected["current_status"], "queued");
    assert!(
        rejected["action"]
            .as_str()
            .unwrap()
            .contains("Do not blindly resend")
    );
    assert_eq!(runs.snapshot(&first.id).unwrap().activity, second.activity);

    let accepted = send(
        &runs,
        &second.id,
        second.attempt,
        "MATCHING_SECOND_ATTEMPT_ONLY",
    )
    .await;
    assert_eq!(accepted["status"], "queued");
    assert_eq!(accepted["current_attempt"], 2);
    observed.release(1);
    wait_outcome(&runs, &blocker.id).await;
    wait_for_calls(&observed, 3).await;
    let requests = observed.requests();
    let text = requests[2]
        .messages
        .iter()
        .map(mimir_types::Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!text.contains("STALE_FIRST_ATTEMPT_ONLY"), "{text}");
    assert!(text.contains("MATCHING_SECOND_ATTEMPT_ONLY"), "{text}");
    observed.release(1);
    wait_outcome(&runs, &second.id).await;
}

#[tokio::test]
async fn terminal_and_closed_finalizing_guidance_are_not_tool_errors() {
    for status in [
        SubagentRunStatus::Completed,
        SubagentRunStatus::Failed,
        SubagentRunStatus::Deadline,
        SubagentRunStatus::Stopped,
        SubagentRunStatus::Interrupted,
        SubagentRunStatus::Queued,
        SubagentRunStatus::Running,
    ] {
        let runs = SubagentRuns::new("session-a", 1, |_| {});
        let mut snapshot = running_snapshot("agent-lifecycle", true);
        snapshot.attempt = 7;
        snapshot.status = status;
        // The fixture's receiver is closed, reproducing the cleanup/finalizing gap.
        runs.insert_snapshot_for_test(snapshot.clone());
        let result = send(&runs, &snapshot.id, 7, "late guidance").await;
        assert_eq!(result["status"], "not_delivered");
        assert_eq!(
            result["reason"],
            if status.is_terminal() {
                "terminal"
            } else {
                "finalizing"
            }
        );
        assert_eq!(result["current_attempt"], 7);
        assert_eq!(result["current_status"], status.as_str());
        let action = result["action"].as_str().unwrap();
        assert!(action.contains(if status.is_terminal() {
            "operation=continue"
        } else {
            "Do not retry"
        }));
        assert_eq!(
            runs.snapshot(&snapshot.id).unwrap().activity,
            snapshot.activity
        );
    }
}

#[tokio::test(start_paused = true)]
async fn expired_attempt_does_not_enqueue_even_with_an_open_receiver() {
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    let mut snapshot = running_snapshot("agent-expired", true);
    snapshot.timeout = Some(Duration::from_secs(1));
    runs.insert_snapshot_for_test(snapshot);
    let (commands, mut receiver) = mpsc::unbounded_channel();
    runs.inner
        .state
        .lock()
        .unwrap()
        .records
        .get_mut("agent-expired")
        .unwrap()
        .commands = commands;
    tokio::time::advance(Duration::from_secs(1)).await;
    let result = send(&runs, "agent-expired", 1, "too late").await;
    assert_eq!(result["status"], "not_delivered");
    assert_eq!(result["reason"], "finalizing");
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
}

#[tokio::test]
async fn invalid_guidance_inputs_remain_contract_errors() {
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    runs.insert_snapshot_for_test(running_snapshot("agent-known", true));
    let tool = SendSubagentMessageTool::new(runs.clone());
    for input in [
        json!({"agent_id": "agent-known", "message": "fact"}),
        json!({"agent_id": "agent-known", "attempt": 0, "message": "fact"}),
        json!({"agent_id": "agent-known", "attempt": -1, "message": "fact"}),
        json!({"agent_id": "agent-known", "attempt": 1.5, "message": "fact"}),
        json!({"agent_id": "agent-known", "attempt": 4_294_967_296_u64, "message": "fact"}),
        json!({"agent_id": "agent-known", "attempt": 1, "message": "  "}),
        json!({"agent_id": "agent-unknown", "attempt": 1, "message": "fact"}),
        json!({"agent_id": "88787", "attempt": 1, "message": "fact"}),
    ] {
        let result = tool.execute(input.clone(), &context()).await;
        assert!(result.is_error, "{input}: {}", result.content);
        assert_eq!(
            result.retry_policy,
            mimir_tools::ToolRetryPolicy::ContractRejected
        );
    }
    assert!(
        runs.steer("agent-known", 0, "fact", ControlSource::Parent)
            .is_err()
    );
    assert!(
        runs.steer("agent-known", 1, "  ", ControlSource::Parent)
            .is_err()
    );
    assert!(
        runs.steer("agent-unknown", 1, "fact", ControlSource::Parent)
            .is_err()
    );
}

#[tokio::test]
async fn launch_continue_and_replace_receipts_expose_the_admitted_attempt() {
    let (runs, mut starts) = controlled_runs(1);
    runs.set_resolver(|request| {
        let mut resolved = launch(&request.attempt.description, true, 60);
        resolved.attempt = request.attempt.resolve(resolved.definition_timeout)?;
        Ok(resolved)
    });
    let tool = AgentTool::new(runs.clone());
    let mut handle = String::new();
    for (operation, expected_attempt) in [("launch", 1), ("continue", 2), ("replace", 3)] {
        let operation = match operation {
            "launch" => json!({"kind": "launch", "agent": "general-purpose"}),
            "continue" => json!({"kind": "continue", "handle": handle}),
            _ => json!({"kind": "replace", "handle": handle, "agent": "general-purpose"}),
        };
        let result = tool
            .execute(
                json!({
                    "operation": operation,
                    "brief": {"objective": "Inspect receipt identity"},
                    "description": "Receipt identity",
                    "run_in_background": true,
                }),
                &context(),
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(
            result
                .content
                .contains(&format!("attempt {expected_attempt}")),
            "{}",
            result.content
        );
        let admitted = runs
            .snapshots()
            .into_iter()
            .find(|snapshot| !snapshot.status.is_terminal())
            .unwrap();
        assert_eq!(admitted.attempt, expected_attempt);
        assert!(result.content.contains(&admitted.id));
        if expected_attempt == 2 {
            assert_eq!(admitted.id, handle);
        } else if expected_attempt == 3 {
            assert_ne!(admitted.id, handle);
        }
        handle = admitted.id;
        let (_, _, release) = next_build_start(&mut starts).await;
        release.send(()).unwrap();
        wait_outcome(&runs, &handle).await;
    }
}

fn user_text(request: &CompletionRequest) -> String {
    request
        .messages
        .iter()
        .filter(|message| message.role() == Role::User)
        .map(mimir_types::Message::model_text)
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn user_guidance_reads_as_the_users_and_the_parent_learns_of_it_once() {
    let runs = SubagentRuns::new("session-a", 1, |_| {});
    let provider = ReleasingCaptureProvider::default();
    let observed = provider.clone();
    runs.set_builder(move |_| {
        let provider = provider.clone();
        async move { build_test_agent(provider) }
    });
    let id = runs.launch(launch("user steered", true, 30)).unwrap().id;
    wait_for_calls(&observed, 1).await;

    let delivery = runs
        .steer(&id, 1, "Use the fixture in tests/data", ControlSource::User)
        .unwrap();
    assert_eq!(delivery.refused, None);
    runs.steer(&id, 1, "Parent detail", ControlSource::Parent)
        .unwrap();
    observed.release(1);
    wait_for_calls(&observed, 2).await;
    let seen = user_text(&observed.requests()[1]);
    assert!(
        seen.contains(
            "<user_guidance>\nThe user, not your parent agent, sent you this message:\nUse the fixture in tests/data\n</user_guidance>"
        ),
        "{seen}"
    );
    assert!(seen.contains("Parent detail"), "{seen}");
    assert!(!seen.contains(
        "<user_guidance>\nThe user, not your parent agent, sent you this message:\nParent detail"
    ));

    assert_eq!(
        runs.take_user_actions(),
        [mimir_types::UserSubagentAction {
            agent_id: id.clone(),
            attempt: 1,
            kind: mimir_types::UserSubagentActionKind::Messaged(
                "Use the fixture in tests/data".into()
            ),
        }],
        "only the user's message is reported to the parent"
    );
    assert!(
        runs.take_user_actions().is_empty(),
        "each action is reported once"
    );

    assert_eq!(
        runs.stop(&id, 2, ControlSource::User).unwrap().refused,
        Some(AttemptRefusal::AttemptChanged)
    );
    assert!(
        runs.take_user_actions().is_empty(),
        "a refused stop is not reported"
    );
    assert_eq!(
        runs.stop(&id, 1, ControlSource::User).unwrap().refused,
        None
    );
    assert_eq!(
        runs.take_user_actions(),
        [mimir_types::UserSubagentAction {
            agent_id: id.clone(),
            attempt: 1,
            kind: mimir_types::UserSubagentActionKind::Stopped,
        }]
    );
    observed.release(1);
    assert_eq!(
        wait_outcome(&runs, &id).await.snapshot.status,
        SubagentRunStatus::Stopped
    );
}
