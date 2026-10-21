use super::*;

#[tokio::test]
async fn view_state_does_not_materialize_history() {
    const CHILD: &str = "MIMIR_VIEW_STATE_COUNTER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "runtime::controller::plugin::entries::tests::perf::view_state_does_not_materialize_history", "--nocapture"])
            .env(CHILD, "1")
            .output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}\n{stderr}"
        );
        eprint!("{stderr}");
        return;
    }
    let fixture = Fixture::new();
    fixture
        .messages(
            &(0..256)
                .map(|i| Message::user(format!("message {i} {}", "payload ".repeat(512))))
                .collect::<Vec<_>>(),
        )
        .await;
    let before = mimir_types::metrics::snapshot();
    let state = fixture.controller.view_state().await.unwrap();
    assert_eq!(state.info.id, "visible-entries");
    assert!(state.requests.is_empty());
    assert!(state.active_request.is_none());
    assert!(state.plan.is_none() && state.goal.is_none());
    let after = mimir_types::metrics::snapshot();
    let projections = after.jsonl_projections - before.jsonl_projections;
    let messages = after.jsonl_projected_messages - before.jsonl_projected_messages;
    let display = after.jsonl_display_entries - before.jsonl_display_entries;
    eprintln!(
        "view_state projections={projections} model_messages={messages} display_entries={display}"
    );
    assert_eq!((projections, messages, display), (0, 0, 0));
    fixture.close().await;
}

fn assert_plan_and_goal(state: &api::ViewState) {
    assert_eq!(
        state.plan.as_ref().unwrap().status,
        api::PlanStatus::ReviewPending
    );
    let goal = state.goal.as_ref().unwrap();
    assert_eq!(goal.id, "goal-1");
    assert_eq!(goal.objective, "deliver");
    assert_eq!(goal.phase, api::GoalPhase::Active);
}

#[tokio::test]
async fn view_state_follows_durable_requests_and_branch_selection() {
    use mimir_memory::PromptCommandStatus as Status;
    let fixture = Fixture::new();
    let root = fixture.messages(&[Message::user("root")]).await.remove(0);
    let mut first = mimir_agent::RunInput::new("large prompt ".repeat(4096))
        .prompt_command("first", Status::Queued);
    first.submission_key = Some("ack-first".into());
    let second = mimir_agent::RunInput::new("second").prompt_command("second", Status::Errored);
    let plan = SessionPlanLifecycle {
        artifact: mimir_types::PlanArtifactIdentity::new("plan-1", "ship-it", "Ship it"),
        status: PlanLifecycleStatus::ReviewPending,
        fingerprint: "0".repeat(64),
        markdown: None,
    };
    fixture
        .append(&[
            SessionAppendItem::PromptCommand(first.clone()),
            SessionAppendItem::PromptCommand(second),
            SessionAppendItem::PlanLifecycle(plan),
            SessionAppendItem::GoalChange(mimir_types::GoalChange {
                goal: mimir_types::GoalRecord {
                    id: mimir_types::GoalId::new("goal-1"),
                    revision: 1,
                    objective: "deliver".into(),
                    phase: mimir_types::GoalPhase::Active,
                    cause: mimir_types::GoalCause::Started,
                    reason: None,
                    review_gap: None,
                    work_rounds_started: 1,
                    completion: None,
                    requested_duration: None,
                    started_at: "2026-10-13T05:00:00Z".into(),
                },
            }),
        ])
        .await;
    let state = fixture.controller.view_state().await.unwrap();
    assert_eq!(
        state
            .requests
            .iter()
            .map(|r| (r.id.as_str(), r.status, r.submission_key.as_deref()))
            .collect::<Vec<_>>(),
        vec![
            ("first", api::RequestStatus::Interrupted, Some("ack-first")),
            ("second", api::RequestStatus::Failed, None),
        ]
    );
    assert_plan_and_goal(&state);
    let configuration = state.configuration;

    let external = mimir_memory::JsonlSessionStore::with_cwd(
        fixture.temp.path().join("sessions"),
        fixture.temp.path(),
    );
    first.status = Status::Completed;
    external
        .append_entries(
            "visible-entries",
            SessionAppendParent::Active,
            &[SessionAppendItem::PromptCommand(first)],
        )
        .await
        .unwrap();
    let state = fixture.controller.view_state().await.unwrap();
    assert_eq!(state.requests.len(), 2);
    assert_eq!(state.requests[0].id, "first");
    assert_eq!(state.requests[0].status, api::RequestStatus::Completed);
    assert_eq!(
        state.requests[0].submission_key.as_deref(),
        Some("ack-first")
    );
    assert_eq!(state.configuration.provider, configuration.provider);
    assert_eq!(state.configuration.model, configuration.model);
    assert_eq!(state.configuration.reasoning, configuration.reasoning);
    assert_eq!(state.configuration.mode, configuration.mode);
    let branch = fixture
        .controller
        .memory
        .active_leaf_target("visible-entries")
        .await
        .unwrap();
    fixture
        .controller
        .memory
        .move_active_leaf("visible-entries", SessionLeafTarget::Entry(root), None)
        .await
        .unwrap();
    let state = fixture.controller.view_state().await.unwrap();
    assert!(state.requests.is_empty());
    assert!(state.plan.is_none());
    assert!(state.goal.is_none());
    fixture
        .controller
        .memory
        .move_active_leaf("visible-entries", branch, None)
        .await
        .unwrap();
    let state = fixture.controller.view_state().await.unwrap();
    assert_eq!(state.requests[0].status, api::RequestStatus::Completed);
    assert_plan_and_goal(&state);
    fixture.close().await;
}
