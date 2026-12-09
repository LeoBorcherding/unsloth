//! Goal withdrawal must reclaim exited children without frontend participation.
use super::*;
use crate::runtime::controller::SessionController;

async fn completed_goal_child(
    runs: &SubagentRuns,
    goal: &mimir_types::GoalContext,
    tools: Option<Arc<mimir_agent::ToolExecutionRuntime>>,
) -> (String, std::sync::Weak<Agent>) {
    runs.set_builder(move |_| {
        let tools = tools.clone();
        async move {
            let mut builder = Agent::builder()
                .provider(RepeatingTextProvider::new("done", StopReason::EndTurn))
                .model("test-model");
            if let Some(tools) = tools {
                builder = builder.tool_runtime(tools);
            }
            builder
                .build()
                .map(Arc::new)
                .map_err(|error| error.to_string())
        }
    });
    let mut owned = launch("goal retirement", true, 10);
    owned.attempt.parent_context.task_intent = TaskIntent::Goal { goal: goal.clone() };
    let id = runs.launch(owned).unwrap().id;
    assert_eq!(
        wait_outcome(runs, &id).await.snapshot.status,
        SubagentRunStatus::Completed
    );
    let agent = runs
        .retained_agent_probe_for_memory_diagnostic(&id)
        .unwrap();
    // The completed driver's own retirement drain must have finished first.
    wait_for_agent_owner_count(&agent, 1).await;
    (id, agent)
}

#[tokio::test(start_paused = true)]
async fn goal_retirement_retains_recovery_after_cancellation_and_timeout() {
    let runs = SubagentRuns::new("goal-recovery", 1, |_| {});
    let goal = mimir_types::GoalContext::new(mimir_types::GoalId::new("goal-recovery"), None);
    let tools = Arc::new(
        mimir_agent::ToolExecutionRuntime::new(
            std::env::current_dir().unwrap(),
            "goal-recovery",
            None,
            None,
        )
        .unwrap(),
    );
    let (id, agent) = completed_goal_child(&runs, &goal, Some(tools.clone())).await;
    assert!(runs.completion_is_pending(&id));
    let held = tools.try_configuration_guard().unwrap();
    let mut settlement = Box::pin(runs.settle_goal(&goal.id));
    assert!(futures::poll!(settlement.as_mut()).is_pending());
    assert!(!warm_handles(&runs).contains(&id));
    assert!(!runs.completion_is_pending(&id));
    assert_eq!(runs.inner.state.lock().unwrap().retiring_agents.len(), 1);
    drop(settlement);
    assert!(
        agent.upgrade().is_some(),
        "cancellation must retain recovery ownership"
    );

    let error = runs.settle_goal(&goal.id).await.unwrap_err();
    assert!(error.contains("TimedOut"), "{error}");
    assert!(
        agent.upgrade().is_some(),
        "timeout must retain recovery ownership"
    );
    assert_eq!(runs.inner.state.lock().unwrap().retiring_agents.len(), 1);
    drop(held);
    assert!(
        tools.try_configuration_guard().is_err(),
        "retirement closes admission permanently"
    );
    assert_eq!(runs.settle_goal(&goal.id).await.unwrap(), 0);
    assert!(agent.upgrade().is_none());
    assert!(runs.inner.state.lock().unwrap().retiring_agents.is_empty());
    assert_eq!(
        runs.outcome(&id).unwrap().unwrap().result.as_deref(),
        Some("done")
    );
}

#[derive(Clone, Default)]
struct GoalExitProvider {
    entered: Arc<Notify>,
    fail: CancellationToken,
}

#[async_trait]
impl Provider for GoalExitProvider {
    fn name(&self) -> &'static str {
        "goal-exit"
    }
    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }
    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..ProviderCapabilities::default()
        }
    }
    async fn complete(&self, _: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        self.entered.notify_one();
        self.fail.cancelled().await;
        Err(mimir_types::MimirError::Provider(
            "goal provider failed".into(),
        ))
    }
}

fn goal_controller() -> (
    tempfile::TempDir,
    Arc<SessionController>,
    mimir_types::GoalContext,
    GoalExitProvider,
) {
    let temp = tempfile::tempdir().unwrap();
    let mut config = SessionConfig::with_id(temp.path(), "controller-goal-retirement");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = crate::runtime::SessionHost::for_test(config.clone());
    let provider = GoalExitProvider::default();
    host.session.attach_agent(Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .model("test-model")
            .session_id(&config.id)
            .shared_memory(host.memory.clone())
            .build()
            .unwrap(),
    ));
    let crate::goal::GoalAction::Start(goal) = host
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "finish goal".into(),
                done_when: Vec::new(),
                duration: None,
            },
            Some(mimir_agent::RunInput::new("finish goal")),
            None,
            None,
        )
        .unwrap()
    else {
        panic!("expected prepared goal")
    };
    host.session.commit_goal(goal);
    let goal = host.session.goal_context().unwrap();
    let controller = Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    (temp, controller, goal, provider)
}

#[tokio::test]
async fn controller_goal_errors_and_cancellation_reclaim_exited_children_without_tui() {
    for exit in ["error", "frontend-cancel", "manual-cancel"] {
        let (_temp, controller, goal, provider) = goal_controller();
        let runs = controller.subagents();
        let (id, agent) = completed_goal_child(&runs, &goal, None).await;
        let lease = controller.acquire_prompt().unwrap();
        let cancel = lease.cancellation_token();
        let completion = lease.spawn(
            mimir_agent::RunInput::new("continue")
                .with_task_intent(TaskIntent::Goal { goal: goal.clone() }),
            None,
            None,
        );
        tokio::time::timeout(TEST_TIMEOUT, provider.entered.notified())
            .await
            .unwrap();
        let cancellation_cleanup = match exit {
            "error" => {
                provider.fail.cancel();
                None
            }
            "frontend-cancel" => {
                cancel.cancel();
                None
            }
            "manual-cancel" => {
                let cancellation = controller.begin_user_cancel().unwrap();
                Some(tokio::spawn(cancellation.settle()))
            }
            _ => unreachable!(),
        };
        let completion = tokio::time::timeout(TEST_TIMEOUT, completion)
            .await
            .unwrap()
            .unwrap();
        if exit == "error" {
            assert!(
                completion
                    .outcome
                    .as_ref()
                    .unwrap_err()
                    .to_string()
                    .contains("goal provider failed")
            );
        } else {
            assert_eq!(
                completion.outcome.as_ref().unwrap().stop_reason,
                StopReason::Cancelled
            );
        }
        assert_eq!(
            goal.controller.snapshot().unwrap().phase,
            mimir_types::GoalPhase::Paused
        );
        assert!(
            agent.upgrade().is_none(),
            "{exit} retained an exited goal child"
        );
        assert!(!runs.completion_is_pending(&id));
        assert_eq!(
            runs.outcome(&id).unwrap().unwrap().result.as_deref(),
            Some("done")
        );
        drop(completion);
        if let Some(cleanup) = cancellation_cleanup {
            cleanup.await.unwrap().unwrap();
        }
        controller.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn controller_goal_persistence_failure_still_reclaims_exited_children() {
    let (temp, controller, goal, _provider) = goal_controller();
    let runs = controller.subagents();
    let (id, agent) = completed_goal_child(&runs, &goal, None).await;
    let sessions = temp.path().join("sessions");
    let saved = temp.path().join("saved-sessions");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::rename(&sessions, &saved).unwrap();
    std::fs::write(&sessions, "not a directory").unwrap();
    let result = controller
        .execute_goal(crate::commands::GoalCommand::Pause, None, None)
        .await;
    std::fs::remove_file(&sessions).unwrap();
    std::fs::rename(&saved, &sessions).unwrap();
    let Err(error) = result else {
        panic!("persistence should fail")
    };
    assert!(
        error.to_string().contains("failed to persist goal command"),
        "{error}"
    );
    assert!(agent.upgrade().is_none());
    assert!(!runs.completion_is_pending(&id));
    controller.shutdown().await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn controller_goal_cleanup_failure_is_reported_and_retryable() {
    let (_temp, controller, goal, _provider) = goal_controller();
    let tools = Arc::new(
        mimir_agent::ToolExecutionRuntime::new(
            std::env::current_dir().unwrap(),
            "goal-command-recovery",
            None,
            None,
        )
        .unwrap(),
    );
    let runs = controller.subagents();
    let (_, agent) = completed_goal_child(&runs, &goal, Some(tools.clone())).await;
    let held = tools.try_configuration_guard().unwrap();
    let result = controller
        .execute_goal(crate::commands::GoalCommand::Clear, None, None)
        .await;
    let Err(error) = result else {
        panic!("cleanup should time out")
    };
    assert!(
        error.to_string().contains("Subagent retirement incomplete"),
        "{error}"
    );
    assert!(agent.upgrade().is_some());
    let lease = controller.acquire_prompt().unwrap();
    lease.cancellation_token().cancel();
    let completion = lease
        .run(mimir_agent::RunInput::new(
            "cancelled with recovery pending",
        ))
        .await
        .unwrap();
    assert!(
        completion
            .outcome
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("Subagent retirement incomplete"),
        "cancellation is not proof that cleanup settled"
    );
    assert!(agent.upgrade().is_some());
    drop(completion);
    drop(held);
    // Finalization must retry even after the terminal goal ID was consumed.
    let lease = controller.acquire_prompt().unwrap();
    lease.cancellation_token().cancel();
    let completion = lease
        .run(mimir_agent::RunInput::new("cancelled before execution"))
        .await
        .unwrap();
    assert_eq!(
        completion.outcome.as_ref().unwrap().stop_reason,
        StopReason::Cancelled
    );
    assert!(agent.upgrade().is_none());
    drop(completion);
    controller.shutdown().await.unwrap();
}
