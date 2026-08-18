use async_trait::async_trait;
use cersei_memory::JsonlSessionStore;
use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use cersei_types::{
    BuildSubmode, CerseiError, Message, ModeSelectionOrigin, SelectedMode, TurnMode,
};

use crate::{Agent, SessionMode};

struct NoopProvider;

#[async_trait]
impl Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _: &str) -> u64 {
        4096
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
        Err(CerseiError::Provider("noop provider should not run".into()))
    }
}

#[test]
fn session_mode_facade_is_agent_scoped() {
    let first = Agent::builder()
        .provider(NoopProvider)
        .session_id("first")
        .build()
        .expect("first agent should build");
    let second = Agent::builder()
        .provider(NoopProvider)
        .session_id("second")
        .build()
        .expect("second agent should build");

    assert_eq!(first.mode(), SessionMode::Build);
    assert_eq!(first.toggle_plan_mode(), SessionMode::Plan);
    assert_eq!(first.mode(), SessionMode::Plan);
    assert_eq!(second.mode(), SessionMode::Build);

    first.set_mode(SessionMode::Build);
    assert_eq!(first.mode(), SessionMode::Build);
}

#[test]
fn session_mode_facade_preserves_a_compatible_selected_submode() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    let selected = SelectedMode::new(
        TurnMode::Build(BuildSubmode::Investigate),
        ModeSelectionOrigin::Router,
    );
    agent.remember_selected_mode(selected);

    agent.set_mode(SessionMode::Build);

    assert_eq!(agent.selected_mode(), Some(selected));
}

#[tokio::test]
async fn append_message_preserves_loaded_history_shape() {
    let memory = JsonlSessionStore::temporary();
    memory
        .checkpoint(
            "session-a",
            &[Message::assistant("first"), Message::assistant("second")],
            &[],
        )
        .await
        .expect("initial history should checkpoint");

    let agent = Agent::builder()
        .provider(NoopProvider)
        .memory(memory.clone())
        .session_id("session-a")
        .build()
        .expect("agent should build");

    agent
        .append_message(Message::user("next"))
        .await
        .expect("append should not rewrite loaded history");

    let messages = memory
        .load("session-a")
        .await
        .expect("history should load after append");
    let texts = messages
        .iter()
        .map(Message::display_text)
        .collect::<Vec<_>>();

    assert_eq!(texts, ["first", "second", "next"]);
}

#[tokio::test]
async fn projection_restore_retains_terminal_plan_lifecycle_outside_model_messages() {
    let memory = JsonlSessionStore::temporary();
    let artifact =
        cersei_types::PlanArtifactIdentity::new("plan-1", "session-a-plan-1", "Restored Plan");
    let lifecycle_outcome = memory
        .append_entries(
            "session-a",
            cersei_memory::SessionAppendParent::Active,
            &[
                cersei_memory::SessionAppendItem::Message(Message::user("root request")),
                cersei_memory::SessionAppendItem::PlanLifecycle(
                    cersei_memory::SessionPlanLifecycle {
                        artifact: artifact.clone(),

                        notice_kind: cersei_memory::PlanNoticeKind::Submitted,
                        status: cersei_memory::PlanLifecycleStatus::ReviewPending,
                        source_tool_id: Some("submit-1".to_string()),
                    },
                ),
                cersei_memory::SessionAppendItem::PlanLifecycle(
                    cersei_memory::SessionPlanLifecycle {
                        artifact,

                        notice_kind: cersei_memory::PlanNoticeKind::Submitted,
                        status: cersei_memory::PlanLifecycleStatus::Completed,
                        source_tool_id: None,
                    },
                ),
            ],
        )
        .await
        .expect("lifecycle entries should persist");
    let source_boundary = lifecycle_outcome
        .entry_ids
        .first()
        .expect("lifecycle append should have a boundary")
        .clone();
    let source_revision = memory
        .session_revision("session-a")
        .await
        .expect("session revision should load");
    let checkpoint = Message::user("History processor:\ncheckpoint facts");
    memory
        .append_entries(
            "session-a",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::Compaction(
                cersei_memory::SessionCompaction {
                    trigger: cersei_memory::SessionCompactionTrigger::Automatic,
                    source_revision,
                    source_boundary,
                    usage: cersei_types::Usage::default(),
                    messages: vec![checkpoint.clone()],
                },
            )],
        )
        .await
        .expect("checkpoint should persist");
    let projection = memory
        .project_session("session-a", cersei_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");
    assert!(projection.plan_lifecycle.is_none());
    assert_eq!(projection.model_messages, [checkpoint]);

    let public_restore = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    public_restore.restore_session_projection(&projection);
    assert_eq!(
        public_restore
            .latest_plan_lifecycle()
            .expect("latest lifecycle should restore")
            .status,
        cersei_memory::PlanLifecycleStatus::Completed
    );
    public_restore.restore_session_messages(&projection.model_messages);
    assert_eq!(
        public_restore
            .latest_plan_lifecycle()
            .expect("message-only rebuild must not erase plan information")
            .status,
        cersei_memory::PlanLifecycleStatus::Completed
    );

    let runner_restore = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    crate::runner::history::restore_session_projection(&runner_restore, &projection)
        .await
        .expect("runner projection should restore");
    assert_eq!(
        runner_restore
            .latest_plan_lifecycle()
            .expect("runner should retain latest lifecycle")
            .status,
        cersei_memory::PlanLifecycleStatus::Completed
    );
}

#[tokio::test]
async fn timed_out_host_shutdown_keeps_tracked_task_retryable() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    agent
        .runtime
        .tool_runtime
        .record_runtime_observation(cersei_tools::RuntimeObservation::new(
            cersei_tools::RuntimeObservationKind::Tool,
            "test",
            "must survive timeout",
        ));
    let release = std::sync::Arc::new(tokio::sync::Notify::new());
    let task_release = std::sync::Arc::clone(&release);
    agent
        .runtime
        .active_run_tasks
        .lock()
        .push(tokio::spawn(async move { task_release.notified().await }));

    let timed_out = agent.shutdown_for_host(std::time::Duration::ZERO).await;
    assert_eq!(timed_out.cleanup, crate::HostCleanupStatus::TimedOut);
    assert_eq!(agent.runtime.active_run_tasks.lock().len(), 1);
    assert_eq!(agent.runtime.tool_runtime.runtime_observations(8).len(), 1);

    release.notify_one();
    let retried = agent
        .shutdown_for_host(std::time::Duration::from_secs(1))
        .await;
    assert_eq!(retried.cleanup, crate::HostCleanupStatus::Completed);
    assert!(agent.runtime.active_run_tasks.lock().is_empty());
    assert!(
        agent
            .runtime
            .tool_runtime
            .runtime_observations(8)
            .is_empty()
    );
}

#[tokio::test]
async fn failed_tracked_task_is_reported_and_cleanup_remains_retryable() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    agent
        .runtime
        .active_run_tasks
        .lock()
        .push(tokio::spawn(async { panic!("tracked run failure") }));
    while !agent.runtime.active_run_tasks.lock()[0].is_finished() {
        tokio::task::yield_now().await;
    }

    let failed = agent
        .shutdown_for_host(std::time::Duration::from_secs(1))
        .await;
    assert!(matches!(
        failed.cleanup,
        crate::HostCleanupStatus::Failed(_)
    ));
    assert!(agent.runtime.active_run_tasks.lock().is_empty());

    let retried = agent
        .shutdown_for_host(std::time::Duration::from_secs(1))
        .await;
    assert_eq!(retried.cleanup, crate::HostCleanupStatus::Completed);
}

#[tokio::test]
async fn waiting_for_tracked_task_does_not_hold_tracking_lock() {
    let agent = std::sync::Arc::new(
        Agent::builder()
            .provider(NoopProvider)
            .build()
            .expect("agent should build"),
    );
    let release = std::sync::Arc::new(tokio::sync::Notify::new());
    let task_release = std::sync::Arc::clone(&release);
    agent
        .runtime
        .active_run_tasks
        .lock()
        .push(tokio::spawn(async move { task_release.notified().await }));

    let shutdown_agent = std::sync::Arc::clone(&agent);
    let shutdown = tokio::spawn(async move {
        shutdown_agent
            .shutdown_for_host(std::time::Duration::from_secs(1))
            .await
    });
    tokio::task::yield_now().await;

    assert!(agent.runtime.active_run_tasks.try_lock().is_some());
    release.notify_one();
    assert_eq!(
        shutdown.await.expect("shutdown task should join").cleanup,
        crate::HostCleanupStatus::Completed
    );
}
