use async_trait::async_trait;
use mimir_memory::JsonlSessionStore;
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_types::{BuildSubmode, Message, MimirError, ModeSelectionOrigin, SelectedMode, TurnMode};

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

    async fn complete(&self, _: CompletionRequest) -> mimir_types::Result<CompletionStream> {
        Err(MimirError::Provider("noop provider should not run".into()))
    }
}

#[tokio::test]
async fn frontend_stream_observers_receive_only_their_activity() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    let first = agent.event_emitter().new_activity();
    let second = agent.event_emitter().new_activity();
    let (first_tx, mut first_rx) = tokio::sync::mpsc::unbounded_channel();
    let (second_tx, mut second_rx) = tokio::sync::mpsc::unbounded_channel();
    let _first_registration = agent.observe_stream(&first.activity_id(), first_tx);
    let _second_registration = agent.observe_stream(&second.activity_id(), second_tx);

    first.emit(crate::events::SessionEvent::Run(
        crate::events::RunEvent::Status("first".to_string()),
    ));
    second.emit(crate::events::SessionEvent::Run(
        crate::events::RunEvent::Error("second".to_string()),
    ));
    agent.observation_broker().drain().await;

    assert!(matches!(
        first_rx.try_recv(),
        Ok(crate::events::SessionEvent::Run(crate::events::RunEvent::Status(status)))
            if status == "first"
    ));
    assert!(first_rx.try_recv().is_err());
    assert!(matches!(
        second_rx.try_recv(),
        Ok(crate::events::SessionEvent::Run(crate::events::RunEvent::Error(error)))
            if error == "second"
    ));
    assert!(second_rx.try_recv().is_err());
}

#[tokio::test]
async fn terminal_observation_closes_frontend_stream_with_registration_retained() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    let activity = agent.event_emitter().new_activity();
    let (stream_tx, mut stream_rx) = tokio::sync::mpsc::unbounded_channel();
    let _registration = agent.observe_stream(&activity.activity_id(), stream_tx);

    activity.emit(crate::events::SessionEvent::Run(
        crate::events::RunEvent::Error("terminal".to_string()),
    ));
    agent.observation_broker().drain().await;

    assert!(matches!(
        stream_rx.recv().await,
        Some(crate::events::SessionEvent::Run(crate::events::RunEvent::Error(error)))
            if error == "terminal"
    ));
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(1), stream_rx.recv())
            .await
            .expect("terminal frontend stream must disconnect")
            .is_none()
    );
}

#[tokio::test]
async fn paused_frontend_stream_does_not_stall_other_observers_or_barrier() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    let activity = agent.event_emitter().new_activity();
    let (stream_tx, mut stream_rx) = tokio::sync::mpsc::unbounded_channel();
    let _stream_registration = agent.observe_stream(&activity.activity_id(), stream_tx);
    let observed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let _healthy_registration =
        agent
            .observation_broker()
            .observe(crate::ObservationOwner::native("healthy"), {
                let observed = std::sync::Arc::clone(&observed);
                move |_| {
                    let observed = std::sync::Arc::clone(&observed);
                    async move {
                        observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok(())
                    }
                }
            });

    for index in 0..600 {
        activity.emit(crate::events::SessionEvent::Run(
            crate::events::RunEvent::Status(format!("event-{index}")),
        ));
    }
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        agent.observation_broker().drain(),
    )
    .await
    .expect("a paused frontend must not stall broker progress");

    assert_eq!(observed.load(std::sync::atomic::Ordering::SeqCst), 600);
    assert_eq!(
        std::iter::from_fn(|| stream_rx.try_recv().ok()).count(),
        600
    );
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
        mimir_types::PlanArtifactIdentity::new("plan-1", "session-a-plan-1", "Restored Plan");
    let lifecycle_outcome = memory
        .append_entries(
            "session-a",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user("root request")),
                mimir_memory::SessionAppendItem::PlanLifecycle(
                    mimir_memory::SessionPlanLifecycle {
                        artifact: artifact.clone(),

                        notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                        status: mimir_memory::PlanLifecycleStatus::ReviewPending,
                        source_tool_id: Some("submit-1".to_string()),
                    },
                ),
                mimir_memory::SessionAppendItem::PlanLifecycle(
                    mimir_memory::SessionPlanLifecycle {
                        artifact,

                        notice_kind: mimir_memory::PlanNoticeKind::Submitted,
                        status: mimir_memory::PlanLifecycleStatus::Completed,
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
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Compaction(
                mimir_memory::SessionCompaction {
                    trigger: mimir_memory::SessionCompactionTrigger::Automatic,
                    source_revision,
                    source_boundary,
                    usage: mimir_types::Usage::default(),
                    messages: vec![checkpoint.clone()],
                },
            )],
        )
        .await
        .expect("checkpoint should persist");
    let projection = memory
        .project_session("session-a", mimir_memory::SessionLeafTarget::Default)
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
        mimir_memory::PlanLifecycleStatus::Completed
    );
    public_restore.restore_session_messages(&projection.model_messages);
    assert_eq!(
        public_restore
            .latest_plan_lifecycle()
            .expect("message-only rebuild must not erase plan information")
            .status,
        mimir_memory::PlanLifecycleStatus::Completed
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
        mimir_memory::PlanLifecycleStatus::Completed
    );
}

#[tokio::test]
async fn timed_out_host_shutdown_keeps_tracked_task_retryable() {
    let agent = Agent::builder()
        .provider(NoopProvider)
        .build()
        .expect("agent should build");
    agent.runtime.tools.tool_runtime.record_runtime_observation(
        mimir_tools::RuntimeObservation::new(
            mimir_tools::RuntimeObservationKind::Tool,
            "test",
            "must survive timeout",
        ),
    );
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
    assert_eq!(
        agent
            .runtime
            .tools
            .tool_runtime
            .runtime_observations(8)
            .len(),
        1
    );

    release.notify_one();
    let retried = agent
        .shutdown_for_host(std::time::Duration::from_secs(1))
        .await;
    assert_eq!(retried.cleanup, crate::HostCleanupStatus::Completed);
    assert!(agent.runtime.active_run_tasks.lock().is_empty());
    assert!(
        agent
            .runtime
            .tools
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
