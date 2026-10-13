//! Native all-hosted-session admission, independently of frontend DTOs.
use super::*;
use mimir_plugin::session_control::SessionError;

fn attach(
    runtime: &RuntimeHost,
    path: &std::path::Path,
    id: &str,
) -> Arc<crate::runtime::session_registry::SessionAttachment> {
    runtime
        .sessions
        .reserve(id)
        .unwrap()
        .attach(controller(runtime, path, id))
}

fn controller(runtime: &RuntimeHost, path: &std::path::Path, id: &str) -> Arc<SessionController> {
    let mut config = crate::session::SessionConfig::with_id(path, id);
    config.dir = path.join("sessions");
    config.agent_dir = path.join("agent");
    Arc::new(SessionController::new(
        runtime.clone(),
        SessionHost::for_test(config),
        Arc::new(StdMutex::new(CancellationToken::new())),
    ))
}

fn runtime(path: &std::path::Path) -> RuntimeHost {
    RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(path),
        crate::runtime::SessionFrontend::Headless,
    )
}

#[tokio::test]
async fn idle_restart_rejects_a_held_sdk_tool_snapshot_before_host_cleanup() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    let owner = attach(&runtime, temp.path(), "held-tool-snapshot");
    // The broker and pinned generation are the same ones retained by SDK tool
    // snapshots. No fresh SessionAccess check occurs when a held snapshot invokes.
    let broker = mimir_agent::ToolInvocationBroker::for_session(
        owner.controller.tool_catalog.view(),
        owner.controller.tool_interception.clone(),
        owner.controller.tool_runtime.clone(),
        mimir_agent::SessionMode::Build,
    );
    let tool = broker.snapshot().get("write_file").unwrap().clone();
    let context = owner
        .controller
        .tool_runtime
        .context(CancellationToken::new(), mimir_tools::Extensions::default());
    let marker = temp.path().join("must-not-write.txt");
    // Stall awaited host cleanup so the test exercises the precise interval
    // after idle reservation guards drop, before ToolExecutionRuntime shutdown.
    let host = owner.controller.host.lock().await;
    let mut drain = Box::pin(runtime.sessions.drain(true));
    assert!(futures::poll!(drain.as_mut()).is_pending());
    let result = Box::pin(broker.invoke(
        tool,
        serde_json::json!({
            "path": marker, "content": "late side effect"
        }),
        context,
    ))
    .await;
    let side_effect = marker.exists();
    drop(host);
    drain.await.unwrap();
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
    assert!(
        !side_effect,
        "held SDK snapshot executed after native retirement admission"
    );
    assert!(
        result.is_error,
        "retired snapshot must be rejected: {}",
        result.content
    );
}

#[tokio::test]
async fn restart_refuses_native_queued_work_without_a_running_root() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    let owner = attach(&runtime, temp.path(), "queued");
    owner
        .controller
        .follow_ups
        .push(crate::session::QueuedFollowUp::new(
            "queued-request".into(),
            RunInput::new("queued native input").with_prompt_command_id("queued-request"),
        ));
    assert!(!owner.controller.is_busy());
    assert!(matches!(
        runtime.sessions.drain(true).await,
        Err(SessionError::Busy(_))
    ));
    assert!(owner.controller.follow_ups.contains("queued-request"));
    owner
        .controller
        .follow_ups
        .remove("queued-request")
        .unwrap();
    runtime.sessions.drain(true).await.unwrap();
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn restart_refuses_an_unattached_busy_owner_without_partial_retirement() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    // Neither owner is in a product frontend's attachment map. Native owns scope.
    let first = attach(&runtime, temp.path(), "first");
    let second = attach(&runtime, temp.path(), "second");
    let work = second.controller.acquire_prompt().unwrap();
    assert!(matches!(
        runtime.sessions.drain(true).await,
        Err(SessionError::Busy(_))
    ));
    assert!(!work.cancellation_token().is_cancelled());
    assert!(runtime.sessions.get("first").is_some());
    assert!(runtime.sessions.get("second").is_some());
    assert!(
        first.controller.acquire_prompt().is_ok(),
        "refusal releases every idle reservation"
    );
    drop(work);
    let ids = runtime.sessions.drain(true).await.unwrap();
    assert_eq!(ids, ["first", "second"]);
    assert!(first.controller.acquire_prompt().is_err());
    assert!(second.controller.acquire_prompt().is_err());
    assert!(runtime.sessions.reserve("successor").is_err());
    first.release().await.unwrap();
    second.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn restart_refuses_pending_question_even_without_a_root_request() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    let owner = attach(&runtime, temp.path(), "question");
    let tools = owner.controller.tool_runtime.state();
    let wait = tools
        .begin_ask_user(vec![mimir_tools::ask_user::AskUserQuestion {
            id: "choice".into(),
            prompt: "Proceed?".into(),
            allow_multiple: false,
            options: Vec::new(),
        }])
        .unwrap();
    assert!(
        !owner.controller.is_busy(),
        "question has an independent native owner"
    );
    assert!(matches!(
        runtime.sessions.drain(true).await,
        Err(SessionError::Busy(_))
    ));
    assert!(
        tools.pending_user_request().is_some(),
        "refusal cannot answer or cancel a question"
    );
    drop(wait);
    runtime.sessions.drain(true).await.unwrap();
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn restart_refuses_native_opening_and_leaves_admission_open() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    let opening = runtime.sessions.reserve("opening").unwrap();
    assert!(matches!(
        runtime.sessions.drain(true).await,
        Err(SessionError::Busy(_))
    ));
    let concurrent = runtime.sessions.reserve("concurrent").unwrap();
    drop(opening);
    drop(concurrent);
    assert!(runtime.sessions.drain(true).await.unwrap().is_empty());
    assert!(runtime.sessions.reserve("after-drain").is_err());
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn shutdown_seals_an_incarnation_published_by_an_already_reserved_open() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    let opening = runtime.sessions.reserve("opening").unwrap();
    let coming = controller(&runtime, temp.path(), "opening");
    let mut drain = Box::pin(runtime.sessions.drain(false));
    assert!(futures::poll!(drain.as_mut()).is_pending());
    let owner = opening.attach(coming);
    assert!(owner.controller.acquire_prompt().is_err());
    assert_eq!(drain.await.unwrap(), ["opening"]);
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn shutdown_waits_for_opening_and_seals_admission_before_acknowledgment() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = runtime(temp.path());
    let owner = attach(&runtime, temp.path(), "active");
    let work = owner.controller.acquire_prompt().unwrap();
    let opening = runtime.sessions.reserve("opening").unwrap();
    let mut drain = Box::pin(runtime.sessions.drain(false));
    assert!(futures::poll!(drain.as_mut()).is_pending());
    assert!(runtime.sessions.reserve("successor").is_err());
    assert!(
        work.cancellation_token().is_cancelled(),
        "opening cannot delay cancellation of already hosted work"
    );
    assert!(
        owner
            .controller
            .prepare_submission(
                RunInput::new("must not queue"),
                InputDelivery::FollowUp,
                "successor".into(),
            )
            .is_err(),
        "retained adapters cannot admit work while shutdown waits for opening"
    );
    drop(work);
    drop(opening);
    assert_eq!(drain.await.unwrap(), ["active", "opening"]);
    owner.release().await.unwrap();
    runtime.shutdown().await.unwrap();
}
