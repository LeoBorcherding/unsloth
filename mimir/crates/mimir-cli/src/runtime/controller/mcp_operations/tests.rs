mod lifetime;

use super::*;
use mimir_plugin::session_control::PluginSession;
use std::time::Duration;

fn fixture() -> (Arc<SessionController>, tempfile::TempDir) {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "mcp-operations");
    config.agent_dir = temp.path().join("agent");
    config.dir = temp.path().join("sessions");
    config.project_trusted = true;
    std::fs::create_dir_all(&config.agent_dir).unwrap();
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        crate::runtime::SessionFrontend::Headless,
    );
    let mut host = crate::runtime::SessionHost::for_test(config.clone());
    host.mcp =
        crate::mcp::McpRuntime::load_for_session(&config.agent_dir, &config.cwd, true, vec![])
            .unwrap()
            .0;
    (
        Arc::new(SessionController::new(
            runtime,
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        )),
        temp,
    )
}
fn id() -> String {
    uuid::Uuid::new_v4().to_string()
}
async fn refused(controller: &Arc<SessionController>) {
    // Dropping a prior prompt lease intentionally cancels its token. Refusal
    // must preserve that existing state, not reset or additionally cancel it.
    let cancelled_before = controller.prompt_cancel.lock().unwrap().is_cancelled();
    for kind in [
        api::McpOperationKind::Apply,
        api::McpOperationKind::Reconnect,
    ] {
        let operation = id();
        assert!(matches!(
            controller
                .request_mcp_operation(operation.clone(), kind, None)
                .await,
            Err(api::McpError::Busy(_))
        ));
        assert!(
            controller.mcp_operation(&operation).is_none(),
            "refusals are not admitted failed operations"
        );
        assert_eq!(
            controller.prompt_cancel.lock().unwrap().is_cancelled(),
            cancelled_before,
            "busy refusal must never mutate cancellation"
        );
    }
}

#[tokio::test]
async fn busy_requests_queues_questions_and_command_cleanup_are_not_cancelled() {
    let (controller, _temp) = fixture();
    let lease = controller.acquire_prompt().unwrap();
    refused(&controller).await;
    drop(lease);
    let input = mimir_agent::RunInput::new("queued").with_prompt_command_id("queued");
    controller
        .follow_ups
        .push(crate::session::QueuedFollowUp::new("queued".into(), input));
    refused(&controller).await;
    assert_eq!(controller.follow_ups.ids(), ["queued"]);
    // Independent fixture proves an unanswered native question fences apply.
    let (question_controller, _question_temp) = fixture();
    let state = question_controller.tool_runtime.state();
    let pending = state.begin_ask_user(vec![]).unwrap();
    let question = pending.request().id.clone();
    refused(&question_controller).await;
    assert_eq!(state.pending_user_request().unwrap().id, question);
    drop(pending);
    let _boundary = question_controller.host_operation.lock().await;
    refused(&question_controller).await;
}

#[tokio::test]
async fn busy_tool_child_and_direct_mcp_admission_fences_are_reused() {
    let (controller, _temp) = fixture();
    let tools = controller.tool_runtime.try_configuration_guard().unwrap();
    refused(&controller).await;
    drop(tools);
    let children = controller.subagents();
    let child = children.try_configuration_guard().unwrap();
    refused(&controller).await;
    drop(child);
    let direct = controller.mcp.try_configuration_guard().unwrap();
    refused(&controller).await;
    drop(direct);
    let configuration = controller.mcp.try_management_guard().unwrap();
    refused(&controller).await;
    drop(configuration);
    let completed = controller
        .request_mcp_operation(id(), api::McpOperationKind::Apply, None)
        .await
        .unwrap();
    assert_eq!(completed.status, api::McpOperationStatus::Completed);
}

#[tokio::test]
async fn exact_inspection_is_read_only_and_retained_ids_deduplicate_not_retarget() {
    let (controller, _temp) = fixture();
    let session = super::super::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let unknown = id();
    let before = controller.quiescence().unwrap();
    assert!(
        session
            .mcp_inspect_operation(unknown)
            .unwrap()
            .operation
            .is_none()
    );
    assert_eq!(before.epoch, controller.quiescence().unwrap().epoch);
    let operation = id();
    let first = session.mcp_apply(operation.clone()).await.unwrap();
    let repeated = session.mcp_apply(operation.clone()).await.unwrap();
    assert_eq!(first.operation_id, repeated.operation_id);
    assert_eq!(first.applied_revision, repeated.applied_revision);
    assert_eq!(
        session
            .mcp_inspect_operation(operation.clone())
            .unwrap()
            .operation
            .unwrap()
            .status,
        api::McpOperationStatus::Completed
    );
    assert!(matches!(
        session.mcp_reconnect(operation.clone(), None).await,
        Err(api::McpError::Conflict(_))
    ));
    for _ in 0..16 {
        session.mcp_apply(id()).await.unwrap();
    }
    assert!(
        session
            .mcp_inspect_operation(operation)
            .unwrap()
            .operation
            .is_none()
    );
    assert!(matches!(
        session.mcp_apply("not-an-id".into()).await,
        Err(api::McpError::Invalid(_))
    ));
    controller.shutdown().await.unwrap();
    assert!(matches!(
        session.mcp_inspect_operation(id()),
        Err(api::McpError::Closed)
    ));
}

#[tokio::test]
async fn saved_revision_is_distinct_and_partial_invalid_apply_has_no_complete_applied_revision() {
    let (controller, temp) = fixture();
    let before = mcp_config::inventory(&controller);
    assert_eq!(
        before.applied_revision.as_deref(),
        Some(before.saved_revision.as_str())
    );
    let path = temp.path().join("agent/mcp.json");
    let raw =
        r#"{"mcpServers":{"private-server":{"command":"","args":["secret-operation-argument"]}}}"#;
    std::fs::write(&path, raw).unwrap();
    let saved = mcp_config::inventory(&controller);
    assert_ne!(saved.saved_revision, before.saved_revision);
    assert_ne!(
        saved.applied_revision.as_deref(),
        Some(saved.saved_revision.as_str())
    );
    let operation = controller
        .request_mcp_operation(id(), api::McpOperationKind::Apply, None)
        .await
        .unwrap();
    assert_eq!(operation.status, api::McpOperationStatus::Failed);
    assert!(operation.applied_revision.is_none());
    assert!(
        !operation
            .error
            .unwrap()
            .contains("secret-operation-argument")
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn lost_apply_reply_stays_running_then_failed_and_shutdown_awaits_it() {
    let (controller, temp) = fixture();
    // A real silent peer keeps initialization in progress until the native deadline.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "http://{}/mcp?secret=lost-result",
        listener.local_addr().unwrap()
    );
    let peer = tokio::spawn(async move {
        use tokio::io::AsyncReadExt;
        let (mut socket, _) = mimir_test_support::accept_request(&listener).await;
        let mut buffer = [0; 4096];
        while socket.read(&mut buffer).await.unwrap_or(0) != 0 {}
    });
    std::fs::write(temp.path().join("agent/mcp.json"), serde_json::json!({"mcpServers":{"hung":{"transport":"http","url":url,"connectTimeoutMs":500}}}).to_string()).unwrap();
    let operation = id();
    let caller = controller.clone();
    let requested = operation.clone();
    let reply = tokio::spawn(async move {
        caller
            .request_mcp_operation(requested, api::McpOperationKind::Apply, None)
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), async {
        while controller.mcp_operation(&operation).is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        controller.mcp_operation(&operation).unwrap().status,
        api::McpOperationStatus::Running
    );
    reply.abort();
    assert_eq!(
        controller
            .request_mcp_operation(operation.clone(), api::McpOperationKind::Apply, None)
            .await
            .unwrap()
            .status,
        api::McpOperationStatus::Running
    );
    refused(&controller).await;
    // Saving while connection/application is pending must not relabel installed
    // definitions with the newer desired source revision.
    std::fs::write(temp.path().join("agent/mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    let changed_revision = mcp_config::inventory(&controller).saved_revision;
    let shutdown_controller = controller.clone();
    let mut shutdown = tokio::spawn(async move { shutdown_controller.shutdown().await });
    assert!(
        tokio::time::timeout(Duration::from_millis(30), &mut shutdown)
            .await
            .is_err()
    );
    tokio::time::timeout(Duration::from_secs(10), shutdown)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let record = controller.mcp_operation(&operation).unwrap();
    assert_eq!(record.status, api::McpOperationStatus::Failed);
    assert_eq!(
        record.applied_revision.as_deref(),
        Some(record.saved_revision.as_str())
    );
    assert_ne!(
        record.applied_revision.as_deref(),
        Some(changed_revision.as_str())
    );
    assert!(!record.error.unwrap().contains("lost-result"));
    tokio::time::timeout(Duration::from_secs(5), peer)
        .await
        .unwrap()
        .unwrap();
}
