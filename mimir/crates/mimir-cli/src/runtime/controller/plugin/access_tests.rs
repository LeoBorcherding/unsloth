use super::super::SessionController;
use super::*;
use tokio_util::sync::CancellationToken;

fn controller(
    runtime: &RuntimeHost,
    config: crate::session::SessionConfig,
) -> Arc<SessionController> {
    Arc::new(SessionController::new(
        runtime.clone(),
        crate::runtime::SessionHost::for_test(config),
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ))
}

#[tokio::test]
async fn ambient_handles_subscriptions_and_tools_do_not_own_the_session() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "ambient-access");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let opening = runtime.sessions.reserve(&config.id).unwrap();
    assert!(
        runtime
            .current(&config.id)
            .err()
            .unwrap()
            .contains("not ready")
    );
    let first_controller = controller(&runtime, config.clone());
    let owner = opening.attach(first_controller.clone());
    let another_owner = runtime.open(config.id.clone()).await.unwrap();
    let ambient = runtime.current(&config.id).unwrap();
    let subscription = ambient.subscribe().unwrap();
    let tools = ambient
        .clone()
        .tools(mimir_plugin::ToolCallContext {
            plugin_id: "ambient-test".into(),
            command_invocation: None,
            cancellation: CancellationToken::new(),
            deadline: None,
            parent: None,
        })
        .await
        .unwrap();
    assert_eq!(
        Arc::strong_count(&owner),
        2,
        "ambient access must not acquire ownership"
    );
    owner.release().await.unwrap();
    assert!(
        ambient.subscribe().is_ok(),
        "the remaining explicit owner keeps it live"
    );
    another_owner.release().await.unwrap();
    assert!(first_controller.host.lock().await.is_none());
    assert!(ambient.subscribe().is_err());
    assert!(ambient.snapshot().await.is_err());
    assert!(runtime.current(&config.id).is_err());

    // Keep the old controller allocated to prove incarnation pinning, not merely
    // a failed Weak upgrade. A same-ID reopen must not retarget old capabilities.
    let replacement = controller(&runtime, config.clone());
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(replacement.clone());
    let fresh = runtime.current(&config.id).unwrap();
    assert!(fresh.subscribe().is_ok());
    assert!(ambient.subscribe().is_err());
    assert!(ambient.cancel_request("unknown").await.is_err());
    ambient.cancel_all();
    assert!(!replacement.prompt_cancel.lock().unwrap().is_cancelled());
    drop(tools);
    drop(subscription);
    ambient.release().await.unwrap();
    assert!(fresh.subscribe().is_ok());
    owner.release().await.unwrap();
    assert!(fresh.subscribe().is_err());
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn ambient_mcp_owner_upgrade_is_explicit_and_incarnation_checked() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "ambient-mcp");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let live = controller(&runtime, config.clone());
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(live.clone());
    let ambient = SessionAccess::Ambient(Arc::downgrade(&live));
    let mcp_owner = ambient.owner().unwrap();
    owner.release().await.unwrap();
    assert!(ambient.controller().is_ok());
    mcp_owner.release().await.unwrap();
    assert!(ambient.owner().is_err());
    runtime.shutdown().await.unwrap();
}
