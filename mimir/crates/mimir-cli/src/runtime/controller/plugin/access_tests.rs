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
    let subscription = ambient.subscribe(api::EventDetail::Full).unwrap();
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
        ambient.subscribe(api::EventDetail::Full).is_ok(),
        "the remaining explicit owner keeps it live"
    );
    another_owner.release().await.unwrap();
    assert!(first_controller.host.lock().await.is_none());
    assert!(ambient.subscribe(api::EventDetail::Full).is_err());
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
    assert!(fresh.subscribe(api::EventDetail::Full).is_ok());
    assert!(ambient.subscribe(api::EventDetail::Full).is_err());
    assert!(ambient.cancel_request("unknown").await.is_err());
    ambient.cancel_all();
    assert!(!replacement.prompt_cancel.lock().unwrap().is_cancelled());
    drop(tools);
    drop(subscription);
    ambient.release().await.unwrap();
    assert!(fresh.subscribe(api::EventDetail::Full).is_ok());
    owner.release().await.unwrap();
    assert!(fresh.subscribe(api::EventDetail::Full).is_err());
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

struct LiveSession {
    runtime: RuntimeHost,
    live: Arc<SessionController>,
    owner: Arc<crate::runtime::session_registry::SessionAttachment>,
    access: Arc<dyn PluginSession>,
}

impl LiveSession {
    async fn shutdown(self) {
        drop(self.access);
        self.owner.release().await.unwrap();
        self.runtime.shutdown().await.unwrap();
    }
}

fn live_session(temp: &tempfile::TempDir, id: &str) -> LiveSession {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), id);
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
    let access = runtime.current(&config.id).unwrap();
    LiveSession {
        runtime,
        live,
        owner,
        access,
    }
}

#[tokio::test]
async fn status_matches_snapshot_requests_without_messages() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "status-access");
    let (live, access) = (&session.live, &session.access);
    live.persist_request(
        &mimir_agent::RunInput::new("inspect").with_prompt_command_id("request-1"),
        mimir_memory::PromptCommandStatus::Completed,
    )
    .await
    .unwrap();

    let status = access.status().await.unwrap();
    let snapshot = access.snapshot().await.unwrap();
    assert_eq!(status.requests.len(), 1);
    assert_eq!(status.requests[0].id, "request-1");
    assert_eq!(
        format!(
            "{:?}",
            (
                &status.info,
                &status.configuration,
                &status.active_request,
                &status.requests,
                &status.user_request,
            )
        ),
        format!(
            "{:?}",
            (
                &snapshot.info,
                &snapshot.configuration,
                &snapshot.active_request,
                &snapshot.requests,
                &snapshot.user_request,
            )
        ),
    );
    session.shutdown().await;
}

#[tokio::test]
async fn lifecycle_subscription_skips_deltas_and_display_text() {
    use mimir_plugin::session_observation as observed;
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "lifecycle-access");
    let (live, access) = (&session.live, &session.access);
    let mut full = access.subscribe(api::EventDetail::Full).unwrap();
    let mut lifecycle = access.subscribe(api::EventDetail::Lifecycle).unwrap();
    let observation = |event| {
        api::Event::Observation(mimir_plugin::GuestObservation {
            sequence: 1,
            source: mimir_plugin::GuestObservationSource {
                session_id: "lifecycle-access".into(),
                run_id: "run".into(),
                agent_id: "agent".into(),
                parent_agent_id: None,
                turn: None,
                model_attempt: None,
                tool_call_id: None,
            },
            event,
        })
    };
    live.display("progress text");
    for event in [
        observation(observed::Event::TextDelta(observed::IndexedValue {
            index: 0,
            value: "partial".into(),
        })),
        observation(observed::Event::ToolApprovalSettled("call-1".into())),
        // Context pressure per model request, without messages.
        observation(observed::Event::ModelRequestStarted(
            observed::ModelRequestStarted {
                turn: 1,
                message_count: 12,
                token_estimate: 90_000,
                system_prompt_tokens: 4_000,
                tool_definitions_tokens: 6_000,
                conversation_history_tokens: 70_000,
                tool_results_tokens: 10_000,
                attachments_tokens: 0,
                request_local_guidance: Vec::new(),
                acceptance_pack_ids: Vec::new(),
                workspace_revision: 0,
                current_validation_count: 0,
                stale_validation_count: 0,
                stable_instructions_hash: String::new(),
                tool_schema_hash: String::new(),
                prompt_cache_key_hash: None,
                provider_session_id_hash: None,
            },
        )),
        observation(observed::Event::TokenWarning(observed::TokenWarning {
            pct_used: 91.5,
            state: "warning".into(),
        })),
        api::Event::Resync,
    ] {
        live.api_updates.send(event).unwrap();
    }

    let kind = |event: api::Event| match event {
        api::Event::Display(_) => "display",
        api::Event::Observation(observation) => match observation.event {
            observed::Event::TextDelta(_) => "text-delta",
            observed::Event::ToolApprovalSettled(_) => "approval-settled",
            observed::Event::ModelRequestStarted(_) => "model-request-started",
            observed::Event::TokenWarning(_) => "token-warning",
            _ => "other",
        },
        api::Event::Resync => "resync",
        _ => "other",
    };
    let mut full_kinds = Vec::new();
    for _ in 0..6 {
        full_kinds.push(kind(full.recv().await.unwrap()));
    }
    assert_eq!(
        full_kinds,
        [
            "display",
            "text-delta",
            "approval-settled",
            "model-request-started",
            "token-warning",
            "resync"
        ]
    );
    let mut lifecycle_kinds = Vec::new();
    for _ in 0..4 {
        lifecycle_kinds.push(kind(lifecycle.recv().await.unwrap()));
    }
    assert_eq!(
        lifecycle_kinds,
        [
            "approval-settled",
            "model-request-started",
            "token-warning",
            "resync"
        ]
    );
    assert!(lifecycle.try_recv().is_err(), "nothing else was queued");
    session.shutdown().await;
}

#[tokio::test]
async fn plugin_release_records_parent_cancelled() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "plugin-release");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let mut host = crate::runtime::SessionHost::for_test(config.clone());
    let started = Arc::new(tokio::sync::Notify::new());
    host.session.attach_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(
                mimir_test_support::PendingProvider::signalling(Arc::clone(&started))
                    .with_context_window(32_768),
            )
            .session_id(&config.id)
            .shared_memory(host.memory.clone())
            .build()
            .unwrap(),
    ));
    let live = Arc::new(SessionController::new(
        runtime.clone(),
        host,
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ));
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(live.clone());
    let session: Arc<dyn PluginSession> = Arc::new(SessionAccess::Owned(owner));
    live.submit(
        mimir_agent::RunInput::new("wait for the plugin"),
        super::super::InputDelivery::Start,
    )
    .await
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), started.notified())
        .await
        .unwrap();

    session.release().await.unwrap();

    let projection = live.projection().await.unwrap();
    let run = projection.run_lifecycle.as_ref().unwrap();
    assert_eq!(
        run.terminal_cause,
        Some(mimir_types::ExecutionTerminalCause::ParentCancelled)
    );
    assert_eq!(run.status, mimir_memory::RunLifecycleStatus::Interrupted);
    runtime.shutdown().await.unwrap();
}
