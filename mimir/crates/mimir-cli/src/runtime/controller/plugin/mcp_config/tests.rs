use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHost};
use crate::session::SessionConfig;
use serde_json::{Value, json};

fn fixture(trust: bool) -> (tempfile::TempDir, Arc<SessionController>) {
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("project");
    std::fs::create_dir_all(project.join(".mimir")).unwrap();
    let mut config = SessionConfig::with_id(&project, "mcp-settings-test");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    config.project_trusted = trust;
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let mcp =
        crate::mcp::McpRuntime::load_for_session(&config.agent_dir, &config.cwd, trust, Vec::new())
            .unwrap()
            .0;
    let mut host = SessionHost::for_test(config);
    host.mcp = mcp;
    let controller = Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(Mutex::new(tokio_util::sync::CancellationToken::new())),
    ));
    (temp, controller)
}
fn workspace(controller: &SessionController) -> String {
    inventory(controller)
        .documents
        .into_iter()
        .rev()
        .find(|doc| matches!(doc.scope, api::McpScope::Workspace))
        .unwrap()
        .source
}
fn write(controller: &SessionController, value: &Value) {
    std::fs::write(
        controller.cwd.join(".mimir/mcp.json"),
        serde_json::to_vec(value).unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn scoped_inventory_is_redacted_and_trust_is_native() {
    let (_temp, controller) = fixture(false);
    write(
        &controller,
        &json!({"mcpServers":{"docs":{"command":"command-secret","args":["argument-secret"],"env":{"TOKEN":"credential-secret"},"enabled":false}}}),
    );
    let snapshot = inventory(&controller);
    let encoded = serde_json::to_string(&snapshot).unwrap();
    for secret in ["command-secret", "argument-secret", "credential-secret"] {
        assert!(!encoded.contains(secret));
    }
    let document = snapshot
        .documents
        .iter()
        .rev()
        .find(|doc| matches!(doc.scope, api::McpScope::Workspace))
        .unwrap();
    assert!(!document.writable);
    assert!(
        snapshot.entries.iter().any(|entry| entry.name == "docs"
            && matches!(entry.state, api::McpConfigState::TrustBlocked))
    );
    assert!(matches!(
        begin(&controller, &document.source, "docs"),
        Err(api::McpError::Denied(_))
    ));
    assert!(matches!(
        begin(&controller, "/arbitrary/path", "docs"),
        Err(api::McpError::NotFound(_))
    ));
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn saved_revision_keeps_native_snapshot_and_never_applies_or_cancels() {
    let (_temp, controller) = fixture(true);
    write(
        &controller,
        &json!({"keep":"unknown-field","mcpServers":{"docs":{"command":"old","enabled":false}}}),
    );
    let target = workspace(&controller);
    let first = begin(&controller, &target, "docs").unwrap();
    let second = begin(&controller, &target, "docs").unwrap();
    let (original, _) = first.read().unwrap();
    let (other, _) = second.read().unwrap();
    let before = controller.mcp.status();
    let (saved, saved_json) = first
        .save(&original.revision, r#"{"command":"new-secret"}"#)
        .unwrap();
    let inventory = inventory(&controller);
    assert_ne!(saved.revision, original.revision);
    assert!(matches!(
        saved.configured_state,
        Some(api::McpConfigState::Enabled)
    ));
    assert_eq!(
        serde_json::from_str::<Value>(&saved_json).unwrap()["command"],
        "new-secret"
    );
    assert!(matches!(
        first.save(&original.revision, "null"),
        Err(api::McpError::Conflict(_))
    ));
    assert!(matches!(
        second.save(&other.revision, "null"),
        Err(api::McpError::Conflict(_))
    ));
    assert_eq!(first.read().unwrap().0.revision, saved.revision);
    assert_eq!(second.read().unwrap().0.revision, other.revision);
    assert!(
        inventory
            .effective
            .iter()
            .any(|row| row.name == "docs" && matches!(row.state, api::McpConfigState::Enabled))
    );
    assert!(
        inventory
            .live
            .iter()
            .any(|row| row.name == "docs" && row.pending_apply)
    );
    assert_eq!(controller.mcp.status(), before);
    assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
    assert!(controller.host.lock().await.is_some());
    let persisted: Value =
        serde_json::from_slice(&std::fs::read(controller.cwd.join(".mimir/mcp.json")).unwrap())
            .unwrap();
    assert_eq!(persisted["keep"], "unknown-field");
    // Snapshot is the actual committed document, not a separately re-read token.
    std::fs::write(
        controller.cwd.join(".mimir/mcp.json"),
        serde_json::to_string_pretty(&persisted).unwrap() + "\n  ",
    )
    .unwrap();
    assert!(matches!(
        first.save(&saved.revision, "null"),
        Err(api::McpError::Conflict(_))
    ));
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn persistence_activity_invalidates_idle_retirement_without_pinning_edit_lifetime() {
    let (_temp, controller) = fixture(true);
    // Source discovery observes the MCP management boundary; baseline after it.
    let target = workspace(&controller);
    let initial = controller.quiescence().unwrap();
    assert!(initial.quiescent);
    let edit = begin(&controller, &target, "docs").unwrap();
    let (original, _) = edit.read().unwrap();
    let inspected = controller.quiescence().unwrap();
    assert!(inspected.quiescent);
    assert_eq!(
        inspected.epoch, initial.epoch,
        "read-only edits are not native work"
    );

    edit.save(&original.revision, r#"{"enabled":false}"#)
        .unwrap();
    let saved = controller.quiescence().unwrap();
    assert!(
        saved.quiescent,
        "the retained edit must not own command activity"
    );
    assert!(
        saved.epoch > initial.epoch,
        "a save between idle reads must reset retention"
    );
    assert!(!controller.retire_if_quiescent(initial.epoch));

    assert!(matches!(
        edit.save(&original.revision, "null"),
        Err(api::McpError::Conflict(_))
    ));
    let refused = controller.quiescence().unwrap();
    assert!(
        refused.quiescent,
        "refused saves must release command activity"
    );
    assert!(refused.epoch > saved.epoch);
    assert!(!controller.retire_if_quiescent(saved.epoch));
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn oversized_normalized_and_encoded_drafts_are_rejected_before_persistence() {
    let (_temp, controller) = fixture(true);
    write(
        &controller,
        &json!({"mcpServers":{"docs":{"enabled":false}}}),
    );
    let path = controller.cwd.join(".mimir/mcp.json");
    let before = std::fs::read(&path).unwrap();
    let target = workspace(&controller);
    let edit = begin(&controller, &target, "docs").unwrap();
    let (original, raw) = edit.read().unwrap();
    let compact =
        |count| serde_json::to_string(&json!({"args":vec!["x";count],"enabled":false})).unwrap();
    let normalized_overflow = compact(90_000);
    assert!(normalized_overflow.len() < 512 * 1024);
    let encoded_overflow = compact(46_000);
    let normalized =
        serde_json::to_string_pretty(&serde_json::from_str::<Value>(&encoded_overflow).unwrap())
            .unwrap();
    assert!(normalized.len() < 512 * 1024);
    assert!(serde_json::to_vec(&normalized).unwrap().len() > 512 * 1024);
    for submitted in [
        normalized_overflow,
        encoded_overflow,
        format!("{}{{\"enabled\":false}}", " ".repeat(512 * 1024)),
    ] {
        assert!(matches!(
            edit.save(&original.revision, &submitted),
            Err(api::McpError::Invalid(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert_eq!(edit.read().unwrap().0.revision, original.revision);
        assert_eq!(edit.read().unwrap().1, raw);
        assert_eq!(
            begin(&controller, &target, "docs")
                .unwrap()
                .read()
                .unwrap()
                .1,
            raw
        );
    }
    edit.save(&original.revision, r#"{"enabled":false,"args":["retry"]}"#)
        .unwrap();
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn validation_and_failed_persistence_retain_the_resource_revision() {
    let (_temp, controller) = fixture(true);
    let target = workspace(&controller);
    let edit = begin(&controller, &target, "docs").unwrap();
    let (original, raw) = edit.read().unwrap();
    for invalid in [
        "{secret-invalid",
        r#"{"command":"do-not-echo-secret","connectTimeoutMs":-2}"#,
    ] {
        let error = edit.save(&original.revision, invalid).unwrap_err();
        assert!(matches!(error, api::McpError::Invalid(_)));
        assert!(!format!("{error:?}").contains("do-not-echo-secret"));
        assert_eq!(edit.read().unwrap().0.revision, original.revision);
        assert_eq!(edit.read().unwrap().1, raw);
    }
    // OS failure after acquiring an absent-document edit, without mocking persistence.
    let path = controller.cwd.join(".mimir/mcp.json");
    std::fs::create_dir(&path).unwrap();
    assert!(
        edit.save(&original.revision, r#"{"enabled":false}"#)
            .is_err()
    );
    assert_eq!(edit.read().unwrap().0.revision, original.revision);
    std::fs::remove_dir(&path).unwrap();
    let (saved, _) = edit
        .save(&original.revision, r#"{"enabled":false}"#)
        .unwrap();
    assert_ne!(saved.revision, original.revision);
    let (again, _) = edit.save(&saved.revision, "null").unwrap();
    assert_ne!(again.revision, saved.revision);
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn parallel_writers_one_wins_and_the_losing_draft_remains() {
    let (_temp, controller) = fixture(true);
    let target = workspace(&controller);
    let writers = (0..2)
        .map(|_| begin(&controller, &target, "docs").unwrap())
        .collect::<Vec<_>>();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let handles = writers
        .iter()
        .map(|edit| {
            let edit = edit.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let revision = edit.read().unwrap().0.revision;
                barrier.wait();
                edit.save(&revision, r#"{"enabled":false}"#)
            })
        })
        .collect::<Vec<_>>();
    let outcomes = handles
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(outcomes.iter().filter(|outcome| outcome.is_ok()).count(), 1);
    assert_eq!(
        outcomes
            .iter()
            .filter(|outcome| matches!(outcome, Err(api::McpError::Conflict(_))))
            .count(),
        1
    );
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn retained_edit_is_nonowning_and_refuses_a_retired_incarnation() {
    let (_temp, controller) = fixture(true);
    let strong = Arc::strong_count(&controller);
    let edit = begin(&controller, &workspace(&controller), "docs").unwrap();
    assert_eq!(Arc::strong_count(&controller), strong);
    let revision = edit.read().unwrap().0.revision;
    controller.shutdown().await.unwrap();
    assert!(matches!(edit.read(), Err(api::McpError::Closed)));
    assert!(matches!(
        edit.save(&revision, r#"{"enabled":false}"#),
        Err(api::McpError::Closed)
    ));
    assert!(!controller.cwd.join(".mimir/mcp.json").exists());
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn saving_during_an_actual_admitted_request_keeps_it_running() {
    use api::PluginSession as _;
    let (_temp, controller) = fixture(true);
    let started = Arc::new(tokio::sync::Notify::new());
    {
        let mut host = controller.host_for_test();
        let agent = mimir_agent::Agent::builder()
            .provider(mimir_test_support::PendingProvider::signalling(
                started.clone(),
            ))
            .session_id(&host.config().id)
            .shared_memory(host.memory.clone())
            .build()
            .unwrap();
        host.session.attach_agent(Arc::new(agent));
    }
    let access = super::super::SessionAccess::Ambient(Arc::downgrade(&controller));
    let edit = access.mcp_edit(&workspace(&controller), "docs").unwrap();
    let revision = edit.read().unwrap().0.revision;
    let request = access
        .prompt(
            api::Input {
                references: Vec::new(),
                subagent_mentions: Vec::new(),
                text: "keep running".into(),
                images: Vec::new(),
                skills: Vec::new(),
            },
            api::Delivery::Start,
            None,
        )
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    let before = access.state().await.unwrap();
    assert_eq!(before.active_request.as_deref(), Some(request.as_str()));
    edit.save(&revision, r#"{"enabled":false}"#).unwrap();
    let after = access.state().await.unwrap();
    assert_eq!(after.active_request, before.active_request);
    assert!(
        after
            .requests
            .iter()
            .any(|row| row.id == request && matches!(row.status, api::RequestStatus::Running))
    );
    assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
    assert!(access.cancel_request(&request).await.unwrap());
    controller.shutdown().await.unwrap();
    controller.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_writer_busy_refusal_retains_revision_for_retry() {
    let (_temp, controller) = fixture(true);
    let edit = begin(&controller, &workspace(&controller), "docs").unwrap();
    let revision = edit.read().unwrap().0.revision;
    let lock = crate::config::DocumentSnapshot::read(&controller.cwd.join(".mimir/mcp.json"))
        .unwrap()
        .lock_for_test()
        .unwrap();
    assert!(matches!(
        edit.save(&revision, r#"{"enabled":false}"#),
        Err(api::McpError::Busy(_))
    ));
    assert_eq!(edit.read().unwrap().0.revision, revision);
    assert!(!controller.cwd.join(".mimir/mcp.json").exists());
    drop(lock);
    let saved = edit.save(&revision, r#"{"enabled":false}"#).unwrap().0;
    assert_ne!(saved.revision, revision);
    controller.shutdown().await.unwrap();
    controller.runtime.shutdown().await.unwrap();
}
