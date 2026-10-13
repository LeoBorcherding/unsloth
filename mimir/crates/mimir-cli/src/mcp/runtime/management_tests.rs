use super::super::{ConfigSource, McpConnectionState, lock, write_lock};
use super::*;
use serde_json::{Value, json};

#[tokio::test]
async fn native_mcp_retirement_tracks_direct_and_configuration_pulses() {
    let runtime = McpRuntime::empty();
    let initial = runtime.activity_epoch();
    let request = runtime.admit_direct_request().unwrap();
    assert!(!runtime.is_quiescent());
    assert!(runtime.try_retirement_guard().is_err());
    drop(request);
    assert!(runtime.is_quiescent());
    assert!(runtime.activity_epoch() > initial);
    let after_request = runtime.activity_epoch();
    let configuration = runtime.inner.configuration.lock().await;
    assert!(!runtime.is_quiescent());
    assert!(runtime.try_retirement_guard().is_err());
    drop(configuration);
    assert!(runtime.is_quiescent());
    assert!(runtime.activity_epoch() > after_request);
    let guard = runtime.try_retirement_guard().unwrap();
    assert!(runtime.admit_direct_request().is_err());
    runtime.close_admission();
    drop(guard);
    assert!(runtime.admit_direct_request().is_err());
    assert!(runtime.shutdown().await);
}

const NAME: &str = "management_snapshot_test";

fn definition() -> Value {
    json!({"command":"never-run-secret-command", "args":["secret-argument"], "env":{"TOKEN":"secret-environment"}})
}

fn write_source(root: &std::path::Path, definition: &Value) {
    std::fs::write(
        root.join(".mcp.json"),
        json!({"mcpServers":{NAME:definition}}).to_string(),
    )
    .unwrap();
}

fn fixture(trusted: bool) -> (tempfile::TempDir, McpRuntime) {
    let root = tempfile::tempdir().unwrap();
    write_source(root.path(), &definition());
    let source = ConfigSource {
        agent_dir: root.path().join("agent"),
        cwd: root.path().into(),
        project_trusted: trusted,
    };
    let loaded = config::load(&source);
    let runtime = McpRuntime::from_servers(source, loaded.servers, BTreeMap::new());
    (root, runtime)
}

fn configured(snapshot: &McpManagementSnapshot) -> &McpManagementServer {
    snapshot
        .servers
        .iter()
        .find(|row| row.name == NAME && row.source == McpManagementSource::Configured)
        .unwrap()
}

#[test]
fn snapshot_tracks_changes_disable_tombstone_invalid_and_removal_without_applying() {
    let (root, runtime) = fixture(true);
    let initial = runtime.management_snapshot().unwrap();
    let row = configured(&initial);
    assert!(!row.pending_apply);
    assert_eq!(row.desired_state, Some(McpConfigState::Enabled));
    assert_eq!(
        row.desired_path.as_deref(),
        Some(root.path().join(".mcp.json").as_path())
    );
    assert_eq!(
        row.live.as_ref().unwrap().state,
        McpConnectionState::Disconnected
    );

    for (definition, state) in [
        (
            json!({"command":"different-command"}),
            McpConfigState::Enabled,
        ),
        (
            json!({"command":"unused", "enabled":false}),
            McpConfigState::Disabled,
        ),
        (Value::Null, McpConfigState::Tombstoned),
        (json!({"command":42}), McpConfigState::Invalid),
    ] {
        write_source(root.path(), &definition);
        let before = std::fs::read(root.path().join(".mcp.json")).unwrap();
        let snapshot = runtime.management_snapshot().unwrap();
        let row = configured(&snapshot);
        assert!(row.pending_apply);
        assert_eq!(row.desired_state, Some(state));
        if state == McpConfigState::Invalid {
            assert!(
                row.diagnostics
                    .iter()
                    .any(|message| message.contains("`command` must be a non-empty string"))
            );
        }
        assert!(row.live.is_some());
        assert_eq!(
            std::fs::read(root.path().join(".mcp.json")).unwrap(),
            before
        );
    }
    std::fs::write(root.path().join(".mcp.json"), r#"{"mcpServers":{}}"#).unwrap();
    let snapshot = runtime.management_snapshot().unwrap();
    assert!(configured(&snapshot).pending_apply);
    assert!(configured(&snapshot).desired_state.is_none());
    assert!(configured(&snapshot).live.is_some());
    assert!(lock(&runtime.inner.startup).is_none());
    assert!(
        read_lock(&runtime.inner.servers)[NAME]
            .connection
            .try_lock()
            .unwrap()
            .is_none()
    );
}

#[test]
fn snapshot_new_definition_is_pending_and_untrusted_definition_is_not() {
    let (root, runtime) = fixture(false);
    let snapshot = runtime.management_snapshot().unwrap();
    let row = configured(&snapshot);
    assert_eq!(row.desired_state, Some(McpConfigState::TrustBlocked));
    assert!(!row.pending_apply);
    assert!(row.live.is_none());

    let source = ConfigSource {
        agent_dir: root.path().join("agent"),
        cwd: root.path().into(),
        project_trusted: true,
    };
    let runtime = McpRuntime::from_servers(source, BTreeMap::new(), BTreeMap::new());
    let snapshot = runtime.management_snapshot().unwrap();
    assert!(configured(&snapshot).pending_apply);
    assert!(configured(&snapshot).live.is_none());
    assert!(runtime.configured_names().is_empty());
}

#[test]
fn snapshot_keeps_session_and_attachment_collisions_separate_from_disk() {
    for source in [
        McpManagementSource::Session,
        McpManagementSource::Attachment,
    ] {
        let (_root, runtime) = fixture(true);
        let config = read_lock(&runtime.inner.servers)[NAME].config.clone();
        if source == McpManagementSource::Session {
            write_lock(&runtime.inner.session_servers).insert(NAME.into(), config);
        } else {
            write_lock(&runtime.inner.owned_servers).insert("owner".into(), vec![NAME.into()]);
        }
        let snapshot = runtime.management_snapshot().unwrap();
        let disk = configured(&snapshot);
        assert!(disk.live.is_none());
        assert!(disk.pending_apply);
        assert!(!disk.diagnostics.is_empty());
        let readonly = snapshot
            .servers
            .iter()
            .find(|row| row.name == NAME && row.source == source)
            .unwrap();
        assert!(readonly.source.read_only());
        assert!(readonly.live.is_some());
        assert!(!readonly.pending_apply);
        assert!(readonly.desired_path.is_none());
        assert!(!readonly.diagnostics.is_empty());
    }
}

#[test]
fn snapshot_withholds_transport_errors_and_never_confuses_failure_with_pending() {
    let (root, runtime) = fixture(true);
    read_lock(&runtime.inner.servers)[NAME]
        .set_failure("peer echoed secret-peer; command secret-argument".into());
    let snapshot = runtime.management_snapshot().unwrap();
    let row = configured(&snapshot);
    assert!(!row.pending_apply);
    let live = row.live.as_ref().unwrap();
    assert_eq!(live.state, McpConnectionState::Failed);
    assert!(live.error.as_ref().unwrap().contains("redacted"));
    let debug = format!("{snapshot:?}");
    for secret in [
        "secret-command",
        "secret-argument",
        "secret-environment",
        "secret-peer",
    ] {
        assert!(!debug.contains(secret), "snapshot exposed {secret}");
    }
    std::fs::write(
        root.path().join(".mcp.json"),
        r#"{"mcpServers": secret-invalid-json}"#,
    )
    .unwrap();
    let snapshot = runtime.management_snapshot().unwrap();
    assert!(!snapshot.diagnostics.is_empty());
    assert!(
        snapshot
            .diagnostics
            .iter()
            .any(|message| message.contains("line 1 column"))
    );
    assert!(!format!("{snapshot:?}").contains("secret-invalid-json"));
}

#[test]
fn snapshot_reports_busy_without_waiting_for_reconfiguration() {
    let (_root, runtime) = fixture(true);
    let guard = runtime.inner.configuration.try_lock().unwrap();
    assert!(
        runtime
            .management_snapshot()
            .unwrap_err()
            .contains("refresh")
    );
    drop(guard);
    assert!(runtime.management_snapshot().is_ok());
}

#[tokio::test]
async fn configuration_guard_refuses_active_direct_admission_without_interrupting_it() {
    let runtime = McpRuntime::empty();
    let request_runtime = runtime.clone();
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
    // Exercise the same admission that plugin_request retains across its entire
    // dispatcher, without requiring a peer or fabricating a guest call context.
    let request = tokio::spawn(async move {
        let _admission = request_runtime.admit_direct_request().unwrap();
        entered_tx.send(()).unwrap();
        finish_rx.await.unwrap();
    });
    entered_rx.await.unwrap();
    assert!(
        runtime
            .try_configuration_guard()
            .unwrap_err()
            .contains("active")
    );
    assert!(!request.is_finished());
    finish_tx.send(()).unwrap();
    request.await.unwrap();
    assert!(runtime.try_configuration_guard().is_ok());
}

#[test]
fn configuration_guard_blocks_direct_admission_and_reopens_on_drop() {
    let runtime = McpRuntime::empty();
    let guard = runtime.try_configuration_guard().unwrap();
    assert!(
        runtime
            .admit_direct_request()
            .unwrap_err()
            .contains("being applied")
    );
    assert!(runtime.try_configuration_guard().is_err());
    assert!(runtime.management_snapshot().is_ok());
    drop(guard);
    let first = runtime.admit_direct_request().unwrap();
    let second = runtime.clone().admit_direct_request().unwrap();
    assert!(runtime.try_configuration_guard().is_err());
    drop(first);
    assert!(runtime.try_configuration_guard().is_err());
    drop(second);
    assert!(runtime.try_configuration_guard().is_ok());
}

#[test]
fn permanent_admission_seal_survives_guard_drop_before_transport_cleanup() {
    let runtime = McpRuntime::empty();
    let guard = runtime.try_configuration_guard().unwrap();
    runtime.close_admission();
    drop(guard);
    assert!(
        runtime
            .admit_direct_request()
            .unwrap_err()
            .contains("closing")
    );
    assert!(
        runtime
            .try_configuration_guard()
            .unwrap_err()
            .contains("closing")
    );
    assert!(
        runtime.management_snapshot().is_ok(),
        "inspection does not reopen admission"
    );
}

#[tokio::test]
async fn dropping_configuration_guard_does_not_reverse_shutdown() {
    let runtime = McpRuntime::empty();
    let guard = runtime.try_configuration_guard().unwrap();
    assert!(runtime.shutdown().await);
    drop(guard);
    assert!(
        runtime
            .admit_direct_request()
            .unwrap_err()
            .contains("closing")
    );
    assert!(
        runtime
            .try_configuration_guard()
            .unwrap_err()
            .contains("closing")
    );
}
