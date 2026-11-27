use std::{fs, path::PathBuf};

use serde_json::json;
use tempfile::{TempDir, tempdir};

use super::*;
use crate::mcp::config::inventory::{McpConfigDocument, McpConfigState, load_documents};

struct Fixture {
    dir: TempDir,
    paths: Vec<PathBuf>,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempdir().expect("tempdir");
        let paths = [
            "shared/mcp.json",
            "agent/mcp.json",
            "project/.mcp.json",
            "project/.mimir/mcp.json",
        ]
        .into_iter()
        .map(|path| dir.path().join(path))
        .collect();
        Self { dir, paths }
    }

    fn write(&self, source: usize, value: &Value) {
        fs::create_dir_all(self.paths[source].parent().expect("parent")).expect("directory");
        fs::write(
            &self.paths[source],
            serde_json::to_vec(value).expect("serialize"),
        )
        .expect("write");
    }

    fn inventory(&self, trusted: bool) -> McpConfigInventory {
        load_documents(
            self.paths
                .iter()
                .enumerate()
                .map(|(index, path)| McpConfigDocument {
                    path: path.clone(),
                    scope: if index < 2 {
                        McpConfigScope::Global
                    } else {
                        McpConfigScope::Workspace
                    },
                    trusted: index < 2 || trusted,
                    host_managed: false,
                    exists: false,
                    diagnostics: Vec::new(),
                })
                .collect(),
        )
    }

    fn value(&self, source: usize) -> Value {
        serde_json::from_slice(&fs::read(&self.paths[source]).expect("read")).expect("JSON")
    }
}

#[test]
fn stale_inventory_record_and_exact_document_revision_refuse_actions() {
    let fixture = Fixture::new();
    fixture.write(1, &json!({"mcpServers": {"docs": {"command": "old"}}}));
    let inventory = fixture.inventory(true);
    let draft = inventory.begin_edit(0, true).expect("begin");
    fixture.write(
        1,
        &json!({"mcpServers": {"docs": {"command": "new-secret"}}}),
    );
    assert!(
        inventory
            .begin_edit(0, true)
            .expect_err("stale row")
            .contains("changed")
    );
    let bytes = fs::read(&fixture.paths[1]).expect("bytes");
    for result in [
        draft.save(&draft.json(), true),
        draft.set_enabled(false, true),
        draft.remove(true),
        draft.save("null", true),
    ] {
        let error = result.expect_err("stale draft");
        assert!(error.contains("changed"));
        assert!(!error.contains("new-secret"));
        assert_eq!(fs::read(&fixture.paths[1]).expect("bytes"), bytes);
    }
    let draft = fixture.inventory(true).begin_edit(0, true).expect("fresh");
    let mut whitespace_only = bytes.clone();
    whitespace_only.push(b'\n');
    fs::write(&fixture.paths[1], whitespace_only).expect("external format");
    assert!(
        draft
            .remove(true)
            .expect_err("exact revision")
            .contains("changed")
    );
}

#[test]
fn inherited_changes_while_editing_require_refresh() {
    let fixture = Fixture::new();
    fixture.write(
        1,
        &json!({"mcpServers": {"docs": {"command": "inherited"}}}),
    );
    let draft = fixture
        .inventory(true)
        .begin_add(McpConfigScope::Workspace, "docs", true)
        .expect("override");
    fixture.write(1, &json!({"mcpServers": {"docs": {"command": "changed"}}}));
    assert!(
        draft
            .save("{}", true)
            .expect_err("stale lower layer")
            .contains("changed")
    );
    assert!(!fixture.paths[3].exists());
}

#[cfg(unix)]
#[test]
fn readable_managed_inherited_directory_does_not_require_write_permission() {
    use std::os::unix::fs::{PermissionsExt as _, symlink};
    // SAFETY: geteuid has no arguments or memory preconditions.
    assert_ne!(
        unsafe { nix::libc::geteuid() },
        0,
        "permission regression requires a non-root process"
    );
    let fixture = Fixture::new();
    let managed = fixture.dir.path().join("managed");
    fs::create_dir(&managed).unwrap();
    let global = managed.join("mcp.json");
    let bytes = br#"{"mcpServers":{"docs":{"command":"shared-managed"}}}"#;
    fs::write(&global, bytes).unwrap();
    fs::create_dir_all(fixture.paths[1].parent().unwrap()).unwrap();
    symlink(&global, &fixture.paths[1]).unwrap();
    fs::create_dir_all(fixture.paths[3].parent().unwrap()).unwrap();
    assert_eq!(fs::read_dir(&managed).unwrap().count(), 1);
    fs::set_permissions(&managed, fs::Permissions::from_mode(0o555)).unwrap();
    let result = (|| -> Result<_, String> {
        let draft = fixture
            .inventory(true)
            .begin_add(McpConfigScope::Workspace, "docs", true)?;
        let saved = draft.save(r#"{"args":["scoped"]}"#, true)?;
        let toggled = saved.set_enabled(false, true)?;
        let removed = toggled.remove(true)?;
        Ok((saved, toggled, removed))
    })();
    // Restore our fixture's permissions even when the operation returns an error.
    fs::set_permissions(&managed, fs::Permissions::from_mode(0o755)).unwrap();
    let (saved, toggled, removed) =
        result.expect("read-only inherited parent must not deny a writable workspace edit");
    assert_eq!(saved.configured_state(), Some(McpConfigState::Enabled));
    assert_eq!(toggled.configured_state(), Some(McpConfigState::Disabled));
    assert_eq!(removed.configured_state(), None);
    assert_eq!(fs::read(&global).unwrap(), bytes);
    assert_eq!(fs::read_dir(&managed).unwrap().count(), 1);
    assert!(fixture.value(3)["mcpServers"].get("docs").is_none());
}

#[test]
fn inherited_native_writer_is_serialized_during_save() {
    const CHILD: &str = "MIMIR_MCP_INHERITED_RACE_CHILD";
    if let Some(path) = std::env::var_os(CHILD) {
        let snapshot = DocumentSnapshot::read(Path::new(&path)).unwrap();
        match snapshot.update(|root| {
            root["mcpServers"]["docs"]["command"] = json!("changed-during-save");
            Ok(())
        }) {
            Ok(_) => println!("LOWER_COMMITTED"),
            Err(error) if error.kind() == io::ErrorKind::ResourceBusy => println!("LOWER_BUSY"),
            Err(error) => panic!("unexpected native lower writer result: {error}"),
        }
        return;
    }
    let fixture = Fixture::new();
    fixture.write(1, &json!({"mcpServers":{"docs":{"command":"inherited"}}}));
    let draft = fixture
        .inventory(true)
        .begin_add(McpConfigScope::Workspace, "docs", true)
        .unwrap();
    let lower = fixture.paths[1].clone();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    let higher = std::thread::spawn(move || {
        DocumentSnapshot::after_read_for_test(lower, move || {
            ready_tx.send(()).unwrap();
            resume_rx
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap();
        });
        draft.save(r#"{"args":["higher"]}"#, true)
    });
    ready_rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .unwrap();
    // The higher save has already captured its lower-layer validation input.
    // A real native writer in another process now races it, not before save starts.
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mcp::config::edit::tests::inherited_native_writer_is_serialized_during_save",
            "--nocapture",
        ])
        .env(CHILD, &fixture.paths[1])
        .output()
        .unwrap();
    resume_tx.send(()).unwrap();
    let saved = higher.join().unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    let output = String::from_utf8_lossy(&child.stdout);
    assert!(output.contains("LOWER_BUSY") || output.contains("LOWER_COMMITTED"));
    if output.contains("LOWER_COMMITTED") {
        assert!(
            !fixture.paths[3].exists(),
            "a conflicting validation input must be refused before target commit"
        );
    }
    assert!(
        output.contains("LOWER_BUSY")
            || saved.as_ref().is_err_and(|error| error.contains("changed")),
        "lower layer committed during validation but higher save did not refuse: {output}; {saved:?}"
    );
    if output.contains("LOWER_BUSY") {
        saved.unwrap();
        assert_eq!(
            fixture.value(1)["mcpServers"]["docs"]["command"],
            "inherited"
        );
        assert_eq!(
            fixture.value(3)["mcpServers"]["docs"]["args"],
            json!(["higher"])
        );
        // Release of the higher transaction restores normal lower-writer access.
        DocumentSnapshot::read(&fixture.paths[1])
            .unwrap()
            .update(|root| {
                root.insert("after".into(), json!(true));
                Ok(())
            })
            .unwrap();
    }
}

#[test]
fn scope_defaults_explicit_shared_edit_and_duplicate_add_are_source_aware() {
    let fixture = Fixture::new();
    let inventory = fixture.inventory(false);
    let global = inventory
        .begin_add(McpConfigScope::Global, "docs", false)
        .expect("global");
    assert_eq!(global.entry.document().path(), fixture.paths[1]);
    global.save(r#"{"command":"server"}"#, false).expect("add");
    assert!(!fixture.paths[0].exists());
    assert!(
        fixture
            .inventory(true)
            .begin_add(McpConfigScope::Global, "docs", true)
            .is_err()
    );
    fixture.write(
        0,
        &json!({"mcpServers": {"shared": {"command": "shared-server"}}}),
    );
    let shared = fixture
        .inventory(true)
        .begin_edit(0, true)
        .expect("shared record");
    assert_eq!(shared.entry.document().path(), fixture.paths[0]);
    shared.set_enabled(false, true).expect("shared toggle");
    assert_eq!(fixture.value(0)["mcpServers"]["shared"]["enabled"], false);
    assert!(
        fixture.value(1)["mcpServers"]["docs"]
            .get("enabled")
            .is_none()
    );
    assert_eq!(
        fixture
            .inventory(true)
            .begin_add(McpConfigScope::Workspace, "docs", true)
            .expect("workspace")
            .entry
            .document()
            .path(),
        fixture.paths[3]
    );
    assert!(fixture.dir.path().exists());
}

#[test]
fn untrusted_and_revoked_workspace_writes_are_rejected_and_sessions_have_no_target() {
    let fixture = Fixture::new();
    fixture.write(3, &json!({"mcpServers": {"docs": {"command": "project"}}}));
    let blocked = fixture.inventory(false);
    assert!(blocked.begin_edit(0, false).is_err());
    assert!(
        blocked.begin_edit(0, true).is_err(),
        "refresh trust-blocked inventory first"
    );
    assert!(
        blocked
            .begin_add(McpConfigScope::Workspace, "new", false)
            .is_err()
    );
    assert!(
        blocked.begin_edit(usize::MAX, true).is_err(),
        "session servers have no source record"
    );
    let draft = fixture
        .inventory(true)
        .begin_edit(0, true)
        .expect("trusted draft");
    let bytes = fs::read(&fixture.paths[3]).expect("bytes");
    for result in [
        draft.save(&draft.json(), false),
        draft.set_enabled(false, false),
        draft.remove(false),
        draft.save("null", false),
    ] {
        assert!(result.expect_err("revoked trust").contains("read-only"));
        assert_eq!(fs::read(&fixture.paths[3]).expect("bytes"), bytes);
    }
}

#[test]
fn disable_tombstone_enable_and_remove_preserve_inheritance_without_copying_secrets() {
    let fixture = Fixture::new();
    let inherited = json!({"mcpServers": {"docs": {"command": "global-secret", "env": {"TOKEN": "inherited-secret"}}}});
    fixture.write(1, &inherited);
    let draft = fixture
        .inventory(true)
        .begin_add(McpConfigScope::Workspace, "docs", true)
        .expect("override");
    let disabled = draft.set_enabled(false, true).expect("disable");
    assert_eq!(
        fixture.value(3)["mcpServers"]["docs"],
        json!({"enabled": false})
    );
    assert_eq!(
        fixture.inventory(true).effective["docs"].state,
        McpConfigState::Disabled
    );
    let tombstone = disabled.save("null", true).expect("hide");
    assert_eq!(fixture.value(3)["mcpServers"]["docs"], Value::Null);
    assert_eq!(
        fixture.inventory(true).effective["docs"].state,
        McpConfigState::Tombstoned
    );
    let enabled = tombstone.set_enabled(true, true).expect("enable");
    assert_eq!(
        fixture.value(3)["mcpServers"]["docs"],
        json!({"enabled": true})
    );
    assert_eq!(
        fixture.inventory(true).effective["docs"].state,
        McpConfigState::Enabled
    );
    enabled.remove(true).expect("remove override");
    assert!(fixture.value(3)["mcpServers"].get("docs").is_none());
    let effective = fixture.inventory(true);
    assert_eq!(
        effective.entries[effective.effective["docs"].entry].document,
        1
    );
    assert_eq!(fixture.value(1), inherited);
}

#[test]
fn field_nulls_use_runtime_merge_and_edit_validation_does_not_echo_secrets() {
    let fixture = Fixture::new();
    fixture.write(
        1,
        &json!({"mcpServers": {"docs": {"command": "old-secret"}}}),
    );
    let draft = fixture
        .inventory(true)
        .begin_add(McpConfigScope::Workspace, "docs", true)
        .expect("override");
    let saved = draft.save(r#"{"command":null,"url":"https://example.com?token=url-secret","headers":{"Authorization":"header-secret"}}"#, true).expect("transport override");
    assert_eq!(
        fixture.inventory(true).effective["docs"].transport,
        Some("http")
    );
    assert_eq!(
        fixture.value(3)["mcpServers"]["docs"]["command"],
        Value::Null
    );
    for text in [
        r#"{"url":"https://user:password-secret@example.com"}"#,
        r#"{"command":null,"url":"https://example.com","requestTimeoutMs":0}"#,
        r#"{"command":null,"url":"https://example.com","headers":{"Authorization":42}}"#,
        r#"{"url":"unterminated-secret""#,
    ] {
        let error = saved.save(text, true).expect_err("invalid definition");
        assert!(!error.contains("password-secret"));
        assert!(!error.contains("unterminated-secret"));
    }
}

#[test]
fn malformed_documents_are_not_overwritten_and_invalid_records_can_be_removed() {
    let fixture = Fixture::new();
    for bad in ["{invalid-secret", r#"{"mcpServers":[]}"#, "[]"] {
        fs::create_dir_all(fixture.paths[1].parent().expect("parent")).expect("directory");
        fs::write(&fixture.paths[1], bad).expect("bad document");
        let inventory = fixture.inventory(true);
        let error = inventory
            .begin_add(McpConfigScope::Global, "docs", true)
            .expect_err("malformed");
        assert!(!error.contains("invalid-secret"));
        assert_eq!(
            fs::read_to_string(&fixture.paths[1]).expect("unchanged"),
            bad
        );
    }
    fixture.write(
        1,
        &json!({"mcpServers": {"invalid name": "invalid-secret", "docs": {"url": false}}}),
    );
    let inventory = fixture.inventory(true);
    let invalid = inventory
        .entries
        .iter()
        .position(|entry| entry.name == "invalid name")
        .expect("record");
    inventory
        .begin_edit(invalid, true)
        .expect("draft")
        .remove(true)
        .expect("remove invalid");
    let docs = fixture
        .inventory(true)
        .begin_edit(0, true)
        .expect("invalid transport draft");
    let disabled = docs
        .set_enabled(false, true)
        .expect("disable invalid transport");
    assert_eq!(
        fixture.value(1)["mcpServers"]["docs"],
        json!({"url": false, "enabled": false})
    );
    assert!(disabled.set_enabled(true, true).is_err());
}
