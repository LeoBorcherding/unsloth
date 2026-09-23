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

#[test]
fn scope_defaults_explicit_shared_edit_and_duplicate_add_are_source_aware() {
    let fixture = Fixture::new();
    let inventory = fixture.inventory(false);
    let global = inventory
        .begin_add(McpConfigScope::Global, "docs", false)
        .expect("global");
    assert_eq!(global.document.path(), fixture.paths[1]);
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
    assert_eq!(shared.document.path(), fixture.paths[0]);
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
            .document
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
    assert!(!fixture.paths[3].with_extension("json.lock").exists());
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
