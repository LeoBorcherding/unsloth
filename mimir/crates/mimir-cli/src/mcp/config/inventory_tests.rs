use std::fs;

use serde_json::json;
use tempfile::tempdir;

use super::*;
use crate::mcp::config::TransportConfig;

fn fixture(path: &Path, value: &Value, scope: McpConfigScope, trusted: bool) -> McpConfigDocument {
    fs::write(path, serde_json::to_vec(value).expect("serialize")).expect("write config");
    document(path.to_path_buf(), scope, trusted)
}

#[test]
fn disabled_tombstoned_invalid_and_shadowed_records_survive_with_field_origins() {
    let dir = tempdir().expect("tempdir");
    let first = fixture(
        &dir.path().join("global.json"),
        &json!({"mcpServers": {
            "docs": {"command": "server", "args": ["inherited"], "cwd": "/old"},
            "off": {"command": "server"},
            "gone": {"command": "server"},
            "shadow": {"command": "old"},
            "broken": {"url": false}
        }}),
        McpConfigScope::Global,
        true,
    );
    let second = fixture(
        &dir.path().join("project.json"),
        &json!({"mcpServers": {
            "docs": {"command": "new", "cwd": null},
            "off": {"enabled": false},
            "gone": null,
            "shadow": {"command": "new"},
            "invalid-shape": "secret-value"
        }}),
        McpConfigScope::Workspace,
        true,
    );
    let inventory = load_documents(vec![first, second]);
    let index = |name: &str, document| {
        inventory
            .entries
            .iter()
            .position(|entry| entry.name == name && entry.document == document)
            .expect("record")
    };
    assert_eq!(inventory.entries.len(), 10);
    assert_eq!(inventory.effective["off"].state, McpConfigState::Disabled);
    assert_eq!(
        inventory.effective["gone"].state,
        McpConfigState::Tombstoned
    );
    assert_eq!(inventory.effective["broken"].state, McpConfigState::Invalid);
    assert_eq!(
        inventory.entries[index("invalid-shape", 1)].state,
        McpConfigState::Invalid
    );
    assert!(!inventory.effective.contains_key("invalid-shape"));
    assert!(!inventory.contributes(index("gone", 0)));
    assert!(!inventory.contributes(index("shadow", 0)));
    assert!(inventory.contributes(index("docs", 0)));
    assert!(inventory.contributes(index("docs", 1)));
    let docs = &inventory.effective["docs"];
    assert_eq!(docs.transport, Some("stdio"));
    assert_eq!(docs.field_origins["args"], index("docs", 0));
    assert_eq!(docs.field_origins["command"], index("docs", 1));
    assert_eq!(docs.field_origins["cwd"], index("docs", 1));
    assert_eq!(inventory.documents[1].scope, McpConfigScope::Workspace);
    assert!(inventory.documents.iter().all(|doc| doc.exists));
    let loaded = inventory.into_loaded();
    assert_eq!(
        loaded
            .servers
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["docs", "shadow"]
    );
    let TransportConfig::Stdio { args, cwd, .. } = &loaded.servers["docs"].transport else {
        panic!("stdio")
    };
    assert_eq!(args, &["inherited"]);
    assert_eq!(*cwd, None);
    assert_eq!(loaded.warnings.len(), 2);
}

#[test]
fn tombstone_resets_all_inheritance_and_invalid_overrides_do_not_hide_valid_lower_record() {
    let dir = tempdir().expect("tempdir");
    let documents = vec![
        fixture(
            &dir.path().join("one.json"),
            &json!({"mcpServers": {
                "docs": {"command": "old", "args": ["old"], "enabled": false},
                "keep": {"command": "server"}
            }}),
            McpConfigScope::Global,
            true,
        ),
        fixture(
            &dir.path().join("two.json"),
            &json!({"mcpServers": {"docs": null, "keep": 7}}),
            McpConfigScope::Global,
            true,
        ),
        fixture(
            &dir.path().join("three.json"),
            &json!({"mcpServers": {"docs": {"command": "new"}}}),
            McpConfigScope::Workspace,
            true,
        ),
    ];
    let inventory = load_documents(documents);
    assert_eq!(inventory.effective["docs"].state, McpConfigState::Enabled);
    assert_eq!(inventory.effective["docs"].field_origins.len(), 1);
    assert_eq!(inventory.effective["keep"].entry, 1);
    assert_eq!(inventory.entries[3].state, McpConfigState::Invalid);
    assert!(!inventory.contributes(3));
    let loaded = inventory.into_loaded();
    assert_eq!(loaded.servers.len(), 2);
    let TransportConfig::Stdio { args, .. } = &loaded.servers["docs"].transport else {
        panic!("stdio")
    };
    assert!(args.is_empty());
}

#[test]
fn untrusted_layers_are_visible_but_never_merged_or_expanded() {
    let dir = tempdir().expect("tempdir");
    let global = fixture(
        &dir.path().join("global.json"),
        &json!({"mcpServers": {"docs": {"command": "global"}}}),
        McpConfigScope::Global,
        true,
    );
    let project = fixture(
        &dir.path().join("project.json"),
        &json!({"mcpServers": {
            "docs": null,
            "project": {"command": "${MIMIR_INVENTORY_MISSING_ENV_561B}"}
        }}),
        McpConfigScope::Workspace,
        false,
    );
    let blocked = load_documents(vec![global.clone(), project.clone()]);
    assert_eq!(blocked.entries.len(), 3);
    assert!(
        blocked.entries[1..].iter().all(
            |entry| entry.state == McpConfigState::TrustBlocked && entry.diagnostics.is_empty()
        )
    );
    assert_eq!(blocked.effective.len(), 1);
    assert_eq!(blocked.effective["docs"].state, McpConfigState::Enabled);
    assert!(!blocked.contributes(1));
    assert!(blocked.into_loaded().warnings.is_empty());
    let trusted = load_documents(vec![
        global,
        McpConfigDocument {
            trusted: true,
            ..project
        },
    ]);
    assert_eq!(trusted.effective["docs"].state, McpConfigState::Tombstoned);
    assert_eq!(trusted.effective["project"].state, McpConfigState::Invalid);
    let loaded = trusted.into_loaded();
    assert!(loaded.servers.is_empty());
    assert_eq!(loaded.warnings.len(), 1);
}

#[test]
fn raw_definitions_stay_unexpanded_and_debug_and_inspection_redact_secrets() {
    let dir = tempdir().expect("tempdir");
    let source = fixture(
        &dir.path().join("config.json"),
        &json!({"mcpServers": {
            "http": {"url": "https://example.com/mcp?token=url-secret", "headers": {"Authorization": "header-secret"}},
            "stdio": {"command": "node", "args": ["arg-secret"], "env": {"TOKEN": "env-secret", "PATH": "${PATH}"}, "cwd": "/workspace", "requestTimeoutMs": 42},
            "off": {"enabled": false, "command": "uvx", "vendor": "vendor-secret"},
            "invalid": {"url": "https://user:password-secret@example.com"}
        }}),
        McpConfigScope::Global,
        true,
    );
    let inventory = load_documents(vec![source]);
    let stdio = inventory
        .entries
        .iter()
        .find(|entry| entry.name == "stdio")
        .expect("stdio");
    assert_eq!(stdio.raw["env"]["PATH"], "${PATH}");
    assert_eq!(stdio.redacted_definition()["requestTimeoutMs"], 42);
    assert_eq!(stdio.redacted_definition()["command"], "[REDACTED]");
    assert_eq!(stdio.redacted_definition()["cwd"], "[REDACTED]");
    let debug = format!("{inventory:?}");
    let inspection = inventory
        .entries
        .iter()
        .map(|entry| entry.redacted_definition().to_string())
        .collect::<Vec<_>>()
        .join("\n");
    for secret in [
        "url-secret",
        "header-secret",
        "arg-secret",
        "env-secret",
        "vendor-secret",
        "password-secret",
    ] {
        assert!(!debug.contains(secret), "Debug exposed {secret}");
        assert!(!inspection.contains(secret), "inspection exposed {secret}");
    }
    let loaded = inventory.into_loaded();
    let TransportConfig::Stdio { env, .. } = &loaded.servers["stdio"].transport else {
        panic!("stdio")
    };
    assert_eq!(env["PATH"], std::env::var("PATH").expect("PATH"));
    assert!(!loaded.warnings.join("\n").contains("password-secret"));
}

#[test]
fn embedding_host_supplies_read_only_defaults() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("managed.json");
    fs::write(&path, r#"{"mcpServers":{"example":{"command":"example"}}}"#).unwrap();
    let source = ConfigSource {
        cwd: dir.path().into(),
        agent_dir: dir.path().into(),
        project_trusted: false,
    };
    let inventory = load_documents(documents_with_host(&source, Some(path)));
    assert!(inventory.loaded().servers.contains_key("example"));
    assert!(inventory.edit_at(0, "example", true).is_err());
    assert!(
        inventory
            .begin_add(McpConfigScope::Global, "another", false)
            .is_ok()
    );
}
