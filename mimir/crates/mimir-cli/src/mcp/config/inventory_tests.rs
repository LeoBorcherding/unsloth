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
fn invalid_and_missing_documents_have_source_diagnostics_without_hiding_siblings() {
    let dir = tempdir().expect("tempdir");
    let malformed = dir.path().join("malformed.json");
    fs::write(&malformed, "{bad-json-secret").expect("write");
    let documents = vec![
        document(malformed, McpConfigScope::Workspace, false),
        fixture(
            &dir.path().join("wrong-root.json"),
            &json!({"mcpServers": []}),
            McpConfigScope::Global,
            true,
        ),
        document(
            dir.path().join("missing.json"),
            McpConfigScope::Global,
            true,
        ),
        fixture(
            &dir.path().join("valid.json"),
            &json!({"mcpServers": {"docs": {"command": "server"}}}),
            McpConfigScope::Global,
            true,
        ),
    ];
    let inventory = load_documents(documents);
    assert_eq!(inventory.documents[0].diagnostics.len(), 1);
    assert_eq!(inventory.documents[1].diagnostics.len(), 1);
    assert!(!inventory.documents[2].exists);
    assert!(inventory.documents[2].diagnostics.is_empty());
    assert!(!format!("{inventory:?}").contains("bad-json-secret"));
    let loaded = inventory.into_loaded();
    assert_eq!(loaded.servers.len(), 1);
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
fn server_limit_is_visible_and_maps_exactly_to_runtime_selection() {
    let dir = tempdir().expect("tempdir");
    let entries: Map<String, Value> = (0..105)
        .map(|index| (format!("server{index:03}"), json!({"command": "server"})))
        .collect();
    let source = fixture(
        &dir.path().join("config.json"),
        &json!({"mcpServers": entries}),
        McpConfigScope::Global,
        true,
    );
    let inventory = load_documents(vec![source]);
    assert_eq!(inventory.entries.len(), 105);
    assert_eq!(
        inventory
            .effective
            .values()
            .filter(|entry| entry.state == McpConfigState::LimitExceeded)
            .count(),
        5
    );
    let enabled = inventory
        .effective
        .iter()
        .filter(|(_, config)| config.state == McpConfigState::Enabled)
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    let loaded = inventory.into_loaded();
    assert_eq!(enabled, loaded.servers.into_keys().collect::<Vec<_>>());
    assert_eq!(loaded.warnings.len(), 1);
}

#[test]
fn repaired_invalid_layer_retains_diagnostics_but_runtime_uses_final_fields_only() {
    let dir = tempdir().expect("tempdir");
    let first = fixture(
        &dir.path().join("first.json"),
        &json!({"mcpServers": {"docs": {"command": 42, "env": {"OLD": "old"}}}}),
        McpConfigScope::Global,
        true,
    );
    let second = fixture(
        &dir.path().join("second.json"),
        &json!({"mcpServers": {"docs": {"command": "server", "env": {"NEW": "new"}}}}),
        McpConfigScope::Workspace,
        true,
    );
    let inventory = load_documents(vec![first, second]);
    assert_eq!(inventory.entries[0].state, McpConfigState::Invalid);
    assert_eq!(inventory.entries[0].diagnostics.len(), 1);
    assert!(!inventory.contributes(0));
    assert_eq!(inventory.effective["docs"].field_origins["env"], 1);
    let loaded = inventory.into_loaded();
    assert!(loaded.warnings.is_empty());
    let TransportConfig::Stdio { env, .. } = &loaded.servers["docs"].transport else {
        panic!("stdio")
    };
    assert_eq!(env, &BTreeMap::from([("NEW".into(), "new".into())]));
}

#[test]
fn crate_inventory_api_and_runtime_use_the_same_project_layers() {
    let dir = tempdir().expect("tempdir");
    let agent = dir.path().join("agent");
    let project = dir.path().join("project");
    fs::create_dir_all(&agent).expect("agent directory");
    fs::create_dir_all(project.join(".mimir")).expect("project directory");
    let name = "mimir_inventory_api_713d";
    fixture(
        &agent.join("mcp.json"),
        &json!({"mcpServers": {name: {"command": "global"}}}),
        McpConfigScope::Global,
        true,
    );
    fixture(
        &project.join(".mcp.json"),
        &json!({"mcpServers": {name: {"enabled": false}}}),
        McpConfigScope::Workspace,
        true,
    );
    fixture(
        &project.join(".mimir/mcp.json"),
        &json!({"mcpServers": {name: {"enabled": null, "command": "project"}}}),
        McpConfigScope::Workspace,
        true,
    );
    for trusted in [false, true] {
        let inventory = crate::mcp::inventory::load(&agent, &project, trusted);
        let runtime = crate::mcp::config::load(&ConfigSource {
            agent_dir: agent.clone(),
            cwd: project.clone(),
            project_trusted: trusted,
        });
        assert_eq!(inventory.effective[name].state, McpConfigState::Enabled);
        assert_eq!(
            inventory
                .entries
                .iter()
                .filter(|entry| entry.name == name)
                .count(),
            3
        );
        let TransportConfig::Stdio { command, .. } = &runtime.servers[name].transport else {
            panic!("stdio")
        };
        assert_eq!(command, if trusted { "project" } else { "global" });
        assert!(inventory.into_loaded().servers == runtime.servers);
    }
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
