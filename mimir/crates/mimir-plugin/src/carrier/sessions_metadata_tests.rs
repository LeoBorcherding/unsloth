use super::*;

fn inventory() -> wit::McpInventory {
    wit::McpInventory {
        saved_revision: "saved".into(),
        applied_revision: None,
        configured_tools: 0,
        documents: vec![],
        entries: vec![],
        effective: vec![],
        live: vec![],
        live_available: false,
        diagnostics: vec![String::new()],
    }
}

#[test]
fn mcp_metadata_limit_accepts_exact_boundary_and_rejects_the_next_byte() {
    let mut value = inventory();
    let overhead = serde_json::to_vec(&value).unwrap().len();
    value.diagnostics[0] = "x".repeat(MAX_MCP_METADATA_BYTES - overhead);
    let value = bounded_mcp_inventory(value).unwrap();
    assert_eq!(
        serde_json::to_vec(&value).unwrap().len(),
        MAX_MCP_METADATA_BYTES
    );
    let mut value = value;
    value.diagnostics[0].push('x');
    assert!(
        matches!(bounded_mcp_inventory(value), Err(wit::McpError::Failed(message)) if message.contains("1 MiB"))
    );
}

#[test]
fn mcp_metadata_limit_counts_json_escaping_and_aggregate_rows() {
    let mut value = inventory();
    value.diagnostics = vec!["\0".repeat(MAX_MCP_METADATA_BYTES / 6)];
    assert!(bounded_mcp_inventory(value).is_err());
    let mut value = inventory();
    value.entries = (0..65_537)
        .map(|index| wit::McpConfigEntry {
            source: "source".into(),
            name: format!("metadata-{index}"),
            state: wit::McpConfigState::Disabled,
            contributes: true,
            definition_json: "{}".into(),
            diagnostics: vec![],
        })
        .collect();
    assert!(matches!(
        bounded_mcp_inventory(value),
        Err(wit::McpError::Failed(_))
    ));
}
