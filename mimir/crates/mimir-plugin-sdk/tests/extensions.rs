use mimir_plugin_sdk::raw::session_control as api;
use serde_json::json;

#[test]
fn scoped_reload_status_uses_generated_snake_case_wire_contract() {
    let status = api::PluginReloadStatus {
        operation_id: "84c1b18e-61dc-4bc1-b366-dc80e6db9c37".into(),
        generation: 4,
        session_id: "target".into(),
        status: api::PluginReloadPhase::Deferred,
        changed: 0,
        diagnostic_count: 0,
        error: None,
    };
    let expected = json!({"operation_id":"84c1b18e-61dc-4bc1-b366-dc80e6db9c37","generation":4,"session_id":"target","status":"deferred","changed":0,"diagnostic_count":0,"error":null});
    assert_eq!(serde_json::to_value(&status).unwrap(), expected);
    let decoded: api::PluginReloadStatus = serde_json::from_value(expected).unwrap();
    assert_eq!(decoded.status, api::PluginReloadPhase::Deferred);
    assert_eq!(
        serde_json::to_value(api::PluginReloadError::ReconcileFailed).unwrap(),
        "reconcile_failed"
    );
    assert_eq!(
        serde_json::to_value(api::PluginReloadError::SessionClosed).unwrap(),
        "session_closed"
    );
}

#[test]
fn inventory_distinguishes_selection_from_live_activation_and_selected_frontend() {
    let entry = api::PluginInventoryEntry {
        id: "example.installed".into(),
        name: "Installed, not active".into(),
        version: "1.0.0".into(),
        lifetime: api::ExtensionLifetime::Runtime,
        installed: true,
        enabled: false,
        eligible: true,
        selected: false,
        selected_frontend: true,
        live: true,
        mounted: true,
        pending: true,
        retained: false,
        load_failed: false,
        runtime_failed: false,
        missing_requirements: Vec::new(),
        mount_id: Some("42".into()),
    };
    let wire = serde_json::to_value(entry).unwrap();
    assert_eq!(wire["lifetime"], "runtime");
    assert_eq!(wire["enabled"], false);
    assert_eq!(wire["selected"], false);
    assert_eq!(wire["selected_frontend"], true);
    assert_eq!(wire["live"], true);
    let decoded: api::PluginInventoryEntry = serde_json::from_value(wire).unwrap();
    assert!(decoded.pending && decoded.selected_frontend && decoded.live);
}
