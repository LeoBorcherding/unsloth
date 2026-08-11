use super::*;

#[tokio::test]
async fn ordinary_cargo_failure_is_exact_and_retains_failure_facts() {
    let temp = tempfile::tempdir().unwrap();
    let raw = format!(
        "{}---- tests::fails stdout ----\nthread 'tests::fails' panicked at src/lib.rs:9\ntest result: FAILED. 0 passed; 1 failed\n",
        "   Compiling demo v0.1.0\n".repeat(200)
    );
    let result = shell_result(raw.clone(), 101);
    let projection = project_tool_output(
        &test_agent(temp.path()),
        cersei_tools::tool_names::SHELL,
        &serde_json::json!({"command": "cargo test -p demo"}),
        &result,
        Duration::from_millis(999),
    )
    .await;

    assert_eq!(projection.display.text, raw);
    assert_eq!(projection.model_text, projection.display.text);
    assert!(projection.reductions.is_empty());
    assert!(projection.raw_artifact.is_none());
    let shell = projection.retention.shell.as_ref().unwrap();
    assert_eq!(shell.command, "cargo test -p demo");
    assert_eq!(shell.exit_code, Some(101));
    assert_eq!(shell.cwd.as_deref(), Some("/repo"));
    assert_eq!(shell.duration_ms, 321);
    assert!(projection.retention.failure.is_error);
    assert!(
        projection
            .retention
            .failure
            .critical_lines
            .iter()
            .any(|line| line.contains("tests::fails"))
    );
}

#[test]
fn typed_shell_metadata_round_trips_through_tool_details() {
    let result = ToolResult::success("ok").with_shell_metadata(serde_json::json!({
        "command": "cargo check",
        "exitCode": 0,
        "timedOut": false,
        "requestedTimeoutSeconds": 60,
        "cwd": "/repo",
        "newCwd": "/repo/crates",
        "duration_ms": 42,
        "status": "completed"
    }));
    let details = result.details();
    let restored = ShellExecutionMetadata::from_details(&details).unwrap();
    assert_eq!(restored.command, "cargo check");
    assert_eq!(restored.exit_code, Some(0));
    assert_eq!(restored.new_cwd.as_deref(), Some("/repo/crates"));
}
