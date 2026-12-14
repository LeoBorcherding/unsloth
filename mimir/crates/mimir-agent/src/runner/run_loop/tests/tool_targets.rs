/// The `target_path` each tool call announces when it starts.
async fn started_targets(
    workspace: &std::path::Path,
    calls: Vec<(&'static str, serde_json::Value)>,
) -> Vec<Option<String>> {
    let provider = ScriptedToolProvider::default();
    let count = calls.len();
    for (tool, input) in calls {
        provider.next_call(tool, input);
    }
    let agent = Agent::builder()
        .provider(provider.clone())
        .working_dir(workspace)
        .tool(mimir_tools::file_write::WriteFileTool)
        .tool(mimir_tools::file_edit::EditFileTool)
        .tool(mimir_tools::file_read::ReadFileTool)
        .build()
        .expect("agent should build");
    let (events, _registration) = capture_observations(&agent, "targets");
    for _ in 0..count {
        run_agent(&agent, RunInput::new("change the file"))
            .await
            .expect("the run completes");
    }
    events
        .lock()
        .unwrap()
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Tool(ToolEvent::Started { target_path, .. }) => {
                Some(target_path.clone())
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_running_file_write_names_its_workspace_file() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join("notes.md"), "draft\n").unwrap();
    let outside = workspace.path().parent().unwrap().join("elsewhere.md");
    let targets = started_targets(
        workspace.path(),
        vec![
            (
                mimir_tools::tool_names::WRITE_FILE,
                serde_json::json!({"path": "docs/../src/new.rs", "content": "fn main() {}\n"}),
            ),
            (
                mimir_tools::tool_names::EDIT_FILE,
                serde_json::json!({
                    "path": workspace.path().join("notes.md"),
                    "old_string": "draft",
                    "new_string": "final"
                }),
            ),
            (
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({"paths": ["notes.md"]}),
            ),
            (
                mimir_tools::tool_names::WRITE_FILE,
                serde_json::json!({"path": outside, "content": "x"}),
            ),
        ],
    )
    .await;
    assert_eq!(
        targets,
        [
            Some("src/new.rs".to_string()),
            Some("notes.md".to_string()),
            None,
            None
        ]
    );
}
