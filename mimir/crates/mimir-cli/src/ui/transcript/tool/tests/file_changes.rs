use super::support::*;

#[test]
fn created_and_deleted_file_change_profiles_keep_status_labels() {
    let mut created = tool_with_input_kind(
        "write_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "new.txt" }),
        Some("created"),
    );
    created.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "new.txt",
            FileChangeStatus::Created,
            "",
            "hello\n",
            None,
            1,
        ),
    )));

    let mut deleted = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "old.txt" }),
        Some("deleted"),
    );
    deleted.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff("old.txt", FileChangeStatus::Deleted, "bye\n", "", None, 1),
    )));

    let created_rendered = rendered_rows(&created, 80, ToolOutputMode::Preview);
    let deleted_rendered = rendered_rows(&deleted, 80, ToolOutputMode::Preview);

    assert!(
        created_rendered
            .iter()
            .any(|line| { line.contains("new.txt · created") && line.contains("+1 -0") })
    );
    assert!(
        deleted_rendered
            .iter()
            .any(|line| { line.contains("old.txt · deleted") && line.contains("+0 -1") })
    );
}
