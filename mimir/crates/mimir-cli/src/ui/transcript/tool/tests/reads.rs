use super::support::*;

#[test]
fn update_status_receipt_is_quiet_but_details_and_full_history_retain_active_items() {
    let tool = tool_with_input_presentation(
        "update_status",
        mimir_tools::status_update::StatusUpdateTool.presentation(&json!({})),
        json!({
            "items": [
                {
                    "step": "Map repository",
                    "active_form": "Mapping the repository",
                    "status": "completed",
                    "blocked_by": []
                },
                {
                    "step": "Inspect Python package",
                    "active_form": "Inspecting the Python package",
                    "status": "in_progress",
                    "blocked_by": [1]
                }
            ]
        }),
        Some("Status updated (2 items):\n1. [x] Map repository\n2. [>] Inspect Python package"),
    );

    let parts = [crate::state::TurnPart::Tool(tool.clone())];
    assert!(part_rows(&parts, 80, ToolOutputMode::Preview, false).is_empty());
    let details = part_rows(&parts, 80, ToolOutputMode::Preview, true);
    assert_eq!(details.first().map(String::as_str), Some("◆︎ Update status"));
    let full = tool_lines(&tool, 80, ToolOutputMode::Full).lines;
    assert!(
        full.iter()
            .map(line_text)
            .any(|line| line.contains("Inspect Python package"))
    );
    assert_eq!(full[0].spans[1].style.fg, theme::body_style().fg);
    assert!(
        full.iter()
            .map(line_text)
            .any(|line| line.contains("Status updated"))
    );
}

#[test]
fn grouped_read_budget_limits_are_visible_without_expanding_file_content() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["large.rs", "later.rs"], "end_line": 500 }),
        Some("fn kept() {}"),
    );
    let mut entry = file_read_entry("large.rs", 1, 240, 600);
    entry.requested_end_line = Some(500);
    tool.output_profile = Some(multi_file_read_profile(vec![entry]));
    let text = part_rows(
        &[crate::state::TurnPart::Tool(tool)],
        100,
        ToolOutputMode::Preview,
        false,
    )
    .join("\n");
    assert!(text.contains("Read large.rs:1-240"), "{text}");
    assert!(text.contains("partial read"), "{text}");
    assert!(text.contains("1 file not read"), "{text}");
    assert!(!text.contains("kept"), "{text}");
}
