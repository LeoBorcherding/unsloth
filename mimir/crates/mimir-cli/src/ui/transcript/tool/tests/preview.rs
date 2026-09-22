use super::support::*;

#[test]
fn generic_and_mcp_preview_count_wrapped_rows_and_keep_tail_links() {
    for kind in [ToolDisplayKind::Generic, ToolDisplayKind::Mcp] {
        let output = format!("{}\nhttps://example.com/tail\nlast", "x".repeat(960));
        let tool = tool_with_kind("external", kind, "", Some(&output));
        let original = tool.clone();
        let preview = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let text = preview.lines.iter().map(line_text).collect::<Vec<_>>();
        assert_eq!(
            text.len(),
            6,
            "header + four data rows + omission: {text:?}"
        );
        assert_eq!(text[3], "    … +8 output lines (Ctrl+T to expand)");
        assert_eq!(text[4], "    https://example.com/tail");
        assert_eq!(text[5], "    last");
        assert_eq!(span_fg(&preview.lines[5], "last"), theme::muted_style().fg);
        assert!(preview.annotations.iter().any(|annotation| {
            annotation.row == 4
                && annotation.annotations.iter().any(|link| {
                    link.destination == "https://example.com/tail"
                        && &text[4][link.range.clone()] == "https://example.com/tail"
                })
        }));
        let full = tool_lines(&tool, 100, ToolOutputMode::Full);
        assert_eq!(full.lines.len(), 13);
        assert_eq!(tool, original);
    }
}

#[test]
fn compact_policy_never_hides_errors_or_interruptions() {
    for kind in [
        ToolDisplayKind::FileRead,
        ToolDisplayKind::FileContentSearch,
        ToolDisplayKind::FilePathSearch,
        ToolDisplayKind::Web,
        ToolDisplayKind::ImageView,
        ToolDisplayKind::Plan,
        ToolDisplayKind::Generic,
        ToolDisplayKind::Mcp,
    ] {
        for status in [ToolStatus::Error, ToolStatus::Interrupted] {
            let mut tool = tool_with_input_presentation(
                "external",
                RuntimeToolPresentation::new(kind, "Owner action")
                    .with_preview(ToolPreviewPolicy::Compact),
                json!({"paths": ["src/missing.rs"], "url": "https://example.com"}),
                Some("Permission denied\none\ntwo\nthree\nfour\nfinal diagnostic"),
            );
            tool.status = status;
            let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview);
            let text = rendered
                .lines
                .iter()
                .map(line_text)
                .collect::<Vec<_>>()
                .join("\n");
            assert!(text.contains("Permission denied"), "{kind:?}: {text}");
            assert!(text.contains("final diagnostic"), "{kind:?}: {text}");
            assert!(text.contains("… +2 output lines"), "{kind:?}: {text}");
            assert!(!super::super::tool_is_groupable_exploration(&tool));
        }
    }
}

#[test]
fn partial_edit_failure_keeps_diff_and_error_reason() {
    let mut tool = edit_tool_with_file_change_profile("src/lib.rs", "old", "new", 1);
    tool.status = ToolStatus::Error;
    tool.set_complete_output("Second edit failed: anchor no longer exists");
    let text = tool_lines(&tool, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("old"), "{text}");
    assert!(text.contains("new"), "{text}");
    assert!(
        text.contains("Second edit failed: anchor no longer exists"),
        "{text}"
    );
}

#[test]
fn native_status_errors_and_custom_status_presentations_are_visible() {
    let mut tool = tool_with_input_presentation(
        "update_status",
        mimir_tools::status_update::StatusUpdateTool.presentation(&json!({})),
        json!({}),
        Some("Invalid dependency"),
    );
    tool.status = ToolStatus::Error;
    let text = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("Invalid dependency"));
    tool.status = ToolStatus::Done;
    tool.presentation.title = "Owner status result".into();
    let text = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("Owner status result"));
    assert!(text.contains("Invalid dependency"));
}

#[test]
fn failed_read_separates_successful_exploration_groups() {
    use super::super::super::{cell::ThinkingState, turn::render_parts};
    use crate::state::{TextPart, TurnPart};

    let read = |path| {
        tool_with_input_kind(
            "read_file",
            ToolDisplayKind::FileRead,
            json!({"paths": [path]}),
            Some("file body"),
        )
    };
    let first = read("first.rs");
    let mut failed = read("missing.rs");
    failed.status = ToolStatus::Error;
    failed.set_complete_output("File not found");
    let last = read("last.rs");
    let parts = [
        TurnPart::Tool(first),
        TurnPart::Tool(failed),
        TurnPart::Tool(last),
        TurnPart::Text(TextPart::from("done")),
    ];
    let text = render_parts(&parts, 80, ToolOutputMode::Preview, ThinkingState::Complete)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    let first = text.find("first.rs").unwrap();
    let failure = text.find("File not found").unwrap();
    let last = text.find("last.rs").unwrap();
    assert!(first < failure && failure < last, "{text}");
    assert!(
        !text.contains("file body"),
        "successful reads remain compact: {text}"
    );
}
