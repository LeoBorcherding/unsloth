use super::support::*;

#[test]
fn explicit_public_text_replaces_machine_output_in_preview_and_full_view() {
    for kind in [ToolDisplayKind::Generic, ToolDisplayKind::Mcp] {
        let machine = r#"{"result":"machine report","session_id":"private-diagnostic"}"#;
        let mut tool = tool_with_kind("external_worker", kind, "", Some(machine));
        tool.display_content = vec![
            mimir_types::DisplayContent::text("Finished · 00:02\nThe worker's actual response."),
            mimir_types::DisplayContent::text(
                "Task: Inspect the picker\nExact handoff and activity",
            ),
        ];
        for width in [100, 60] {
            for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
                let text = rendered(&tool, width, mode);
                assert!(text.contains("The worker's actual response."), "{text}");
                assert!(text.contains("Task: Inspect the picker"), "{text}");
                assert!(!text.contains("machine report"), "{text}");
                assert!(!text.contains("private-diagnostic"), "{text}");
            }
        }
        assert_eq!(tool.output().as_deref(), Some(machine));
        tool.display_content.clear();
        assert!(rendered(&tool, 100, ToolOutputMode::Full).contains("machine report"));
    }
}

#[test]
fn mixed_public_resources_remain_readable_without_machine_or_binary_dump() {
    use mimir_types::DisplayContent;
    for kind in [ToolDisplayKind::Generic, ToolDisplayKind::Mcp] {
        let mut tool = tool_with_kind("external", kind, "", Some("MODEL_ONLY_SECRET"));
        tool.display_content = vec![
            DisplayContent::text("Report attached"),
            DisplayContent::ResourceText {
                uri: "resource://report".into(),
                mime_type: Some("text/plain".into()),
                text: "Actual report contents".into(),
            },
            DisplayContent::ResourceLink {
                uri: "https://example.com/report".into(),
                name: "report".into(),
                title: Some("Full report".into()),
                description: Some("Additional findings".into()),
                mime_type: None,
                size: None,
            },
            DisplayContent::ResourceBlob {
                uri: "resource://binary".into(),
                mime_type: Some("application/pdf".into()),
                blob: "BINARY_PAYLOAD".into(),
            },
        ];
        let text = rendered(&tool, 100, ToolOutputMode::Full);
        for expected in [
            "Report attached",
            "resource://report",
            "Actual report contents",
            "Full report",
            "https://example.com/report",
            "Additional findings",
            "resource://binary",
            "application/pdf",
        ] {
            assert!(text.contains(expected), "{expected}: {text}");
        }
        assert!(text.find("Report attached") < text.find("Actual report contents"));
        assert!(text.find("Actual report contents") < text.find("Additional findings"));
        assert!(!text.contains("MODEL_ONLY_SECRET"));
        assert!(!text.contains("BINARY_PAYLOAD"));
    }
}

#[test]
fn clipped_preview_keeps_the_lead_not_a_false_middle_tail() {
    let output = format!(
        "Finished\nActual response\nTask: Inspect the picker\nDetails\n{}",
        "middle-only\n".repeat(2_100)
    );
    let tool = tool_with_kind(
        "external_worker",
        ToolDisplayKind::Generic,
        "",
        Some(&output),
    );
    let text = rendered(&tool, 100, ToolOutputMode::Preview);
    assert!(text.contains("Actual response"), "{text}");
    assert!(text.contains("Task: Inspect the picker"), "{text}");
    assert!(text.contains("output clipped"), "{text}");
    assert!(!text.contains("middle-only"), "{text}");
}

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
fn compact_policy_never_hides_errors_and_interruptions_stay_muted() {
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
        let mut tool = tool_with_input_presentation(
            "external",
            RuntimeToolPresentation::new(kind, "Owner action")
                .with_preview(ToolPreviewPolicy::Compact),
            json!({"paths": ["src/missing.rs"], "url": "https://example.com"}),
            Some("Permission denied\none\ntwo\nthree\nfour\nfinal diagnostic"),
        );
        tool.status = ToolStatus::Error;
        let text = rendered(&tool, 100, ToolOutputMode::Preview);
        assert!(text.contains("Permission denied"), "{kind:?}: {text}");
        assert!(text.contains("final diagnostic"), "{kind:?}: {text}");
        assert!(text.contains("… +2 output lines"), "{kind:?}: {text}");
        assert!(!super::super::tool_is_groupable_exploration(&tool));

        tool.status = ToolStatus::Interrupted;
        let preview = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let rows = preview.lines.iter().map(line_text).collect::<Vec<_>>();
        assert_eq!(rows[0], "◆︎ Owner action · interrupted", "{kind:?}");
        assert!(
            !rows.iter().any(|row| row.contains("Permission denied")),
            "{kind:?}: {rows:?}"
        );
        assert_eq!(preview.lines[0].spans[0].style, theme::muted_style());
        assert!(
            preview.lines[0]
                .spans
                .iter()
                .all(|span| span.style.fg != theme::error_style().fg)
        );
        let full = rendered(&tool, 100, ToolOutputMode::Full);
        assert!(full.contains("final diagnostic"), "{kind:?}: {full}");
        assert!(!super::super::tool_is_groupable_exploration(&tool));
    }
}

#[test]
fn owner_failure_summary_replaces_the_raw_body_in_preview() {
    let mut tool = tool_with_input_presentation(
        "external",
        RuntimeToolPresentation::new(ToolDisplayKind::Generic, "Create cohort"),
        json!({}),
        None,
    );
    let mut finished = tool.presentation.clone();
    finished.title = "Couldn't create the cohort".into();
    finished.summary = Some("a check's coverage \"GPU 1\" must be a short id".into());
    tool.finish(&failed_tool(
        "{\"error\":{\"code\":\"invalid_identifier\"}}",
        finished,
    ));
    assert_eq!(tool.status, ToolStatus::Error);

    let preview = tool_lines(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(
        preview.lines.iter().map(line_text).collect::<Vec<_>>(),
        ["◆︎ Couldn't create the cohort: a check's coverage \"GPU 1\" must be a short id"]
    );
    assert!(
        preview.lines[0]
            .spans
            .iter()
            .all(|span| span.style.fg == theme::error_style().fg)
    );
    let full = rendered(&tool, 100, ToolOutputMode::Full);
    assert!(full.contains("invalid_identifier"), "{full}");

    // A summary the call already had describes its input, not the failure.
    let mut described = tool_with_input_presentation(
        "external",
        RuntimeToolPresentation::new(ToolDisplayKind::Generic, "Find files").with_summary("*.rs"),
        json!({}),
        None,
    );
    let presentation = described.presentation.clone();
    described.finish(&failed_tool("invalid glob", presentation));
    let preview = rendered(&described, 100, ToolOutputMode::Preview);
    assert!(preview.starts_with("◆︎ Find files: *.rs"), "{preview}");
    assert!(preview.contains("invalid glob"), "{preview}");
}

#[test]
fn failed_file_change_keeps_diff_and_error_reason() {
    // A plugin tool can fail after applying part of its change; edit_file
    // changes nothing when it fails.
    let mut tool = edit_tool_with_file_change_profile("src/lib.rs", "old", "new", 1);
    tool.name = "plugin_edit".into();
    tool.status = ToolStatus::Error;
    tool.set_complete_output("Second hunk failed: context no longer matches");
    let text = rendered(&tool, 100, ToolOutputMode::Preview);
    assert!(text.contains("old"), "{text}");
    assert!(text.contains("new"), "{text}");
    assert!(
        text.contains("Second hunk failed: context no longer matches"),
        "{text}"
    );
}

#[test]
fn failing_quiet_calls_stay_visible_but_interrupted_ones_hide() {
    let mut tool = tool_with_input_presentation(
        "update_status",
        mimir_tools::status_update::StatusUpdateTool.presentation(&json!({})),
        json!({}),
        Some("Invalid dependency"),
    );
    tool.status = ToolStatus::Error;
    let rows = part_rows(
        &[crate::state::TurnPart::Tool(tool.clone())],
        80,
        ToolOutputMode::Preview,
        false,
    );
    assert_eq!(rows[0], "◆︎ Update status");
    assert!(rows.iter().any(|row| row.contains("Invalid dependency")));

    tool.status = ToolStatus::Interrupted;
    let parts = [crate::state::TurnPart::Tool(tool)];
    assert!(part_rows(&parts, 80, ToolOutputMode::Preview, false).is_empty());
    assert_eq!(
        part_rows(&parts, 80, ToolOutputMode::Preview, true),
        ["◆︎ Update status · interrupted"]
    );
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
