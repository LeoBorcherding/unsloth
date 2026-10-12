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
fn update_status_completed_output_is_compact() {
    let tool = tool_with_input_presentation(
        "update_status",
        mimir_tools::status_update::StatusUpdateTool.presentation(&json!({})),
        json!({
            "items": [
                {
                    "step": "Summarize findings",
                    "active_form": "Summarizing findings",
                    "status": "completed",
                    "blocked_by": []
                }
            ]
        }),
        Some("Status updated (1 items):\n1. [x] Summarize findings"),
    );

    let parts = [crate::state::TurnPart::Tool(tool.clone())];
    assert!(part_rows(&parts, 80, ToolOutputMode::Preview, false).is_empty());
    let full = tool_lines(&tool, 80, ToolOutputMode::Full).lines;
    assert!(
        full.iter()
            .map(line_text)
            .any(|line| line.contains("Summarize findings"))
    );
    assert!(
        full.iter()
            .map(line_text)
            .any(|line| line.contains("[x] Summarize findings"))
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

#[test]
fn read_file_full_output_preserves_plain_text_and_highlighting() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["src/lib.rs"] }),
        Some("fn main() {}"),
    );
    tool.output_profile = Some(file_read_profile("src/lib.rs", 7, 7, 7));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Full).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Read: src/lib.rs");
    assert_eq!(rendered[1], "  src/lib.rs [7 – 7 of 7]");
    assert_eq!(rendered[2], "  └ fn main() {}");
    assert_eq!(lines[0].spans[0].style.fg, theme::tool_name_style().fg);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[0].style.fg, theme::block_border_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_lead_style().fg);
    assert!(
        lines[2]
            .spans
            .iter()
            .skip(1)
            .any(|span| span.style.fg.is_some())
    );
}

#[test]
fn read_preview_shows_compact_event_and_total_range() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["big-file.ts"], "start_line": 1, "end_line": 700 }),
        Some("const x = 1;\nconst y = 2;"),
    );
    tool.output_profile = Some(file_read_profile("/abs/big-file.ts", 1, 700, 5_000));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Read: big-file.ts");
    assert_eq!(rendered[1], "  /abs/big-file.ts [1 – 700 of 5,000]");
    assert!(!rendered.iter().any(|line| line.contains("const x")));
    assert!(!rendered.iter().any(|line| is_tool_body_row(line)));
}

#[test]
fn multi_file_read_lead_uses_profile_path_and_read_files_label() {
    let mut tool = tool_with_input_presentation(
        "read_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileRead, "Read files"),
        json!({ "paths": ["/repo/Cargo.toml", "/repo/src/lib.rs"], "start_line": 31 }),
        Some("[workspace]\nresolver = \"2\""),
    );
    tool.output_profile = Some(multi_file_read_profile(vec![
        file_read_entry("/repo/Cargo.toml", 31, 340, 340),
        file_read_entry("/repo/src/lib.rs", 31, 50, 120),
    ]));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[0], "◆︎ Read files");
    assert_eq!(rendered[1], "  /repo/Cargo.toml [31 – 340 of 340]");
    assert_eq!(rendered[2], "  /repo/src/lib.rs [31 – 50 of 120]");
    assert!(!rendered.iter().any(|line| line.contains("[workspace]")));
    assert!(!rendered.iter().any(|line| line.contains("resolver")));
    assert!(!rendered.iter().any(|line| line.contains("{}")));
}

#[test]
fn file_view_full_output_shows_model_visibility_notes() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["big-file.ts"], "start_line": 1, "end_line": 1000 }),
        Some("const x = 1;"),
    );
    tool.output_profile = Some(file_read_profile("/abs/big-file.ts", 1, 1_000, 5_000));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(rendered.iter().any(|line| line == "  └ const x = 1;"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("file view: 1 – 1,000 of 5,000"))
    );
    assert!(rendered.iter().any(|line| {
        line.contains(
            "more below: call read_file with paths=[\"/abs/big-file.ts\"], start_line=1001",
        )
    }));
}

#[test]
fn hidden_read_context_visibility_suppresses_file_view_notes() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["big-file.ts"], "start_line": 1, "end_line": 1000 }),
        Some("File content was compacted before model context: big-file.ts."),
    );
    tool.output_profile = Some(file_read_profile("/abs/big-file.ts", 1, 1_000, 5_000));
    tool.context_visibility = Some(ToolContextVisibility {
        state: ToolContextVisibilityState::Hidden,
        source_spans: Vec::new(),
    });

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("file view: 1 – 1,000 of 5,000"))
    );
}

#[test]
fn read_file_full_output_hides_headers_and_line_numbers() {
    let output = "\
--- /abs/src/lib.rs ---
[Lines: 1-2 of 2]
1\tfn main() {}
2\t";
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["/abs/src/lib.rs"] }),
        Some(output),
    );
    let entry = file_read_entry("/abs/src/lib.rs", 1, 2, 2);
    tool.output_profile = Some(multi_file_read_profile(vec![entry]));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(rendered.iter().any(|line| line == "  └ fn main() {}"));
    assert!(!rendered.iter().any(|line| line.contains("[Lines:")));
}

#[test]
fn read_file_full_output_renders_empty_files_as_empty_file() {
    let output = "\
--- /tmp/empty.txt ---
[Lines: 1-1 of 1]
1\t";
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["/tmp/empty.txt"] }),
        Some(output),
    );
    tool.output_profile = Some(multi_file_read_profile(vec![FileReadEntry {
        path: "/tmp/empty.txt".to_string(),
        start_line: Some(1),
        end_line: Some(1),
        total_lines: 1,
        lines_returned: 1,
        requested_start_line: None,
        requested_end_line: None,
        content_fingerprint: "empty".to_string(),
    }]));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(rendered.iter().any(|line| line == "  └ empty file"));
}

#[test]
fn duplicate_model_compaction_notes_are_deduped() {
    let mut tool = tool_with_kind("shell", ToolDisplayKind::Shell, "run", Some("short"));
    let compaction = ToolResultCompaction::new(
        ToolResultCompactionStage::OutputCap,
        "shell",
        12_000,
        1_200,
        "generic-char-cap",
        "generic",
    )
    .with_tool_call_id("tool-1");
    tool.add_model_compaction(compaction.clone());
    tool.add_model_compaction(compaction);

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);
    let note_count = rendered
        .iter()
        .filter(|line| line.contains("excerpted for model: 12KB -> 1.2KB"))
        .count();

    assert_eq!(note_count, 1);
}

#[test]
fn full_output_keeps_artifact_compaction_note_compact() {
    let artifact_path =
        "artifacts/tool-output/ab/abcdef0123456789abcdef0123456789abcdef0123456789.txt";
    let mut tool = tool_with_kind("shell", ToolDisplayKind::Shell, "run", Some("short"));
    tool.restored_artifact_path = Some(artifact_path.into());
    tool.add_model_compaction(
        ToolResultCompaction::new(
            ToolResultCompactionStage::OutputCap,
            "shell",
            120_000,
            1_200,
            "deterministic-fallback",
            "generic",
        )
        .with_tool_call_id("tool-1")
        .with_artifact(artifact_path, "deterministic-fallback"),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("raw artifact saved"))
    );
    assert!(!rendered.iter().any(|line| line.contains(artifact_path)));
}

#[test]
fn projection_visibility_reports_excerpt_artifact_and_fallback() {
    let mut tool = tool_with_kind("shell", ToolDisplayKind::Shell, "run", Some("rich display"));
    tool.output_projection = Some(ToolOutputProjection {
        display: ToolDisplayProjection {
            text: "persisted display".to_string(),
            availability: ToolDisplayAvailability::RawArtifactPreferred,
        },
        model_text: "model excerpt".to_string(),
        raw_artifact: Some(RawOutputArtifact {
            path: "artifacts/tool-output/aa/hash.txt".to_string(),
            sha256: "hash".to_string(),
            bytes: 10_000,
            publication_id: String::new(),
        }),
        reductions: vec![OutputReduction::new(
            OutputReductionKind::GenericExcerpt,
            "generic-excerpt",
            "budget",
            3_000,
            1_000,
            true,
        )],
        retention: ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: ToolFailureFacts {
                is_error: true,
                retry_policy: "retryable".to_string(),
                critical_lines: Vec::new(),
            },
        },
    });
    tool.restored_display_source = Some(RestoredToolDisplaySource::PersistedDisplay);

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("excerpted for model"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("raw artifact saved"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("raw artifact unavailable"))
    );
}

#[test]
fn read_preview_omits_returned_snippet_and_truncation_footer() {
    let output = (1..=20)
        .map(|line| format!("const value{line} = {line};"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["src/lib.ts"], "start_line": 1, "end_line": 20 }),
        Some(&output),
    );
    let mut tool = tool;
    tool.output_profile = Some(file_read_profile("src/lib.ts", 1, 20, 20));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered[0], "◆︎ Read: src/lib.ts");
    assert_eq!(rendered[1], "  src/lib.ts [1 – 20 of 20]");
    assert!(!rendered.iter().any(|line| line.contains("value")));
    assert!(!rendered.iter().any(|line| is_tool_body_row(line)));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Ctrl+T to expand"))
    );
}

#[test]
fn read_without_range_data_names_its_path_in_the_title_only() {
    let tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["src/lib.rs"] }),
        None,
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(rendered, ["◆︎ Read: src/lib.rs"]);
}

#[test]
fn read_output_wraps_under_content_column() {
    let tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["src/lib.rs"] }),
        Some("a very long line that wraps cleanly"),
    );

    let rendered = rendered_rows(&tool, 24, ToolOutputMode::Full);

    assert_eq!(rendered[1], "  └ a very long line");
    assert_eq!(rendered[2], "    that wraps cleanly");
}

#[test]
fn failed_read_names_its_path_once() {
    let input = json!({"paths": ["artifacts/report.json"]});
    let mut tool = tool_with_input_presentation(
        mimir_tools::tool_names::READ_FILE,
        mimir_tools::file_read::ReadFileTool.presentation(&input),
        input,
        Some("File not found: artifacts/report.json"),
    );
    tool.status = ToolStatus::Error;

    let rows = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    assert_eq!(
        rows.iter()
            .filter(|row| row.contains("artifacts/report.json"))
            .count(),
        2,
        "{rows:#?}"
    );
    assert_eq!(rows[0], "◆︎ Read: artifacts/report.json");
    assert!(rows[1].contains("File not found"), "{rows:#?}");
}
