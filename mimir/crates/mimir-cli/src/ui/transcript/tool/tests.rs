use cersei_agent::events::{ToolResultCompaction, ToolResultCompactionStage};
use cersei_tools::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileReadEntry, FileReadProfile,
    RetrievalAnchor, RetrievalProfile, Tool, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile,
    ToolPresentation as RuntimeToolPresentation, ToolPreviewPolicy,
};
use ratatui::{style::Modifier, text::Line};
use serde_json::json;

use crate::state::{
    ToolCall, ToolContextSourceSpan, ToolContextVisibility, ToolContextVisibilityState, ToolStatus,
};

use super::super::super::theme;
use super::output::{FULL_MAX_CHARS, PREVIEW_MAX_CHARS};
use super::{ToolOutputMode, grouped_exploration_lines, tool_lines};

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn span_fg(line: &Line<'_>, text: &str) -> Option<ratatui::style::Color> {
    line.spans
        .iter()
        .find(|span| span.content.as_ref() == text)
        .and_then(|span| span.style.fg)
}

fn is_tool_body_row(line: &str) -> bool {
    line.starts_with("│ └ ") || line.starts_with("│   ")
}

fn tool_with_kind(
    name: &str,
    display_kind: ToolDisplayKind,
    summary: &str,
    output: Option<&str>,
) -> ToolCall {
    let input = if summary.is_empty() {
        serde_json::Value::Null
    } else {
        json!({ "command": summary })
    };
    tool_with_input_kind(name, display_kind, input, output)
}

fn tool_with_input_kind(
    name: &str,
    display_kind: ToolDisplayKind,
    input: serde_json::Value,
    output: Option<&str>,
) -> ToolCall {
    tool_with_input_presentation(
        name,
        RuntimeToolPresentation::new(display_kind),
        input,
        output,
    )
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "test helper accepts inline json! values for readable fixtures"
)]
fn tool_with_input_presentation(
    name: &str,
    presentation: RuntimeToolPresentation,
    input: serde_json::Value,
    output: Option<&str>,
) -> ToolCall {
    let mut tool = ToolCall::running("tool-1", name, &input, presentation);
    tool.status = ToolStatus::Done;
    if let Some(output) = output {
        tool.output_full = Some(output.to_string());
    }
    tool
}

fn no_match_tool(mut tool: ToolCall, display_kind: ToolDisplayKind) -> ToolCall {
    let defaults = tool.presentation.clone();
    tool.presentation = RuntimeToolPresentation::no_matches(display_kind).merge_defaults(defaults);
    tool
}

fn edit_tool_with_file_change_profile(
    path: &str,
    old: &str,
    new: &str,
    replacements: u64,
) -> ToolCall {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": path }),
        Some("Edited file."),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            path,
            FileChangeStatus::Updated,
            old,
            new,
            Some(replacements),
            3,
        ),
    )));
    tool
}

fn file_read_profile(
    path: &str,
    start_line: u64,
    end_line: u64,
    total_lines: u64,
) -> ToolOutputProfile {
    ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![file_read_entry(path, start_line, end_line, total_lines)],
        content_fingerprint: "result-fingerprint".to_string(),
    })
}

fn multi_file_read_profile(files: Vec<FileReadEntry>) -> ToolOutputProfile {
    ToolOutputProfile::FileRead(FileReadProfile {
        files,
        content_fingerprint: "result-fingerprint".to_string(),
    })
}

fn file_read_entry(path: &str, start_line: u64, end_line: u64, total_lines: u64) -> FileReadEntry {
    FileReadEntry {
        path: path.to_string(),
        include_anchors: false,
        start_line: Some(start_line),
        end_line: Some(end_line),
        total_lines,
        lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
        requested_start_line: Some(start_line),
        requested_end_line: Some(end_line),
        content_fingerprint: "file-fingerprint".to_string(),
    }
}

fn labels(success: &'static str, no_matches: Option<&'static str>) -> ToolDisplayLabels {
    let labels = ToolDisplayLabels::new().success(success);
    if let Some(no_matches) = no_matches {
        labels.no_matches(no_matches)
    } else {
        labels
    }
}

fn labeled_presentation(
    kind: ToolDisplayKind,
    success: &'static str,
    no_matches: Option<&'static str>,
) -> RuntimeToolPresentation {
    RuntimeToolPresentation::new(kind).with_labels(labels(success, no_matches))
}

#[test]
fn tool_status_block_styles_marker_and_title_separately() {
    let mut tool = tool_with_kind("bash", ToolDisplayKind::Shell, "cargo test", Some("ok"));
    tool.duration_ms = Some(12);

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Ran cargo test");
    assert_eq!(rendered[1], "│ └ ok");
    assert!(!rendered[0].contains('✓'));
    assert!(!rendered[0].contains("12ms"));
    assert_eq!(lines[0].spans[0].style.fg, theme::tool_name_style().fg);
    assert!(
        lines[0].spans[0]
            .style
            .add_modifier
            .contains(Modifier::BOLD)
    );
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert!(
        !lines[0].spans[1]
            .style
            .add_modifier
            .contains(Modifier::BOLD)
    );
    assert!(lines[0].spans.iter().skip(3).any(|span| {
        !span.content.trim().is_empty() && span.style.fg != theme::tool_activity_detail_style().fg
    }));
    assert_eq!(
        lines[1].spans[1].style.fg,
        theme::tool_activity_detail_style().fg
    );
}

#[test]
fn update_status_output_uses_active_item_summary() {
    let tool = tool_with_input_presentation(
        "update_status",
        RuntimeToolPresentation::new(ToolDisplayKind::Status)
            .with_labels(ToolDisplayLabels::new().success("Updated status")),
        json!({
            "items": [
                {
                    "step": "Map repository",
                    "status": "completed"
                },
                {
                    "step": "Inspect Python package",
                    "status": "in_progress"
                }
            ]
        }),
        Some("Status updated (2 items):\n1. [x] Map repository\n2. [>] Inspect Python package"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Updated status: → Inspect Python package");
    assert_eq!(rendered[1], "│ └ ◐ in progress");
    assert_eq!(lines[0].spans[0].style.fg, theme::tool_name_style().fg);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_lead_style().fg);
    assert!(!rendered.iter().any(|line| line.contains("Status updated")));
}

#[test]
fn update_status_completed_output_is_compact() {
    let tool = tool_with_input_presentation(
        "update_status",
        RuntimeToolPresentation::new(ToolDisplayKind::Status)
            .with_labels(ToolDisplayLabels::new().success("Updated status")),
        json!({
            "items": [
                {
                    "step": "Summarize findings",
                    "status": "completed"
                }
            ]
        }),
        Some("Status updated (1 items):\n1. [x] Summarize findings"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Updated status: ✓ Summarize findings");
    assert_eq!(rendered[1], "│ └ ✓ completed");
}

#[test]
fn failed_submit_plan_uses_error_label_and_output() {
    let mut tool = tool_with_input_presentation(
        "submit_plan",
        RuntimeToolPresentation::new(ToolDisplayKind::Plan).with_labels(
            ToolDisplayLabels::new()
                .success("Submitted plan")
                .error("Plan submit failed"),
        ),
        json!({
            "name": "Structured plan",
            "proposal": [{"body": "Missing a title"}],
            "delivery_plan": [{"title": "Verify", "body": "Run tests"}]
        }),
        Some("Invalid submit_plan input: missing field `title`"),
    );
    tool.status = ToolStatus::Error;

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Plan submit failed: Structured plan");
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Invalid submit_plan input"))
    );
    assert!(!rendered.iter().any(|line| line.contains("Submitted plan")));
}

#[test]
fn successful_submit_plan_suppresses_tool_body() {
    let tool = tool_with_input_presentation(
        "submit_plan",
        RuntimeToolPresentation::new(ToolDisplayKind::Plan)
            .with_labels(ToolDisplayLabels::new().success("Submitted plan")),
        json!({
            "name": "Structured plan",
            "proposal": [{"title": "Scope", "body": "Keep UI stable"}],
            "delivery_plan": [{"title": "Verify", "body": "Run tests"}]
        }),
        Some("Plan submitted successfully."),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Submitted plan: Structured plan"]);
    assert!(!rendered.iter().any(|line| line.contains("Plan submitted")));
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

    let lines = tool_lines(&tool, 80, ToolOutputMode::Full);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Read file");
    assert_eq!(rendered[1], "│ src/lib.rs [7 – 7 of 7]");
    assert_eq!(rendered[2], "│ └ fn main() {}");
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

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Read file");
    assert_eq!(rendered[1], "│ /abs/big-file.ts [1 – 700 of 5,000]");
    assert!(!rendered.iter().any(|line| line.contains("const x")));
    assert!(!rendered.iter().any(|line| is_tool_body_row(line)));
}

#[test]
fn multi_file_read_lead_uses_profile_path_and_read_files_label() {
    let mut tool = tool_with_input_presentation(
        "read_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileRead),
        json!({ "paths": ["/repo/Cargo.toml", "/repo/src/lib.rs"], "start_line": 31 }),
        Some("[workspace]\nresolver = \"2\""),
    );
    tool.output_profile = Some(multi_file_read_profile(vec![
        file_read_entry("/repo/Cargo.toml", 31, 340, 340),
        file_read_entry("/repo/src/lib.rs", 31, 50, 120),
    ]));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Read files");
    assert_eq!(rendered[1], "│ /repo/Cargo.toml [31 – 340 of 340]");
    assert_eq!(rendered[2], "│ /repo/src/lib.rs [31 – 50 of 120]");
    assert!(!rendered.iter().any(|line| line.contains("[workspace]")));
    assert!(!rendered.iter().any(|line| line.contains("resolver")));
    assert!(!rendered.iter().any(|line| line.contains("{}")));
}

#[test]
fn read_file_preview_shows_compact_event_without_body() {
    let mut tool = tool_with_input_presentation(
        "read_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileRead),
        json!({ "paths": ["/repo/Cargo.toml"], "end_line": 310 }),
        Some("[package]\nname = \"cersei\""),
    );
    tool.output_profile = Some(file_read_profile("/repo/Cargo.toml", 1, 310, 340));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Read file");
    assert_eq!(rendered[1], "│ /repo/Cargo.toml [1 – 310 of 340]");
    assert!(!rendered.iter().any(|line| line.contains("[package]")));
    assert!(!rendered.iter().any(|line| is_tool_body_row(line)));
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│ └ const x = 1;"));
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
        anchors_available: false,
    });

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("file view: 1 – 1,000 of 5,000"))
    );
    assert!(!rendered.iter().any(|line| line.contains("anchored read")));
}

#[test]
fn preview_read_context_visibility_shows_only_visible_spans() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["big-file.ts"], "include_anchors": true }),
        Some("Anchor§first\n[... omitted ...]\nAnchor§last"),
    );
    let mut profile = file_read_profile("/abs/big-file.ts", 1, 5_000, 5_000);
    let ToolOutputProfile::FileRead(profile) = &mut profile else {
        panic!("fixture should be a file-read profile");
    };
    profile.files[0].include_anchors = true;
    tool.output_profile = Some(ToolOutputProfile::FileRead(profile.clone()));
    tool.context_visibility = Some(ToolContextVisibility {
        state: ToolContextVisibilityState::Preview,
        source_spans: vec![
            ToolContextSourceSpan {
                path: "/abs/big-file.ts".to_string(),
                start_line: Some(1),
                end_line: Some(80),
                anchors_available: true,
            },
            ToolContextSourceSpan {
                path: "/abs/big-file.ts".to_string(),
                start_line: Some(4_921),
                end_line: Some(5_000),
                anchors_available: true,
            },
        ],
        anchors_available: true,
    });

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("file preview: 1 – 80 of 5,000"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("file preview: 4,921 – 5,000 of 5,000"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("anchored preview"))
    );
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("file view: 1 – 5,000 of 5,000"))
    );
}

#[test]
fn read_file_full_output_hides_headers_hashes_and_visual_anchors() {
    let output = "\
--- /abs/src/lib.rs ---
[File Hash: abc123]
[Lines: 1-2 of 2]
AnchorOne§fn main() {}
AnchorTwo§";
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["/abs/src/lib.rs"], "include_anchors": true }),
        Some(output),
    );
    let mut entry = file_read_entry("/abs/src/lib.rs", 1, 2, 2);
    entry.include_anchors = true;
    tool.output_profile = Some(multi_file_read_profile(vec![entry]));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│ └ fn main() {}"));
    assert!(!rendered.iter().any(|line| line.contains("[File Hash:")));
    assert!(!rendered.iter().any(|line| line.contains("[Lines:")));
    assert!(!rendered.iter().any(|line| line.contains("AnchorOne§")));
    assert!(rendered.iter().any(|line| line.contains("anchored read")));
}

#[test]
fn read_file_full_output_renders_empty_files_as_empty_file() {
    let output = "\
--- /tmp/empty.txt ---
[File Hash: e3b0]
[Lines: none of 0]
";
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["/tmp/empty.txt"] }),
        Some(output),
    );
    tool.output_profile = Some(multi_file_read_profile(vec![FileReadEntry {
        path: "/tmp/empty.txt".to_string(),
        include_anchors: false,
        start_line: None,
        end_line: None,
        total_lines: 0,
        lines_returned: 0,
        requested_start_line: None,
        requested_end_line: None,
        content_fingerprint: "empty".to_string(),
    }]));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│ └ empty file"));
}

#[test]
fn duplicate_model_compaction_notes_are_deduped() {
    let mut tool = tool_with_kind("bash", ToolDisplayKind::Shell, "run", Some("short"));
    let compaction = ToolResultCompaction::new(
        ToolResultCompactionStage::OutputCap,
        "bash",
        12_000,
        1_200,
        "generic-char-cap",
        "generic",
    )
    .with_tool_call_id("tool-1");
    tool.add_model_compaction(compaction.clone());
    tool.add_model_compaction(compaction);

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let note_count = rendered
        .iter()
        .filter(|line| line.contains("tool output capped: 12KB -> 1.2KB before model"))
        .count();

    assert_eq!(note_count, 1);
}

#[test]
fn full_output_shows_model_compaction_note() {
    let mut tool = tool_with_kind("bash", ToolDisplayKind::Shell, "run", Some("short"));
    tool.add_model_compaction(
        ToolResultCompaction::new(
            ToolResultCompactionStage::OutputCap,
            "bash",
            12_000,
            1_200,
            "generic-char-cap",
            "generic",
        )
        .with_tool_call_id("tool-1"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("tool output capped: 12KB -> 1.2KB before model"))
    );
}

#[test]
fn read_file_context_frame_compaction_note_explains_visibility_budget() {
    let mut tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["/abs/src/lib.rs"], "start_line": 20, "end_line": 35 }),
        Some("fn main() {}"),
    );
    tool.output_profile = Some(file_read_profile("/abs/src/lib.rs", 20, 35, 104));
    tool.add_model_compaction(
        ToolResultCompaction::new(
            ToolResultCompactionStage::ContextFrame,
            "read_file",
            963,
            295,
            "source-visible-budget",
            "file_read",
        )
        .with_tool_call_id("tool-1"),
    );

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| {
        line.contains("context frame hid file content: 963B -> 295B before model")
    }));
}

#[test]
fn full_output_keeps_artifact_compaction_note_compact() {
    let artifact_path =
        "artifacts/tool-output/ab/abcdef0123456789abcdef0123456789abcdef0123456789.txt";
    let mut tool = tool_with_kind("bash", ToolDisplayKind::Shell, "run", Some("short"));
    tool.add_model_compaction(
        ToolResultCompaction::new(
            ToolResultCompactionStage::OutputCap,
            "bash",
            120_000,
            1_200,
            "llm-summary",
            "generic",
        )
        .with_tool_call_id("tool-1")
        .with_artifact(artifact_path, "llm-summary"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("raw artifact saved"))
    );
    assert!(!rendered.iter().any(|line| line.contains(artifact_path)));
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Read file");
    assert_eq!(rendered[1], "│ src/lib.ts [1 – 20 of 20]");
    assert!(!rendered.iter().any(|line| line.contains("value")));
    assert!(!rendered.iter().any(|line| is_tool_body_row(line)));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn read_lead_keeps_path_only_without_range_data() {
    let tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["src/lib.rs"] }),
        None,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "│ src/lib.rs");
}

#[test]
fn read_output_wraps_under_content_column() {
    let tool = tool_with_input_kind(
        "read_file",
        ToolDisplayKind::FileRead,
        json!({ "paths": ["src/lib.rs"] }),
        Some("a very long line that wraps cleanly"),
    );

    let rendered = tool_lines(&tool, 24, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[2], "│ └ a very long line");
    assert_eq!(rendered[3], "│   that wraps cleanly");
}

#[test]
fn edit_profile_uses_semantic_diff_styles() {
    let tool = edit_tool_with_file_change_profile("src/main.rs", "removed\n", "added\n", 1);

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let removed = lines
        .iter()
        .find(|line| line_text(line).contains("-1  removed"))
        .expect("deletion line should render");
    let added = lines
        .iter()
        .find(|line| line_text(line).contains("+1  added"))
        .expect("addition line should render");

    assert_eq!(rendered[1], "│ src/main.rs · +1 -1 · 1 replacement");
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "+1")
            .expect("addition count should render")
            .style
            .fg,
        Some(theme::SUCCESS)
    );
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "-1")
            .expect("deletion count should render")
            .style
            .fg,
        Some(theme::ERROR)
    );
    assert!(!rendered.iter().any(|line| line.contains("--- old")));
    assert!(!rendered.iter().any(|line| line.contains("+++ new")));
    assert!(!rendered.iter().any(|line| line.contains("@@")));
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
    assert_eq!(
        removed
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('-'))
            .expect("deletion gutter should render")
            .style
            .bg,
        Some(theme::DIFF_DELETION_BG)
    );
    assert_eq!(
        added
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('+'))
            .expect("addition gutter should render")
            .style
            .bg,
        Some(theme::DIFF_ADDITION_BG)
    );
    assert_eq!(
        removed
            .spans
            .last()
            .expect("deletion line should have padded background")
            .style
            .bg,
        Some(theme::DIFF_DELETION_BG)
    );
    assert_eq!(
        added
            .spans
            .last()
            .expect("addition line should have padded background")
            .style
            .bg,
        Some(theme::DIFF_ADDITION_BG)
    );
}

#[test]
fn wrapped_diff_rows_paint_continuation_indent_background() {
    let long_line = "Cersei is a Cargo workspace of Rust runtime crates that back Mimir sessions, permissions, tools, and transcript rendering.\n";
    let tool = edit_tool_with_file_change_profile("src/main.rs", "", long_line, 1);

    let lines = tool_lines(&tool, 72, ToolOutputMode::Preview);
    let continuation = lines
        .iter()
        .find(|line| line_text(line).contains("transcript rendering"))
        .expect("wrapped addition continuation should render");

    for span in continuation.spans.iter().skip(1) {
        assert_eq!(span.style.bg, Some(theme::DIFF_ADDITION_BG));
    }
}

#[test]
fn wide_diff_output_uses_sign_line_gutters() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│     9  context"));
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   -10  old")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +10  new")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +11  more")
    );
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
}

#[test]
fn narrow_diff_output_keeps_plain_unified_lines() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 40, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.trim_end() == "│   - old"));
    assert!(rendered.iter().any(|line| line.trim_end() == "│   + new"));
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
}

#[test]
fn wide_replacement_diff_stays_unified() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 140, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(!rendered.iter().any(|line| line.contains("before")));
    assert!(!rendered.iter().any(|line| line.contains("after")));
    let context_line = rendered
        .iter()
        .find(|line| line.contains("context"))
        .expect("split diff should include context");
    assert!(context_line.contains(" 9  context"));
    assert!(!context_line.contains("-9  context"));
    assert!(!context_line.contains("+9  context"));
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   -10  old")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +10  new")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +11  more")
    );
    assert!(!rendered.iter().any(|line| line.contains("10 old │")));
    assert!(!rendered.iter().any(|line| line.contains("10 new │")));
}

#[test]
fn wide_insert_only_diff_stays_unified() {
    let diff = "--- old\n+++ new\n@@ -11,2 +11,6 @@\n ## Section 2\n text\n+\n+## Section 3\n+new content\n+more";
    let tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "sample.txt" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 140, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "│   +14  ## Section 3")
    );
    assert!(!rendered.iter().any(|line| line.contains("old │")));
    assert!(!rendered.iter().any(|line| line.contains("new │")));
}

#[test]
fn compact_file_write_preview_renders_created_file_diff() {
    let mut tool = tool_with_input_presentation(
        "write_to_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Wrote file"))
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "sample.txt" }),
        Some("File created successfully at: /home/alice/code/cersei/sample.txt"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "sample.txt",
            FileChangeStatus::Created,
            "",
            "hello\nworld\n",
            None,
            3,
        ),
    )));

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(preview[0], "● Wrote file");
    assert!(
        preview
            .iter()
            .any(|line| line.contains("sample.txt · created") && line.contains("+2 -0"))
    );
    assert!(preview.iter().any(|line| line.contains("+1  hello")));
    assert!(preview.iter().any(|line| line.contains("+2  world")));
    assert!(full.iter().any(|line| line.contains("+1  hello")));
}

#[test]
fn compact_file_write_preview_caps_large_created_file_diff() {
    use std::fmt::Write as _;

    let mut content = String::new();
    for line in 1..=120 {
        writeln!(&mut content, "line-{line}").expect("writing test content should succeed");
    }
    let mut tool = tool_with_input_presentation(
        "write_to_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Wrote file"))
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "generated.txt" }),
        Some("File created successfully at: /home/alice/code/cersei/generated.txt"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "generated.txt",
            FileChangeStatus::Created,
            "",
            &content,
            None,
            3,
        ),
    )));

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        preview
            .iter()
            .any(|line| line.contains("generated.txt · created") && line.contains("+120 -0"))
    );
    assert!(preview.iter().any(|line| line.contains("line-1")));
    assert!(!preview.iter().any(|line| line.contains("line-120")));
    assert!(
        preview
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
    assert!(full.iter().any(|line| line.contains("line-120")));
}

#[test]
fn failed_file_change_uses_error_lifecycle_label() {
    let mut tool = tool_with_input_presentation(
        "edit_file",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange).with_labels(
            ToolDisplayLabels::new()
                .success("Edited files")
                .error("Editing failed"),
        ),
        json!({ "file_path": "sample.txt" }),
        Some("You must Read 'sample.txt' before editing it."),
    );
    tool.status = ToolStatus::Error;

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Editing failed");
    assert_eq!(rendered[1], "│ sample.txt");
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("You must Read 'sample.txt'"))
    );
}

#[test]
fn created_and_deleted_file_change_profiles_keep_status_labels() {
    let mut created = tool_with_input_kind(
        "write_to_file",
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

    let created_rendered = tool_lines(&created, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let deleted_rendered = tool_lines(&deleted, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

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

#[test]
fn replace_symbol_profile_renders_semantic_file_change() {
    let mut tool = tool_with_input_kind(
        "replace_symbol",
        ToolDisplayKind::FileChange,
        json!({
            "replacements": [{"path": "README.md", "symbol": "title", "text": "new\n"}]
        }),
        Some("Replaced 1 symbol(s) across 1 file(s):\n  README.md: title"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile::single(
        FileChangeFile::from_text_diff(
            "README.md",
            FileChangeStatus::Updated,
            "old\n",
            "new\n",
            None,
            3,
        ),
    )));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "│ README.md · +1 -1");
    assert!(rendered.iter().any(|line| line.contains("-1  old")));
    assert!(rendered.iter().any(|line| line.contains("+1  new")));
    assert!(!rendered.iter().any(|line| line.contains("replacements")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Replaced 1 symbol"))
    );
}

#[test]
fn replace_symbol_lead_is_plural_for_multi_file_change() {
    let mut tool = tool_with_input_kind(
        "replace_symbol",
        ToolDisplayKind::FileChange,
        json!({
            "replacements": [
                {"path": "README.md", "symbol": "title", "text": "new\n"},
                {"path": "Cargo.toml", "symbol": "package", "text": "new\n"}
            ]
        }),
        Some("Replaced 2 symbol(s) across 2 file(s):\n  README.md: title\n  Cargo.toml: package"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![
            FileChangeFile::from_text_diff(
                "README.md",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
            FileChangeFile::from_text_diff(
                "Cargo.toml",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
        ],
    }));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "│ 2 files · +2 -2");
}

#[test]
fn plain_bash_output_does_not_use_diff_kind_for_plus_text() {
    let tool = tool_with_kind(
        "bash",
        ToolDisplayKind::Shell,
        "printf",
        Some("+ not a diff"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(
        lines[1].spans[1].style.fg,
        theme::tool_activity_detail_style().fg
    );
}

#[test]
fn bash_exploration_done_shows_activity_without_body() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "ls crates",
        Some("cersei\nmimir-cli"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Explored", "│ └ List crates"]);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_name_style().fg);
    assert_eq!(
        lines[1].spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
}

#[test]
fn grouped_exploration_styles_semantic_activity_words() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "ls crates",
        Some("cersei\nmimir-cli"),
    );

    let lines = grouped_exploration_lines(&[&tool], 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Explored", "│ └ List crates"]);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_name_style().fg);
    assert_eq!(
        lines[1].spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
}

#[test]
fn search_activity_mutes_only_connector_words() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "rg 'web_(search|fetch)' crates",
        Some("crates/mimir-cli/src/agent/tools.rs"),
    );

    let lines = grouped_exploration_lines(&[&tool], 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        vec!["● Explored", "│ └ Search web_(search|fetch) in crates"]
    );
    assert_eq!(
        lines[1].spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
    assert_eq!(lines[1].spans[4].content.as_ref(), " in ");
    assert_eq!(lines[1].spans[4].style.fg, theme::muted_style().fg);
    assert_eq!(
        lines[1].spans[5].style.fg,
        theme::tool_activity_detail_style().fg
    );
}

#[test]
fn bash_find_piped_to_head_renders_exploration_summary() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "find /home/alice/code/cersei -maxdepth 2 -type d | head -50",
        Some("/home/alice/code/cersei\n/home/alice/code/cersei/crates"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Explored", "│ └ List cersei"]);
}

#[test]
fn bash_exploration_running_shows_activity() {
    let tool = ToolCall::running(
        "tool-1",
        cersei_tools::tool_names::BASH,
        &json!({ "command": "rg ToolInput crates/mimir-cli/src" }),
        RuntimeToolPresentation::new(ToolDisplayKind::Shell),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered,
        vec![
            "● Exploring",
            "│ └ Search ToolInput in crates/mimir-cli/src"
        ]
    );
}

#[test]
fn bash_exploration_error_hides_output() {
    let mut tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "rg missing src",
        Some("command failed"),
    );
    tool.status = ToolStatus::Error;

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Explored", "│ └ Search missing in src"]);
    assert_eq!(span_fg(&lines[1], "Search"), theme::error_style().fg);
    assert!(!rendered.iter().any(|line| line.contains("command failed")));
}

#[test]
fn bash_exploration_full_mode_adds_detail() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "cat Cargo.toml",
        Some("[workspace]\nmembers = []"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Explored");
    assert_eq!(rendered[1], "│ └ Read Cargo.toml");
    assert!(
        rendered
            .iter()
            .any(|line| line == "│ └ Ran: cat Cargo.toml")
    );
    assert!(rendered.iter().any(|line| line == "│ └ [workspace]"));
    assert!(rendered.iter().any(|line| line == "│   members = []"));
}

#[test]
fn non_exploring_bash_preserves_command_and_output() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "cargo build",
        Some("Finished dev profile"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Ran cargo build");
    assert!(
        rendered
            .iter()
            .any(|line| line == "│ └ Finished dev profile")
    );
}

#[test]
fn non_exploring_bash_wraps_long_command_under_header() {
    let command = "if [ -f .firecrawl/agents-md-guidelines.json ]; then rm .firecrawl/agents-md-guidelines.json; fi";
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        command,
        Some("-- final status --\nM AGENTS.md"),
    );

    let rendered = tool_lines(&tool, 54, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].starts_with("● Ran if [ -f"));
    assert!(rendered[0].contains(".firecrawl"));
    assert!(rendered.iter().any(|line| {
        line.starts_with("│ ") && line.contains("rm .firecrawl/agents-md-guidelines.json")
    }));
    assert!(rendered.iter().any(|line| line == "│ └ -- final status --"));
    assert!(rendered.iter().any(|line| line == "│   M AGENTS.md"));
}

#[test]
fn non_exploring_bash_preserves_multiline_command() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::BASH,
        ToolDisplayKind::Shell,
        "printf one\nprintf two",
        Some("done"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Ran printf one");
    assert!(rendered.iter().any(|line| line == "│ printf two"));
    assert!(rendered.iter().any(|line| line == "│ └ done"));
}

#[test]
fn non_bash_shell_does_not_use_bash_exploration() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::POWERSHELL,
        ToolDisplayKind::Shell,
        "ls crates",
        Some("listing"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● powershell: ls crates");
    assert_eq!(rendered[1], "│ └ listing");
}

#[test]
fn generic_unified_diff_text_stays_plain_without_file_change_kind() {
    let tool = tool_with_kind(
        "Synthetic",
        ToolDisplayKind::Generic,
        "diff-shaped text",
        Some("--- old\n+++ new\n@@ -1 +1 @@\n-old\n+new"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│   -old"));
    assert!(!rendered.iter().any(|line| line.contains("old - old")));
    assert!(!rendered.iter().any(|line| line.contains("new + new")));
}

#[test]
fn shell_preview_uses_tighter_line_cap() {
    let output = (0..30)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_kind("bash", ToolDisplayKind::Shell, "cargo build", Some(&output));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│ └ line-0"));
    assert!(rendered.iter().any(|line| line == "│   line-1"));
    assert!(
        rendered
            .iter()
            .any(|line| { line == "│   ... +26 lines (ctrl + t to view transcript)" })
    );
    assert!(rendered.iter().any(|line| line == "│   line-28"));
    assert!(rendered.iter().any(|line| line == "│   line-29"));
    assert!(!rendered.iter().any(|line| line == "│   line-15"));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn grep_no_matches_uses_no_matches_heading() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "search_contents_by_grep",
            labeled_presentation(
                ToolDisplayKind::FileContentSearch,
                "Searched",
                Some("No matches for"),
            ),
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        ),
        ToolDisplayKind::FileContentSearch,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● No text matches: \"auto dream\"");
}

#[test]
fn runtime_display_kind_drives_search_rendering_for_unknown_tool_name() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "SearchInternal",
            labeled_presentation(
                ToolDisplayKind::FileContentSearch,
                "Searched",
                Some("No matches for"),
            ),
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        ),
        ToolDisplayKind::FileContentSearch,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● No text matches: \"auto dream\"");
}

#[test]
fn shell_full_output_keeps_lines_beyond_preview_cap() {
    let output = (0..30)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_kind("bash", ToolDisplayKind::Shell, "cargo build", Some(&output));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "│   line-29"));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("output clipped for terminal"))
    );
}

#[test]
fn content_search_header_describes_no_match_result() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "search_contents_by_grep",
            labeled_presentation(
                ToolDisplayKind::FileContentSearch,
                "Searched",
                Some("No matches for"),
            ),
            json!({ "command": "auto dream" }),
            Some("No matches found."),
        ),
        ToolDisplayKind::FileContentSearch,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● No text matches: \"auto dream\"");
    assert_eq!(rendered[1], "│ └ No matches found.");
}

#[test]
fn grep_search_lead_shows_path_and_glob_metadata() {
    let tool = tool_with_input_kind(
        "search_contents_by_grep",
        ToolDisplayKind::FileContentSearch,
        json!({
            "pattern": "AutoDream",
            "path": "crates",
            "glob": "*.rs"
        }),
        Some("crates/x.rs:10:AutoDream"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Found \"AutoDream\" in crates · *.rs");
}

#[test]
fn grep_search_preview_groups_files_and_shows_more_count() {
    let mut tool = tool_with_input_kind(
        "search_contents_by_grep",
        ToolDisplayKind::FileContentSearch,
        json!({ "pattern": "def main" }),
        Some("raw output is not parsed for preview rows"),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: "pattern=\"def main\"; path=\".\"".to_string(),
        total: Some(7),
        shown: Some(7),
        anchors: (0..7)
            .map(|index| RetrievalAnchor {
                label: None,
                read_path: Some(format!("scripts/file_{index}.py")),
                start_line: Some(10 + index),
                end_line: Some(10 + index),
            })
            .collect(),
    }));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Found \"def main\"");
    assert_eq!(rendered[1], "│ scripts/file_0.py [10]");
    assert_eq!(lines[0].spans[0].style.fg, theme::tool_name_style().fg);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[0].style.fg, theme::block_border_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_lead_style().fg);
    assert!(rendered.iter().any(|line| line == "│ ..."));
    assert!(rendered.iter().any(|line| line == "│ 2 files more"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn glob_header_describes_pattern_matching() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "search_paths_by_glob",
            labeled_presentation(
                ToolDisplayKind::FilePathSearch,
                "Matched files for",
                Some("No files matched"),
            ),
            json!({ "pattern": "**/*.rs" }),
            Some("No files matched."),
        ),
        ToolDisplayKind::FilePathSearch,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● No files matched: \"**/*.rs\"");
    assert_eq!(rendered[1], "│ └ No files matched.");
}

#[test]
fn glob_search_preview_shows_ellipsis_and_more_files() {
    let mut tool = tool_with_input_kind(
        "search_paths_by_glob",
        ToolDisplayKind::FilePathSearch,
        json!({ "pattern": "**/*.md" }),
        Some("raw output is not parsed for preview rows"),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: "pattern=\"**/*.md\"; path=\".\"".to_string(),
        total: Some(9),
        shown: Some(9),
        anchors: (0..9)
            .map(|index| RetrievalAnchor {
                label: Some(format!("docs/page_{index}.md")),
                read_path: Some(format!("docs/page_{index}.md")),
                start_line: None,
                end_line: None,
            })
            .collect(),
    }));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Found \"**/*.md\"");
    assert_eq!(rendered[1], "│ docs/page_0.md");
    assert_eq!(lines[1].spans[0].style.fg, theme::block_border_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_lead_style().fg);
    assert!(rendered.iter().any(|line| line == "│ ..."));
    assert!(rendered.iter().any(|line| line == "│ 4 files more"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn web_tools_get_specific_titles() {
    let search_output = "\
1. **Ratatui**
   https://ratatui.rs
   Terminal UI library

2. **Termina backend**
   https://ratatui.rs/backend/termina
   Ratatui Termina backend
";
    let fetch = tool_with_input_presentation(
        cersei_tools::tool_names::WEB_FETCH,
        labeled_presentation(ToolDisplayKind::Web, "Fetched URL", None),
        json!({ "url": "https://example.com" }),
        Some("Example"),
    );
    let web_search = cersei_tools::web_search::WebSearchTool;
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(),
        json!({ "query": "rust tui" }),
        Some(search_output),
    );

    let fetch_rendered = tool_lines(&fetch, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let search_rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let search_full = tool_lines(&search, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(fetch_rendered[0], "● Fetched URL: https://example.com");
    assert_eq!(fetch_rendered.len(), 1);
    let fetch_header = tool_lines(&fetch, 80, ToolOutputMode::Preview)
        .into_iter()
        .next()
        .expect("fetch header should render");
    assert_eq!(
        fetch_header.spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
    assert!(!fetch_rendered.iter().any(|line| line.contains("Example")));
    assert_eq!(
        search_rendered,
        vec![
            "● Searched web for \"rust tui\"".to_string(),
            "│ Found 2 results".to_string()
        ]
    );
    let search_header = tool_lines(&search, 80, ToolOutputMode::Preview)
        .into_iter()
        .next()
        .expect("search header should render");
    assert_eq!(search_header.spans[1].content.as_ref(), "Searched web for");
    assert_eq!(search_header.spans[1].style.fg, theme::tool_name_style().fg);
    assert_eq!(search_header.spans[3].content.as_ref(), "\"rust tui\"");
    assert_eq!(
        search_header.spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );
    assert!(
        search_full
            .iter()
            .any(|line| line.contains("2. **Termina backend**"))
    );
}

#[test]
fn read_skill_uses_semantic_label_and_compact_preview() {
    let skill_tool = cersei_tools::skill_tool::SkillTool::new();
    let tool = tool_with_input_presentation(
        skill_tool.name(),
        skill_tool.presentation(),
        json!({ "name": "find-docs" }),
        Some("# Documentation Lookup\n\nLong skill body"),
    );

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(preview, vec!["● Read skill: find-docs".to_string()]);
    assert!(
        full.iter()
            .any(|line| line.contains("# Documentation Lookup"))
    );
}

#[test]
fn web_search_no_results_preview_keeps_semantic_lead() {
    let web_search = cersei_tools::web_search::WebSearchTool;
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(),
        json!({ "query": "unlikely query" }),
        Some("No results found"),
    );

    let rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered,
        vec![
            "● Searched web for \"unlikely query\"".to_string(),
            "│ No results found".to_string()
        ]
    );
}

#[test]
fn fetch_url_full_output_keeps_body() {
    let fetch = tool_with_input_presentation(
        cersei_tools::tool_names::WEB_FETCH,
        labeled_presentation(ToolDisplayKind::Web, "Fetched URL", None),
        json!({ "url": "https://example.com" }),
        Some("Example body"),
    );

    let rendered = tool_lines(&fetch, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Fetched URL: https://example.com");
    assert!(rendered.iter().any(|line| line.contains("Example body")));
}

#[test]
fn truncated_tool_preview_gets_footer_line() {
    let tool = tool_with_kind(
        "bash",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(PREVIEW_MAX_CHARS + 1)),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn full_output_gets_clipped_footer_at_guardrail() {
    let tool = tool_with_kind(
        "bash",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(FULL_MAX_CHARS + 1)),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("output clipped for terminal"))
    );
}
