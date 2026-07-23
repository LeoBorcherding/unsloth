use cersei_agent::{
    OutputReduction, OutputReductionKind, RawOutputArtifact, RestoredToolDisplaySource,
    ToolDisplayAvailability, ToolDisplayProjection, ToolFailureFacts, ToolOutputProjection,
    ToolRetentionFacts,
    events::{ToolResultCompaction, ToolResultCompactionStage},
};
use cersei_tools::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileReadEntry, FileReadProfile,
    RetrievalAnchor, RetrievalProfile, Tool, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile,
    ToolPresentation as RuntimeToolPresentation, ToolPreviewPolicy,
    ask_user::{AskUserAnswer, AskUserResponse},
};
use cersei_types::{SubagentRunPresentation, SubagentRunStatus};
use ratatui::text::Line;
use serde_json::json;

use crate::state::{ToolCall, ToolContextVisibility, ToolContextVisibilityState, ToolStatus};

use super::super::super::{highlight, theme};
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

fn highlighted_span_fg(code: &str, lang: &str, text: &str) -> Option<ratatui::style::Color> {
    highlight::highlight_code_to_styled_spans(code, lang)
        .and_then(|lines| lines.into_iter().next())
        .and_then(|spans| {
            spans
                .into_iter()
                .find(|span| span.content.as_ref() == text)
                .and_then(|span| span.style.fg)
        })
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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one rendering fixture verifies typed answers, styling, wrapping, and lossless text"
)]
fn answered_user_request_is_compact_styled_and_lossless() {
    let input = json!({
        "questions": [
            {
                "id": "exposure",
                "prompt": "How should MCP tools be exposed?",
                "options": [
                    {"label": "Direct", "description": "Expose them directly."},
                    {"label": "Adapter", "description": "Use an adapter."}
                ]
            },
            {
                "id": "definitions",
                "prompt": "Where should Mimir read definitions?"
            },
            {
                "id": "transports",
                "prompt": "Which transports should v1 support?",
                "options": [
                    {"label": "Stdio + HTTP (Recommended)", "description": "Support both."},
                    {"label": "Stdio", "description": "Support stdio only."}
                ]
            }
        ]
    });
    let mut tool = tool_with_input_presentation(
        "ask_user",
        RuntimeToolPresentation::new(ToolDisplayKind::UserRequest),
        input,
        Some("User replied"),
    );
    tool.ask_user_response = Some(AskUserResponse {
        answers: vec![
            AskUserAnswer {
                question_id: "exposure".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("  Whatever, commas,\nexactly as written  ".to_string()),
                none_of_above: true,
            },
            AskUserAnswer {
                question_id: "definitions".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("From the project.".to_string()),
                none_of_above: false,
            },
            AskUserAnswer {
                question_id: "transports".to_string(),
                selected_options: vec!["Stdio + HTTP (Recommended)".to_string()],
                freeform_text: None,
                none_of_above: false,
            },
        ],
    });

    let lines = tool_lines(&tool, 120, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(
        rendered,
        [
            "• Questions 3/3 answered",
            "  • How should MCP tools be exposed?",
            "    answer: None of the above",
            "    note:   Whatever, commas,",
            "          exactly as written  ",
            "",
            "  • Where should Mimir read definitions?",
            "    answer: From the project.",
            "",
            "  • Which transports should v1 support?",
            "    answer: Stdio + HTTP (Recommended)",
        ]
    );
    assert_eq!(span_fg(&lines[0], " 3/3 answered"), theme::muted_style().fg);
    assert!(
        lines[0]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "Questions")
            .is_some_and(|span| span
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::BOLD))
    );
    assert_eq!(
        span_fg(&lines[3], "  Whatever, commas,"),
        Some(theme::accent_color())
    );
    assert_eq!(
        span_fg(&lines[4], "exactly as written  "),
        Some(theme::accent_color())
    );

    let narrow = tool_lines(&tool, 34, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        narrow
            .iter()
            .any(|line| line == "            (Recommended)")
    );
    assert!(
        narrow
            .iter()
            .any(|line| line == "          exactly as written  ")
    );
}

#[test]
fn successful_legacy_user_request_without_typed_answers_is_hidden() {
    let mut tool = tool_with_input_kind(
        "ask_user",
        ToolDisplayKind::UserRequest,
        json!({"questions": [{"id": "choice", "prompt": "Choose?"}]}),
        Some("legacy response"),
    );

    assert!(tool_lines(&tool, 80, ToolOutputMode::Preview).is_empty());

    tool.status = ToolStatus::Error;
    assert!(!tool_lines(&tool, 80, ToolOutputMode::Preview).is_empty());
}

#[test]
fn image_view_uses_semantic_exploration_summary() {
    let presentation = RuntimeToolPresentation::new(ToolDisplayKind::ImageView)
        .with_labels(ToolDisplayLabels::new().success("Viewed image"));
    let tool = tool_with_input_presentation(
        "view_image",
        presentation,
        json!({ "path": "/repo/artifacts/screenshots/image.webp" }),
        Some("Attached image for model viewing."),
    );

    let rendered = grouped_exploration_lines(&[&tool], 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, ["● Explored", "│ └ View image.webp"]);
    assert!(!rendered.iter().any(|line| line.contains("Read image.webp")));
}

#[test]
fn image_view_presentation_drives_active_and_success_labels() {
    let presentation = cersei_tools::view_image::ViewImageTool
        .presentation(&json!({ "path": "/repo/artifacts/screenshots/image.webp" }));
    assert_eq!(presentation.summary.as_deref(), Some("image.webp"));

    let running = ToolCall::running(
        "image-1",
        "view_image",
        &json!({ "path": "/repo/artifacts/screenshots/image.webp" }),
        presentation.clone(),
    );
    let running_lines = tool_lines(&running, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(running_lines, ["● Viewing Image image.webp"]);

    let completed = tool_with_input_presentation(
        "view_image",
        presentation,
        json!({ "path": "/repo/artifacts/screenshots/image.webp" }),
        Some("Attached image for model viewing."),
    );
    let completed_lines = tool_lines(&completed, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(completed_lines, ["● Viewed Image image.webp"]);
    assert!(
        !completed_lines
            .iter()
            .any(|line| line.contains("Attached image"))
    );
}

#[test]
fn mcp_call_heading_styles_server_and_tool_as_invocation_names() {
    let input = json!({
        "action": "call_tool",
        "server": "ue-mcp",
        "tool": "blueprint",
        "arguments": { "asset": "Hero" }
    });
    let presentation =
        crate::mcp::McpTool::new(crate::mcp::McpRuntime::empty()).presentation(&input);
    let completed =
        tool_with_input_presentation("mcp", presentation.clone(), input.clone(), Some("compiled"));
    let completed_lines = tool_lines(&completed, 80, ToolOutputMode::Preview);

    assert_eq!(
        line_text(&completed_lines[0]),
        "● Called ue-mcp.blueprint({\"asset\":\"Hero\"})"
    );
    assert_eq!(
        span_fg(&completed_lines[0], "ue-mcp"),
        theme::tool_name_style().fg
    );
    assert_eq!(
        span_fg(&completed_lines[0], "blueprint"),
        theme::tool_name_style().fg
    );
    assert_eq!(
        span_fg(&completed_lines[0], r#"{"asset":"Hero"}"#),
        theme::muted_style().fg
    );
    assert_eq!(
        span_fg(&completed_lines[1], "compiled"),
        theme::muted_style().fg
    );

    let running = ToolCall::running("mcp-2", "mcp", &input, presentation);
    let running_lines = tool_lines(&running, 80, ToolOutputMode::Preview);
    assert!(line_text(&running_lines[0]).starts_with("● Calling ue-mcp.blueprint("));
}

#[test]
fn interrupted_and_missing_metadata_tools_never_render_as_success() {
    let mut interrupted = ToolCall::running(
        "shell-1",
        "shell",
        &json!({ "command": "echo ok" }),
        RuntimeToolPresentation::new(ToolDisplayKind::Shell),
    );
    interrupted.status = ToolStatus::Interrupted;
    interrupted.output_full = Some("Tool interrupted before completion.".to_string());
    let interrupted_lines = tool_lines(&interrupted, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(interrupted_lines[0].starts_with("● Ran"));
    assert!(!interrupted_lines[0].contains("success"));

    let mut missing = ToolCall::running(
        "read-1",
        "read_file",
        &json!({ "paths": ["src/lib.rs"] }),
        RuntimeToolPresentation::new(ToolDisplayKind::Generic)
            .with_labels(ToolDisplayLabels::new().error("Tool metadata unavailable")),
    );
    missing.status = ToolStatus::MetadataUnavailable;
    missing.output_full = Some("content".to_string());
    let missing_lines = tool_lines(&missing, 80, ToolOutputMode::Preview);
    assert!(line_text(&missing_lines[0]).starts_with("● Tool metadata unavailable"));
    assert_eq!(missing_lines[0].spans[0].style.fg, theme::error_style().fg);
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
        file_hash: "file-hash".to_string(),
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
fn update_status_output_uses_active_item_summary() {
    let tool = tool_with_input_presentation(
        "update_status",
        RuntimeToolPresentation::new(ToolDisplayKind::Status)
            .with_labels(ToolDisplayLabels::new().success("Updated status")),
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
                    "active_form": "Summarizing findings",
                    "status": "completed",
                    "blocked_by": []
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
        file_hash: "file-hash".to_string(),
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let note_count = rendered
        .iter()
        .filter(|line| line.contains("excerpted for model: 12KB -> 1.2KB"))
        .count();

    assert_eq!(note_count, 1);
}

#[test]
fn full_output_shows_model_compaction_note() {
    let mut tool = tool_with_kind("shell", ToolDisplayKind::Shell, "run", Some("short"));
    tool.add_model_compaction(
        ToolResultCompaction::new(
            ToolResultCompactionStage::OutputCap,
            "shell",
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
            .any(|line| line.contains("excerpted for model: 12KB -> 1.2KB"))
    );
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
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
        Some(theme::success_color())
    );
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "-1")
            .expect("deletion count should render")
            .style
            .fg,
        Some(theme::error_color())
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
        Some(theme::diff_deletion_bg())
    );
    assert_eq!(
        added
            .spans
            .iter()
            .find(|span| span.content.as_ref().starts_with('+'))
            .expect("addition gutter should render")
            .style
            .bg,
        Some(theme::diff_addition_bg())
    );
    assert_eq!(
        removed
            .spans
            .last()
            .expect("deletion line should have padded background")
            .style
            .bg,
        Some(theme::diff_deletion_bg())
    );
    assert_eq!(
        added
            .spans
            .last()
            .expect("addition line should have padded background")
            .style
            .bg,
        Some(theme::diff_addition_bg())
    );
}

#[test]
fn multi_file_change_rows_keep_paths_readable() {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({ "files": ["src/main.rs", "src/lib.rs"] }),
        Some("Edited files."),
    );
    tool.output_profile = Some(ToolOutputProfile::FileChange(FileChangeProfile {
        files: vec![
            FileChangeFile::from_text_diff(
                "src/main.rs",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
            FileChangeFile::from_text_diff(
                "src/lib.rs",
                FileChangeStatus::Updated,
                "old\n",
                "new\n",
                Some(1),
                3,
            ),
        ],
    }));

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let summary = lines
        .iter()
        .find(|line| line_text(line).contains("src/main.rs · updated"))
        .expect("multi-file summary row should render");

    assert_eq!(span_fg(summary, "src/main.rs"), theme::body_style().fg);
    assert_eq!(span_fg(summary, "updated"), theme::muted_style().fg);
}

#[test]
fn file_change_context_lines_use_syntax_highlighting() {
    let tool = edit_tool_with_file_change_profile(
        "src/main.rs",
        "fn main() {\n    let value = 1;\n    removed();\n}\n",
        "fn main() {\n    let value = 1;\n    added();\n}\n",
        1,
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let context = lines
        .iter()
        .find(|line| line_text(line).contains("let value = 1;"))
        .expect("unchanged context line should render");

    assert!(context.spans.iter().skip(2).any(|span| {
        !span.content.trim().is_empty() && span.style.fg != theme::body_style().fg
    }));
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
        assert_eq!(span.style.bg, Some(theme::diff_addition_bg()));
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
fn compact_file_create_preview_renders_created_file_diff() {
    let mut tool = tool_with_input_presentation(
        "create",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Created file"))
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

    assert_eq!(preview[0], "● Created file");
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
fn compact_file_create_preview_caps_large_created_file_diff() {
    use std::fmt::Write as _;

    let mut content = String::new();
    for line in 1..=120 {
        writeln!(&mut content, "line-{line}").expect("writing test content should succeed");
    }
    let mut tool = tool_with_input_presentation(
        "create",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Created file"))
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
        "create",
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
fn edit_file_profile_renders_file_change() {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({
            "files": [{"path": "README.md", "edits": [{"anchor": "old", "text": "new\\n"}]}]
        }),
        Some("Applied 1/1 edit(s) successfully (+1, -1 lines)."),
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
    assert!(!rendered.iter().any(|line| line.contains("edits")));
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("Applied 1/1 edit"))
    );
}

#[test]
fn edit_file_lead_is_plural_for_multi_file_change() {
    let mut tool = tool_with_input_kind(
        "edit_file",
        ToolDisplayKind::FileChange,
        json!({
            "files": [
                {"path": "README.md", "edits": [{"anchor": "old", "text": "new\\n"}]},
                {"path": "Cargo.toml", "edits": [{"anchor": "old", "text": "new\\n"}]}
            ]
        }),
        Some("Applied 2/2 edit(s) successfully (+2, -2 lines)."),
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
fn plain_shell_output_does_not_use_diff_kind_for_plus_text() {
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "printf",
        Some("+ not a diff"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(lines[1].spans[1].style.fg, theme::muted_style().fg);
}

#[test]
fn shell_exploration_done_shows_activity_without_body() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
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
fn grouped_exploration_summarizes_shell_activity() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "ls crates",
        Some("cersei\nmimir-cli"),
    );

    let rendered = grouped_exploration_lines(&[&tool], 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Explored", "│ └ List crates"]);
}

#[test]
fn shell_find_piped_to_head_renders_exploration_summary() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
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
fn shell_exploration_running_shows_activity() {
    let tool = ToolCall::running(
        "tool-1",
        cersei_tools::tool_names::SHELL,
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
fn shell_exploration_error_hides_output() {
    let mut tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "rg missing src",
        Some("command failed"),
    );
    tool.status = ToolStatus::Error;

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        vec!["● Exploration failed", "│ └ Search missing in src"]
    );
    assert_eq!(span_fg(&lines[1], "Search"), theme::error_style().fg);
    assert!(!rendered.iter().any(|line| line.contains("command failed")));
}

#[test]
fn shell_exploration_full_mode_adds_detail() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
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
fn non_exploring_shell_preserves_command_and_output() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "cargo build",
        Some("Finished dev profile"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Ran cargo build");
    assert!(
        rendered
            .iter()
            .any(|line| line == "│ └ Finished dev profile")
    );
    assert_eq!(
        span_fg(&lines[1], "Finished dev profile"),
        theme::shell_output_style().fg
    );
}

#[test]
fn non_exploring_shell_uses_themed_output_style_for_each_line() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "cargo test",
        Some("stdout line\nstderr line"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(
        span_fg(&lines[1], "stdout line"),
        theme::shell_output_style().fg
    );
    assert_eq!(
        span_fg(&lines[2], "stderr line"),
        theme::shell_output_style().fg
    );
}

#[test]
fn empty_plan_resubmission_uses_canonical_name_without_raw_arguments() {
    let mut tool = tool_with_input_presentation(
        cersei_tools::tool_names::SUBMIT,
        RuntimeToolPresentation::new(ToolDisplayKind::Plan).with_labels(
            ToolDisplayLabels::new()
                .success("Submitted plan")
                .error("Plan submit failed"),
        ),
        json!({}),
        None,
    );
    tool.input.plan_name = Some("apodex-research-backend".to_string());

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered[0],
        "● Submitted updated plan: apodex-research-backend"
    );
    assert!(!rendered.iter().any(|line| line.contains("{}")));
}

#[test]
fn empty_plan_resubmission_without_name_has_human_readable_fallback() {
    let tool = tool_with_input_kind(
        cersei_tools::tool_names::SUBMIT,
        ToolDisplayKind::Plan,
        json!({}),
        None,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Submitted updated plan");
}

#[test]
fn non_exploring_shell_wraps_long_command_under_header() {
    let command = "if [ -f .firecrawl/agents-md-guidelines.json ]; then rm .firecrawl/agents-md-guidelines.json; fi";
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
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
fn non_exploring_shell_preserves_multiline_command() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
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
fn non_exploring_shell_highlights_multiline_command() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "if [ -f Cargo.toml ]; then\nprintf two",
        Some("done"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let second_command = lines
        .iter()
        .find(|line| line_text(line).contains("printf two"))
        .expect("multiline command should render continuation line");

    assert_eq!(
        span_fg(&lines[0], "if"),
        highlighted_span_fg("if [ -f Cargo.toml ]; then", "bash", "if")
    );
    assert_eq!(
        span_fg(second_command, "printf"),
        highlighted_span_fg("printf two", "bash", "printf")
    );
}

#[test]
fn powershell_style_command_uses_generic_shell_rendering() {
    let tool = tool_with_kind(
        cersei_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "Get-ChildItem crates",
        Some("listing"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Ran Get-ChildItem crates");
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
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "cargo build",
        Some(&output),
    );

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
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "cargo build",
        Some(&output),
    );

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
            "pattern": "SearchIndex",
            "path": "crates",
            "glob": "*.rs"
        }),
        Some("crates/x.rs:10:SearchIndex"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Found \"SearchIndex\" in crates · *.rs");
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
    let web_search = cersei_tools::web_search::WebSearchTool::default();
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(&json!({ "query": "rust tui" })),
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
        skill_tool.presentation(&json!({ "name": "find-docs" })),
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
    let web_search = cersei_tools::web_search::WebSearchTool::default();
    let search = tool_with_input_presentation(
        web_search.name(),
        web_search.presentation(&json!({ "query": "unlikely query" })),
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
        "shell",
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
fn running_agent_renders_semantic_inline_progress() {
    let mut tool = ToolCall::running(
        "agent-call",
        "agent",
        &json!({
            "agent": "explore",
            "task": "Inspect auth",
            "description": "Find auth files"
        }),
        RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_labels(
            ToolDisplayLabels::new()
                .success("Agent completed")
                .error("Agent failed"),
        ),
    );
    tool.set_live_output("↻3≤30 · 2 tool uses · 12.4k token (8%) · 4.1s\n⎿ searching…".to_string());

    let rendered = tool_lines(&tool, 90, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].contains("Explore"));
    assert!(rendered[0].contains("Find auth files"));
    assert!(rendered.iter().any(|line| line.contains("↻3≤30")));
    assert!(rendered.iter().any(|line| line.contains("searching…")));
}
#[test]
fn completed_intermediate_answer_renders_full_semantic_output_without_json() {
    let answer =
        "Yes—the plan chooses the policy explicitly.\n\n### Why\nIt keeps the public API stable.";
    let tool = tool_with_input_presentation(
        cersei_tools::tool_names::INTERMEDIATE_ANSWER,
        RuntimeToolPresentation::new(ToolDisplayKind::Answer)
            .with_labels(ToolDisplayLabels::new().success("Answered")),
        json!({"full_answer": answer}),
        Some(answer),
    );

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");

    assert!(rendered.starts_with("● Answered\n│ └ Yes—the plan"));
    assert!(rendered.contains("### Why"));
    assert!(rendered.contains("public API stable"));
    assert!(!rendered.contains("full_answer"));
    assert!(!rendered.contains("{\""));
}

#[test]
fn running_agent_renders_compact_activity_when_widget_has_details() {
    let mut tool = ToolCall::running(
        "agent-call",
        "agent",
        &json!({
            "agent": "explore",
            "task": "Inspect auth",
            "description": "Find auth files"
        }),
        RuntimeToolPresentation::new(ToolDisplayKind::Agent),
    );
    tool.set_live_output("searching…".to_string());

    let rendered = tool_lines(&tool, 40, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].contains("Explore"));
    assert!(rendered[0].contains("Find auth files"));
    assert!(rendered.iter().any(|line| line.contains("searching…")));
    assert!(!rendered.iter().any(|line| line.contains('↻')));
    assert!(!rendered.iter().any(|line| line.contains("tool use")));
}

#[test]
fn background_agent_launch_uses_description_and_hides_control_acknowledgement() {
    let tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Agent started")
                    .error("Agent failed to start"),
            )
            .with_preview(ToolPreviewPolicy::Compact),
        json!({
            "agent": "explore",
            "task": "Map the runtime contract surface",
            "description": "Map runtime contracts",
            "run_in_background": true
        }),
        Some(
            "Background subagent is running with ID agent-2026-opaque. You will be notified when it finishes.",
        ),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, ["● Explore started: Map runtime contracts"]);
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("agent-2026-opaque"))
    );
}

#[test]
fn typed_agent_launch_uses_nickname_without_exposing_run_id() {
    let mut run = SubagentRunPresentation::new(
        "agent-2026-opaque",
        "explore",
        "Map runtime contracts",
        SubagentRunStatus::Running,
    );
    run.nickname = "Atlas".to_string();
    run.model = "chatgpt/gpt-5.5".to_string();
    run.background = true;
    run.timeout_ms = 30_000;
    run.remaining_ms = 12_000;
    run.phase = "validate".to_string();
    let tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_preview(ToolPreviewPolicy::Compact)
            .with_subagent(run),
        json!({
            "agent": "explore",
            "task": "Map the runtime contract surface",
            "description": "Map runtime contracts",
            "run_in_background": true
        }),
        Some("Background subagent is running with ID agent-2026-opaque."),
    );

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, ["● Atlas started: Map runtime contracts"]);
    let expanded = tool_lines(&tool, 100, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(expanded, rendered);
    assert!(!rendered.join("\n").contains("chatgpt/gpt-5.5"));
    assert!(!rendered.join("\n").contains("agent-2026-opaque"));
}

#[test]
fn typed_inline_agent_uses_widget_spinner_and_previews_terminal_output() {
    let mut running = SubagentRunPresentation::new(
        "agent-2026-opaque",
        "explore",
        "Map runtime contracts",
        SubagentRunStatus::Running,
    );
    running.nickname = "Atlas".to_string();
    running.elapsed_ms = 200;
    let input = json!({
        "agent": "explore",
        "task": "Map the runtime contract surface",
        "description": "Map runtime contracts",
        "run_in_background": false
    });
    let running_tool = ToolCall::running(
        "agent-call",
        "agent",
        &input,
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_preview(ToolPreviewPolicy::Compact)
            .with_subagent(running),
    );
    let running_lines = tool_lines(&running_tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let spinner = crate::ui::subagents::spinner_frame(std::time::Duration::from_millis(200));
    assert!(running_lines[0].starts_with(&format!("{spinner} Atlas")));

    let mut completed = SubagentRunPresentation::new(
        "agent-2026-opaque",
        "explore",
        "Map runtime contracts",
        SubagentRunStatus::Completed,
    );
    completed.nickname = "Atlas".to_string();
    completed.tool_uses = 61;
    completed.tokens = 1_400_000;
    let completed_tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_preview(ToolPreviewPolicy::Compact)
            .with_subagent(completed),
        input,
        Some("first finding\nsecond finding\nthird finding\nfourth finding"),
    );
    let completed_lines = tool_lines(&completed_tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        completed_lines[0],
        "● Atlas completed: Map runtime contracts"
    );
    assert_eq!(
        completed_lines[1..],
        [
            "│ └ first finding",
            "│   second finding",
            "│   third finding",
            "│ └ ctrl+t to see the full output",
        ]
    );
    assert!(!completed_lines[0].contains("token"));
}

#[test]
fn agent_result_wait_input_controls_running_heading_without_showing_id() {
    let presentation = RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_labels(
        ToolDisplayLabels::new()
            .success("Agent result")
            .error("Agent result failed"),
    );
    let waiting = ToolCall::running(
        "wait-call",
        "get_subagent_result",
        &json!({"agent_id": "agent-2026-opaque", "wait": true}),
        presentation.clone(),
    );
    let checking = ToolCall::running(
        "check-call",
        "get_subagent_result",
        &json!({"agent_id": "agent-2026-opaque", "wait": false}),
        presentation,
    );

    let waiting = tool_lines(&waiting, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let checking = tool_lines(&checking, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(waiting, ["● Waiting for agent"]);
    assert_eq!(checking, ["● Checking agent"]);
    assert!(!waiting[0].contains("agent-2026-opaque"));
    assert!(!checking[0].contains("agent-2026-opaque"));
}

#[test]
fn completed_agent_result_keeps_substantive_output_and_human_summary() {
    let tool = tool_with_input_presentation(
        "get_subagent_result",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Agent result")
                    .error("Agent result failed"),
            )
            .with_summary("Map runtime contracts"),
        json!({"agent_id": "agent-2026-opaque", "wait": true}),
        Some("Mapped the runtime contracts in crates/cersei-agent/src/contract.rs."),
    );

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Agent result: Map runtime contracts");
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("Mapped the runtime contracts"))
    );
    assert!(!rendered[0].contains("agent-2026-opaque"));
}

#[test]
fn nonterminal_agent_check_is_compact_but_errors_remain_visible() {
    let mut running = tool_with_input_presentation(
        "get_subagent_result",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Checking agent result")
                    .error("Agent result failed"),
            )
            .with_summary("Map runtime contracts")
            .with_preview(ToolPreviewPolicy::Compact),
        json!({"agent_id": "agent-2026-opaque"}),
        Some("Subagent agent-2026-opaque is running: reading (turn 4, 7 tool uses)."),
    );
    let running_rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    running.status = ToolStatus::Error;
    running.presentation = RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_labels(
        ToolDisplayLabels::new()
            .success("Agent result")
            .error("Agent result failed"),
    );
    running.output_full = Some("Unknown subagent ID".to_string());
    let error_rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        running_rendered,
        ["● Checking agent result: Map runtime contracts"]
    );
    assert_eq!(error_rendered[0], "● Agent result failed");
    assert!(
        error_rendered
            .iter()
            .any(|line| line.contains("Unknown subagent ID"))
    );
}

#[test]
fn agent_guidance_uses_semantic_headings_and_hides_success_acknowledgement() {
    let presentation = RuntimeToolPresentation::new(ToolDisplayKind::Agent)
        .with_labels(
            ToolDisplayLabels::new()
                .success("Sent agent guidance")
                .error("Agent guidance failed"),
        )
        .with_preview(ToolPreviewPolicy::Compact);
    let input = json!({
        "agent_id": "agent-2026-opaque",
        "message": "Keep the public API unchanged and run the integration test."
    });
    let running = ToolCall::running(
        "message-call",
        "send_subagent_message",
        &input,
        presentation.clone(),
    );
    let done = tool_with_input_presentation(
        "send_subagent_message",
        presentation.clone(),
        input.clone(),
        Some("Guidance queued for subagent agent-2026-opaque."),
    );
    let mut error = tool_with_input_presentation(
        "send_subagent_message",
        presentation,
        input,
        Some("The subagent is no longer running."),
    );
    error.status = ToolStatus::Error;

    let running = tool_lines(&running, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let done = tool_lines(&done, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let error = tool_lines(&error, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(running, ["● Steering agent"]);
    assert_eq!(done, ["● Sent agent guidance"]);
    assert_eq!(error[0], "● Agent guidance failed");
    assert!(error.iter().any(|line| line.contains("no longer running")));
    assert!(
        running
            .iter()
            .chain(done.iter())
            .chain(error.iter().take(1))
            .all(|line| !line.contains("agent-2026-opaque")
                && !line.contains("public API unchanged"))
    );
}

#[test]
fn full_output_gets_clipped_footer_at_guardrail() {
    let tool = tool_with_kind(
        "shell",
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

#[test]
fn clipped_full_output_shows_verified_raw_artifact_path() {
    let artifact_path = "/tmp/mimir/raw-output.txt";
    let mut tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(FULL_MAX_CHARS + 1)),
    );
    tool.restored_artifact_path = Some(artifact_path.into());

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("full raw output")));
    assert!(rendered.iter().any(|line| line.contains(artifact_path)));
}
