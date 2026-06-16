use cersei::events::{ToolResultCompaction, ToolResultCompactionStage};
use cersei::tools::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, RetrievalAnchor, RetrievalKind,
    RetrievalProfile, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile,
    ToolPresentation as RuntimeToolPresentation, ToolPreviewPolicy, ToolResultState,
};
use ratatui::text::Line;
use serde_json::json;

use crate::state::{ToolCall, ToolStatus};

use super::super::super::theme;
use super::output::{FULL_MAX_CHARS, PREVIEW_MAX_CHARS};
use super::{ToolOutputMode, tool_lines};

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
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
        "Edit",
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
fn tool_status_block_uses_mimir_header_and_body() {
    let mut tool = tool_with_kind("Bash", ToolDisplayKind::Shell, "cargo test", Some("ok"));
    tool.duration_ms = Some(12);

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Bash: cargo test");
    assert_eq!(rendered[1], "  │ ok");
    assert!(!rendered[0].contains('✓'));
    assert!(!rendered[0].contains("12ms"));
}

#[test]
fn todowrite_output_uses_active_todo_summary() {
    let tool = tool_with_input_presentation(
        "TodoWrite",
        RuntimeToolPresentation::new(ToolDisplayKind::Todo)
            .with_labels(ToolDisplayLabels::new().success("Updated todos")),
        json!({
            "todos": [
                {
                    "content": "Map repository",
                    "status": "completed",
                    "activeForm": "Mapping repository"
                },
                {
                    "content": "Inspect Python package",
                    "status": "in_progress",
                    "activeForm": "Inspecting Python package"
                }
            ]
        }),
        Some("Todos updated (2 items):\n1. [x] Map repository\n2. [>] Inspect Python package"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Updated todos: → Inspect Python package");
    assert_eq!(rendered[1], "  │ ◐ in progress");
    assert!(!rendered.iter().any(|line| line.contains("Todos updated")));
}

#[test]
fn todowrite_completed_output_is_compact() {
    let tool = tool_with_input_presentation(
        "TodoWrite",
        RuntimeToolPresentation::new(ToolDisplayKind::Todo)
            .with_labels(ToolDisplayLabels::new().success("Updated todos")),
        json!({
            "todos": [
                {
                    "content": "Summarize findings",
                    "status": "completed",
                    "activeForm": "Summarizing findings"
                }
            ]
        }),
        Some("Todos updated (1 items):\n1. [x] Summarize findings"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Updated todos: ✓ Summarize findings");
    assert_eq!(rendered[1], "  │ ✓ completed");
}

#[test]
fn submit_plan_output_is_compact() {
    let tool = tool_with_input_kind(
        "SubmitPlan",
        ToolDisplayKind::Plan,
        json!({
            "name": "Structured plan",
            "proposal": [
                {"title": "Requirements", "body": "A long requirements section"},
                {"title": "Technical Design", "body": "A long technical design section"}
            ],
            "delivery_plan": [
                {"title": "Stage one", "body": "Implement the tool"},
                {"title": "Stage two", "body": "Verify the flow"}
            ]
        }),
        Some("Plan submitted: Structured plan\nTabs: 2\nDelivery stages: 2"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, vec!["● Submitted plan: Structured plan"]);
    assert!(!rendered.iter().any(|line| line.contains("Plan submitted")));
    assert!(!rendered.iter().any(|line| line.contains("requirements")));
}

#[test]
fn failed_submit_plan_uses_error_label_and_output() {
    let mut tool = tool_with_input_presentation(
        "SubmitPlan",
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
        Some("Invalid SubmitPlan input: missing field `title`"),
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
            .any(|line| line.contains("Invalid SubmitPlan input"))
    );
    assert!(!rendered.iter().any(|line| line.contains("Submitted plan")));
}

#[test]
fn read_output_uses_muted_line_gutter_and_highlighted_code() {
    let tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({ "file_path": "src/lib.rs" }),
        Some("7  fn main() {}"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Full);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Opened file");
    assert_eq!(rendered[1], "  src/lib.rs [7 – 7]");
    assert_eq!(rendered[2], "  │ 7  fn main() {}");
    assert_eq!(lines[2].spans[1].style.fg, Some(theme::MUTED_TEXT));
    assert!(
        lines[2]
            .spans
            .iter()
            .skip(2)
            .any(|span| span.style.fg.is_some())
    );
}

#[test]
fn read_preview_shows_highlighted_snippet_and_total_range() {
    let mut tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({ "file_path": "big-file.ts", "offset": 0, "limit": 700 }),
        Some("1  const x = 1;\n2  const y = 2;"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileRead {
        path: "/abs/big-file.ts".to_string(),
        start_line: Some(1),
        end_line: Some(700),
        total_lines: Some(5_000),
        lines_returned: Some(700),
        requested_offset: Some(0),
        requested_limit: Some(700),
    });

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let first_code_line = lines
        .iter()
        .find(|line| line_text(line).contains("const x"))
        .expect("preview should include highlighted code");

    assert_eq!(rendered[0], "● Opened file");
    assert_eq!(rendered[1], "  big-file.ts [1 – 700 of 5,000]");
    assert!(rendered.iter().any(|line| line == "  │ 1  const x = 1;"));
    assert!(rendered.iter().any(|line| line == "  │ 2  const y = 2;"));
    assert!(
        first_code_line
            .spans
            .iter()
            .skip(2)
            .any(|span| span.style.fg.is_some())
    );
}

#[test]
fn read_full_output_shows_model_visibility_notes() {
    let mut tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({ "file_path": "big-file.ts", "offset": 0, "limit": 700 }),
        Some("1  const x = 1;"),
    );
    tool.output_profile = Some(ToolOutputProfile::FileRead {
        path: "/abs/big-file.ts".to_string(),
        start_line: Some(1),
        end_line: Some(700),
        total_lines: Some(5_000),
        lines_returned: Some(700),
        requested_offset: Some(0),
        requested_limit: Some(700),
    });

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "  │ 1  const x = 1;"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("read returned: lines 1-700 of 5,000"))
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("read more: use offset=700 to continue"))
    );
}

#[test]
fn full_output_shows_model_compaction_note() {
    let mut tool = tool_with_kind("Bash", ToolDisplayKind::Shell, "run", Some("short"));
    tool.add_model_compaction(
        ToolResultCompaction::new(
            ToolResultCompactionStage::PreContextCap,
            "Bash",
            12_000,
            1_200,
            "generic-line-cap",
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
            .any(|line| line.contains("sent compacted: 12KB -> 1.2KB before model"))
    );
}

#[test]
fn read_preview_shows_only_short_returned_snippet() {
    let output = (1..=20)
        .map(|line| format!("{line}  const value{line} = {line};"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({ "file_path": "src/lib.ts", "offset": 0, "limit": 20 }),
        Some(&output),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("value12")));
    assert!(!rendered.iter().any(|line| line.contains("value13")));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn read_lead_uses_offset_and_limit_range_when_output_has_no_numbers() {
    let tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({
            "file_path": "pyproject.toml",
            "offset": 0,
            "limit": 120
        }),
        None,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Opened file");
    assert_eq!(rendered[1], "  pyproject.toml [1 – 120]");
}

#[test]
fn read_lead_uses_one_based_nonzero_offset_range() {
    let tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({
            "file_path": "src/lib.rs",
            "offset": 10,
            "limit": 20
        }),
        None,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "  src/lib.rs [11 – 30]");
}

#[test]
fn read_lead_keeps_path_only_without_range_data() {
    let tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({ "file_path": "src/lib.rs" }),
        None,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "  src/lib.rs");
}

#[test]
fn numbered_read_output_wraps_under_content_column() {
    let tool = tool_with_input_kind(
        "Read",
        ToolDisplayKind::FileOpen,
        json!({ "file_path": "src/lib.rs" }),
        Some("7  a very long line that wraps cleanly"),
    );

    let rendered = tool_lines(&tool, 24, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[2], "  │ 7  a very long");
    assert_eq!(rendered[3], "  │    line that wraps");
    assert_eq!(rendered[4], "  │    cleanly");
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

    assert_eq!(rendered[1], "  src/main.rs · +1 -1 · 1 replacement");
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "+1")
            .expect("addition count should render")
            .style
            .fg,
        Some(theme::GREEN)
    );
    assert_eq!(
        lines[1]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "-1")
            .expect("deletion count should render")
            .style
            .fg,
        Some(theme::RED)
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
fn wide_diff_output_uses_sign_line_gutters() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "Edit",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "  │   9  context"));
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "  │ -10  old")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "  │ +10  new")
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.trim_end() == "  │ +11  more")
    );
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
}

#[test]
fn narrow_diff_output_keeps_plain_unified_lines() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new";
    let tool = tool_with_input_kind(
        "Edit",
        ToolDisplayKind::FileChange,
        json!({ "file_path": "src/lib.rs" }),
        Some(diff),
    );

    let rendered = tool_lines(&tool, 40, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.trim_end() == "  │ - old"));
    assert!(rendered.iter().any(|line| line.trim_end() == "  │ + new"));
    assert!(!rendered.iter().any(|line| line.contains("old -")));
    assert!(!rendered.iter().any(|line| line.contains("new +")));
}

#[test]
fn wide_diff_output_uses_split_old_new_layout() {
    let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -9,2 +9,3 @@\n context\n-old\n+new\n+more";
    let tool = tool_with_input_kind(
        "Edit",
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
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("-10  old") && line.contains("+10  new"))
    );
    assert!(rendered.iter().any(|line| line.contains("+11  more")));
    assert!(!rendered.iter().any(|line| line.contains("10 old │")));
    assert!(!rendered.iter().any(|line| line.contains("10 new │")));
}

#[test]
fn wide_insert_only_diff_stays_unified() {
    let diff = "--- old\n+++ new\n@@ -11,2 +11,6 @@\n ## Section 2\n text\n+\n+## Section 3\n+new content\n+more";
    let tool = tool_with_input_kind(
        "Edit",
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
            .any(|line| line.trim_end() == "  │ +14  ## Section 3")
    );
    assert!(!rendered.iter().any(|line| line.contains("old │")));
    assert!(!rendered.iter().any(|line| line.contains("new │")));
}

#[test]
fn compact_file_write_preview_uses_header_and_lead_only() {
    let tool = tool_with_input_presentation(
        "Write",
        RuntimeToolPresentation::new(ToolDisplayKind::FileChange)
            .with_labels(ToolDisplayLabels::new().success("Wrote file"))
            .with_preview(ToolPreviewPolicy::Compact),
        json!({ "file_path": "sample.txt" }),
        Some("File created successfully at: /home/alice/code/cersei/sample.txt"),
    );

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(preview, vec!["● Wrote file", "  sample.txt"]);
    assert!(
        full.iter()
            .any(|line| line.contains("File created successfully at:"))
    );
}

#[test]
fn failed_file_change_uses_error_lifecycle_label() {
    let mut tool = tool_with_input_presentation(
        "Edit",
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
    assert_eq!(rendered[1], "  sample.txt");
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("You must Read 'sample.txt'"))
    );
}

#[test]
fn apply_patch_profile_renders_semantic_file_change() {
    let mut tool = tool_with_input_kind(
        "ApplyPatch",
        ToolDisplayKind::FileChange,
        json!({
            "patch": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n"
        }),
        Some("Patch applied to 1 file(s):\n  README.md"),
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

    assert_eq!(rendered[1], "  README.md · +1 -1");
    assert!(rendered.iter().any(|line| line.contains("-1  old")));
    assert!(rendered.iter().any(|line| line.contains("+1  new")));
    assert!(!rendered.iter().any(|line| line.contains("--- a/README.md")));
    assert!(!rendered.iter().any(|line| line.contains("@@")));
    assert!(!rendered.iter().any(|line| line.contains("Patch applied")));
}

#[test]
fn apply_patch_lead_is_plural_for_multi_file_patch() {
    let tool = tool_with_input_kind(
        "ApplyPatch",
        ToolDisplayKind::FileChange,
        json!({
            "patch": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n--- a/Cargo.toml\n+++ b/Cargo.toml\n@@ -1 +1 @@\n-old\n+new\n"
        }),
        Some("Patch applied to 2 file(s):\n  README.md\n  Cargo.toml"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[1], "  2 files");
}

#[test]
fn plain_bash_output_does_not_use_diff_kind_for_plus_text() {
    let tool = tool_with_kind(
        "Bash",
        ToolDisplayKind::Shell,
        "printf",
        Some("+ not a diff"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(lines[1].spans[1].style.fg, Some(theme::TEXT));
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

    assert!(rendered.iter().any(|line| line == "  │ -old"));
    assert!(!rendered.iter().any(|line| line.contains("old - old")));
    assert!(!rendered.iter().any(|line| line.contains("new + new")));
}

#[test]
fn shell_preview_uses_tighter_line_cap() {
    let output = (0..30)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_kind("Bash", ToolDisplayKind::Shell, "ls -R", Some(&output));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "  │ line-15"));
    assert!(!rendered.iter().any(|line| line == "  │ line-16"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn grep_no_matches_uses_no_matches_heading() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "Grep",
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
fn codebase_graph_no_matches_uses_presentation_state() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "find_code",
            labeled_presentation(
                ToolDisplayKind::Codebase,
                "Searched code graph",
                Some("No code graph matches"),
            ),
            json!({ "query": "missing provider" }),
            Some("No indexed symbols matched."),
        ),
        ToolDisplayKind::Codebase,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(tool.presentation.result_state, ToolResultState::NoMatches);
    assert_eq!(rendered[0], "● No codebase matches: \"missing provider\"");
}

#[test]
fn codebase_text_no_matches_uses_presentation_state() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "search_text",
            labeled_presentation(
                ToolDisplayKind::Codebase,
                "Searched text",
                Some("No text matches"),
            ),
            json!({ "pattern": "missing symbol" }),
            Some("No exact text matches found."),
        ),
        ToolDisplayKind::Codebase,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● No codebase matches: \"missing symbol\"");
}

#[test]
fn codebase_trace_no_matches_uses_presentation_state() {
    let tool = no_match_tool(
        tool_with_input_presentation(
            "trace_symbol",
            labeled_presentation(
                ToolDisplayKind::Codebase,
                "Traced symbol",
                Some("No trace results"),
            ),
            json!({ "function_name": "project.src.missing" }),
            Some("No callers found.\nNo callees found."),
        ),
        ToolDisplayKind::Codebase,
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● No trace results: project.src.missing");
}

#[test]
fn shell_full_output_keeps_lines_beyond_preview_cap() {
    let output = (0..30)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_kind("Bash", ToolDisplayKind::Shell, "ls -R", Some(&output));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line == "  │ line-29"));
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
            "Grep",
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
    assert_eq!(rendered[1], "  │ No matches found.");
}

#[test]
fn grep_search_lead_shows_path_and_glob_metadata() {
    let tool = tool_with_input_kind(
        "Grep",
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
        "Grep",
        ToolDisplayKind::FileContentSearch,
        json!({ "pattern": "def main" }),
        Some("raw output is not parsed for preview rows"),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Search,
        subject: "pattern=\"def main\"; path=\".\"".to_string(),
        total: Some(7),
        shown: Some(7),
        anchors: (0..7)
            .map(|index| RetrievalAnchor {
                label: None,
                read_path: Some(format!("scripts/file_{index}.py")),
                start_line: Some(10 + index),
                end_line: Some(10 + index),
                open_handle: None,
            })
            .collect(),
    }));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Found \"def main\"");
    assert_eq!(rendered[1], "  │ scripts/file_0.py [10]");
    assert!(rendered.iter().any(|line| line == "  │ ..."));
    assert!(rendered.iter().any(|line| line == "  │ 2 files more"));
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
            "Glob",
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
    assert_eq!(rendered[1], "  │ No files matched.");
}

#[test]
fn glob_search_preview_shows_ellipsis_and_more_files() {
    let mut tool = tool_with_input_kind(
        "Glob",
        ToolDisplayKind::FilePathSearch,
        json!({ "pattern": "**/*.md" }),
        Some("raw output is not parsed for preview rows"),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Search,
        subject: "pattern=\"**/*.md\"; path=\".\"".to_string(),
        total: Some(9),
        shown: Some(9),
        anchors: (0..9)
            .map(|index| RetrievalAnchor {
                label: Some(format!("docs/page_{index}.md")),
                read_path: Some(format!("docs/page_{index}.md")),
                start_line: None,
                end_line: None,
                open_handle: None,
            })
            .collect(),
    }));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "● Found \"**/*.md\"");
    assert_eq!(rendered[1], "  │ docs/page_0.md");
    assert!(rendered.iter().any(|line| line == "  │ ..."));
    assert!(rendered.iter().any(|line| line == "  │ 4 files more"));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );
}

#[test]
fn web_tools_get_specific_titles() {
    let fetch = tool_with_input_presentation(
        "WebFetch",
        labeled_presentation(ToolDisplayKind::Web, "Fetched URL", None),
        json!({ "url": "https://example.com" }),
        Some("Example"),
    );
    let search = tool_with_input_presentation(
        "WebSearch",
        labeled_presentation(ToolDisplayKind::Web, "Searched web for", None),
        json!({ "query": "rust tui" }),
        Some("result"),
    );

    let fetch_rendered = tool_lines(&fetch, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let search_rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(fetch_rendered[0], "● Fetched URL: https://example.com");
    assert_eq!(search_rendered[0], "● Searched web for \"rust tui\"");
}

#[test]
fn codebase_tools_get_specific_titles() {
    let find = tool_with_input_presentation(
        "find_code",
        labeled_presentation(ToolDisplayKind::Codebase, "Searched code graph", None),
        json!({ "query": "provider routing" }),
        Some("find_code: query=\"provider routing\""),
    );
    let open = tool_with_input_presentation(
        "open_symbol",
        labeled_presentation(ToolDisplayKind::Codebase, "Opened symbol", None),
        json!({ "qualified_name": "crate::provider::Router" }),
        Some("open_symbol: Router [Struct] src/provider.rs:10-20"),
    );
    let trace = tool_with_input_presentation(
        "trace_symbol",
        labeled_presentation(ToolDisplayKind::Codebase, "Traced symbol", None),
        json!({ "function_name": "build_agent" }),
        Some("trace_symbol: build_agent (calls, both)."),
    );
    let search = tool_with_input_presentation(
        "search_text",
        labeled_presentation(ToolDisplayKind::Codebase, "Searched text", None),
        json!({ "pattern": "connection refused" }),
        Some("search_text: pattern=\"connection refused\""),
    );

    let find_rendered = tool_lines(&find, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let open_rendered = tool_lines(&open, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let trace_rendered = tool_lines(&trace, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let search_rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        find_rendered[0],
        "● Searched codebase: \"provider routing\""
    );
    assert_eq!(open_rendered[0], "● Opened symbol: crate::provider::Router");
    assert_eq!(trace_rendered[0], "● Traced symbol: build_agent");
    assert_eq!(
        search_rendered[0],
        "● Searched codebase: \"connection refused\""
    );
}

#[test]
fn codebase_search_header_uses_retrieval_subject() {
    let mut tool = tool_with_input_presentation(
        "find_code",
        labeled_presentation(ToolDisplayKind::Codebase, "Searched code graph", None),
        json!({}),
        Some("find_code results\nquery: \"ignored output text\""),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Search,
        subject: "how mermaid diagrams are rendered".to_string(),
        total: Some(2),
        shown: Some(2),
        anchors: Vec::new(),
    }));

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered[0],
        "● Searched codebase: \"how mermaid diagrams are rendered\""
    );
}

#[test]
fn codebase_open_symbol_renders_source_without_fences() {
    let mut tool = tool_with_input_presentation(
        "open_symbol",
        RuntimeToolPresentation::new(ToolDisplayKind::Codebase)
            .with_labels(labels("Opened symbol", None))
            .with_summary("project.src.widget.Widget")
            .with_primary_anchor("/repo/src/widget.rs:10-11"),
        json!({ "qualified_name": "project.src.widget.Widget" }),
        Some("  10 | pub fn widget() {}\n  11 | "),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Source,
        subject: "project.src.widget.Widget".to_string(),
        total: Some(1),
        shown: Some(1),
        anchors: vec![RetrievalAnchor {
            label: Some("Widget [Function] /repo/src/widget.rs:10-11".to_string()),
            read_path: Some("/repo/src/widget.rs".to_string()),
            start_line: Some(10),
            end_line: Some(11),
            open_handle: Some("project.src.widget.Widget".to_string()),
        }],
    }));

    let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let source_line = lines
        .iter()
        .find(|line| line_text(line).contains("pub fn widget"))
        .expect("source line should render");

    assert_eq!(rendered[0], "● Opened symbol: project.src.widget.Widget");
    assert_eq!(rendered[1], "  /repo/src/widget.rs:10-11");
    assert!(!rendered.iter().any(|line| line.contains("```")));
    assert!(!rendered.iter().any(|line| line.contains("name: Widget")));
    assert!(!rendered.iter().any(|line| line.contains("file: ")));
    assert_eq!(source_line.spans[1].style.fg, Some(theme::MUTED_TEXT));
    assert!(
        source_line
            .spans
            .iter()
            .skip(2)
            .any(|span| span.style.fg.is_some())
    );
}

#[test]
fn codebase_search_renders_plain_rows_with_typed_anchor() {
    let mut tool = tool_with_input_presentation(
        "find_code",
        RuntimeToolPresentation::new(ToolDisplayKind::Codebase)
            .with_labels(labels("Searched code graph", None))
            .with_summary("query=\"widget builder\""),
        json!({ "query": "widget builder" }),
        Some(
            "find_code results\nquery: \"widget builder\"\nmode: bm25\ntotal: 2\nshown: 1\n1.\nname: build_widget\nkind: Function\nfile: /repo/src/widget.rs:24-31\nread: Read file_path=\"/repo/src/widget.rs\" offset=23 limit=8\nopen: open_symbol qualified_name=\"project.src.widget.build_widget\"",
        ),
    );
    tool.output_profile = Some(ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Search,
        subject: "query=\"widget builder\"".to_string(),
        total: Some(2),
        shown: Some(1),
        anchors: vec![RetrievalAnchor {
            label: Some("build_widget [Function] /repo/src/widget.rs:24-31".to_string()),
            read_path: Some("/repo/src/widget.rs".to_string()),
            start_line: Some(24),
            end_line: Some(31),
            open_handle: Some("project.src.widget.build_widget".to_string()),
        }],
    }));

    let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let query_line = lines
        .iter()
        .find(|line| line_text(line).contains("query: \"widget builder\""))
        .expect("query field should render");
    let open_line = lines
        .iter()
        .find(|line| line_text(line).contains("open_symbol qualified_name"))
        .expect("open command should render");

    assert!(rendered.iter().any(|line| line == "  │ 1."));
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("name: build_widget"))
    );
    assert_eq!(rendered[1], "  /repo/src/widget.rs:24-31");
    assert_eq!(query_line.spans[1].style.fg, Some(theme::TEXT));
    assert!(
        !open_line
            .spans
            .iter()
            .any(|span| span.content.as_ref() == "qualified_name="
                && span.style.fg == Some(theme::ORANGE))
    );
}

#[test]
fn truncated_tool_preview_gets_footer_line() {
    let tool = tool_with_kind(
        "Bash",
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
        "Bash",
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
