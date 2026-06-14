use cersei::events::ToolResultCompaction;
use cersei::tools::{ToolDisplayKind, ToolOutputProfile};
use ratatui::text::Line;

use crate::state::{ToolCall, ToolStatus};

#[cfg(test)]
use super::super::theme;

mod output;
mod presentation;
mod render;

use output::display_text;
use presentation::tool_presentation;
use render::{
    tool_clipped_line, tool_footer_line, tool_header_lines, tool_lead_lines, tool_output_lines,
    tool_truncation_line,
};

#[cfg(test)]
use output::{FULL_MAX_CHARS, PREVIEW_MAX_CHARS};

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum ToolOutputMode {
    Preview,
    Full,
}

#[derive(Debug, Clone, Copy)]
struct FileReadView<'a> {
    path: &'a str,
    start_line: Option<u64>,
    end_line: Option<u64>,
    total_lines: Option<u64>,
    requested_limit: Option<u64>,
}

pub(super) fn tool_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let kind = tool_display_kind(tool);
    let presentation = tool_presentation(tool, kind);
    let mut lines = tool_header_lines(tool, &presentation.heading, width);

    if let Some(lead) = presentation.lead {
        lines.extend(tool_lead_lines(&lead, width));
    }

    let display = display_text(tool, kind, output_mode);
    if !display.content.is_empty() {
        lines.extend(tool_output_lines(tool, kind, &display.content, width));
    }

    if display.truncated {
        lines.push(tool_truncation_line());
    } else if display.clipped {
        lines.push(tool_clipped_line());
    }
    if output_mode == ToolOutputMode::Full {
        lines.extend(
            model_visibility_notes(tool, kind)
                .into_iter()
                .map(|note| tool_footer_line(&note)),
        );
    }
    lines
}

fn model_visibility_notes(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<String> {
    let mut notes = Vec::new();
    if kind == ToolDisplayKind::FileOpen && tool.status != ToolStatus::Error {
        notes.extend(file_read_visibility_notes(tool));
    }
    notes.extend(tool.model_compactions.iter().map(compaction_note));
    notes
}

fn file_read_visibility_notes(tool: &ToolCall) -> Vec<String> {
    let Some(view) = file_read_view(tool) else {
        return Vec::new();
    };
    let Some(start) = view.start_line else {
        return Vec::new();
    };
    let Some(end) = view.end_line else {
        return Vec::new();
    };

    let mut notes = vec![match view.total_lines {
        Some(total) => format!(
            "read returned: lines {}-{} of {}",
            format_count(start),
            format_count(end),
            format_count(total)
        ),
        None => format!(
            "read returned: lines {}-{}",
            format_count(start),
            format_count(end)
        ),
    }];

    if view.requested_limit != Some(0)
        && let Some(total) = view.total_lines
        && end < total
    {
        notes.push(format!("read more: use offset={end} to continue"));
    }
    notes
}

fn compaction_note(compaction: &ToolResultCompaction) -> String {
    format!(
        "sent compacted: {} -> {} before model",
        compact_bytes(compaction.original_bytes),
        compact_bytes(compaction.compacted_bytes)
    )
}

fn compact_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000 {
        return compact_decimal(bytes, 1_000_000, "MB");
    }
    if bytes >= 1_000 {
        return compact_decimal(bytes, 1_000, "KB");
    }
    format!("{bytes}B")
}

fn compact_decimal(value: u64, unit: u64, suffix: &str) -> String {
    let whole = value / unit;
    let tenth = (value % unit) / (unit / 10);
    if tenth == 0 {
        format!("{whole}{suffix}")
    } else {
        format!("{whole}.{tenth}{suffix}")
    }
}

fn format_count(value: u64) -> String {
    let digits = value.to_string();
    let mut formatted = String::new();
    for (index, ch) in digits.chars().rev().enumerate() {
        if index > 0 && index % 3 == 0 {
            formatted.push(',');
        }
        formatted.push(ch);
    }
    formatted.chars().rev().collect()
}

fn tool_display_kind(tool: &ToolCall) -> ToolDisplayKind {
    tool.presentation.display_kind
}

fn file_read_view(tool: &ToolCall) -> Option<FileReadView<'_>> {
    match tool.output_profile.as_ref()? {
        ToolOutputProfile::FileRead {
            path,
            start_line,
            end_line,
            total_lines,
            requested_limit,
            ..
        } => Some(FileReadView {
            path,
            start_line: *start_line,
            end_line: *end_line,
            total_lines: *total_lines,
            requested_limit: *requested_limit,
        }),
        ToolOutputProfile::Generic | ToolOutputProfile::Retrieval(_) => None,
    }
}

fn is_apply_patch_tool(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "applypatch" | "apply_patch"
    )
}

fn tool_path(tool: &ToolCall) -> Option<&str> {
    tool.input
        .path
        .as_deref()
        .or_else(|| (!tool.input.summary.is_empty()).then_some(tool.input.summary.as_str()))
}

#[cfg(test)]
mod tests {
    use cersei::events::ToolResultCompactionStage;
    use cersei::tools::{ToolDisplayKind, ToolPresentation as SdkToolPresentation};
    use serde_json::json;

    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    fn tool(name: &str, summary: &str, output: Option<&str>) -> ToolCall {
        let input = if summary.is_empty() {
            serde_json::Value::Null
        } else {
            json!({ "command": summary })
        };
        tool_with_input(name, input, output)
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "test helper accepts inline json! values for readable fixtures"
    )]
    fn tool_with_input(name: &str, input: serde_json::Value, output: Option<&str>) -> ToolCall {
        let mut tool = ToolCall::running(
            "tool-1",
            name,
            &input,
            SdkToolPresentation::new(ToolDisplayKind::for_tool_name(name)),
        );
        tool.status = ToolStatus::Done;
        if let Some(output) = output {
            tool.output_full = Some(output.to_string());
        }
        tool
    }

    fn no_match_tool(mut tool: ToolCall) -> ToolCall {
        tool.presentation = SdkToolPresentation::no_matches(ToolDisplayKind::FileSearch);
        tool
    }

    #[test]
    fn tool_status_block_uses_mimir_header_and_body() {
        let mut tool = tool("Bash", "cargo test", Some("ok"));
        tool.duration_ms = Some(12);

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Bash:  cargo test");
        assert_eq!(rendered[1], "  │ ok");
        assert!(!rendered[0].contains('✓'));
        assert!(!rendered[0].contains("12ms"));
    }

    #[test]
    fn todowrite_output_uses_active_todo_summary() {
        let tool = tool_with_input(
            "TodoWrite",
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

        assert_eq!(rendered[0], "● TodoWrite:  → Inspect Python package");
        assert_eq!(rendered[1], "  │ ◐ in progress");
        assert!(!rendered.iter().any(|line| line.contains("Todos updated")));
    }

    #[test]
    fn todowrite_completed_output_is_compact() {
        let tool = tool_with_input(
            "TodoWrite",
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

        assert_eq!(rendered[0], "● TodoWrite:  ✓ Summarize findings");
        assert_eq!(rendered[1], "  │ ✓ completed");
    }

    #[test]
    fn submit_plan_output_is_compact() {
        let tool = tool_with_input(
            "SubmitPlan",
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

        assert_eq!(rendered, vec!["● Submitted plan:  Structured plan"]);
        assert!(!rendered.iter().any(|line| line.contains("Plan submitted")));
        assert!(!rendered.iter().any(|line| line.contains("requirements")));
    }

    #[test]
    fn failed_submit_plan_keeps_tool_name_and_error_output() {
        let mut tool = tool_with_input(
            "SubmitPlan",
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

        assert_eq!(rendered[0], "● SubmitPlan:  Structured plan");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Invalid SubmitPlan input"))
        );
        assert!(!rendered.iter().any(|line| line.contains("Submitted plan")));
    }

    #[test]
    fn read_output_uses_muted_line_gutter_and_highlighted_code() {
        let tool = tool_with_input(
            "Read",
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
        let mut tool = tool_with_input(
            "Read",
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
        let mut tool = tool_with_input(
            "Read",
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
        let mut tool = tool("Bash", "run", Some("short"));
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
        let tool = tool_with_input(
            "Read",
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
                .any(|line| line.contains("Ctrl+T to see the full transcript"))
        );
    }

    #[test]
    fn read_lead_uses_offset_and_limit_range_when_output_has_no_numbers() {
        let tool = tool_with_input(
            "Read",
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
        let tool = tool_with_input(
            "Read",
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
        let tool = tool_with_input("Read", json!({ "file_path": "src/lib.rs" }), None);

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[1], "  src/lib.rs");
    }

    #[test]
    fn numbered_read_output_wraps_under_content_column() {
        let tool = tool_with_input(
            "Read",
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
    fn edit_output_uses_diff_styles() {
        let diff = "The file src/main.rs has been updated.\n--- old\n+++ new\n@@ -1 +1 @@\n-removed\n+added";
        let tool = tool_with_input("Edit", json!({ "file_path": "src/main.rs" }), Some(diff));

        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let removed = lines
            .iter()
            .find(|line| line_text(line).contains("-removed"))
            .expect("deletion line should render");
        let added = lines
            .iter()
            .find(|line| line_text(line).contains("+added"))
            .expect("addition line should render");

        assert_eq!(rendered[1], "  src/main.rs");
        assert_eq!(removed.spans[1].style.fg, Some(theme::RED));
        assert_eq!(added.spans[1].style.fg, Some(theme::GREEN));
    }

    #[test]
    fn apply_patch_renders_patch_argument_as_diff() {
        let tool = tool_with_input(
            "ApplyPatch",
            json!({
                "patch": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n"
            }),
            Some("Patch applied to 1 file(s):\n  README.md"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.contains("--- a/README.md")));
        assert!(rendered.iter().any(|line| line.contains("+new")));
        assert!(rendered.iter().any(|line| line.contains("Patch applied")));
    }

    #[test]
    fn apply_patch_lead_is_plural_for_multi_file_patch() {
        let tool = tool_with_input(
            "ApplyPatch",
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
        let tool = tool("Bash", "printf", Some("+ not a diff"));

        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);

        assert_eq!(lines[1].spans[1].style.fg, Some(theme::TEXT));
    }

    #[test]
    fn shell_preview_uses_tighter_line_cap() {
        let output = (0..30)
            .map(|index| format!("line-{index}"))
            .collect::<Vec<_>>()
            .join("\n");
        let tool = tool("Bash", "ls -R", Some(&output));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line == "  │ line-15"));
        assert!(!rendered.iter().any(|line| line == "  │ line-16"));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Ctrl+T to see the full transcript"))
        );
    }

    #[test]
    fn grep_no_matches_uses_no_matches_heading() {
        let tool = no_match_tool(tool_with_input(
            "Grep",
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        ));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No matches for \"auto dream\"");
    }

    #[test]
    fn grep_no_matches_text_without_metadata_uses_normal_heading() {
        let tool = tool_with_input(
            "Grep",
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Searched \"auto dream\"");
    }

    #[test]
    fn sdk_display_kind_drives_search_rendering_for_unknown_tool_name() {
        let tool = no_match_tool(tool_with_input(
            "SearchInternal",
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        ));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No matches for \"auto dream\"");
    }

    #[test]
    fn shell_full_output_keeps_lines_beyond_preview_cap() {
        let output = (0..30)
            .map(|index| format!("line-{index}"))
            .collect::<Vec<_>>()
            .join("\n");
        let tool = tool("Bash", "ls -R", Some(&output));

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
    fn file_search_header_describes_no_match_result() {
        let tool = no_match_tool(tool("Grep", "auto dream", Some("No matches found.")));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No matches for \"auto dream\"");
        assert_eq!(rendered[1], "  │ No matches found.");
    }

    #[test]
    fn grep_search_lead_shows_path_and_glob_metadata() {
        let tool = tool_with_input(
            "Grep",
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

        assert_eq!(rendered[0], "● Searched \"AutoDream\"");
        assert_eq!(rendered[1], "  in crates • *.rs");
    }

    #[test]
    fn glob_header_describes_pattern_matching() {
        let tool = no_match_tool(tool_with_input(
            "Glob",
            json!({ "pattern": "**/*.rs" }),
            Some("No files matched the pattern."),
        ));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No files matched \"**/*.rs\"");
        assert_eq!(rendered[1], "  │ No files matched the pattern.");
    }

    #[test]
    fn web_tools_get_specific_titles() {
        let fetch = tool_with_input(
            "WebFetch",
            json!({ "url": "https://example.com" }),
            Some("Example"),
        );
        let search = tool_with_input("WebSearch", json!({ "query": "rust tui" }), Some("result"));

        let fetch_rendered = tool_lines(&fetch, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        let search_rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(fetch_rendered[0], "● Fetched URL:  https://example.com");
        assert_eq!(search_rendered[0], "● Searched web for \"rust tui\"");
    }

    #[test]
    fn codebase_tools_get_specific_titles() {
        let find = tool_with_input(
            "find_code",
            json!({ "query": "provider routing" }),
            Some("find_code: query=\"provider routing\""),
        );
        let open = tool_with_input(
            "open_symbol",
            json!({ "qualified_name": "crate::provider::Router" }),
            Some("open_symbol: Router [Struct] src/provider.rs:10-20"),
        );
        let trace = tool_with_input(
            "trace_symbol",
            json!({ "function_name": "build_agent" }),
            Some("trace_symbol: build_agent (calls, both)."),
        );
        let search = tool_with_input(
            "search_text",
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

        assert_eq!(find_rendered[0], "● Searched code graph:  provider routing");
        assert_eq!(
            open_rendered[0],
            "● Opened symbol:  crate::provider::Router"
        );
        assert_eq!(trace_rendered[0], "● Traced symbol:  build_agent");
        assert_eq!(search_rendered[0], "● Searched text:  connection refused");
    }

    #[test]
    fn codebase_open_symbol_renders_source_without_fences() {
        let tool = tool_with_input(
            "open_symbol",
            json!({ "qualified_name": "project.src.widget.Widget" }),
            Some(
                "Opened symbol\nname: Widget\nkind: Function\nfile: /repo/src/widget.rs:10-11\nread: Read file_path=\"/repo/src/widget.rs\" offset=9 limit=2\nopen: open_symbol qualified_name=\"project.src.widget.Widget\"\nsource:\n  10 | pub fn widget() {}\n  11 | ",
            ),
        );

        let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let name_line = lines
            .iter()
            .find(|line| line_text(line).contains("name: Widget"))
            .expect("semantic name line should render");
        let source_line = lines
            .iter()
            .find(|line| line_text(line).contains("pub fn widget"))
            .expect("source line should render");

        assert!(!rendered.iter().any(|line| line.contains("```")));
        assert_eq!(name_line.spans[1].style.fg, Some(theme::ORANGE));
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
    fn codebase_search_renders_semantic_rows() {
        let tool = tool_with_input(
            "find_code",
            json!({ "query": "widget builder" }),
            Some(
                "find_code results\nquery: \"widget builder\"\nmode: bm25\ntotal: 2\nshown: 1\n1.\nname: build_widget\nkind: Function\nfile: /repo/src/widget.rs:24-31\nread: Read file_path=\"/repo/src/widget.rs\" offset=23 limit=8\nopen: open_symbol qualified_name=\"project.src.widget.build_widget\"",
            ),
        );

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
        assert_eq!(query_line.spans[1].style.fg, Some(theme::ORANGE));
        assert!(
            open_line
                .spans
                .iter()
                .any(|span| span.content.as_ref() == "qualified_name="
                    && span.style.fg == Some(theme::ORANGE))
        );
    }

    #[test]
    fn truncated_tool_preview_gets_footer_line() {
        let tool = tool("Bash", "", Some(&"x".repeat(PREVIEW_MAX_CHARS + 1)));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Ctrl+T to see the full transcript"))
        );
    }

    #[test]
    fn full_output_gets_clipped_footer_at_guardrail() {
        let tool = tool("Bash", "", Some(&"x".repeat(FULL_MAX_CHARS + 1)));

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
}
