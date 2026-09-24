pub(super) use mimir_agent::{
    OutputReduction, OutputReductionKind, RawOutputArtifact, RestoredToolDisplaySource,
    ToolDisplayAvailability, ToolDisplayProjection, ToolFailureFacts, ToolOutputProjection,
    ToolRetentionFacts,
    events::{ToolResultCompaction, ToolResultCompactionStage},
};
pub(super) use mimir_tools::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileReadEntry, FileReadProfile,
    RetrievalAnchor, RetrievalProfile, Tool, ToolDisplayKind, ToolOutputProfile,
    ToolPresentation as RuntimeToolPresentation, ToolPreviewPolicy,
    ask_user::{AskUserAnswer, AskUserResponse},
};
pub(super) use mimir_types::{SubagentRunPresentation, SubagentRunStatus};
pub(super) use ratatui::text::Line;
pub(super) use serde_json::json;

pub(super) use crate::state::{
    ToolCall, ToolContextVisibility, ToolContextVisibilityState, ToolStatus,
};

pub(super) use super::super::super::super::{highlight, theme};
pub(super) use super::super::output::{FULL_MAX_CHARS, PREVIEW_MAX_CHARS};
pub(super) use super::super::{ToolOutputMode, grouped_exploration_lines, tool_lines};

pub(super) fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

/// Rendered rows of `tool` as plain text.
pub(super) fn rendered_rows(tool: &ToolCall, width: u16, mode: ToolOutputMode) -> Vec<String> {
    tool_lines(tool, width, mode)
        .lines
        .iter()
        .map(line_text)
        .collect()
}

/// Rendered rows of `tool` joined with newlines.
pub(super) fn rendered(tool: &ToolCall, width: u16, mode: ToolOutputMode) -> String {
    rendered_rows(tool, width, mode).join("\n")
}

pub(super) fn span_fg(line: &Line<'_>, text: &str) -> Option<ratatui::style::Color> {
    line.spans
        .iter()
        .find(|span| span.content.as_ref() == text)
        .and_then(|span| span.style.fg)
}

pub(super) fn highlighted_span_fg(
    code: &str,
    lang: &str,
    text: &str,
) -> Option<ratatui::style::Color> {
    highlight::highlight_code_to_styled_spans(code, lang)
        .and_then(|lines| lines.into_iter().next())
        .and_then(|spans| {
            spans
                .into_iter()
                .find(|span| span.content.as_ref() == text)
                .and_then(|span| span.style.fg)
        })
}

pub(super) fn is_tool_body_row(line: &str) -> bool {
    line.starts_with("  └ ") || line.starts_with("    ")
}

pub(super) fn tool_with_kind(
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

pub(super) fn tool_with_input_kind(
    name: &str,
    display_kind: ToolDisplayKind,
    input: serde_json::Value,
    output: Option<&str>,
) -> ToolCall {
    let mut presentation = match name {
        "shell" => mimir_tools::shell::ShellTool.presentation(&input),
        "read_file" => mimir_tools::file_read::ReadFileTool.presentation(&input),
        "edit_file" => mimir_tools::anchor_edit::EditFileTool.presentation(&input),
        "write_file" => mimir_tools::file_write::WriteFileTool.presentation(&input),
        "search_contents_by_grep" => mimir_tools::grep_tool::GrepTool.presentation(&input),
        "search_paths_by_glob" => mimir_tools::glob_tool::GlobTool.presentation(&input),
        _ => RuntimeToolPresentation::new(display_kind, name.replace('_', " ")),
    };
    presentation.display_kind = display_kind;
    tool_with_input_presentation(name, presentation, input, output)
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "test helper accepts inline json! values for readable fixtures"
)]
pub(super) fn tool_with_input_presentation(
    name: &str,
    presentation: RuntimeToolPresentation,
    input: serde_json::Value,
    output: Option<&str>,
) -> ToolCall {
    let mut tool = ToolCall::running("tool-1", name, &input, presentation);
    tool.status = ToolStatus::Done;
    if let Some(output) = output {
        tool.set_complete_output(output);
        if name == mimir_tools::tool_names::SHELL
            && tool.input.shell_action.as_deref().unwrap_or("run") == "run"
        {
            tool.shell_execution = mimir_tools::ShellExecutionMetadata::from_metadata(&json!({
                "command": tool.input.command.as_deref().unwrap_or_default(),
                "status": "completed", "exitCode": 0, "outputEmpty": output.is_empty(),
            }));
        }
    }
    tool
}

pub(super) fn no_match_tool(mut tool: ToolCall, title: &str) -> ToolCall {
    tool.presentation.result_state = mimir_types::ToolResultState::NoMatches;
    tool.presentation.title = title.to_string();
    tool
}

pub(super) fn edit_tool_with_file_change_profile(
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

pub(super) fn file_read_profile(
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

pub(super) fn multi_file_read_profile(files: Vec<FileReadEntry>) -> ToolOutputProfile {
    ToolOutputProfile::FileRead(FileReadProfile {
        files,
        content_fingerprint: "result-fingerprint".to_string(),
    })
}

pub(super) fn file_read_entry(
    path: &str,
    start_line: u64,
    end_line: u64,
    total_lines: u64,
) -> FileReadEntry {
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

/// A failed completion for `tool-1` with its final presentation.
pub(super) fn failed_tool(
    output: &str,
    presentation: RuntimeToolPresentation,
) -> mimir_agent::FinishedTool {
    crate::state::finished_tool_for_test(
        "tool-1",
        "external",
        output,
        true,
        ToolOutputProfile::default(),
        presentation,
        None,
    )
}

/// Rows of `parts` rendered as one assistant turn, where quiet calls apply.
pub(super) fn part_rows(
    parts: &[crate::state::TurnPart],
    width: u16,
    mode: ToolOutputMode,
    details: bool,
) -> Vec<String> {
    super::super::super::turn::render_parts_with_details(
        parts,
        width,
        mode,
        details,
        super::super::super::cell::ThinkingState::Complete,
    )
    .iter()
    .map(line_text)
    .collect()
}
