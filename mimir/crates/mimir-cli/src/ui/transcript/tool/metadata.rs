use cersei::tools::{FileChangeProfile, ToolDisplayKind, ToolOutputProfile};

use crate::state::ToolCall;

#[derive(Debug, Clone, Copy)]
pub(super) struct FileReadView<'a> {
    pub(super) path: &'a str,
    pub(super) start_line: Option<u64>,
    pub(super) end_line: Option<u64>,
    pub(super) total_lines: Option<u64>,
    pub(super) requested_limit: Option<u64>,
}

pub(super) fn format_count(value: u64) -> String {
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

pub(super) fn tool_display_kind(tool: &ToolCall) -> ToolDisplayKind {
    tool.presentation.display_kind
}

pub(super) fn file_read_view(tool: &ToolCall) -> Option<FileReadView<'_>> {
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
        ToolOutputProfile::Generic
        | ToolOutputProfile::FileChange(_)
        | ToolOutputProfile::Retrieval(_) => None,
    }
}

pub(super) fn file_change_profile(tool: &ToolCall) -> Option<&FileChangeProfile> {
    let ToolOutputProfile::FileChange(profile) = tool.output_profile.as_ref()? else {
        return None;
    };
    Some(profile)
}

pub(super) fn file_read_path(tool: &ToolCall) -> Option<&str> {
    tool.input
        .path
        .as_deref()
        .or_else(|| file_read_view(tool).map(|view| view.path))
        .or_else(|| non_empty_summary(tool))
}

pub(super) fn tool_path(tool: &ToolCall) -> Option<&str> {
    tool.input
        .path
        .as_deref()
        .or_else(|| non_empty_summary(tool))
}

fn non_empty_summary(tool: &ToolCall) -> Option<&str> {
    (!tool.input.summary.is_empty()).then_some(tool.input.summary.as_str())
}
