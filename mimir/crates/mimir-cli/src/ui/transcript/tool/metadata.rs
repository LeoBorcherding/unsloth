use cersei_tools::{FileChangeProfile, FileReadEntry, ToolDisplayKind, ToolOutputProfile};

use crate::state::ToolCall;

#[derive(Debug, Clone, Copy)]
pub(super) struct FileReadView<'a> {
    pub(super) files: &'a [FileReadEntry],
}

impl FileReadView<'_> {
    pub(super) fn first_file(&self) -> Option<&FileReadEntry> {
        self.files.first()
    }

    pub(super) fn is_multi_file(self) -> bool {
        self.files.len() > 1
    }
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
        ToolOutputProfile::FileRead(profile) => Some(FileReadView {
            files: profile.files.as_slice(),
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
        .or_else(|| match tool.output_profile.as_ref()? {
            ToolOutputProfile::FileRead(profile) => {
                profile.files.first().map(|file| file.path.as_str())
            }
            ToolOutputProfile::Generic
            | ToolOutputProfile::FileChange(_)
            | ToolOutputProfile::Retrieval(_) => None,
        })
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
