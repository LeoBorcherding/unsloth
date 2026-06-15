use cersei::tools::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, ToolDisplayKind, ToolOutputProfile,
};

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

pub(super) fn file_change_profile_lead(profile: &FileChangeProfile) -> Option<String> {
    match profile.files.as_slice() {
        [] => None,
        [file] => Some(file_change_lead_summary(file)),
        files => {
            let additions: u64 = files.iter().map(|file| file.additions).sum();
            let deletions: u64 = files.iter().map(|file| file.deletions).sum();
            Some(format!(
                "{} files · {}",
                files.len(),
                change_stats_label(additions, deletions)
            ))
        }
    }
}

pub(super) fn file_change_body_summary(file: &FileChangeFile) -> String {
    let status = match file.status {
        FileChangeStatus::Created => "created",
        FileChangeStatus::Updated => "updated",
        FileChangeStatus::Deleted => "deleted",
    };
    format!(
        "{} · {} · {}{}",
        file.path,
        status,
        change_stats_label(file.additions, file.deletions),
        replacement_suffix(file)
    )
}

fn file_change_lead_summary(file: &FileChangeFile) -> String {
    let status = match file.status {
        FileChangeStatus::Created => Some("created"),
        FileChangeStatus::Updated => None,
        FileChangeStatus::Deleted => Some("deleted"),
    };
    let mut parts = vec![file.path.clone()];
    if let Some(status) = status {
        parts.push(status.to_string());
    }
    parts.push(change_stats_label(file.additions, file.deletions));
    if let Some(replacements) = file.replacements {
        parts.push(replacement_label(replacements));
    }
    parts.join(" · ")
}

fn change_stats_label(additions: u64, deletions: u64) -> String {
    format!("+{} -{}", format_count(additions), format_count(deletions))
}

fn replacement_suffix(file: &FileChangeFile) -> String {
    file.replacements
        .map(|replacements| format!(" · {}", replacement_label(replacements)))
        .unwrap_or_default()
}

fn replacement_label(replacements: u64) -> String {
    if replacements == 1 {
        "1 replacement".to_string()
    } else {
        format!("{} replacements", format_count(replacements))
    }
}

pub(super) fn tool_path(tool: &ToolCall) -> Option<&str> {
    tool.input
        .path
        .as_deref()
        .or_else(|| (!tool.input.summary.is_empty()).then_some(tool.input.summary.as_str()))
}
