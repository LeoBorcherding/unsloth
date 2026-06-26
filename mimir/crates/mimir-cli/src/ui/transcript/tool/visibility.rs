use cersei_agent::events::ToolResultCompaction;
use cersei_tools::ToolDisplayKind;

use crate::state::{ToolCall, ToolStatus};

use super::metadata::{file_read_view, format_count};

pub(super) fn model_visibility_notes(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<String> {
    let mut notes = Vec::new();
    if kind == ToolDisplayKind::FileRead && tool.status != ToolStatus::Error {
        notes.extend(file_read_visibility_notes(tool));
    }
    notes.extend(tool.model_compactions.iter().map(compaction_note));
    notes
}

fn file_read_visibility_notes(tool: &ToolCall) -> Vec<String> {
    let Some(view) = file_read_view(tool) else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    for file in view.files {
        let (Some(start), Some(end)) = (file.start_line, file.end_line) else {
            continue;
        };
        let prefix = if view.is_multi_file() {
            format!("file view: {} lines", file.path)
        } else {
            "file view: lines".to_string()
        };
        notes.push(format!(
            "{prefix} {}-{} of {}",
            format_count(start),
            format_count(end),
            format_count(file.total_lines)
        ));
        if end < file.total_lines {
            let next_line = end.saturating_add(1);
            notes.push(format!(
                "more below: call read_file with paths=[\"{}\"], start_line={}",
                file.path, next_line
            ));
        }
    }
    notes
}

fn compaction_note(compaction: &ToolResultCompaction) -> String {
    let base = format!(
        "sent compacted: {} -> {} before model",
        compact_bytes(compaction.original_bytes),
        compact_bytes(compaction.compacted_bytes)
    );
    if compaction.artifact_path.is_some() {
        return format!("{base}; raw artifact saved");
    }
    base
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
