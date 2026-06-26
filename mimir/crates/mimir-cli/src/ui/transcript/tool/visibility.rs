use cersei_agent::events::ToolResultCompaction;
use cersei_agent::events::ToolResultCompactionStage;
use cersei_tools::ToolDisplayKind;

use crate::state::{ToolCall, ToolStatus};

use super::metadata::{file_read_range, file_read_view};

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
        let Some(range) = file_read_range(file) else {
            continue;
        };
        let prefix = if view.is_multi_file() {
            format!("file view: {}", file.path)
        } else {
            "file view".to_string()
        };
        notes.push(format!("{prefix}: {range}"));
        if file.include_anchors {
            let note = if view.is_multi_file() {
                format!("anchored read: {}", file.path)
            } else {
                "anchored read".to_string()
            };
            notes.push(note);
        }
        let Some(end) = file.end_line else {
            continue;
        };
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
        "{}: {} -> {} before model",
        compaction_label(compaction),
        compact_bytes(compaction.original_bytes),
        compact_bytes(compaction.compacted_bytes)
    );
    if compaction.artifact_path.is_some() {
        return format!("{base}; raw artifact saved");
    }
    base
}

fn compaction_label(compaction: &ToolResultCompaction) -> &'static str {
    match compaction.stage {
        ToolResultCompactionStage::PreContextCap if compaction.profile_kind == "file_read" => {
            "file read capped"
        }
        ToolResultCompactionStage::PreContextCap => "tool result capped",
        ToolResultCompactionStage::Budget if compaction.strategy == "read-file-duplicate" => {
            "unchanged read collapsed"
        }
        ToolResultCompactionStage::Budget if compaction.profile_kind == "file_read" => {
            "request budget hid file content"
        }
        ToolResultCompactionStage::Budget => "request budget compacted result",
    }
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
