use cersei_agent::events::ToolResultCompaction;
use cersei_tools::ToolDisplayKind;

use crate::state::{ToolCall, ToolStatus};

use super::metadata::{file_read_view, format_count};

pub(super) fn model_visibility_notes(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<String> {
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
            "file view: lines {}-{} of {}",
            format_count(start),
            format_count(end),
            format_count(total)
        ),
        None => format!(
            "file view: lines {}-{}",
            format_count(start),
            format_count(end)
        ),
    }];

    if view.requested_limit != Some(0)
        && let Some(total) = view.total_lines
        && end < total
    {
        let next_line = end.saturating_add(1);
        notes.push(format!(
            "more below: call open with line_number={} or scroll_down",
            format_count(next_line)
        ));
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
