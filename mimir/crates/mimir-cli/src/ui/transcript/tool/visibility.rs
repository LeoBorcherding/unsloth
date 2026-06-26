use cersei_agent::events::ToolResultCompaction;
use cersei_agent::events::ToolResultCompactionStage;
use cersei_tools::ToolDisplayKind;

use crate::state::{ToolCall, ToolContextVisibility, ToolContextVisibilityState, ToolStatus};

use super::metadata::{file_read_range, file_read_view, format_count};

pub(super) fn model_visibility_notes(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<String> {
    let mut notes = Vec::new();
    if kind == ToolDisplayKind::FileRead && tool.status != ToolStatus::Error {
        notes.extend(file_read_visibility_notes(tool));
    }
    notes.extend(tool.model_compactions.iter().map(compaction_note));
    notes
}

fn file_read_visibility_notes(tool: &ToolCall) -> Vec<String> {
    if let Some(visibility) = &tool.context_visibility {
        return file_read_context_visibility_notes(tool, visibility);
    }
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

fn file_read_context_visibility_notes(
    tool: &ToolCall,
    visibility: &ToolContextVisibility,
) -> Vec<String> {
    if visibility.state == ToolContextVisibilityState::Hidden {
        return Vec::new();
    }
    let Some(view) = file_read_view(tool) else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    let multi_file = view.is_multi_file();
    for span in &visibility.source_spans {
        let Some(range) =
            context_span_range(tool, span.path.as_str(), span.start_line, span.end_line)
        else {
            continue;
        };
        let base = if visibility.state == ToolContextVisibilityState::Preview {
            "file preview"
        } else {
            "file view"
        };
        let prefix = if multi_file {
            format!("{base}: {}", span.path)
        } else {
            base.to_string()
        };
        notes.push(format!("{prefix}: {range}"));
        if span.anchors_available {
            let anchor_note = if visibility.state == ToolContextVisibilityState::Preview {
                "anchored preview"
            } else {
                "anchored read"
            };
            if multi_file {
                notes.push(format!("{anchor_note}: {}", span.path));
            } else {
                notes.push(anchor_note.to_string());
            }
        }
    }
    notes
}

fn context_span_range(
    tool: &ToolCall,
    path: &str,
    start_line: Option<u64>,
    end_line: Option<u64>,
) -> Option<String> {
    let total_lines = file_read_view(tool)?
        .files
        .iter()
        .find(|file| file.path == path)
        .map(|file| file.total_lines);
    match (start_line, end_line, total_lines) {
        (Some(start), Some(end), Some(total)) => Some(format!(
            "{} – {} of {}",
            format_count(start),
            format_count(end),
            format_count(total)
        )),
        (Some(line), None, Some(total)) | (None, Some(line), Some(total)) => {
            Some(format!("{} of {}", format_count(line), format_count(total)))
        }
        (Some(start), Some(end), None) => {
            Some(format!("{} – {}", format_count(start), format_count(end)))
        }
        (Some(line), None, None) | (None, Some(line), None) => Some(format_count(line)),
        (None, None, _) => None,
    }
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
    match compaction.strategy.as_str() {
        "source-preview-cap" => "source preview capped",
        "source-visible-budget" => "context frame hid file content",
        "tool-round-budget" => "context frame compacted result",
        "tool-round-repaired" => "tool result pair repaired",
        "condense-summary" => "condense summary compacted context",
        "structured-cap-profile" | "generic-char-cap" | "deterministic-fallback" => {
            "tool output capped"
        }
        _ => match compaction.stage {
            ToolResultCompactionStage::OutputCap => "tool output capped",
            ToolResultCompactionStage::ContextFrame => "context frame compacted result",
        },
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
