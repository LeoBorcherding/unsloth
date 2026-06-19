use cersei::tools::status_update::StatusItemStatus;
use cersei::tools::{ToolDisplayKind, ToolOutputProfile, ToolPreviewPolicy};

use crate::state::{ToolCall, ToolStatus};

use super::ToolOutputMode;

// The normal transcript must stay compact; full transcript mode can be large,
// but still needs a hard cap so pathological tool output does not stall draws.
pub(super) const PREVIEW_MAX_CHARS: usize = 600;
const PREVIEW_MAX_LINES: usize = 40;
// Shell listings can be dense; keep normal chat previews short and rely on Ctrl+T for full output.
const SHELL_PREVIEW_MAX_LINES: usize = 16;
const READ_PREVIEW_MAX_CHARS: usize = 2_000;
const READ_PREVIEW_MAX_LINES: usize = 12;
pub(super) const FULL_MAX_CHARS: usize = 200_000;
const FULL_MAX_LINES: usize = 2_000;

pub(super) struct DisplayText {
    pub(super) content: String,
    pub(super) truncated: bool,
    pub(super) clipped: bool,
}

pub(super) fn display_text(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> DisplayText {
    let raw = source_text(tool, kind);
    match output_mode {
        ToolOutputMode::Preview => {
            if tool.presentation.preview == ToolPreviewPolicy::Compact
                && tool.status != ToolStatus::Error
            {
                return DisplayText {
                    content: String::new(),
                    truncated: false,
                    clipped: false,
                };
            }
            let (max_chars, max_lines) = preview_bounds(kind);
            bounded_text(&raw, max_chars, max_lines, false)
        }
        ToolOutputMode::Full => bounded_text(&raw, FULL_MAX_CHARS, FULL_MAX_LINES, true),
    }
}

fn preview_bounds(kind: ToolDisplayKind) -> (usize, usize) {
    if kind == ToolDisplayKind::FileOpen {
        return (READ_PREVIEW_MAX_CHARS, READ_PREVIEW_MAX_LINES);
    }
    let max_lines = if kind == ToolDisplayKind::Shell {
        SHELL_PREVIEW_MAX_LINES
    } else {
        PREVIEW_MAX_LINES
    };
    (PREVIEW_MAX_CHARS, max_lines)
}

fn source_text(tool: &ToolCall, kind: ToolDisplayKind) -> String {
    if kind == ToolDisplayKind::Status
        && let Some(text) = status_update_text(tool)
    {
        return text;
    }
    if kind == ToolDisplayKind::Plan && tool.status != ToolStatus::Error {
        return String::new();
    }
    if kind == ToolDisplayKind::UserRequest {
        return String::new();
    }

    let output = tool.output_full().unwrap_or_default();
    if kind == ToolDisplayKind::FileChange
        && matches!(
            tool.output_profile.as_ref(),
            Some(ToolOutputProfile::FileChange(_))
        )
    {
        return output.to_string();
    }
    if kind == ToolDisplayKind::FileChange
        && let Some(patch) = tool.input.patch.as_deref()
    {
        if output.trim().is_empty() {
            return patch.to_string();
        }
        return format!("{patch}\n\n{output}");
    }
    output.to_string()
}

fn bounded_text(value: &str, max_chars: usize, max_lines: usize, clipped: bool) -> DisplayText {
    let mut content = String::new();
    let mut chars = 0usize;
    let mut lines = 0usize;
    let mut truncated = false;

    for line in value.lines() {
        if lines >= max_lines {
            truncated = true;
            break;
        }
        if lines > 0 {
            content.push('\n');
        }
        for ch in line.chars() {
            if chars >= max_chars {
                truncated = true;
                break;
            }
            content.push(ch);
            chars = chars.saturating_add(1);
        }
        lines = lines.saturating_add(1);
        if truncated {
            break;
        }
    }

    DisplayText {
        content,
        truncated: truncated && !clipped,
        clipped: truncated && clipped,
    }
}

fn status_update_text(tool: &ToolCall) -> Option<String> {
    if tool.status == ToolStatus::Error {
        return tool
            .output_full()
            .map(str::trim)
            .filter(|output| !output.is_empty())
            .map(ToOwned::to_owned);
    }

    let items = tool.input.status_items.as_deref()?;
    if items
        .iter()
        .any(|item| item.status == StatusItemStatus::InProgress)
    {
        return Some("◐ in progress".to_string());
    }
    if items
        .iter()
        .any(|item| item.status == StatusItemStatus::Pending)
    {
        return Some("○ pending".to_string());
    }
    if items
        .iter()
        .all(|item| item.status == StatusItemStatus::Cancelled)
    {
        return Some("⊘ cancelled".to_string());
    }
    (!items.is_empty()).then(|| "✓ completed".to_string())
}
