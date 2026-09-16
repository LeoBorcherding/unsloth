use mimir_tools::status_update::StatusItemStatus;
use mimir_tools::{ToolDisplayKind, ToolOutputProfile};

use crate::state::{ToolCall, ToolStatus};

use super::ToolOutputMode;

// Keep previews compact. Full agent responses use the model-delivered bounds;
// other tool output retains a terminal rendering guardrail.
pub(super) const PREVIEW_MAX_CHARS: usize = 600;
const PREVIEW_MAX_LINES: usize = 40;
const SHELL_PREVIEW_HEAD_LINES: usize = 2;
const SHELL_PREVIEW_TAIL_LINES: usize = 2;
const SHELL_PREVIEW_MAX_LINE_CHARS: usize = 240;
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
    let raw = source_text(tool, kind, output_mode);
    match output_mode {
        ToolOutputMode::Preview if kind == ToolDisplayKind::Shell => shell_preview_text(&raw),
        ToolOutputMode::Preview => {
            let (max_chars, max_lines) = preview_bounds(kind);
            bounded_text(&raw, max_chars, max_lines, false)
        }
        ToolOutputMode::Full if kind == ToolDisplayKind::Agent => DisplayText {
            content: raw,
            truncated: false,
            clipped: false,
        },
        ToolOutputMode::Full => bounded_text(&raw, FULL_MAX_CHARS, FULL_MAX_LINES, true),
    }
}

fn preview_bounds(kind: ToolDisplayKind) -> (usize, usize) {
    if kind == ToolDisplayKind::FileRead {
        return (READ_PREVIEW_MAX_CHARS, READ_PREVIEW_MAX_LINES);
    }
    if kind == ToolDisplayKind::Answer {
        return (FULL_MAX_CHARS, FULL_MAX_LINES);
    }

    if kind == ToolDisplayKind::Agent {
        return (PREVIEW_MAX_CHARS, 3);
    }
    (PREVIEW_MAX_CHARS, PREVIEW_MAX_LINES)
}

fn source_text(tool: &ToolCall, kind: ToolDisplayKind, output_mode: ToolOutputMode) -> String {
    if kind == ToolDisplayKind::Agent
        && tool.status.is_finished()
        && let Some(projection) = &tool.output_projection
    {
        return projection.model_text.clone();
    }
    if kind == ToolDisplayKind::Status
        && output_mode == ToolOutputMode::Preview
        && let Some(text) = status_update_text(tool)
    {
        return text;
    }
    let output = tool.output().unwrap_or_default();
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

fn shell_preview_text(value: &str) -> DisplayText {
    let total = value.lines().count();
    if total <= SHELL_PREVIEW_HEAD_LINES + SHELL_PREVIEW_TAIL_LINES + 1 {
        let preview_lines = value.lines().map(shell_preview_line).collect::<Vec<_>>();
        return DisplayText {
            content: preview_lines
                .iter()
                .map(|(line, _)| line.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
            truncated: preview_lines.iter().any(|(_, truncated)| *truncated),
            clipped: false,
        };
    }

    let omitted = total.saturating_sub(SHELL_PREVIEW_HEAD_LINES + SHELL_PREVIEW_TAIL_LINES);
    let mut truncated = false;
    let mut selected = value
        .lines()
        .take(SHELL_PREVIEW_HEAD_LINES)
        .map(|line| {
            let (preview, line_truncated) = shell_preview_line(line);
            truncated |= line_truncated;
            preview
        })
        .collect::<Vec<_>>();
    selected.push(format!(
        "... +{omitted} lines (ctrl + t to view transcript)"
    ));
    selected.extend(
        value
            .lines()
            .rev()
            .take(SHELL_PREVIEW_TAIL_LINES)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|line| {
                let (preview, line_truncated) = shell_preview_line(line);
                truncated |= line_truncated;
                preview
            }),
    );

    DisplayText {
        content: selected.join("\n"),
        truncated,
        clipped: false,
    }
}

fn shell_preview_line(line: &str) -> (String, bool) {
    let mut preview = String::new();
    for (index, character) in line.chars().enumerate() {
        if index >= SHELL_PREVIEW_MAX_LINE_CHARS {
            preview.push('…');
            return (preview, true);
        }
        preview.push(character);
    }
    (preview, false)
}

fn status_update_text(tool: &ToolCall) -> Option<String> {
    if tool.status == ToolStatus::Error {
        return tool
            .output()
            .map(|output| output.trim().to_string())
            .filter(|output| !output.is_empty());
    }

    let items = tool.input.status_items.as_deref()?;
    if let Some(item) = items
        .iter()
        .find(|item| item.status == StatusItemStatus::InProgress)
    {
        return Some(format!("◐ {}", item.active_form));
    }
    if let Some(item) = items
        .iter()
        .find(|item| item.status == StatusItemStatus::Pending)
    {
        return Some(format!("○ {}", item.step));
    }
    if let Some(item) = items
        .iter()
        .find(|item| item.status == StatusItemStatus::Failed)
    {
        return Some(format!("! {}", item.step));
    }

    if let Some(item) = items
        .iter()
        .find(|item| item.status == StatusItemStatus::Cancelled)
    {
        return Some(format!("⊘ {}", item.step));
    }
    items.last().map(|item| format!("✓ {}", item.step))
}
