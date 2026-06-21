use ratatui::text::Line;

use crate::state::ToolCall;

mod metadata;
mod output;
mod presentation;
mod render;
mod visibility;

use metadata::tool_display_kind;
use output::display_text;
use presentation::tool_presentation;
use render::{
    file_change_lead_lines, file_change_profile_lines, search_result_output_lines,
    tool_clipped_line, tool_footer_line, tool_header_lines, tool_lead_lines, tool_output_lines,
    tool_truncation_line,
};
use visibility::model_visibility_notes;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum ToolOutputMode {
    Preview,
    Full,
}

pub(super) fn tool_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let kind = tool_display_kind(tool);
    let presentation = tool_presentation(tool, kind);
    let mut lines = tool_header_lines(tool, &presentation.heading, width);

    if let Some(profile) = tool_file_change_profile(tool, kind) {
        if let Some(lead_lines) = file_change_lead_lines(profile, width) {
            lines.extend(lead_lines);
        }
    } else if let Some(lead) = presentation.lead {
        lines.extend(tool_lead_lines(&lead, width));
    }

    if let Some(search_output) = search_result_output_lines(tool, kind, output_mode, width) {
        lines.extend(search_output.lines);
        if search_output.preview_hidden {
            lines.push(tool_truncation_line());
        }
        if output_mode == ToolOutputMode::Full {
            lines.extend(
                model_visibility_notes(tool, kind)
                    .into_iter()
                    .map(|note| tool_footer_line(&note)),
            );
        }
        return lines;
    }

    if output_mode == ToolOutputMode::Preview && kind == cersei::tools::ToolDisplayKind::FileOpen {
        return lines;
    }

    let display = display_text(tool, kind, output_mode);
    if !display.content.is_empty() {
        lines.extend(tool_output_lines(tool, kind, &display.content, width));
    }

    if display.truncated {
        lines.push(tool_truncation_line());
    } else if display.clipped {
        lines.push(tool_clipped_line());
    }
    if output_mode == ToolOutputMode::Full {
        lines.extend(
            model_visibility_notes(tool, kind)
                .into_iter()
                .map(|note| tool_footer_line(&note)),
        );
    }
    lines
}

pub(super) fn file_change_preview_lines(
    profile: &cersei::tools::FileChangeProfile,
    width: u16,
) -> Vec<Line<'static>> {
    file_change_profile_lines(profile, width)
}

fn tool_file_change_profile(
    tool: &ToolCall,
    kind: cersei::tools::ToolDisplayKind,
) -> Option<&cersei::tools::FileChangeProfile> {
    if kind != cersei::tools::ToolDisplayKind::FileChange {
        return None;
    }
    let cersei::tools::ToolOutputProfile::FileChange(profile) = tool.output_profile.as_ref()?
    else {
        return None;
    };
    Some(profile)
}

#[cfg(test)]
mod tests;
