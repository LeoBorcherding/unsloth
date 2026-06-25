use ratatui::text::Line;

use crate::state::{ToolCall, ToolStatus};

mod metadata;
mod output;
mod presentation;
mod render;
mod visibility;

use metadata::{file_change_profile, tool_display_kind};
use output::display_text;
use presentation::tool_presentation;
use render::{
    file_change_lead_lines, search_result_output_lines, tool_clipped_line, tool_footer_line,
    tool_header_lines, tool_lead_lines, tool_output_lines, tool_truncation_line,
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

    append_tool_lead(&mut lines, tool, kind, presentation.lead.as_deref(), width);

    if append_special_output(&mut lines, tool, kind, output_mode, width) {
        return lines;
    }

    if output_mode == ToolOutputMode::Preview && preview_omits_body(tool, kind) {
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

    append_full_visibility_notes(&mut lines, tool, kind, output_mode);
    lines
}

fn append_tool_lead(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    lead: Option<&str>,
    width: u16,
) {
    if kind == cersei_tools::ToolDisplayKind::FileChange
        && let Some(profile) = file_change_profile(tool)
        && let Some(lead_lines) = file_change_lead_lines(profile, width)
    {
        lines.extend(lead_lines);
        return;
    }

    if let Some(lead) = lead {
        lines.extend(tool_lead_lines(lead, width));
    }
}

fn append_special_output(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> bool {
    if let Some(search_output) = search_result_output_lines(tool, kind, output_mode, width) {
        lines.extend(search_output.lines);
        if search_output.preview_hidden {
            lines.push(tool_truncation_line());
        }
        append_full_visibility_notes(lines, tool, kind, output_mode);
        return true;
    }

    if let Some(web_preview) = web_search_preview_lines(tool, kind, output_mode, width) {
        lines.extend(web_preview);
        return true;
    }

    false
}

fn append_full_visibility_notes(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
) {
    if output_mode == ToolOutputMode::Full {
        lines.extend(
            model_visibility_notes(tool, kind)
                .into_iter()
                .map(|note| tool_footer_line(&note)),
        );
    }
}

fn preview_omits_body(tool: &ToolCall, kind: cersei_tools::ToolDisplayKind) -> bool {
    kind == cersei_tools::ToolDisplayKind::FileOpen
        || kind == cersei_tools::ToolDisplayKind::Web
            && tool.name == cersei_tools::tool_names::WEB_FETCH
}

fn web_search_preview_lines(
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> Option<Vec<Line<'static>>> {
    if output_mode != ToolOutputMode::Preview
        || kind != cersei_tools::ToolDisplayKind::Web
        || tool.name == cersei_tools::tool_names::WEB_FETCH
        || tool.input.query.is_none()
        || tool.status != ToolStatus::Done
    {
        return None;
    }

    let output = tool.output_full()?;
    let count = web_search_result_count(output);
    if count == 0 {
        return output
            .contains("No results found")
            .then(|| tool_lead_lines("No results found", width));
    }

    let suffix = if count == 1 { "result" } else { "results" };
    Some(tool_lead_lines(&format!("Found {count} {suffix}"), width))
}

fn web_search_result_count(output: &str) -> usize {
    output
        .lines()
        .filter(|line| is_web_search_result_heading(line))
        .count()
}

fn is_web_search_result_heading(line: &str) -> bool {
    let line = line.trim_end();
    let Some((number, rest)) = line.split_once(". ") else {
        return false;
    };

    !number.is_empty()
        && number.chars().all(|character| character.is_ascii_digit())
        && rest.starts_with("**")
}

#[cfg(test)]
mod tests;
