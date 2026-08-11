use ratatui::text::Line;

use crate::state::{ToolCall, ToolStatus};
use crate::ui::subagents::{display_agent_name, presentation_metric_candidates, spinner_frame};

mod activity;
mod metadata;
mod output;
mod presentation;
mod render;
mod shell_activity;
mod visibility;

use activity::ToolActivity;
use metadata::{file_change_profile, tool_display_kind};
use output::display_text;
use presentation::{
    StandaloneLead, ToolDetailPolicy, ToolGrouping, ToolHeading, exploration_title,
    standalone_lead, tool_activities, tool_grouping, tool_transcript_view,
};
use render::{
    ActivitySummary, file_change_lead_lines, search_result_output_lines,
    shell_command_detail_lines, shell_command_header_lines, tool_activity_lines,
    tool_clipped_lines, tool_footer_line, tool_header_lines_for_status,
    tool_header_lines_with_prefix, tool_lead_lines, tool_output_lines, tool_truncation_line,
};
use shell_activity::is_shell_tool_name;
use visibility::model_visibility_notes;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum ToolOutputMode {
    Preview,
    Full,
}

const FILE_CHANGE_PROFILE_PREVIEW_MAX_LINES: usize = 80;

pub(super) fn tool_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let kind = tool_display_kind(tool);
    if kind == cersei_tools::ToolDisplayKind::UserRequest
        && tool.status == ToolStatus::Done
        && let Some(response) = &tool.ask_user_response
    {
        return render::answered_user_request_lines(tool, response, width);
    }
    let view = tool_transcript_view(tool, kind, output_mode);
    let header_status = if view.grouping == ToolGrouping::Explore {
        exploration_header_status(tool.status)
    } else {
        agent_visual_status(tool, kind)
    };

    let shell_command_in_header = standalone_shell_command(tool, kind, view.grouping);
    let mut lines = if let Some(command) = shell_command_in_header {
        shell_command_header_lines(header_status, command, width)
    } else if kind == cersei_tools::ToolDisplayKind::Agent
        && matches!(header_status, ToolStatus::Preparing | ToolStatus::Running)
        && let Some(run) = tool.presentation.subagent.as_ref()
    {
        let prefix = format!(
            "{} ",
            spinner_frame(std::time::Duration::from_millis(run.elapsed_ms))
        );
        tool_header_lines_with_prefix(header_status, &view.heading, width, &prefix)
    } else {
        tool_header_lines_for_status(header_status, &view.heading, width)
    };

    if kind == cersei_tools::ToolDisplayKind::Shell && view.grouping == ToolGrouping::Explore {
        append_activity_summaries(
            &mut lines,
            activity_summaries(&view.activities, tool.status),
            width,
        );
    } else {
        append_standalone_lead(&mut lines, tool, standalone_lead(tool, kind), width);
    }

    if output_mode == ToolOutputMode::Full && view.grouping == ToolGrouping::Explore {
        append_grouped_shell_command_detail(&mut lines, tool, kind, output_mode, width);
    }

    let body = append_tool_body(
        &mut lines,
        tool,
        kind,
        output_mode,
        view.detail_policy,
        width,
    );

    if body.truncated {
        lines.push(tool_truncation_line());
    } else if body.clipped {
        lines.extend(tool_clipped_lines(
            tool.restored_artifact_path.as_deref(),
            width,
        ));
    }

    if body.visibility_notes {
        append_full_visibility_notes(&mut lines, tool, kind, output_mode);
    }
    lines
}

pub(super) fn tool_is_groupable_exploration(tool: &ToolCall) -> bool {
    let kind = tool_display_kind(tool);
    if kind == cersei_tools::ToolDisplayKind::ImageView {
        return false;
    }
    let activities = tool_activities(tool, kind);
    tool_grouping(&activities) == ToolGrouping::Explore
}

pub(super) fn grouped_exploration_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let status = exploration_group_status(tools);
    let heading = ToolHeading::plain(exploration_title(status));
    let mut lines = tool_header_lines_for_status(status, &heading, width);

    append_activity_summaries(
        &mut lines,
        tools.iter().flat_map(|tool| {
            let kind = tool_display_kind(tool);
            let activities = tool_activities(tool, kind);
            activity_summaries(&activities, tool.status)
        }),
        width,
    );

    if output_mode == ToolOutputMode::Full {
        for tool in tools {
            append_tool_detail_lines(&mut lines, tool, width, output_mode);
        }
    }

    lines
}

pub(super) fn tool_is_groupable_subagent(tool: &ToolCall) -> bool {
    let waiting_for_result = tool.name
        == crate::subagents::definition::GET_SUBAGENT_RESULT_TOOL_NAME
        && matches!(
            tool.input.subagent,
            Some(crate::state::SubagentToolInput::Result { wait: true, .. })
        );
    let foreground_launch = tool.name == crate::subagents::definition::AGENT_TOOL_NAME
        && matches!(
            tool.input.subagent,
            Some(crate::state::SubagentToolInput::Launch {
                background: false,
                ..
            })
        );
    waiting_for_result || foreground_launch
}

pub(super) fn grouped_subagent_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let all_finished = tools
        .iter()
        .all(|tool| matches!(tool.status, ToolStatus::Done | ToolStatus::Error));
    let any_error = tools.iter().any(|tool| tool.status == ToolStatus::Error);
    let status = if !all_finished {
        ToolStatus::Running
    } else if any_error {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    let title = if all_finished {
        format!("Received {} agent results", tools.len())
    } else {
        format!("Waiting for {} agents", tools.len())
    };
    let mut lines = tool_header_lines_for_status(status, &ToolHeading::plain(title), width);

    for (index, tool) in tools.iter().enumerate() {
        let connector = if index + 1 == tools.len() {
            "└─"
        } else {
            "├─"
        };
        let row = tool.presentation.subagent.as_ref().map_or_else(
            || {
                format!(
                    "{connector} {} Agent",
                    fallback_subagent_status_icon(tool.status)
                )
            },
            |run| {
                let description = run
                    .description
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                let metrics = tool
                    .output_full()
                    .filter(|output| output.contains('\n'))
                    .map(|_| presentation_metric_candidates(run)[2].clone());
                let description = if description.is_empty() {
                    String::new()
                } else {
                    format!("  {description}")
                };
                let metrics = metrics.map_or_else(String::new, |metrics| format!(" · {metrics}"));
                format!(
                    "{connector} {} {}{description}{metrics}",
                    subagent_status_icon(run),
                    display_agent_name(&run.agent),
                )
            },
        );
        lines.extend(tool_lead_lines(&row, width));
    }

    if output_mode == ToolOutputMode::Full {
        for tool in tools {
            append_tool_detail_lines(&mut lines, tool, width, output_mode);
        }
    }
    lines
}

fn subagent_status_icon(run: &cersei_types::SubagentRunPresentation) -> char {
    match run.status {
        cersei_types::SubagentRunStatus::Queued => '◌',
        cersei_types::SubagentRunStatus::Running => {
            spinner_frame(std::time::Duration::from_millis(run.elapsed_ms))
        }
        cersei_types::SubagentRunStatus::Completed => '✓',
        cersei_types::SubagentRunStatus::Failed => '✗',
        cersei_types::SubagentRunStatus::Deadline => '◷',
        cersei_types::SubagentRunStatus::Stopped => '■',
    }
}

const fn fallback_subagent_status_icon(status: ToolStatus) -> char {
    match status {
        ToolStatus::Preparing | ToolStatus::Running => '⠹',
        ToolStatus::Done => '✓',
        ToolStatus::Error | ToolStatus::Interrupted => '✗',
    }
}

fn append_tool_detail_lines(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) {
    let kind = tool_display_kind(tool);
    let view = tool_transcript_view(tool, kind, output_mode);
    append_grouped_shell_command_detail(lines, tool, kind, output_mode, width);
    let body = append_tool_body(lines, tool, kind, output_mode, view.detail_policy, width);

    if body.truncated {
        lines.push(tool_truncation_line());
    } else if body.clipped {
        lines.extend(tool_clipped_lines(
            tool.restored_artifact_path.as_deref(),
            width,
        ));
    }

    if body.visibility_notes {
        append_full_visibility_notes(lines, tool, kind, output_mode);
    }
}

fn append_grouped_shell_command_detail(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) {
    if output_mode == ToolOutputMode::Full
        && kind == cersei_tools::ToolDisplayKind::Shell
        && let Some(command) = tool.input.command.as_deref()
    {
        lines.extend(shell_command_detail_lines(command, width));
    }
}

fn standalone_shell_command(
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    grouping: ToolGrouping,
) -> Option<&str> {
    if grouping == ToolGrouping::Standalone
        && kind == cersei_tools::ToolDisplayKind::Shell
        && is_shell_tool_name(&tool.name)
        && tool.input.shell_action.as_deref().unwrap_or("run") == "run"
    {
        return tool
            .input
            .command
            .as_deref()
            .filter(|command| !command.is_empty());
    }
    None
}

fn append_standalone_lead(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    lead: StandaloneLead,
    width: u16,
) {
    match lead {
        StandaloneLead::None => {}
        StandaloneLead::Text(lead) => lines.extend(tool_lead_lines(&lead, width)),
        StandaloneLead::FileChangeProfile => {
            if let Some(profile) = file_change_profile(tool)
                && let Some(lead_lines) = file_change_lead_lines(profile, width)
            {
                lines.extend(lead_lines);
            }
        }
    }
}

struct ToolBodyResult {
    truncated: bool,
    clipped: bool,
    visibility_notes: bool,
}

fn append_tool_body(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    policy: ToolDetailPolicy,
    width: u16,
) -> ToolBodyResult {
    match policy {
        ToolDetailPolicy::Hidden => ToolBodyResult {
            truncated: false,
            clipped: false,
            visibility_notes: false,
        },
        ToolDetailPolicy::DefaultOutput => {
            append_default_output(lines, tool, kind, output_mode, width)
        }
        ToolDetailPolicy::SearchResults => {
            if let Some(search_output) = search_result_output_lines(tool, kind, output_mode, width)
            {
                lines.extend(search_output.lines);
                ToolBodyResult {
                    truncated: search_output.preview_hidden,
                    clipped: false,
                    visibility_notes: true,
                }
            } else {
                ToolBodyResult {
                    truncated: false,
                    clipped: false,
                    visibility_notes: false,
                }
            }
        }
        ToolDetailPolicy::WebSearchSummary => {
            if let Some(web_preview) = web_search_preview_lines(tool, kind, output_mode, width) {
                lines.extend(web_preview);
                ToolBodyResult {
                    truncated: false,
                    clipped: false,
                    visibility_notes: false,
                }
            } else {
                ToolBodyResult {
                    truncated: false,
                    clipped: false,
                    visibility_notes: false,
                }
            }
        }
    }
}

fn append_default_output(
    lines: &mut Vec<Line<'static>>,
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> ToolBodyResult {
    let display = display_text(tool, kind, output_mode);
    let file_change_profile_body =
        kind == cersei_tools::ToolDisplayKind::FileChange && file_change_profile(tool).is_some();
    let mut profile_truncated = false;
    if !display.content.is_empty() || file_change_profile_body {
        let mut body_lines = tool_output_lines(tool, kind, &display.content, width);
        if output_mode == ToolOutputMode::Preview
            && file_change_profile_body
            && body_lines.len() > FILE_CHANGE_PROFILE_PREVIEW_MAX_LINES
        {
            body_lines.truncate(FILE_CHANGE_PROFILE_PREVIEW_MAX_LINES);
            profile_truncated = true;
        }
        lines.extend(body_lines);
    }
    ToolBodyResult {
        truncated: display.truncated || profile_truncated,
        clipped: display.clipped,
        visibility_notes: true,
    }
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

fn append_activity_summaries(
    lines: &mut Vec<Line<'static>>,
    summaries: impl IntoIterator<Item = ActivitySummary>,
    width: u16,
) {
    lines.extend(tool_activity_lines(summaries, width));
}

fn activity_summaries(activities: &[ToolActivity], status: ToolStatus) -> Vec<ActivitySummary> {
    activities
        .iter()
        .flat_map(ToolActivity::summaries)
        .map(move |text| ActivitySummary { text, status })
        .collect()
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

fn agent_visual_status(tool: &ToolCall, kind: cersei_tools::ToolDisplayKind) -> ToolStatus {
    if kind != cersei_tools::ToolDisplayKind::Agent
        || !matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running)
    {
        return tool.status;
    }
    match tool.presentation.subagent.as_ref().map(|run| run.status) {
        Some(cersei_types::SubagentRunStatus::Completed) => ToolStatus::Done,
        Some(
            cersei_types::SubagentRunStatus::Failed | cersei_types::SubagentRunStatus::Deadline,
        ) => ToolStatus::Error,
        Some(cersei_types::SubagentRunStatus::Stopped) => ToolStatus::Interrupted,
        Some(
            cersei_types::SubagentRunStatus::Queued | cersei_types::SubagentRunStatus::Running,
        )
        | None => tool.status,
    }
}

fn exploration_group_status(tools: &[&ToolCall]) -> ToolStatus {
    if tools
        .iter()
        .any(|tool| matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running))
    {
        ToolStatus::Running
    } else {
        ToolStatus::Done
    }
}

fn exploration_header_status(status: ToolStatus) -> ToolStatus {
    match status {
        ToolStatus::Preparing | ToolStatus::Running => ToolStatus::Running,
        ToolStatus::Done => ToolStatus::Done,
        ToolStatus::Error | ToolStatus::Interrupted => ToolStatus::Error,
    }
}

#[cfg(test)]
mod tests;
