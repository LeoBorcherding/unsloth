use ratatui::text::Line;

use crate::state::{SubagentAnimationOwner, ToolCall, ToolStatus};
use crate::ui::subagents::{display_agent_name, presentation_work_metrics};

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
    shell_command_detail_lines, shell_command_header_lines, shell_command_title_lines,
    tool_activity_lines, tool_clipped_lines, tool_footer_line, tool_header_lines_for_status,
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

pub(super) const INLINE_SUBAGENT_SPINNER_PLACEHOLDER: char = '⠋';

const FETCH_PREVIEW_MAX_ROWS: usize = 3;

struct CategorizedActivitySummary {
    summary: ActivitySummary,
    fetch: bool,
}

pub(super) fn tool_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let kind = tool_display_kind(tool);

    if kind == cersei_tools::ToolDisplayKind::Agent
        && (tool.status != ToolStatus::Error || tool.subagent_control_folded)
        && matches!(
            tool.input.subagent.as_ref(),
            Some(
                crate::state::SubagentToolInput::Result { .. }
                    | crate::state::SubagentToolInput::Message { .. }
            ) | Some(crate::state::SubagentToolInput::Launch {
                handle: Some(_),
                ..
            })
        )
    {
        return Vec::new();
    }

    if kind == cersei_tools::ToolDisplayKind::Plan && tool.status == ToolStatus::Done {
        return Vec::new();
    }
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
    let terminal_command_in_header = retained_terminal_command(tool, kind, view.grouping);
    let mut lines = if let Some(command) = shell_command_in_header {
        shell_command_header_lines(header_status, command, width, output_mode)
    } else if let Some(command) = terminal_command_in_header {
        shell_command_title_lines(
            header_status,
            &view.heading.title,
            command,
            width,
            " · ",
            output_mode,
        )
    } else if inline_subagent_animation_active(tool, kind, header_status) {
        let prefix = format!("{INLINE_SUBAGENT_SPINNER_PLACEHOLDER} ");
        tool_header_lines_with_prefix(header_status, &view.heading, width, &prefix)
    } else {
        tool_header_lines_for_status(header_status, &view.heading, width)
    };

    if kind == cersei_tools::ToolDisplayKind::Shell && view.grouping == ToolGrouping::Explore {
        append_activity_summaries(
            &mut lines,
            activity_summaries(&view.activities, tool.status),
            width,
            output_mode,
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
        output_mode,
    );

    if output_mode == ToolOutputMode::Full {
        for tool in tools {
            append_tool_detail_lines(&mut lines, tool, width, output_mode);
        }
    }

    lines
}

pub(super) fn tool_is_groupable_subagent(tool: &ToolCall) -> bool {
    tool.name == crate::subagents::definition::AGENT_TOOL_NAME
        && tool.presentation.subagent.is_some()
        && matches!(
            tool.input.subagent,
            Some(crate::state::SubagentToolInput::Launch { .. })
        )
}

fn subagent_is_active(tool: &ToolCall) -> bool {
    tool.presentation.subagent.as_ref().is_some_and(|run| {
        matches!(
            run.status,
            cersei_types::SubagentRunStatus::Queued | cersei_types::SubagentRunStatus::Running
        )
    })
}

fn widget_owns_active_subagent(tool: &ToolCall) -> bool {
    tool.subagent_animation_owner() == SubagentAnimationOwner::Widget && subagent_is_active(tool)
}

pub(super) fn grouped_subagent_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let active = tools.iter().any(|tool| subagent_is_active(tool));
    let failed = tools.iter().any(|tool| {
        tool.presentation.subagent.as_ref().is_some_and(|run| {
            matches!(
                run.status,
                cersei_types::SubagentRunStatus::Failed | cersei_types::SubagentRunStatus::Deadline
            )
        })
    });
    let status = if active {
        ToolStatus::Running
    } else if failed {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    let title = if tools.len() == 1 { "Agent" } else { "Agents" };
    let mut lines = tool_header_lines_for_status(status, &ToolHeading::plain(title), width);
    let (widget_owned, detailed): (Vec<_>, Vec<_>) = tools
        .iter()
        .copied()
        .partition(|tool| widget_owns_active_subagent(tool));
    let widget_owned = widget_owned.len();
    let row_count = detailed.len() + usize::from(widget_owned > 0);
    let mut row_index = 0usize;
    if widget_owned > 0 {
        row_index += 1;
        let connector = if row_index == row_count {
            "└─"
        } else {
            "├─"
        };
        let noun = if widget_owned == 1 { "agent" } else { "agents" };
        lines.extend(tool_lead_lines(
            &format!("{connector} ∗ {widget_owned} background {noun} active below"),
            width,
        ));
    }

    for tool in detailed {
        row_index += 1;
        let connector = if row_index == row_count {
            "└─"
        } else {
            "├─"
        };
        let run = tool
            .presentation
            .subagent
            .as_ref()
            .expect("grouped subagent has a run presentation");
        let description = run
            .description
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let continued = if run.continued { " · continued" } else { "" };
        let background = if run.background && !run.status.is_terminal() {
            " · background"
        } else {
            ""
        };
        let metrics = if run.status.is_terminal() {
            format!(" · {}", presentation_work_metrics(run))
        } else {
            String::new()
        };
        let row = format!(
            "{connector} {} {} · {description}{continued}{background} · {}{metrics}",
            subagent_status_icon(tool, run),
            display_agent_name(&run.agent),
            run.status.as_str(),
        );
        lines.extend(tool_lead_lines(&row, width));
        if !run.status.is_terminal()
            && let Some(output) = tool.output()
            && let Some(activity) = output.lines().last()
            && !activity.trim().is_empty()
        {
            lines.extend(tool_lead_lines(&format!("   └ {}", activity.trim()), width));
        }
        if let Some(notice) = tool.subagent_task_notice.as_ref() {
            let notice = match notice {
                crate::state::SubagentTaskNotice::Steered => "steered".to_string(),
                crate::state::SubagentTaskNotice::Error(error) => format!(
                    "control failed · {}",
                    error.lines().next().unwrap_or_default()
                ),
            };
            lines.extend(tool_lead_lines(&format!("   └ {notice}"), width));
        }
    }

    if output_mode == ToolOutputMode::Full {
        for tool in tools {
            append_tool_detail_lines(&mut lines, tool, width, output_mode);
        }
    }
    lines
}

fn subagent_status_icon(tool: &ToolCall, run: &cersei_types::SubagentRunPresentation) -> char {
    match run.status {
        cersei_types::SubagentRunStatus::Queued => '◌',
        cersei_types::SubagentRunStatus::Running if inline_subagent_owns_animation(tool) => {
            INLINE_SUBAGENT_SPINNER_PLACEHOLDER
        }
        cersei_types::SubagentRunStatus::Running => '∗',
        cersei_types::SubagentRunStatus::Completed => '✓',
        cersei_types::SubagentRunStatus::Failed => '✗',
        cersei_types::SubagentRunStatus::Deadline => '◷',
        cersei_types::SubagentRunStatus::Stopped => '■',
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
        lines.extend(shell_command_detail_lines(command, width, output_mode));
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

fn retained_terminal_command(
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    grouping: ToolGrouping,
) -> Option<&str> {
    if grouping != ToolGrouping::Standalone
        || kind != cersei_tools::ToolDisplayKind::Shell
        || !is_shell_tool_name(&tool.name)
        || !matches!(
            tool.input.shell_action.as_deref(),
            Some("inspect" | "terminate")
        )
    {
        return None;
    }
    tool.input
        .command
        .as_deref()
        .filter(|command| !command.trim().is_empty())
        .or_else(|| {
            tool.shell_execution
                .as_ref()
                .map(|shell| shell.command.as_str())
                .filter(|command| !command.trim().is_empty())
        })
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
    summaries: impl IntoIterator<Item = CategorizedActivitySummary>,
    width: u16,
    output_mode: ToolOutputMode,
) {
    let summaries = summaries.into_iter().collect::<Vec<_>>();
    let visible = if output_mode == ToolOutputMode::Full {
        summaries.into_iter().map(|entry| entry.summary).collect()
    } else {
        preview_activity_summaries(summaries)
    };
    lines.extend(tool_activity_lines(visible, width));
}

fn activity_summaries(
    activities: &[ToolActivity],
    status: ToolStatus,
) -> Vec<CategorizedActivitySummary> {
    activities
        .iter()
        .flat_map(|activity| {
            let fetch = matches!(activity, ToolActivity::WebFetch { .. });
            activity
                .summaries()
                .into_iter()
                .map(move |text| CategorizedActivitySummary {
                    summary: ActivitySummary { text, status },
                    fetch,
                })
        })
        .collect()
}

fn preview_activity_summaries(summaries: Vec<CategorizedActivitySummary>) -> Vec<ActivitySummary> {
    let mut visible = Vec::with_capacity(summaries.len());
    let mut visible_done_fetches = 0usize;
    let mut hidden_done_fetches = 0usize;
    let mut overflow_index = None;

    for entry in summaries {
        let collapsible_fetch = entry.fetch && entry.summary.status == ToolStatus::Done;
        if collapsible_fetch && visible_done_fetches >= FETCH_PREVIEW_MAX_ROWS {
            overflow_index.get_or_insert(visible.len());
            hidden_done_fetches += 1;
            continue;
        }
        if collapsible_fetch {
            visible_done_fetches += 1;
        }
        visible.push(entry.summary);
    }

    if let Some(index) = overflow_index {
        visible.insert(
            index,
            ActivitySummary {
                text: format!(
                    "+ {hidden_done_fetches} more {}",
                    if hidden_done_fetches == 1 {
                        "fetch"
                    } else {
                        "fetches"
                    }
                ),
                status: ToolStatus::Done,
            },
        );
    }
    visible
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

    let output = tool.output()?;
    let count = web_search_result_count(&output);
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

fn inline_subagent_owns_animation(tool: &ToolCall) -> bool {
    tool.subagent_animation_owner() == SubagentAnimationOwner::Inline
}

fn inline_subagent_animation_active(
    tool: &ToolCall,
    kind: cersei_tools::ToolDisplayKind,
    status: ToolStatus,
) -> bool {
    kind == cersei_tools::ToolDisplayKind::Agent
        && matches!(status, ToolStatus::Preparing | ToolStatus::Running)
        && tool.presentation.subagent.as_ref().is_some_and(|run| {
            run.status == cersei_types::SubagentRunStatus::Running
                && inline_subagent_owns_animation(tool)
        })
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
mod activity_preview_tests {
    use super::*;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ActivityCountKind {
        Read,
        SearchOrList,
        Fetch,
    }

    fn entry(
        text: &str,
        status: ToolStatus,
        kind: ActivityCountKind,
    ) -> CategorizedActivitySummary {
        CategorizedActivitySummary {
            summary: ActivitySummary {
                text: text.to_string(),
                status,
            },
            fetch: kind == ActivityCountKind::Fetch,
        }
    }

    #[test]
    fn preview_preserves_reads_and_searches_while_compacting_done_fetches() {
        let preview = preview_activity_summaries(vec![
            entry("Read a", ToolStatus::Done, ActivityCountKind::Read),
            entry("Fetch one", ToolStatus::Done, ActivityCountKind::Fetch),
            entry(
                "Search b",
                ToolStatus::Done,
                ActivityCountKind::SearchOrList,
            ),
            entry("Fetch two", ToolStatus::Done, ActivityCountKind::Fetch),
            entry("Read d", ToolStatus::Done, ActivityCountKind::Read),
            entry("Fetch three", ToolStatus::Done, ActivityCountKind::Fetch),
            entry("List e", ToolStatus::Done, ActivityCountKind::SearchOrList),
            entry("Fetch four", ToolStatus::Done, ActivityCountKind::Fetch),
            entry(
                "Read after overflow",
                ToolStatus::Done,
                ActivityCountKind::Read,
            ),
            entry("Fetch five", ToolStatus::Done, ActivityCountKind::Fetch),
        ]);
        let text = preview
            .into_iter()
            .map(|summary| summary.text)
            .collect::<Vec<_>>();
        assert_eq!(
            text,
            [
                "Read a",
                "Fetch one",
                "Search b",
                "Fetch two",
                "Read d",
                "Fetch three",
                "List e",
                "+ 2 more fetches",
                "Read after overflow",
            ]
        );
    }

    #[test]
    fn full_activity_output_keeps_every_fetch() {
        let entries = || {
            (1..=5)
                .map(|index| {
                    entry(
                        &format!("Fetch {index}"),
                        ToolStatus::Done,
                        ActivityCountKind::Fetch,
                    )
                })
                .collect::<Vec<_>>()
        };

        let mut preview_lines = Vec::new();
        append_activity_summaries(&mut preview_lines, entries(), 24, ToolOutputMode::Preview);
        assert_eq!(preview_lines.len(), 4);
        let overflow = preview_lines
            .last()
            .expect("overflow row")
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        assert!(overflow.contains("+ 2 more fetches"), "{overflow}");

        let mut full_lines = Vec::new();
        append_activity_summaries(&mut full_lines, entries(), 80, ToolOutputMode::Full);
        assert_eq!(full_lines.len(), 5);
        assert!(
            full_lines
                .iter()
                .all(|line| !line.spans.iter().any(|span| span.content.contains("more")))
        );
    }

    #[test]
    fn preview_never_hides_active_or_failed_fetches() {
        let preview = preview_activity_summaries(vec![
            entry("Fetch one", ToolStatus::Done, ActivityCountKind::Fetch),
            entry("Fetch two", ToolStatus::Done, ActivityCountKind::Fetch),
            entry("Fetch three", ToolStatus::Done, ActivityCountKind::Fetch),
            entry("Fetch four", ToolStatus::Done, ActivityCountKind::Fetch),
            entry("Read active", ToolStatus::Running, ActivityCountKind::Read),
            entry(
                "Fetch active",
                ToolStatus::Running,
                ActivityCountKind::Fetch,
            ),
            entry("Fetch failed", ToolStatus::Error, ActivityCountKind::Fetch),
        ]);
        let text = preview
            .into_iter()
            .map(|summary| summary.text)
            .collect::<Vec<_>>();
        assert!(text.iter().any(|row| row == "Read active"));
        assert!(text.iter().any(|row| row == "Fetch active"));
        assert!(text.iter().any(|row| row == "Fetch failed"));
        assert_eq!(text.get(3).map(String::as_str), Some("+ 1 more fetch"));
    }
}

#[cfg(test)]
mod tests;
