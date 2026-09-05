use mimir_types::{SubagentRunPresentation, SubagentRunStatus};
use ratatui::{
    buffer::CellWidth,
    style::Style,
    text::{Line, Span},
};
use std::fmt::Write as _;

use crate::{
    state::{SubagentAnimationOwner, SubagentTaskNotice, ToolCall},
    ui::{
        subagents::{compact_count, display_agent_name, presentation_work_metrics, single_line},
        text::{
            width::truncate_to_width,
            wrap::{self, WrapOptions},
        },
        theme,
    },
};

use super::super::{INLINE_SUBAGENT_SPINNER_PLACEHOLDER, ToolOutputMode, output::display_text};

#[derive(Clone, Copy)]
struct AgentRun<'a> {
    tool: &'a ToolCall,
    run: &'a SubagentRunPresentation,
}

pub(in crate::ui::transcript) fn grouped_subagent_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let runs = tools
        .iter()
        .filter_map(|tool| {
            tool.presentation
                .subagent
                .as_ref()
                .map(|run| AgentRun { tool, run })
        })
        .collect::<Vec<_>>();
    if runs.is_empty() {
        return Vec::new();
    }

    let (widget_owned, inline): (Vec<_>, Vec<_>) = runs
        .into_iter()
        .partition(|entry| widget_owns_active_run(*entry));
    if widget_owned.is_empty() {
        return render_inline_group(&inline, width, output_mode);
    }
    if inline.is_empty() {
        return render_widget_group(&widget_owned, width, output_mode);
    }

    let mut lines = render_inline_group(&inline, width, output_mode);
    lines.extend(render_widget_group(&widget_owned, width, output_mode));
    lines
}

fn render_inline_group(
    runs: &[AgentRun<'_>],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let has_foreground = runs
        .iter()
        .any(|entry| !entry.run.background && !entry.run.status.is_terminal());
    let has_background = runs
        .iter()
        .any(|entry| entry.run.background && !entry.run.status.is_terminal());
    if has_foreground && has_background {
        let (background, foreground): (Vec<_>, Vec<_>) = runs
            .iter()
            .copied()
            .partition(|entry| entry.run.background && !entry.run.status.is_terminal());
        let mut lines = render_inline_group(&foreground, width, output_mode);
        lines.extend(render_inline_group(&background, width, output_mode));
        return lines;
    }

    if runs.len() == 1 {
        render_single(runs[0], width, output_mode)
    } else {
        let header = parallel_header(runs);
        render_parallel(runs, &header, width, output_mode)
    }
}

fn render_widget_group(
    runs: &[AgentRun<'_>],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let noun = if runs.len() == 1 { "agent" } else { "agents" };
    let title = format!("{} {noun} running in background", runs.len());
    let mut lines = vec![root_line('↓', &title, width, theme::muted_style())];
    if output_mode == ToolOutputMode::Full {
        lines.extend(parallel_member_lines(runs, width, output_mode));
    } else {
        let failures = runs
            .iter()
            .filter_map(|entry| {
                control_failure(*entry).map(|failure| {
                    if runs.len() == 1 {
                        failure
                    } else {
                        format!("{} · {failure}", description(entry.run))
                    }
                })
            })
            .map(DetailSection::Text)
            .collect::<Vec<_>>();
        append_sections(&mut lines, &failures, "  ", "    ", width);
    }
    lines
}

fn render_single(
    entry: AgentRun<'_>,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let (marker, title, style) = single_header(entry);
    let mut lines = vec![root_line(marker, &title, width, style)];
    let sections = single_sections(entry, output_mode);
    append_sections(&mut lines, &sections, "  ", "    ", width);
    lines
}

fn single_header(entry: AgentRun<'_>) -> (char, String, Style) {
    let run = entry.run;
    let agent = display_agent_name(&run.agent);
    let description = description(run);
    let continued = if run.continued { " · continued" } else { "" };
    let title = match run.status {
        SubagentRunStatus::Queued if run.background => {
            format!("{agent} queued in background · {description}{continued}")
        }
        SubagentRunStatus::Running if run.background => {
            format!("{agent} running in background · {description}{continued}")
        }
        SubagentRunStatus::Queued | SubagentRunStatus::Running => {
            format!("Waiting for {agent} · {description}{continued}")
        }
        status => format!(
            "{agent} {} · {description}{continued}",
            lifecycle_word(status)
        ),
    };
    (status_marker(entry), title, status_style(run.status))
}

fn single_sections(entry: AgentRun<'_>, output_mode: ToolOutputMode) -> Vec<DetailSection> {
    let run = entry.run;
    match run.status {
        SubagentRunStatus::Queued => {
            let state = if output_mode == ToolOutputMode::Full
                && let Some(identity) = agent_model_identity(run)
            {
                format!("{identity} · queued")
            } else {
                "queued".to_string()
            };
            let state = if matches!(
                entry.tool.subagent_task_notice,
                Some(SubagentTaskNotice::Steered)
            ) {
                format!("{state} · guidance queued before start")
            } else {
                state
            };
            let mut sections = vec![DetailSection::Text(state)];
            let telemetry = telemetry_variants(run);
            if output_mode == ToolOutputMode::Full && !telemetry.is_empty() {
                sections.push(DetailSection::Candidates(telemetry));
            }
            sections
        }
        SubagentRunStatus::Running => {
            let activity = control_failure(entry).unwrap_or_else(|| activity(entry.tool));
            let activity = if output_mode == ToolOutputMode::Full
                && let Some(identity) = agent_model_identity(run)
            {
                format!("{identity} · {activity}")
            } else {
                activity
            };
            let mut sections = vec![
                DetailSection::Text(activity),
                DetailSection::Candidates(metric_variants(run).to_vec()),
            ];
            let telemetry = telemetry_variants(run);
            if output_mode == ToolOutputMode::Full && !telemetry.is_empty() {
                sections.push(DetailSection::Candidates(telemetry));
            }
            sections
        }
        SubagentRunStatus::Completed
        | SubagentRunStatus::Failed
        | SubagentRunStatus::Deadline
        | SubagentRunStatus::Stopped
        | SubagentRunStatus::Interrupted => terminal_single_sections(entry, output_mode),
    }
}

fn terminal_single_sections(
    entry: AgentRun<'_>,
    output_mode: ToolOutputMode,
) -> Vec<DetailSection> {
    let run = entry.run;
    if run.background {
        return Vec::new();
    }
    let mut sections = Vec::new();
    match output_mode {
        ToolOutputMode::Preview => {
            if let Some(preview) = result_preview(entry.tool) {
                sections.push(DetailSection::Text(preview));
            }
            if has_work_metrics(run) {
                sections.push(DetailSection::Candidates(metric_variants(run).to_vec()));
            }
        }
        ToolOutputMode::Full => {
            if let Some(identity) = agent_model_identity(run) {
                sections.push(DetailSection::Text(identity));
            }
            if has_work_metrics(run) {
                sections.push(DetailSection::Candidates(metric_variants(run).to_vec()));
            }
            let telemetry = telemetry_variants(run);
            if !telemetry.is_empty() {
                sections.push(DetailSection::Candidates(telemetry));
            }
            if let Some(output) = retained_output(entry.tool) {
                sections.push(DetailSection::Output(output));
            }
        }
    }
    sections
}

fn render_parallel(
    runs: &[AgentRun<'_>],
    header: &ParallelHeader,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut lines = vec![root_line(header.marker, &header.title, width, header.style)];
    lines.extend(parallel_member_lines(runs, width, output_mode));
    lines
}

fn parallel_member_lines(
    runs: &[AgentRun<'_>],
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (index, entry) in runs.iter().copied().enumerate() {
        let last = index + 1 == runs.len();
        let branch = if last { '└' } else { '├' };
        let prefix = format!("  {branch} ");
        let candidates = parallel_member_candidates(entry, output_mode);
        lines.push(candidate_line(
            &prefix,
            &candidates,
            width,
            status_style(entry.run.status),
        ));

        if output_mode == ToolOutputMode::Full {
            let sections = parallel_expanded_sections(entry);
            let ancestor = if last { "     " } else { "  │  " };
            let continuation = if last { "       " } else { "  │    " };
            append_sections(&mut lines, &sections, ancestor, continuation, width);
        }
    }
    lines
}

fn parallel_member_candidates(entry: AgentRun<'_>, output_mode: ToolOutputMode) -> Vec<String> {
    let run = entry.run;
    let marker = terminal_marker(run.status)
        .map(|marker| format!("{marker} "))
        .unwrap_or_default();
    let description = description(run);
    let continued = if run.continued { " · continued" } else { "" };
    let identity = format!("{marker}{description}{continued}");
    let state = match run.status {
        SubagentRunStatus::Queued => Some("queued"),
        status if status.is_terminal() => Some(lifecycle_word(status)),
        _ => None,
    };
    let base = state.map_or_else(|| identity.clone(), |state| format!("{identity} · {state}"));
    let base = if output_mode == ToolOutputMode::Preview {
        control_failure(entry)
            .map(|failure| format!("{base} · {failure}"))
            .unwrap_or(base)
    } else {
        base
    };

    if run.status == SubagentRunStatus::Queued || !has_work_metrics(run) {
        return vec![base];
    }

    let metrics = metric_variants(run);
    let mut candidates = Vec::new();
    if output_mode == ToolOutputMode::Preview
        && !run.background
        && run.status.is_terminal()
        && let Some(preview) = result_preview(entry.tool)
    {
        candidates.push(format!("{base} · {} — {preview}", metrics[0]));
    }
    candidates.extend(
        metrics
            .into_iter()
            .map(|metrics| format!("{base} · {metrics}")),
    );
    candidates.push(base);
    candidates
}

fn parallel_expanded_sections(entry: AgentRun<'_>) -> Vec<DetailSection> {
    let run = entry.run;
    let identity = agent_identity(run);
    match run.status {
        SubagentRunStatus::Queued => {
            let guidance = if matches!(
                entry.tool.subagent_task_notice,
                Some(SubagentTaskNotice::Steered)
            ) {
                " · guidance queued before start"
            } else {
                ""
            };
            let prefix = format!("{identity} · queued{guidance}");
            let telemetry = telemetry_variants(run);
            if telemetry.is_empty() {
                vec![DetailSection::Text(prefix)]
            } else {
                vec![DetailSection::Candidates(
                    telemetry
                        .into_iter()
                        .map(|telemetry| format!("{prefix} · {telemetry}"))
                        .chain(std::iter::once(prefix.clone()))
                        .collect(),
                )]
            }
        }
        SubagentRunStatus::Running => {
            let activity = control_failure(entry).unwrap_or_else(|| activity(entry.tool));
            let steered = if matches!(
                entry.tool.subagent_task_notice,
                Some(SubagentTaskNotice::Steered)
            ) {
                " · steered"
            } else {
                ""
            };
            let mut sections = vec![DetailSection::Text(format!(
                "{identity} · {activity}{steered}"
            ))];
            let telemetry = telemetry_variants(run);
            if !telemetry.is_empty() {
                sections.push(DetailSection::Candidates(telemetry));
            }
            sections
        }
        SubagentRunStatus::Completed
        | SubagentRunStatus::Failed
        | SubagentRunStatus::Deadline
        | SubagentRunStatus::Stopped
        | SubagentRunStatus::Interrupted => {
            let telemetry = telemetry_variants(run);
            let mut sections = if telemetry.is_empty() {
                vec![DetailSection::Text(identity.clone())]
            } else {
                vec![DetailSection::Candidates(
                    telemetry
                        .into_iter()
                        .map(|telemetry| format!("{identity} · {telemetry}"))
                        .chain(std::iter::once(identity.clone()))
                        .collect(),
                )]
            };
            if !run.background
                && let Some(output) = retained_output(entry.tool)
            {
                sections.push(DetailSection::Output(output));
            }
            sections
        }
    }
}
fn agent_model_identity(run: &SubagentRunPresentation) -> Option<String> {
    let agent = display_agent_name(&run.agent);
    run.model
        .as_deref()
        .filter(|model| !model.trim().is_empty())
        .map(|model| format!("{agent} · {model}"))
}

fn agent_identity(run: &SubagentRunPresentation) -> String {
    let agent = display_agent_name(&run.agent);
    run.model
        .as_deref()
        .filter(|model| !model.trim().is_empty())
        .map_or(agent.clone(), |model| format!("{agent} · {model}"))
}

struct ParallelHeader {
    marker: char,
    title: String,
    style: Style,
}

fn parallel_header(runs: &[AgentRun<'_>]) -> ParallelHeader {
    let active = runs
        .iter()
        .filter(|entry| !entry.run.status.is_terminal())
        .count();
    if active > 0 {
        let all_queued = runs
            .iter()
            .filter(|entry| !entry.run.status.is_terminal())
            .all(|entry| entry.run.status == SubagentRunStatus::Queued);
        let background = runs
            .iter()
            .filter(|entry| !entry.run.status.is_terminal())
            .all(|entry| entry.run.background);
        let marker = if all_queued {
            '◌'
        } else if runs.iter().any(|entry| {
            entry.run.status == SubagentRunStatus::Running
                && entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Inline
        }) {
            INLINE_SUBAGENT_SPINNER_PLACEHOLDER
        } else {
            '∗'
        };
        let noun = if runs.len() == 1 { "agent" } else { "agents" };
        let title = if background && active == runs.len() {
            format!("{active} {noun} running in background")
        } else if background {
            format!("{active} of {} agents running in background", runs.len())
        } else if active == runs.len() {
            format!("Waiting for {} {noun}", runs.len())
        } else {
            format!("Waiting for {active} of {} agents", runs.len())
        };
        return ParallelHeader {
            marker,
            title,
            style: theme::running_style(),
        };
    }

    let completed = count_status(runs, SubagentRunStatus::Completed);
    if completed == runs.len() {
        return ParallelHeader {
            marker: '✓',
            title: format!("{} agents completed", runs.len()),
            style: theme::tool_name_style(),
        };
    }

    let failed = count_status(runs, SubagentRunStatus::Failed);
    let timed_out = count_status(runs, SubagentRunStatus::Deadline);
    let stopped = count_status(runs, SubagentRunStatus::Stopped);
    let interrupted = count_status(runs, SubagentRunStatus::Interrupted);
    let (marker, style) = if failed > 0 {
        ('✗', theme::error_style())
    } else if timed_out > 0 {
        ('◷', theme::error_style())
    } else if stopped > 0 || interrupted > 0 {
        ('■', theme::error_style())
    } else {
        ('✓', theme::tool_name_style())
    };
    let mut title = format!("{} agents finished", runs.len());
    for (count, label) in [
        (failed, "failed"),
        (timed_out, "timed out"),
        (stopped, "stopped"),
        (interrupted, "interrupted"),
    ] {
        if count > 0 {
            let _ = write!(title, " · {count} {label}");
        }
    }
    ParallelHeader {
        marker,
        title,
        style,
    }
}

fn count_status(runs: &[AgentRun<'_>], status: SubagentRunStatus) -> usize {
    runs.iter()
        .filter(|entry| entry.run.status == status)
        .count()
}

fn status_marker(entry: AgentRun<'_>) -> char {
    match entry.run.status {
        SubagentRunStatus::Queued => '◌',
        SubagentRunStatus::Running
            if entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Inline =>
        {
            INLINE_SUBAGENT_SPINNER_PLACEHOLDER
        }
        SubagentRunStatus::Running => '∗',
        SubagentRunStatus::Completed => '✓',
        SubagentRunStatus::Failed => '✗',
        SubagentRunStatus::Deadline => '◷',
        SubagentRunStatus::Stopped | SubagentRunStatus::Interrupted => '■',
    }
}

fn terminal_marker(status: SubagentRunStatus) -> Option<char> {
    match status {
        SubagentRunStatus::Completed => Some('✓'),
        SubagentRunStatus::Failed => Some('✗'),
        SubagentRunStatus::Deadline => Some('◷'),
        SubagentRunStatus::Stopped | SubagentRunStatus::Interrupted => Some('■'),
        SubagentRunStatus::Queued | SubagentRunStatus::Running => None,
    }
}

fn lifecycle_word(status: SubagentRunStatus) -> &'static str {
    match status {
        SubagentRunStatus::Deadline => "timed out",
        _ => status.as_str(),
    }
}

fn status_style(status: SubagentRunStatus) -> Style {
    match status {
        SubagentRunStatus::Queued | SubagentRunStatus::Running => theme::running_style(),
        SubagentRunStatus::Completed => theme::tool_name_style(),
        SubagentRunStatus::Failed
        | SubagentRunStatus::Deadline
        | SubagentRunStatus::Stopped
        | SubagentRunStatus::Interrupted => theme::error_style(),
    }
}

fn widget_owns_active_run(entry: AgentRun<'_>) -> bool {
    !entry.run.status.is_terminal()
        && entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Widget
}

fn description(run: &SubagentRunPresentation) -> String {
    let description = single_line(&run.description);
    if description.is_empty() {
        display_agent_name(&run.agent)
    } else {
        description
    }
}

fn activity(tool: &ToolCall) -> String {
    let activity = tool
        .output()
        .as_deref()
        .and_then(|output| output.lines().rev().find(|line| !line.trim().is_empty()))
        .map(normalize_activity)
        .filter(|activity| !activity.is_empty())
        .filter(|activity| !looks_like_encoded_metrics(activity))
        .filter(|activity| !looks_like_protocol_acknowledgement(activity))
        .unwrap_or_else(|| "working".to_string());
    format!("{}…", activity.trim_end_matches(['.', '…']))
}

fn normalize_activity(value: &str) -> String {
    let mut value = value.trim();
    loop {
        let trimmed = value
            .strip_prefix('⎿')
            .or_else(|| value.strip_prefix("└─"))
            .or_else(|| value.strip_prefix("├─"))
            .or_else(|| value.strip_prefix('└'))
            .or_else(|| value.strip_prefix('├'))
            .or_else(|| value.strip_prefix('│'));
        let Some(trimmed) = trimmed else {
            break;
        };
        value = trimmed.trim_start();
    }
    single_line(value)
}

fn looks_like_encoded_metrics(value: &str) -> bool {
    value.contains(" turn") && value.contains(" tool") && value.contains(" token")
}

fn looks_like_protocol_acknowledgement(value: &str) -> bool {
    value.starts_with("Background subagent")
        || value.starts_with("Subagent started")
        || value.starts_with("Subagent agent-")
}

fn control_failure(entry: AgentRun<'_>) -> Option<String> {
    let SubagentTaskNotice::Error(error) = entry.tool.subagent_task_notice.as_ref()? else {
        return None;
    };
    let first = error.lines().find(|line| !line.trim().is_empty())?;
    let message =
        single_line(&single_line(first).replace(&format!("'{}'", entry.run.agent_id), ""));
    Some(format!("control failed · {message}"))
}

fn has_work_metrics(run: &SubagentRunPresentation) -> bool {
    !run.status.is_terminal() || run.turns > 0 || run.tool_uses > 0 || run.tokens > 0
}

fn metric_variants(run: &SubagentRunPresentation) -> [String; 4] {
    let tokens = compact_count(run.tokens);
    let tools = plural(run.tool_uses, "tool");
    [
        presentation_work_metrics(run),
        format!("{}t · {tools} · {tokens}", run.turns),
        format!("{tools} · {tokens}"),
        tokens,
    ]
}

fn telemetry_variants(run: &SubagentRunPresentation) -> Vec<String> {
    let phase = (!run.phase.trim().is_empty()).then(|| single_line(&run.phase));
    let time = if run.status.is_terminal() {
        (run.elapsed_ms > 0).then(|| format!("{} elapsed", compact_duration(run.elapsed_ms)))
    } else if let Some(remaining_ms) = run.remaining_ms {
        Some(format!("{} left", compact_duration(remaining_ms)))
    } else {
        (run.elapsed_ms > 0).then(|| format!("{} elapsed", compact_duration(run.elapsed_ms)))
    };
    let context = run
        .context_percent
        .map(|context| format!("{context}% context"));
    let compactions = (run.compactions > 0).then(|| plural(run.compactions, "compaction"));
    let full = [
        phase.as_deref(),
        time.as_deref(),
        context.as_deref(),
        compactions.as_deref(),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" · ");
    if full.is_empty() {
        return Vec::new();
    }

    let mut candidates = vec![full];
    if let Some(time) = time {
        candidates.push(
            [
                Some(time.as_str()),
                context.as_deref(),
                compactions.as_deref(),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" · "),
        );
        candidates.push(time);
    } else if let Some(context) = context {
        candidates.push(context);
    } else if let Some(phase) = phase {
        candidates.push(phase);
    }
    candidates.dedup();
    candidates
}

fn compact_duration(milliseconds: u64) -> String {
    if milliseconds >= 60_000 {
        let seconds = milliseconds / 1_000;
        return format!("{}m{:02}s", seconds / 60, seconds % 60);
    }
    if milliseconds.is_multiple_of(1_000) {
        format!("{}s", milliseconds / 1_000)
    } else {
        format!(
            "{:.1}s",
            std::time::Duration::from_millis(milliseconds).as_secs_f64()
        )
    }
}

fn plural(value: u32, noun: &str) -> String {
    let suffix = if value == 1 { "" } else { "s" };
    format!("{value} {noun}{suffix}")
}

fn result_preview(tool: &ToolCall) -> Option<String> {
    let output = tool.output()?;
    let mut lines = output.lines().filter(|line| !line.trim().is_empty());
    let first = single_line(lines.next()?);
    if first.is_empty() {
        return None;
    }
    Some(if lines.next().is_some() {
        format!("{}…", first.trim_end_matches(['.', '…']))
    } else {
        first
    })
}

struct RetainedOutput {
    lines: Vec<String>,
}

fn retained_output(tool: &ToolCall) -> Option<RetainedOutput> {
    let display = display_text(
        tool,
        mimir_tools::ToolDisplayKind::Agent,
        ToolOutputMode::Full,
    );
    if display.content.trim().is_empty() {
        return None;
    }
    let lines = display
        .content
        .lines()
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    Some(RetainedOutput { lines })
}

enum DetailSection {
    Text(String),
    Candidates(Vec<String>),
    Output(RetainedOutput),
}

fn append_sections(
    lines: &mut Vec<Line<'static>>,
    sections: &[DetailSection],
    branch_prefix: &str,
    continuation_prefix: &str,
    width: u16,
) {
    for (index, section) in sections.iter().enumerate() {
        let last = index + 1 == sections.len();
        let branch = if last { '└' } else { '├' };
        let prefix = format!("{branch_prefix}{branch} ");
        match section {
            DetailSection::Text(text) => {
                lines.push(one_line(&prefix, text, width, theme::tool_lead_style()));
            }

            DetailSection::Candidates(candidates) => lines.push(candidate_line(
                &prefix,
                candidates,
                width,
                theme::tool_lead_style(),
            )),
            DetailSection::Output(output) => {
                append_output_lines(lines, &output.lines, &prefix, continuation_prefix, width);
            }
        }
    }
}

fn append_output_lines(
    lines: &mut Vec<Line<'static>>,
    output: &[String],
    first_prefix: &str,
    continuation_prefix: &str,
    width: u16,
) {
    let mut first = true;
    for source in output {
        let prefix = if first {
            first_prefix
        } else {
            continuation_prefix
        };
        let wrapped = wrapped_content(source, width, prefix, continuation_prefix);
        if wrapped.is_empty() {
            lines.push(Line::from(Span::styled(
                prefix.to_string(),
                theme::block_border_style(),
            )));
        } else {
            lines.extend(wrapped);
        }
        first = false;
    }
}

fn wrapped_content(
    content: &str,
    width: u16,
    first_prefix: &str,
    continuation_prefix: &str,
) -> Vec<Line<'static>> {
    let prefix_width = usize::from(first_prefix.cell_width());
    let available = usize::from(width).saturating_sub(prefix_width);
    if available == 0 {
        return vec![Line::from(Span::styled(
            truncate_to_width(first_prefix, usize::from(width)),
            theme::block_border_style(),
        ))];
    }
    wrap::adaptive_wrap_line(
        &Line::from(Span::styled(content.to_string(), theme::muted_style())),
        &WrapOptions::new(available),
    )
    .into_iter()
    .enumerate()
    .map(|(index, line)| {
        let prefix = if index == 0 {
            first_prefix
        } else {
            continuation_prefix
        };
        let mut spans = vec![Span::styled(
            prefix.to_string(),
            theme::block_border_style(),
        )];
        spans.extend(line.spans);
        Line::from(spans)
    })
    .collect()
}

fn root_line(marker: char, title: &str, width: u16, style: Style) -> Line<'static> {
    let prefix = format!("{marker} ");
    one_line(&prefix, title, width, style)
}

fn candidate_line(prefix: &str, candidates: &[String], width: u16, style: Style) -> Line<'static> {
    let available = usize::from(width).saturating_sub(usize::from(prefix.cell_width()));
    let selected = candidates
        .iter()
        .find(|candidate| usize::from(candidate.as_str().cell_width()) <= available)
        .or_else(|| candidates.last())
        .map(String::as_str)
        .unwrap_or_default();
    one_line(prefix, selected, width, style)
}

fn one_line(prefix: &str, content: &str, width: u16, style: Style) -> Line<'static> {
    let width = usize::from(width);
    let prefix_width = usize::from(prefix.cell_width());
    if prefix_width >= width {
        return Line::from(Span::styled(
            truncate_to_width(prefix, width),
            theme::block_border_style(),
        ));
    }
    let content = fit_with_ellipsis(content, width - prefix_width);
    Line::from(vec![
        Span::styled(prefix.to_string(), style),
        Span::styled(content, theme::tool_activity_detail_style()),
    ])
}

fn fit_with_ellipsis(value: &str, width: usize) -> String {
    if usize::from(value.cell_width()) <= width {
        return value.to_string();
    }
    if width == 0 {
        return String::new();
    }
    if width == 1 {
        return "…".to_string();
    }
    let mut value = truncate_to_width(value, width - 1);
    value.push('…');
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn narrow_candidates_preserve_high_priority_metrics_and_time() {
        let mut run = SubagentRunPresentation::new(
            "agent-private",
            "review",
            "Review proof",
            SubagentRunStatus::Running,
        );
        run.turns = 9;
        run.tool_uses = 32;
        run.tokens = 412_900;
        run.phase = "lengthy validation phase".to_string();
        run.remaining_ms = Some(12_000);
        run.context_percent = Some(41);
        run.compactions = 2;

        let metrics = candidate_line("  └ ", &metric_variants(&run), 18, theme::tool_lead_style());
        assert_eq!(line_text(&metrics), "  └ 412.9k");

        let telemetry = candidate_line(
            "  └ ",
            &telemetry_variants(&run),
            18,
            theme::tool_lead_style(),
        );
        assert_eq!(line_text(&telemetry), "  └ 12s left");
    }

    #[test]
    fn wrapped_output_uses_alignment_prefix_after_first_row() {
        let wrapped = wrapped_content("first second third fourth", 14, "  └ ", "    ")
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(wrapped.len() > 1);
        assert!(wrapped[0].starts_with("  └ "));
        assert!(wrapped.iter().skip(1).all(|line| line.starts_with("    ")));
        assert!(wrapped.iter().skip(1).all(|line| !line.starts_with("  └ ")));
    }
}
