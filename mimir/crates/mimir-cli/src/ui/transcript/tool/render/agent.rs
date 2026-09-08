use mimir_types::{SubagentRunPresentation, SubagentRunStatus};
use ratatui::{
    buffer::CellWidth,
    style::Style,
    text::{Line, Span},
};

use crate::{
    state::{SubagentAnimationOwner, SubagentToolInput, ToolCall, ToolStatus},
    ui::{
        subagents::{compact_count, display_agent_name, presentation_work_metrics, single_line},
        text::{
            width::truncate_to_width,
            wrap::{self, WrapOptions},
        },
        theme,
        transcript::RenderedSegment,
    },
};

use super::super::{ToolOutputMode, output::display_text};

#[derive(Clone, Copy)]
struct AgentRun<'a> {
    tool: &'a ToolCall,
    run: &'a SubagentRunPresentation,
}

pub(in crate::ui::transcript) fn grouped_subagent_lines(
    tools: &[&ToolCall],
    width: u16,
    output_mode: ToolOutputMode,
) -> RenderedSegment {
    let runs = tools
        .iter()
        .filter_map(|tool| {
            tool.presentation
                .subagent
                .as_ref()
                .map(|run| AgentRun { tool, run })
        })
        .collect::<Vec<_>>();
    let Some(first) = runs.first().copied() else {
        return RenderedSegment::default();
    };
    let pending = runs.iter().any(|entry| inline_running(*entry));
    let (marker, title, style) = if runs.len() == 1 {
        single_header(first)
    } else {
        group_header(&runs)
    };
    let marker = if runs.iter().any(|entry| {
        inline_running(*entry)
            && !pending_wait(*entry)
            && matches!(
                entry.tool.input.subagent,
                Some(SubagentToolInput::Launch { .. })
            )
    }) {
        '⠋'
    } else {
        marker
    };
    let mut lines = vec![root_line(marker, &title, width, style)];
    let mut pending_headers = if pending { vec![0] } else { Vec::new() };
    for (index, entry) in runs.iter().copied().enumerate() {
        let last = index + 1 == runs.len();
        if runs.len() > 1 {
            let branch = if last { '└' } else { '├' };
            let (marker, mut title, style) = single_header(entry);
            if historical_delegation(entry)
                || entry.run.status == SubagentRunStatus::Running
                || pending_wait(entry)
            {
                title = description(entry.run);
            }
            if inline_running(entry) {
                pending_headers.push(lines.len());
            }
            let mut line = one_line(&format!("  {branch} {marker} "), &title, width, style);
            // Keep the tree separate so only the active diamond pulses.
            style_tree_prefix(&mut line, &format!("  {branch} "), style);
            lines.push(line);
        }
        let sections = detail_sections(entry, output_mode);
        let (prefix, continuation) = if runs.len() == 1 {
            ("  ", "    ")
        } else if last {
            ("     ", "       ")
        } else {
            ("  │  ", "  │    ")
        };
        let detail_start = lines.len();
        append_sections(&mut lines, &sections, prefix, continuation, width);
        if runs.len() > 1 && !last {
            // The outer rail belongs to the assignment, not its muted details.
            let (_, _, style) = single_header(entry);
            for line in &mut lines[detail_start..] {
                style_tree_prefix(line, "  │", style);
            }
        }
    }
    let mut segment = RenderedSegment::from(lines);
    segment.pending_headers = pending_headers;
    segment
}

fn pending_wait(entry: AgentRun<'_>) -> bool {
    matches!(
        entry.tool.input.subagent,
        Some(SubagentToolInput::Result { wait: true, .. })
    ) && matches!(
        entry.tool.status,
        ToolStatus::Preparing | ToolStatus::Running
    )
}

fn inline_running(entry: AgentRun<'_>) -> bool {
    pending_wait(entry)
        || entry.run.status == SubagentRunStatus::Running
            && entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Inline
}

fn historical_delegation(entry: AgentRun<'_>) -> bool {
    entry.run.background
        && matches!(
            entry.tool.input.subagent,
            Some(SubagentToolInput::Launch { .. })
        )
        && (entry.run.status.is_terminal()
            || entry.tool.subagent_animation_owner() == SubagentAnimationOwner::Widget
            || entry.tool.status.is_finished()
                && entry.tool.subagent_animation_owner() == SubagentAnimationOwner::None)
}

fn single_header(entry: AgentRun<'_>) -> (char, String, Style) {
    let description = description(entry.run);
    if pending_wait(entry) {
        return (
            '◆',
            format!("Waiting for agent · {description}"),
            theme::running_style(),
        );
    }
    if historical_delegation(entry) {
        return (
            '↓',
            format!("Delegated · {description}"),
            theme::muted_style(),
        );
    }
    let status = entry.run.status;
    let title = match status {
        SubagentRunStatus::Queued => format!("Queued · {description}"),
        SubagentRunStatus::Running => format!("Running · {description}"),
        SubagentRunStatus::Completed => description,
        _ => format!("{description} · {}", lifecycle_word(status)),
    };
    (status_marker(status), title, status_style(status))
}

fn group_header(runs: &[AgentRun<'_>]) -> (char, String, Style) {
    let count = runs.len();
    if runs.iter().all(|entry| historical_delegation(*entry)) {
        return (
            '↓',
            format!("Delegated · {count} assignments"),
            theme::muted_style(),
        );
    }
    if runs.iter().any(|entry| !entry.run.status.is_terminal()) {
        let active = runs
            .iter()
            .filter(|entry| !entry.run.status.is_terminal())
            .count();
        let marker = if runs
            .iter()
            .any(|entry| entry.run.status == SubagentRunStatus::Running || pending_wait(*entry))
        {
            '◆'
        } else {
            '○'
        };
        let label = if runs
            .iter()
            .any(|entry| !entry.run.background || pending_wait(*entry))
        {
            "Waiting"
        } else {
            "Running"
        };
        return (
            marker,
            format!("{label} · {active} assignments"),
            theme::running_style(),
        );
    }
    let status = runs
        .iter()
        .map(|entry| entry.run.status)
        .find(|status| *status != SubagentRunStatus::Completed)
        .unwrap_or(SubagentRunStatus::Completed);
    (
        status_marker(status),
        format!("{count} assignments"),
        status_style(status),
    )
}

fn detail_sections(entry: AgentRun<'_>, mode: ToolOutputMode) -> Vec<DetailSection> {
    let run = entry.run;
    let mut sections = Vec::new();
    if mode == ToolOutputMode::Full {
        sections.push(DetailSection::Text(agent_identity(run)));
        sections.push(DetailSection::Candidates(metric_variants(run).to_vec()));
        let telemetry = telemetry_variants(run);
        if !telemetry.is_empty() {
            sections.push(DetailSection::Candidates(telemetry));
        }
        if run.status.is_terminal() && !historical_delegation(entry) {
            if let Some(output) = retained_output(entry.tool) {
                sections.push(DetailSection::Output(output));
            }
        } else if entry.tool.subagent_steered {
            sections.push(DetailSection::Text(
                if run.status == SubagentRunStatus::Queued {
                    "Guidance queued before start".into()
                } else {
                    "Guidance delivered".into()
                },
            ));
        }
    }
    if !historical_delegation(entry)
        && run.status == SubagentRunStatus::Running
        && entry.tool.subagent_animation_owner() != SubagentAnimationOwner::Widget
    {
        sections.push(DetailSection::Text(activity(entry.tool)));
    } else if mode == ToolOutputMode::Preview
        && run.status.is_terminal()
        && run.status != SubagentRunStatus::Completed
        && !historical_delegation(entry)
        && let Some(preview) = result_preview(entry.tool)
    {
        sections.push(DetailSection::Text(preview));
    }
    sections
}

fn agent_identity(run: &SubagentRunPresentation) -> String {
    let mut parts = vec![display_agent_name(&run.agent), run.agent_id.clone()];
    if let Some(attempt) = run.attempt {
        parts.push(format!("attempt {attempt}"));
    }
    if let Some(model) = run.model.as_ref().filter(|model| !model.trim().is_empty()) {
        parts.push(model.clone());
    }
    parts.join(" · ")
}

fn status_marker(status: SubagentRunStatus) -> char {
    match status {
        SubagentRunStatus::Queued => '○',
        SubagentRunStatus::Running => '◆',
        SubagentRunStatus::Completed => '✓',
        SubagentRunStatus::Failed => '✗',
        SubagentRunStatus::Deadline => '◷',
        SubagentRunStatus::Stopped | SubagentRunStatus::Interrupted => '■',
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
        _ => theme::error_style(),
    }
}

fn description(run: &SubagentRunPresentation) -> String {
    let description = single_line(&run.description);
    if description.is_empty() {
        "Assignment".into()
    } else {
        description
    }
}

fn activity(tool: &ToolCall) -> String {
    let activity = tool
        .output()
        .as_deref()
        .map(single_line)
        .filter(|activity| !activity.is_empty())
        .unwrap_or_else(|| "working".into());
    format!("{}…", activity.trim_end_matches(['.', '…']))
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

fn style_tree_prefix(line: &mut Line<'static>, prefix: &str, style: Style) {
    let Some(first) = line.spans.first_mut() else {
        return;
    };
    if let Some(rest) = first.content.strip_prefix(prefix) {
        let rest = Span::styled(rest.to_string(), first.style);
        *first = Span::styled(prefix.to_string(), style);
        line.spans.insert(1, rest);
    } else if prefix.starts_with(first.content.as_ref()) {
        // A narrow viewport can clip the tree before the marker.
        first.style = style;
    }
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
