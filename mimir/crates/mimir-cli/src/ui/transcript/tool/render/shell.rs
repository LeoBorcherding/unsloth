//! One visual projection for live, completed, and correlated shell calls.
use std::fmt::Write as _;

use mimir_tools::RetainedTerminalStatus;
use ratatui::text::{Line, Span};

use crate::{
    state::{ToolCall, ToolStatus},
    ui::{
        highlight,
        hyperlink::LinkedLine,
        terminal_text,
        text::{width::truncate_to_width_with_ellipsis, wrap::WrapOptions},
        theme,
    },
};

use super::super::{
    RenderedSegment, ToolOutputMode,
    output::{FULL_MAX_CHARS, FULL_MAX_LINES, bounded_text},
    shell,
    visibility::model_visibility_notes,
};
use super::layout::{
    TOOL_BODY_PREFIX, TOOL_HEADER_PREFIX, compact_line, mark_first_tool_body_line, omission_text,
    plain_output_lines, preview_output_rows, tool_clipped_lines, tool_status_style,
    tool_title_style,
};

const COMMAND_CONTINUATION: &str = "  │ ";
const COMMAND_PREVIEW_ROWS: usize = 3;

pub(in crate::ui::transcript) fn shell_lines(
    tools: &[&ToolCall],
    width: u16,
    mode: ToolOutputMode,
) -> RenderedSegment {
    let (Some(first), Some(last)) = (tools.first(), tools.last()) else {
        return RenderedSegment::default();
    };
    if width == 0
        || (mode == ToolOutputMode::Preview && tools.iter().all(|tool| shell::is_empty_poll(tool)))
    {
        return RenderedSegment::default();
    }
    let (title, mut status) = shell::heading(last);
    if tools.iter().any(|tool| shell::has_problem(tool)) {
        status = ToolStatus::Error;
    }
    if width <= 4 {
        return vec![compact_line(
            TOOL_HEADER_PREFIX.trim_end(),
            "",
            width,
            tool_status_style(status),
        )]
        .into();
    }
    let command = shell::command(first).or_else(|| shell::command(last));
    let separator = if shell::is_native(last) { " " } else { ": " };
    let (mut lines, command_omission) =
        command_lines(title, command, separator, status, width, mode);

    let (mut body, clipped) = output_lines(tools, width);
    let body_abbreviated = mode == ToolOutputMode::Preview
        && preview_output_rows(&mut body, width, clipped, theme::shell_output_style());
    if let Some((omitted, clipped)) = command_omission {
        let omission = omission_text(
            "command",
            omitted,
            clipped,
            mode == ToolOutputMode::Preview && !body_abbreviated,
            width.saturating_sub(4),
        );
        lines.push(
            compact_line(
                &omission,
                COMMAND_CONTINUATION,
                width,
                theme::shell_output_style(),
            )
            .into(),
        );
    }
    if let Some(summary) = &last.presentation.summary {
        lines.push(
            compact_line(
                &terminal_text(summary),
                TOOL_BODY_PREFIX,
                width,
                theme::muted_style(),
            )
            .into(),
        );
    }
    lines.extend(body);

    let mut exceptions = Vec::new();
    for exception in tools.iter().filter_map(|tool| shell::exception(tool)) {
        if exception != title && !exceptions.contains(&exception) {
            lines.push(
                compact_line(&exception, TOOL_BODY_PREFIX, width, theme::error_style()).into(),
            );
            exceptions.push(exception);
        }
    }
    if last.shell_execution.as_ref().is_some_and(|shell| {
        shell.status == Some(RetainedTerminalStatus::Running)
            && last
                .live_shell_status
                .is_some_and(|status| status != RetainedTerminalStatus::Running)
    }) {
        lines.push(
            compact_line(
                "Output through the last inspection",
                TOOL_BODY_PREFIX,
                width,
                theme::muted_style(),
            )
            .into(),
        );
    }
    if mode == ToolOutputMode::Full {
        if clipped {
            lines.extend(
                tool_clipped_lines(last.restored_artifact_path.as_deref(), width)
                    .into_iter()
                    .map(LinkedLine::from),
            );
        }
        for tool in tools {
            lines.extend(diagnostic_lines(tool, width));
            for note in model_visibility_notes(tool, mimir_tools::ToolDisplayKind::Shell) {
                lines.extend(plain_output_lines(&note, width, theme::muted_style()));
            }
        }
    }
    RenderedSegment::from(lines).with_pending_header(last.status == ToolStatus::Running)
}

fn command_lines(
    title: &str,
    command: Option<&str>,
    separator: &str,
    status: ToolStatus,
    width: u16,
    mode: ToolOutputMode,
) -> (Vec<LinkedLine>, Option<(usize, bool)>) {
    let mut heading = vec![
        Span::styled(TOOL_HEADER_PREFIX, tool_status_style(status)),
        Span::styled(terminal_text(title), tool_title_style(status)),
    ];
    let Some(command) = command else {
        let available = usize::from(width).saturating_sub(Span::raw(TOOL_HEADER_PREFIX).width());
        heading[1].content =
            truncate_to_width_with_ellipsis(&terminal_text(title), available).into();
        return (vec![Line::from(heading).into()], None);
    };
    let bounded = bounded_text(
        &terminal_text(command),
        FULL_MAX_CHARS,
        FULL_MAX_LINES,
        true,
    );
    let command = bounded.content;
    let source = highlight::highlight_code_to_styled_spans(&command, "bash").unwrap_or_else(|| {
        command
            .lines()
            .map(|line| vec![Span::styled(line.to_string(), theme::inline_code_style())])
            .collect()
    });
    heading.push(Span::styled(separator.to_string(), theme::muted_style()));
    let heading = Line::from(heading);
    if heading.width() >= usize::from(width) {
        return (
            vec![compact_line(title, TOOL_HEADER_PREFIX, width, tool_title_style(status)).into()],
            None,
        );
    }
    let mut rows = Vec::new();
    for (index, spans) in source.into_iter().enumerate() {
        let prefix = if index == 0 {
            heading.clone()
        } else {
            Line::from(Span::styled(
                COMMAND_CONTINUATION,
                theme::block_border_style(),
            ))
        };
        let linked = LinkedLine::annotate_urls(Line::from(spans));
        let mut wrapped = linked.wrap(
            &WrapOptions::new(usize::from(width))
                .code()
                .initial_indent(prefix.to_string())
                .subsequent_indent(COMMAND_CONTINUATION),
        );
        for (row, line) in wrapped.iter_mut().enumerate() {
            if row == 0 {
                let end = usize::from(!line.line.spans.is_empty());
                line.line.spans.splice(..end, prefix.spans.clone());
            } else if let Some(prefix) = line.line.spans.first_mut() {
                prefix.style = theme::block_border_style();
            }
        }
        rows.extend(
            wrapped
                .into_iter()
                .map(|line| line.truncate(usize::from(width))),
        );
    }
    let omitted = if mode == ToolOutputMode::Preview {
        rows.len().saturating_sub(COMMAND_PREVIEW_ROWS)
    } else {
        0
    };
    if omitted > 0 {
        rows.truncate(COMMAND_PREVIEW_ROWS);
    }
    let omission = (bounded.clipped || omitted > 0).then_some((omitted, bounded.clipped));
    (rows, omission)
}

fn output_lines(tools: &[&ToolCall], width: u16) -> (Vec<LinkedLine>, bool) {
    let raw = tools
        .iter()
        .map(|tool| shell::output(tool))
        .collect::<String>();
    let normalized = terminal_text(&raw);
    let display = bounded_text(&normalized, FULL_MAX_CHARS, FULL_MAX_LINES, true);
    let clipped = display.clipped || tools.iter().any(|tool| tool.output_clipped());
    let mut body = plain_output_lines(&display.content, width, theme::shell_output_style());
    if body.is_empty()
        && matches!(
            tools.last().and_then(|tool| shell::process_status(tool)),
            Some(
                RetainedTerminalStatus::Completed
                    | RetainedTerminalStatus::Failed
                    | RetainedTerminalStatus::Terminated
            )
        )
    {
        let known_empty = tools.iter().all(|tool| {
            tool.shell_execution
                .as_ref()
                .is_some_and(|shell| shell.output_empty == Some(true))
        });
        let available = tools.iter().any(|tool| tool.output().is_some());
        body.push(
            compact_line(
                if known_empty || available {
                    "(no output)"
                } else {
                    "(output unavailable)"
                },
                TOOL_BODY_PREFIX,
                width,
                theme::shell_output_style(),
            )
            .into(),
        );
    }
    if let Some(first) = body.first_mut() {
        // Equal terminal widths do not imply equal UTF-8 lengths for hyperlink ranges.
        let before = first
            .line
            .spans
            .first()
            .map_or(0, |span| span.content.len());
        mark_first_tool_body_line(std::slice::from_mut(&mut first.line));
        let after = first
            .line
            .spans
            .first()
            .map_or(0, |span| span.content.len());
        for link in &mut first.annotations {
            link.range.start = link.range.start - before + after;
            link.range.end = link.range.end - before + after;
        }
    }
    (body, clipped)
}

fn diagnostic_lines(tool: &ToolCall, width: u16) -> Vec<LinkedLine> {
    let mut facts = vec![format!(
        "Action: {} · call {}",
        shell::action(tool),
        tool.id
    )];
    if let Some(shell) = &tool.shell_execution {
        let observed = shell::process_status(tool);
        if let Some(status) = observed {
            let mut outcome = format!("Process: {}", status.as_str());
            if observed == shell.status {
                if let Some(exit) = shell.exit_code {
                    let _ = write!(outcome, " · exit {exit}");
                }
                if let Some(duration) = shell.duration_ms {
                    let _ = write!(outcome, " · {duration}ms");
                }
            }
            facts.push(outcome);
        }
        if let Some(id) = shell.session_id {
            facts.push(format!("Session: {id}"));
        }
        if let Some(id) = shell.launch_id {
            facts.push(format!("Launch: {id}"));
        }
        if let Some(wait) = shell.wait_outcome {
            let mut value = format!("Wait: {}", wait.as_str());
            if let Some(requested) = shell.requested_yield_time_ms {
                let _ = write!(value, " · requested {requested}ms");
            }
            if let Some(effective) = shell.effective_yield_time_ms {
                let _ = write!(value, " · effective {effective}ms");
            }
            facts.push(value);
        }
        if let Some(cwd) = &shell.cwd {
            facts.push(format!("Directory: {cwd}"));
        }
        if let Some(cwd) = &shell.new_cwd {
            facts.push(format!("New directory: {cwd}"));
        }
    } else if let Some(duration) = tool.duration_ms {
        facts.push(format!("Duration: {duration}ms"));
    }
    facts
        .into_iter()
        .flat_map(|fact| plain_output_lines(&terminal_text(&fact), width, theme::muted_style()))
        .collect()
}
