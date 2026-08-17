use ratatui::text::{Line, Span};

use crate::state::ToolStatus;

use super::super::ToolOutputMode;

use super::super::super::super::{
    highlight,
    text::{
        width::{truncate_to_width_with_ellipsis, usable_content_width},
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::super::super::formatting::{
    ASSISTANT_CONTINUATION_MARKER, normalize_tool_output_line, prefixed_line,
    tool_body_continuation_indent,
};
use super::super::presentation::ToolHeadingTitleStyle;
use super::layout::{
    TOOL_BODY_PREFIX, TOOL_BODY_RESERVED_COLS, TOOL_BODY_START_PREFIX, TOOL_HEADER_PREFIX,
    activity_verb_style, mark_first_tool_body_line, styled_body_lines, tool_lead_style,
    tool_status_style, tool_title_style,
};

const SHELL_COMMAND_MAX_LINES: usize = 3;

pub(in crate::ui::transcript::tool) struct ActivitySummary {
    pub(in crate::ui::transcript::tool) text: String,
    pub(in crate::ui::transcript::tool) status: ToolStatus,
}

pub(in crate::ui::transcript::tool) fn shell_command_header_lines(
    status: ToolStatus,
    command: &str,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let title = match status {
        ToolStatus::Preparing | ToolStatus::Running => "Running",
        ToolStatus::Done | ToolStatus::Error | ToolStatus::Interrupted => "Ran",
    };
    shell_command_title_lines(status, title, command, width, " ", output_mode)
}

pub(in crate::ui::transcript::tool) fn shell_command_title_lines(
    status: ToolStatus,
    title: &str,
    command: &str,
    width: u16,
    separator: &'static str,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut source_lines = highlighted_shell_lines(command).into_iter();
    let Some(first) = source_lines.next() else {
        return Vec::new();
    };
    let mut spans = vec![
        Span::styled(TOOL_HEADER_PREFIX, tool_status_style(status)),
        Span::styled(
            title.to_string(),
            tool_title_style(status, ToolHeadingTitleStyle::Plain),
        ),
    ];
    if line_has_content(&first) {
        spans.push(Span::styled(separator, theme::muted_style()));
        spans.extend(first.spans);
    }

    let header = Line::from(spans);
    let mut lines = wrap_shell_command_header_line(&header, width);
    for source_line in source_lines {
        lines.extend(wrap_shell_command_continuation(&source_line, width));
    }
    limit_shell_command_lines(lines, ASSISTANT_CONTINUATION_MARKER, output_mode)
}

fn wrap_shell_command_header_line(line: &Line<'_>, width: u16) -> Vec<Line<'static>> {
    wrap::adaptive_wrap_line(
        line,
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    )
}

fn wrap_shell_command_continuation(command: &Line<'_>, width: u16) -> Vec<Line<'static>> {
    let mut spans = vec![Span::styled(
        ASSISTANT_CONTINUATION_MARKER,
        theme::block_border_style(),
    )];
    spans.extend(command.spans.iter().cloned());
    let line = Line::from(spans);
    wrap::adaptive_wrap_line(
        &line,
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    )
}

fn line_has_content(line: &Line<'_>) -> bool {
    line.spans
        .iter()
        .any(|span| !span.content.as_ref().is_empty())
}

pub(in crate::ui::transcript::tool) fn tool_activity_lines(
    summaries: impl IntoIterator<Item = ActivitySummary>,
    width: u16,
) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for summary in summaries {
        let normalized = normalize_tool_output_line(&summary.text);
        if normalized.is_empty() {
            continue;
        }
        let normalized = if normalized.starts_with("+ ") {
            truncate_to_width_with_ellipsis(&normalized, content_width)
        } else {
            normalized
        };
        let line = activity_summary_line(&normalized, summary.status);
        let continuation_indent = tool_body_continuation_indent(&normalized);
        let wrapped = wrap::adaptive_wrap_line(
            &line,
            &WrapOptions::new(content_width).subsequent_indent(" ".repeat(continuation_indent)),
        );
        for wrapped_line in wrapped {
            let prefix = if lines.is_empty() {
                TOOL_BODY_START_PREFIX
            } else {
                TOOL_BODY_PREFIX
            };
            lines.push(prefixed_line(
                Span::styled(prefix, theme::block_border_style()),
                wrapped_line,
            ));
        }
    }
    lines
}

pub(in crate::ui::transcript::tool) fn shell_command_detail_lines(
    command: &str,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    shell_command_display_lines(command, width, Some("Ran:"), output_mode)
}

fn shell_command_display_lines(
    command: &str,
    width: u16,
    label: Option<&'static str>,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let mut source_lines = highlighted_shell_lines(command).into_iter();
    let Some(mut first) = source_lines.next() else {
        return Vec::new();
    };

    let first_indent = if let Some(label) = label {
        let mut spans = vec![
            Span::styled(label, theme::tool_name_style()),
            Span::styled(" ", tool_lead_style()),
        ];
        spans.extend(first.spans);
        first.spans = spans;
        label.len().saturating_add(1)
    } else {
        0
    };

    let mut lines = styled_body_lines(&first, width, Some(first_indent));
    for line in source_lines {
        lines.extend(styled_body_lines(&line, width, Some(0)));
    }
    mark_first_tool_body_line(&mut lines);
    limit_shell_command_lines(lines, TOOL_BODY_PREFIX, output_mode)
}

fn limit_shell_command_lines(
    mut lines: Vec<Line<'static>>,
    omission_prefix: &'static str,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    if output_mode == ToolOutputMode::Full || lines.len() <= SHELL_COMMAND_MAX_LINES {
        return lines;
    }
    let omitted = lines.len().saturating_sub(SHELL_COMMAND_MAX_LINES);
    lines.truncate(SHELL_COMMAND_MAX_LINES);
    lines.push(Line::from(vec![
        Span::styled(omission_prefix, theme::block_border_style()),
        Span::styled(format!("… +{omitted} lines"), theme::muted_style()),
    ]));
    lines
}

fn highlighted_shell_lines(command: &str) -> Vec<Line<'static>> {
    let lines = highlight::highlight_code_to_styled_spans(command, "bash").map_or_else(
        || {
            command
                .lines()
                .map(|line| Line::from(Span::styled(line.to_string(), theme::inline_code_style())))
                .collect()
        },
        |lines| lines.into_iter().map(Line::from).collect::<Vec<_>>(),
    );
    if lines.is_empty() {
        return vec![Line::from(Span::styled(
            String::new(),
            theme::inline_code_style(),
        ))];
    }
    lines
}

fn activity_summary_line(summary: &str, status: ToolStatus) -> Line<'static> {
    let verb_style = activity_verb_style(status);

    if let Some(query) = summary.strip_prefix("Search web ") {
        return Line::from(vec![
            Span::styled("Search web", verb_style),
            Span::styled(" ", theme::tool_activity_detail_style()),
            Span::styled(query.to_string(), theme::tool_activity_detail_style()),
        ]);
    }
    if let Some((verb, rest)) = summary.split_once(' ') {
        let mut spans = vec![
            Span::styled(verb.to_string(), verb_style),
            Span::styled(" ", theme::tool_activity_detail_style()),
        ];
        spans.extend(activity_detail_spans(verb, rest));
        return Line::from(spans);
    }

    Line::from(Span::styled(summary.to_string(), verb_style))
}

fn activity_detail_spans(verb: &str, rest: &str) -> Vec<Span<'static>> {
    if verb == "Search"
        && !rest.starts_with("web ")
        && let Some((query, paths)) = rest.rsplit_once(" in ")
    {
        return vec![
            Span::styled(query.to_string(), theme::tool_activity_detail_style()),
            Span::styled(" in ", theme::muted_style()),
            Span::styled(paths.to_string(), theme::tool_activity_detail_style()),
        ];
    }

    vec![Span::styled(
        rest.to_string(),
        theme::tool_activity_detail_style(),
    )]
}
