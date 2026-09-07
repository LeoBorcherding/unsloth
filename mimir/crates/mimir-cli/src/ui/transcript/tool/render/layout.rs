use crate::ui::hyperlink::LinkedLine;
use std::path::Path;

use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::state::ToolStatus;

use super::super::super::super::{
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::super::super::formatting::{
    ASSISTANT_CONTINUATION_MARKER, ASSISTANT_MARKER, normalize_tool_output_line, prefixed_line,
    tool_body_continuation_indent,
};
use super::super::presentation::{ToolHeading, ToolHeadingSummary, ToolHeadingTitleStyle};

pub(super) const TOOL_HEADER_PREFIX: &str = ASSISTANT_MARKER;
pub(super) const TOOL_LEAD_PREFIX: &str = "  ";
pub(super) const TOOL_BODY_START_PREFIX: &str = "  └ ";
pub(super) const TOOL_BODY_PREFIX: &str = "    ";
pub(super) const TOOL_FOOTER_PREFIX: &str = "  └ ";
pub(super) const TOOL_LEAD_RESERVED_COLS: u16 = 2;
pub(super) const TOOL_BODY_RESERVED_COLS: u16 = 4;

pub(super) fn plain_output_lines(content: &str, width: u16, style: Style) -> Vec<LinkedLine> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };
    content
        .lines()
        .flat_map(|line| {
            let normalized = normalize_tool_output_line(line);
            let indent = tool_body_continuation_indent(&normalized);
            LinkedLine::annotate_urls(Line::from(Span::styled(normalized, style)))
                .wrap(&WrapOptions::new(content_width).subsequent_indent(" ".repeat(indent)))
                .into_iter()
                .map(|line| {
                    line.prefix(Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()))
                })
        })
        .collect()
}

pub(in crate::ui::transcript::tool) fn tool_header_lines_for_status(
    status: ToolStatus,
    heading: &ToolHeading,
    width: u16,
) -> Vec<Line<'static>> {
    tool_header_lines_with_prefix(status, heading, width, TOOL_HEADER_PREFIX)
}

pub(in crate::ui::transcript::tool) fn tool_header_lines_with_prefix(
    status: ToolStatus,
    heading: &ToolHeading,
    width: u16,
    prefix: &str,
) -> Vec<Line<'static>> {
    let mut spans = vec![Span::styled(prefix.to_string(), tool_status_style(status))];
    spans.push(Span::styled(
        heading.title.clone(),
        tool_title_style(status, heading.title_style),
    ));

    if let Some(summary) = &heading.summary {
        append_heading_summary(&mut spans, summary);
    }

    wrap::adaptive_wrap_line(
        &Line::from(spans),
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    )
}

pub(in crate::ui::transcript::tool) fn tool_lead_lines(
    content: &str,
    width: u16,
) -> Vec<Line<'static>> {
    if usable_content_width(width, TOOL_LEAD_RESERVED_COLS).is_none() {
        return Vec::new();
    }

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::styled(
                TOOL_LEAD_PREFIX,
                theme::block_border_style(),
            )));
            continue;
        }

        let continuation_indent = tool_body_continuation_indent(&normalized);
        let line = Line::from(Span::styled(normalized, tool_lead_style()));
        lines.extend(styled_tool_lead_line(
            &line,
            width,
            Some(continuation_indent),
        ));
    }
    lines
}

pub(super) fn styled_tool_lead_line(
    line: &Line<'_>,
    width: u16,
    continuation_indent: Option<usize>,
) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_LEAD_RESERVED_COLS) else {
        return Vec::new();
    };
    let indent = continuation_indent.unwrap_or_else(|| {
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        tool_body_continuation_indent(&text)
    });
    let wrapped = wrap::adaptive_wrap_line(
        line,
        &WrapOptions::new(content_width).subsequent_indent(" ".repeat(indent)),
    );
    wrapped
        .into_iter()
        .map(|wrapped_line| {
            prefixed_line(
                Span::styled(TOOL_LEAD_PREFIX, theme::block_border_style()),
                wrapped_line,
            )
        })
        .collect()
}

fn append_heading_summary(spans: &mut Vec<Span<'static>>, summary: &ToolHeadingSummary) {
    match summary {
        ToolHeadingSummary::Colon(summary) => {
            spans.push(Span::styled(": ", theme::muted_style()));
            spans.push(Span::styled(
                summary.clone(),
                theme::tool_activity_detail_style(),
            ));
        }
        ToolHeadingSummary::Dot(summary) => {
            spans.push(Span::styled(" · ", theme::muted_style()));
            spans.push(Span::styled(
                summary.clone(),
                theme::tool_activity_detail_style(),
            ));
        }

        ToolHeadingSummary::Inline(summary) => {
            spans.push(Span::styled(" ", theme::muted_style()));
            spans.push(Span::styled(
                summary.clone(),
                theme::tool_activity_detail_style(),
            ));
        }
        ToolHeadingSummary::Quoted(summary) => {
            spans.push(Span::styled(" ", theme::muted_style()));
            spans.push(Span::styled(
                format!("\"{summary}\""),
                theme::tool_activity_detail_style(),
            ));
        }
        ToolHeadingSummary::McpInvocation(invocation) => {
            spans.push(Span::styled(" ", theme::muted_style()));
            spans.push(Span::styled(
                invocation.server.clone(),
                theme::tool_name_style(),
            ));
            spans.push(Span::styled(".", theme::body_style()));
            spans.push(Span::styled(
                invocation.tool.clone(),
                theme::tool_name_style(),
            ));
            spans.push(Span::styled("(", theme::body_style()));
            spans.push(Span::styled(
                invocation.arguments.clone(),
                theme::muted_style(),
            ));
            spans.push(Span::styled(")", theme::body_style()));
        }
    }
}

pub(super) fn activity_verb_style(status: ToolStatus) -> Style {
    if status.is_error() {
        theme::error_style()
    } else {
        theme::tool_name_style()
    }
}

pub(super) fn mark_first_tool_body_line(lines: &mut [Line<'static>]) {
    for line in lines {
        if replace_leading_prefix(line, TOOL_BODY_PREFIX, TOOL_BODY_START_PREFIX) {
            break;
        }
    }
}

fn replace_leading_prefix(line: &mut Line<'static>, from: &str, to: &str) -> bool {
    let Some(span) = line.spans.first_mut() else {
        return false;
    };
    if span.content.as_ref() != from {
        return false;
    }
    span.content = to.to_string().into();
    true
}

pub(super) fn styled_body_lines(
    line: &Line<'_>,
    width: u16,
    continuation_indent: Option<usize>,
) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    if line.spans.is_empty() {
        return vec![Line::from(Span::styled(
            TOOL_BODY_PREFIX,
            theme::block_border_style(),
        ))];
    }

    let indent = continuation_indent.unwrap_or_else(|| {
        let text = line
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        tool_body_continuation_indent(&text)
    });
    let wrapped = wrap::adaptive_wrap_line(
        line,
        &WrapOptions::new(content_width).subsequent_indent(" ".repeat(indent)),
    );
    wrapped
        .into_iter()
        .map(|wrapped_line| {
            prefixed_line(
                Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
                wrapped_line,
            )
        })
        .collect()
}

pub(in crate::ui::transcript::tool) fn tool_truncation_line() -> Line<'static> {
    tool_footer_line("ctrl+t to see the full output")
}

pub(in crate::ui::transcript::tool) fn tool_clipped_lines(
    artifact_path: Option<&Path>,
    width: u16,
) -> Vec<Line<'static>> {
    let Some(path) = artifact_path else {
        return vec![tool_footer_line("output clipped for terminal")];
    };
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return vec![tool_footer_line("output clipped for terminal")];
    };
    let text = format!("output clipped; full raw output: {}", path.display());
    wrap::adaptive_wrap_line(
        &Line::from(Span::styled(text, theme::muted_style())),
        &WrapOptions::new(content_width),
    )
    .into_iter()
    .map(|line| {
        prefixed_line(
            Span::styled(TOOL_FOOTER_PREFIX, theme::block_border_style()),
            line,
        )
    })
    .collect()
}

pub(in crate::ui::transcript::tool) fn tool_footer_line(text: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_FOOTER_PREFIX, theme::block_border_style()),
        Span::styled(text.to_string(), theme::muted_style()),
    ])
}

pub(super) fn tool_status_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Preparing | ToolStatus::Running => theme::running_style(),
        ToolStatus::Done => theme::tool_name_style(),
        ToolStatus::Error | ToolStatus::Interrupted => theme::error_style(),
    }
}

pub(super) fn tool_title_style(status: ToolStatus, style: ToolHeadingTitleStyle) -> Style {
    match style {
        ToolHeadingTitleStyle::Activity => activity_verb_style(status),
        ToolHeadingTitleStyle::Plain => {
            if status.is_error() {
                theme::error_style()
            } else {
                theme::body_style()
            }
        }
    }
}

pub(super) fn tool_lead_style() -> Style {
    theme::tool_lead_style()
}
