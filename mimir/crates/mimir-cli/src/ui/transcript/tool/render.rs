use std::path::Path;

use cersei::tools::ToolDisplayKind;
use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::state::{ToolCall, ToolStatus};

use super::super::super::{
    highlight,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::super::formatting::{
    DiffLineKind, classify_diff_line, diff_continuation_indent, first_diff_path,
    looks_like_unified_diff, normalize_tool_output_line, parse_numbered_line,
    parse_pipe_numbered_line, prefixed_line, tool_body_continuation_indent,
};
use super::metadata::tool_path;
use super::presentation::ToolHeading;

const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const TOOL_HEADER_PREFIX: &str = "● ";
const TOOL_LEAD_PREFIX: &str = "  ";
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_FOOTER_PREFIX: &str = "  └ ";
const TOOL_LEAD_RESERVED_COLS: u16 = 2;
const TOOL_BODY_RESERVED_COLS: u16 = 4;
const DIFF_GUTTER_MIN_WIDTH: u16 = 56;

pub(super) fn tool_output_lines(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    content: &str,
    width: u16,
) -> Vec<Line<'static>> {
    if kind == ToolDisplayKind::FileOpen {
        return read_output_lines(content, tool_path(tool), width);
    }
    if kind == ToolDisplayKind::FileChange || looks_like_unified_diff(content) {
        let lang = diff_language(tool, content);
        return diff_output_lines(content, lang.as_deref(), width);
    }
    if kind == ToolDisplayKind::Codebase {
        return codebase_output_lines(content, width);
    }
    plain_output_lines(content, width)
}

fn read_output_lines(content: &str, path: Option<&str>, width: u16) -> Vec<Line<'static>> {
    let parsed = content
        .lines()
        .map(normalize_tool_output_line)
        .map(|line| parse_numbered_line(&line).unwrap_or_else(|| (String::new(), line)))
        .collect::<Vec<_>>();

    let lang = path.and_then(lang_for_path);
    highlighted_code_body_lines(&parsed, lang, width)
}

fn source_output_lines(content: &str, lang: Option<&str>, width: u16) -> Vec<Line<'static>> {
    let parsed = content
        .lines()
        .map(normalize_tool_output_line)
        .map(|line| parse_pipe_numbered_line(&line).unwrap_or_else(|| (String::new(), line)))
        .collect::<Vec<_>>();

    highlighted_code_body_lines(&parsed, lang, width)
}

fn highlighted_code_body_lines(
    parsed: &[(String, String)],
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let code = parsed
        .iter()
        .map(|(_, code)| code.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let highlighted =
        lang.and_then(|language| highlight::highlight_code_to_styled_spans(&code, language));

    let mut lines = Vec::new();
    for (index, (gutter, code)) in parsed.iter().enumerate() {
        let mut spans = Vec::new();
        if !gutter.is_empty() {
            spans.push(Span::styled(gutter.clone(), theme::muted_style()));
        }
        if let Some(highlighted_line) = highlighted.as_ref().and_then(|lines| lines.get(index)) {
            spans.extend(highlighted_line.clone());
        } else {
            spans.push(Span::styled(code.clone(), theme::body_style()));
        }
        lines.extend(styled_body_lines(
            &Line::from(spans),
            width,
            Some(gutter.chars().count()),
        ));
    }
    lines
}

fn codebase_output_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut source = Vec::new();
    let mut in_source = false;
    let mut source_path: Option<String> = None;

    for raw_line in content.lines() {
        let normalized = normalize_tool_output_line(raw_line);
        if in_source {
            source.push(normalized);
            continue;
        }
        if normalized == "source:" {
            lines.extend(semantic_body_lines("source", "", width));
            in_source = true;
            continue;
        }
        if let Some(file_span) = normalized.strip_prefix("file: ") {
            source_path = Some(path_from_file_span(file_span).to_string());
        }
        lines.extend(codebase_semantic_line(&normalized, width));
    }

    if !source.is_empty() {
        let source = source.join("\n");
        let lang = source_path.as_deref().and_then(lang_for_path);
        lines.extend(source_output_lines(&source, lang, width));
    }
    lines
}

fn codebase_semantic_line(line: &str, width: u16) -> Vec<Line<'static>> {
    if let Some((label, value)) = semantic_field(line) {
        return semantic_body_lines(label, value, width);
    }
    if matches!(line, "Callers:" | "Callees:") {
        return styled_body_lines(
            &Line::from(Span::styled(line.to_string(), semantic_label_style())),
            width,
            Some(line.chars().count()),
        );
    }
    if line.ends_with('.')
        && line[..line.len().saturating_sub(1)]
            .chars()
            .all(|ch| ch.is_ascii_digit())
    {
        return styled_body_lines(
            &Line::from(Span::styled(line.to_string(), semantic_label_style())),
            width,
            Some(line.chars().count()),
        );
    }
    styled_body_lines(
        &Line::from(Span::styled(line.to_string(), theme::body_style())),
        width,
        Some(tool_body_continuation_indent(line)),
    )
}

fn semantic_field(line: &str) -> Option<(&str, &str)> {
    let (label, value) = line.split_once(": ")?;
    is_semantic_label(label).then_some((label, value))
}

fn is_semantic_label(label: &str) -> bool {
    matches!(
        label,
        "name"
            | "kind"
            | "file"
            | "read"
            | "open"
            | "query"
            | "name_pattern"
            | "qn_pattern"
            | "pattern"
            | "file_pattern"
            | "path_filter"
            | "semantic_query"
            | "mode"
            | "total"
            | "shown"
            | "total_grep_matches"
            | "raw_match_count"
            | "function"
            | "direction"
            | "callers"
            | "callees"
            | "hop"
            | "match"
            | "source"
    )
}

fn semantic_body_lines(label: &str, value: &str, width: u16) -> Vec<Line<'static>> {
    let mut spans = vec![Span::styled(format!("{label}:"), semantic_label_style())];
    if !value.is_empty() {
        spans.push(Span::raw(" "));
        spans.extend(semantic_value_spans(label, value));
    }
    styled_body_lines(
        &Line::from(spans),
        width,
        Some(label.chars().count().saturating_add(2)),
    )
}

fn semantic_value_spans(label: &str, value: &str) -> Vec<Span<'static>> {
    if matches!(label, "read" | "open") {
        return command_value_spans(value);
    }
    vec![Span::styled(value.to_string(), theme::body_style())]
}

fn command_value_spans(value: &str) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    for (index, token) in value.split(' ').enumerate() {
        if index > 0 {
            spans.push(Span::raw(" "));
        }
        if let Some((param, rest)) = token.split_once('=') {
            spans.push(Span::styled(format!("{param}="), semantic_label_style()));
            spans.push(Span::styled(rest.to_string(), theme::body_style()));
        } else {
            spans.push(Span::styled(token.to_string(), theme::body_style()));
        }
    }
    spans
}

fn semantic_label_style() -> Style {
    Style::default().fg(theme::ORANGE)
}

fn diff_output_lines(content: &str, lang: Option<&str>, width: u16) -> Vec<Line<'static>> {
    let lines = parse_diff_render_lines(content);
    let gutter_width = diff_line_number_width(&lines);
    let show_gutter = gutter_width > 0 && width >= DIFF_GUTTER_MIN_WIDTH;

    lines
        .iter()
        .flat_map(|line| {
            let rendered = diff_line(line, lang, gutter_width, show_gutter);
            let continuation_indent =
                diff_render_continuation_indent(line, gutter_width, show_gutter);
            styled_body_lines(&rendered, width, Some(continuation_indent))
        })
        .collect()
}

#[derive(Debug, Clone)]
struct DiffRenderLine {
    text: String,
    kind: DiffLineKind,
    old_line: Option<usize>,
    new_line: Option<usize>,
}

fn parse_diff_render_lines(content: &str) -> Vec<DiffRenderLine> {
    let mut old_next = None;
    let mut new_next = None;

    content
        .lines()
        .map(|line| {
            let text = normalize_tool_output_line(line);
            let kind = classify_diff_line(&text);
            let (old_line, new_line) = match kind {
                DiffLineKind::Hunk => {
                    if let Some((old_start, new_start)) = parse_hunk_start(&text) {
                        old_next = Some(old_start);
                        new_next = Some(new_start);
                    }
                    (None, None)
                }
                DiffLineKind::Delete => (take_line_number(&mut old_next), None),
                DiffLineKind::Insert => (None, take_line_number(&mut new_next)),
                DiffLineKind::Context => (
                    take_line_number(&mut old_next),
                    take_line_number(&mut new_next),
                ),
                DiffLineKind::Header | DiffLineKind::Plain => (None, None),
            };

            DiffRenderLine {
                text,
                kind,
                old_line,
                new_line,
            }
        })
        .collect()
}

fn parse_hunk_start(line: &str) -> Option<(usize, usize)> {
    let mut parts = line.split_whitespace();
    (parts.next()? == "@@").then_some(())?;
    let old_range = parts.next()?.strip_prefix('-')?;
    let new_range = parts.next()?.strip_prefix('+')?;
    Some((parse_range_start(old_range)?, parse_range_start(new_range)?))
}

fn parse_range_start(range: &str) -> Option<usize> {
    range.split(',').next()?.parse().ok()
}

fn take_line_number(next: &mut Option<usize>) -> Option<usize> {
    let current = *next;
    if let Some(value) = next.as_mut() {
        *value = value.saturating_add(1);
    }
    current
}

fn diff_line_number_width(lines: &[DiffRenderLine]) -> usize {
    lines
        .iter()
        .flat_map(|line| [line.old_line, line.new_line])
        .flatten()
        .map(decimal_width)
        .max()
        .unwrap_or(0)
}

fn decimal_width(mut value: usize) -> usize {
    let mut width = 1;
    while value >= 10 {
        value /= 10;
        width += 1;
    }
    width
}

fn diff_line(
    line: &DiffRenderLine,
    lang: Option<&str>,
    gutter_width: usize,
    show_gutter: bool,
) -> Line<'static> {
    let mut spans = Vec::new();
    if show_gutter && (line.old_line.is_some() || line.new_line.is_some()) {
        spans.push(Span::styled(
            diff_gutter(line.old_line, line.new_line, gutter_width),
            theme::muted_style(),
        ));
    }

    match line.kind {
        DiffLineKind::Insert | DiffLineKind::Delete if line.text.len() > 1 => {
            let style = diff_line_style(line.kind);
            let (sign, content) = line.text.split_at(1);
            spans.push(Span::styled(sign.to_string(), style));
            if let Some(highlighted) = highlighted_single_line(content, lang) {
                spans.extend(highlighted);
            } else {
                spans.push(Span::styled(content.to_string(), style));
            }
        }
        kind => spans.push(Span::styled(line.text.clone(), diff_line_style(kind))),
    }

    Line::from(spans)
}

fn diff_render_continuation_indent(
    line: &DiffRenderLine,
    gutter_width: usize,
    show_gutter: bool,
) -> usize {
    if show_gutter && (line.old_line.is_some() || line.new_line.is_some()) {
        return diff_gutter_width(gutter_width).saturating_add(match line.kind {
            DiffLineKind::Insert | DiffLineKind::Delete | DiffLineKind::Context => 1,
            DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => 0,
        });
    }

    diff_continuation_indent(&line.text)
}

fn diff_gutter(old_line: Option<usize>, new_line: Option<usize>, width: usize) -> String {
    format!(
        "{old:>width$} {new:>width$} │ ",
        old = old_line.map_or_else(String::new, |line| line.to_string()),
        new = new_line.map_or_else(String::new, |line| line.to_string()),
    )
}

fn diff_gutter_width(line_number_width: usize) -> usize {
    line_number_width
        .saturating_mul(2)
        .saturating_add("  │ ".chars().count())
}

fn highlighted_single_line(code: &str, lang: Option<&str>) -> Option<Vec<Span<'static>>> {
    let lang = lang?;
    highlight::highlight_code_to_styled_spans(code, lang)?
        .into_iter()
        .next()
}

fn diff_line_style(kind: DiffLineKind) -> Style {
    match kind {
        DiffLineKind::Header => theme::muted_style(),
        DiffLineKind::Hunk => Style::default().fg(theme::CYAN),
        DiffLineKind::Insert => Style::default().fg(theme::GREEN),
        DiffLineKind::Delete => Style::default().fg(theme::RED),
        DiffLineKind::Context | DiffLineKind::Plain => theme::body_style(),
    }
}

fn plain_output_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    content
        .lines()
        .flat_map(|line| {
            let normalized = normalize_tool_output_line(line);
            styled_body_lines(
                &Line::from(Span::styled(normalized.clone(), theme::body_style())),
                width,
                Some(tool_body_continuation_indent(&normalized)),
            )
        })
        .collect()
}

pub(super) fn tool_header_lines(
    tool: &ToolCall,
    heading: &ToolHeading,
    width: u16,
) -> Vec<Line<'static>> {
    let mut spans = vec![Span::styled(
        TOOL_HEADER_PREFIX,
        tool_status_style(tool.status),
    )];
    spans.push(Span::styled(
        heading.title.clone(),
        tool_title_style(tool.status),
    ));

    if let Some(summary) = &heading.inline_summary {
        spans.push(Span::styled(":  ", theme::muted_style()));
        spans.push(Span::styled(summary.clone(), theme::body_style()));
    }

    wrap::adaptive_wrap_line(
        &Line::from(spans),
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    )
}

pub(super) fn tool_lead_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_LEAD_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::raw(TOOL_LEAD_PREFIX)));
            continue;
        }

        let continuation_indent = tool_body_continuation_indent(&normalized);
        let wrapped = wrap::adaptive_wrap_line(
            &Line::from(Span::styled(normalized, theme::body_style())),
            &WrapOptions::new(content_width).subsequent_indent(" ".repeat(continuation_indent)),
        );
        for wrapped_line in wrapped {
            lines.push(prefixed_line(Span::raw(TOOL_LEAD_PREFIX), wrapped_line));
        }
    }
    lines
}

fn styled_body_lines(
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

pub(super) fn tool_truncation_line() -> Line<'static> {
    tool_footer_line("Ctrl+T to see the full transcript")
}

pub(super) fn tool_clipped_line() -> Line<'static> {
    tool_footer_line("output clipped for terminal")
}

pub(super) fn tool_footer_line(text: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_FOOTER_PREFIX, theme::block_border_style()),
        Span::styled(text.to_string(), theme::muted_style()),
    ])
}

fn tool_status_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Running => theme::running_style(),
        ToolStatus::Done => theme::tool_name_style(),
        ToolStatus::Error => theme::error_style(),
    }
}

fn tool_title_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Running | ToolStatus::Error => tool_status_style(status),
        ToolStatus::Done => theme::tool_name_style(),
    }
}

fn diff_language(tool: &ToolCall, content: &str) -> Option<String> {
    tool_path(tool)
        .or_else(|| first_diff_path(content))
        .and_then(lang_for_path)
        .map(ToOwned::to_owned)
}

fn lang_for_path(path: &str) -> Option<&str> {
    Path::new(path).extension()?.to_str()
}

fn path_from_file_span(file_span: &str) -> &str {
    let Some((path, suffix)) = file_span.rsplit_once(':') else {
        return file_span;
    };
    if suffix.chars().all(|ch| ch.is_ascii_digit() || ch == '-') {
        path
    } else {
        file_span
    }
}
