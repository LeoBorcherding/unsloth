use std::path::Path;

use cersei::events::ToolResultCompaction;
use cersei::tools::todo_write::{TodoItem, TodoStatus};
use cersei::tools::{ToolDisplayKind, ToolOutputProfile, ToolResultState};
use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::state::{ToolCall, ToolStatus};

use super::super::{
    highlight,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::formatting::{
    DiffLineKind, classify_diff_line, diff_continuation_indent, first_diff_path,
    looks_like_unified_diff, normalize_tool_output_line, parse_numbered_line,
    tool_body_continuation_indent,
};

const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const TOOL_HEADER_PREFIX: &str = "● ";
const TOOL_LEAD_PREFIX: &str = "  ";
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_FOOTER_PREFIX: &str = "  └ ";
const TOOL_LEAD_RESERVED_COLS: u16 = 2;
const TOOL_BODY_RESERVED_COLS: u16 = 4;

// The normal transcript must stay compact; full transcript mode can be large,
// but still needs a hard cap so pathological tool output does not stall draws.
const PREVIEW_MAX_CHARS: usize = 600;
const PREVIEW_MAX_LINES: usize = 40;
// Shell listings can be dense; keep normal chat previews short and rely on Ctrl+T for full output.
const SHELL_PREVIEW_MAX_LINES: usize = 16;
const READ_PREVIEW_MAX_CHARS: usize = 2_000;
const READ_PREVIEW_MAX_LINES: usize = 12;
const FULL_MAX_CHARS: usize = 200_000;
const FULL_MAX_LINES: usize = 2_000;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(super) enum ToolOutputMode {
    Preview,
    Full,
}

struct ToolHeading {
    title: String,
    inline_summary: Option<String>,
}

struct ToolRenderPresentation {
    heading: ToolHeading,
    lead: Option<String>,
}

struct DisplayText {
    content: String,
    truncated: bool,
    clipped: bool,
}

#[derive(Debug, Clone, Copy)]
struct FileReadView<'a> {
    path: &'a str,
    start_line: Option<u64>,
    end_line: Option<u64>,
    total_lines: Option<u64>,
    requested_limit: Option<u64>,
}

pub(super) fn tool_lines(
    tool: &ToolCall,
    width: u16,
    output_mode: ToolOutputMode,
) -> Vec<Line<'static>> {
    let kind = tool_display_kind(tool);
    let presentation = tool_presentation(tool, kind);
    let mut lines = tool_header_lines(tool, &presentation.heading, width);

    if let Some(lead) = presentation.lead {
        lines.extend(tool_lead_lines(&lead, width));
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

fn display_text(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
) -> DisplayText {
    let raw = source_text(tool, kind);
    match output_mode {
        ToolOutputMode::Preview => {
            let (max_chars, max_lines) = preview_bounds(kind);
            bounded_text(&raw, max_chars, max_lines, false)
        }
        ToolOutputMode::Full => bounded_text(&raw, FULL_MAX_CHARS, FULL_MAX_LINES, true),
    }
}

fn preview_bounds(kind: ToolDisplayKind) -> (usize, usize) {
    if kind == ToolDisplayKind::FileOpen {
        return (READ_PREVIEW_MAX_CHARS, READ_PREVIEW_MAX_LINES);
    }
    let max_lines = if kind == ToolDisplayKind::Shell {
        SHELL_PREVIEW_MAX_LINES
    } else {
        PREVIEW_MAX_LINES
    };
    (PREVIEW_MAX_CHARS, max_lines)
}

fn source_text(tool: &ToolCall, kind: ToolDisplayKind) -> String {
    if kind == ToolDisplayKind::Todo
        && let Some(text) = todo_status_text(tool)
    {
        return text;
    }
    if kind == ToolDisplayKind::Plan && tool.status != ToolStatus::Error {
        return String::new();
    }

    let output = tool.output_full().unwrap_or_default();
    if kind == ToolDisplayKind::FileChange
        && is_apply_patch_tool(&tool.name)
        && let Some(patch) = tool.input.patch.as_deref()
    {
        if output.trim().is_empty() {
            return patch.to_string();
        }
        return format!("{patch}\n\n{output}");
    }
    output.to_string()
}

fn bounded_text(value: &str, max_chars: usize, max_lines: usize, clipped: bool) -> DisplayText {
    let mut content = String::new();
    let mut chars = 0usize;
    let mut lines = 0usize;
    let mut truncated = false;

    for line in value.lines() {
        if lines >= max_lines {
            truncated = true;
            break;
        }
        if lines > 0 {
            content.push('\n');
        }
        for ch in line.chars() {
            if chars >= max_chars {
                truncated = true;
                break;
            }
            content.push(ch);
            chars = chars.saturating_add(1);
        }
        lines = lines.saturating_add(1);
        if truncated {
            break;
        }
    }

    DisplayText {
        content,
        truncated: truncated && !clipped,
        clipped: truncated && clipped,
    }
}

fn tool_output_lines(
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

fn parse_pipe_numbered_line(line: &str) -> Option<(String, String)> {
    let bytes = line.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(|byte| *byte == b' ') {
        index = index.saturating_add(1);
    }
    let digit_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index = index.saturating_add(1);
    }
    if index == digit_start {
        return None;
    }
    while bytes.get(index).is_some_and(|byte| *byte == b' ') {
        index = index.saturating_add(1);
    }
    if bytes.get(index) != Some(&b'|') {
        return None;
    }
    index = index.saturating_add(1);
    if bytes.get(index) == Some(&b' ') {
        index = index.saturating_add(1);
    }
    Some((line[..index].to_string(), line[index..].to_string()))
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
    content
        .lines()
        .flat_map(|line| {
            let normalized = normalize_tool_output_line(line);
            let line = diff_line(&normalized, lang);
            let continuation_indent = diff_continuation_indent(&normalized);
            styled_body_lines(&line, width, Some(continuation_indent))
        })
        .collect()
}

fn diff_line(line: &str, lang: Option<&str>) -> Line<'static> {
    match classify_diff_line(line) {
        DiffLineKind::Insert | DiffLineKind::Delete if line.len() > 1 => {
            let style = diff_line_style(classify_diff_line(line));
            let (sign, content) = line.split_at(1);
            let mut spans = vec![Span::styled(sign.to_string(), style)];
            if let Some(highlighted) = highlighted_single_line(content, lang) {
                spans.extend(highlighted);
            } else {
                spans.push(Span::styled(content.to_string(), style));
            }
            Line::from(spans)
        }
        kind => Line::from(Span::styled(line.to_string(), diff_line_style(kind))),
    }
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

fn tool_header_lines(tool: &ToolCall, heading: &ToolHeading, width: u16) -> Vec<Line<'static>> {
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

fn tool_lead_lines(content: &str, width: u16) -> Vec<Line<'static>> {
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

fn prefixed_line(prefix: Span<'static>, mut line: Line<'static>) -> Line<'static> {
    let mut spans = vec![prefix];
    spans.append(&mut line.spans);
    Line::from(spans).style(theme::body_style())
}

fn tool_truncation_line() -> Line<'static> {
    tool_footer_line("Ctrl+T to see the full transcript")
}

fn tool_clipped_line() -> Line<'static> {
    tool_footer_line("output clipped for terminal")
}

fn tool_footer_line(text: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_FOOTER_PREFIX, theme::block_border_style()),
        Span::styled(text.to_string(), theme::muted_style()),
    ])
}

fn model_visibility_notes(tool: &ToolCall, kind: ToolDisplayKind) -> Vec<String> {
    let mut notes = Vec::new();
    if kind == ToolDisplayKind::FileOpen && tool.status != ToolStatus::Error {
        notes.extend(file_read_visibility_notes(tool));
    }
    notes.extend(tool.model_compactions.iter().map(compaction_note));
    notes
}

fn file_read_visibility_notes(tool: &ToolCall) -> Vec<String> {
    let Some(view) = file_read_view(tool) else {
        return Vec::new();
    };
    let Some(start) = view.start_line else {
        return Vec::new();
    };
    let Some(end) = view.end_line else {
        return Vec::new();
    };

    let mut notes = vec![match view.total_lines {
        Some(total) => format!(
            "read returned: lines {}-{} of {}",
            format_count(start),
            format_count(end),
            format_count(total)
        ),
        None => format!(
            "read returned: lines {}-{}",
            format_count(start),
            format_count(end)
        ),
    }];

    if view.requested_limit != Some(0)
        && let Some(total) = view.total_lines
        && end < total
    {
        notes.push(format!("read more: use offset={end} to continue"));
    }
    notes
}

fn compaction_note(compaction: &ToolResultCompaction) -> String {
    format!(
        "sent compacted: {} -> {} before model",
        compact_bytes(compaction.original_bytes),
        compact_bytes(compaction.compacted_bytes)
    )
}

fn compact_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000 {
        return compact_decimal(bytes, 1_000_000, "MB");
    }
    if bytes >= 1_000 {
        return compact_decimal(bytes, 1_000, "KB");
    }
    format!("{bytes}B")
}

fn compact_decimal(value: u64, unit: u64, suffix: &str) -> String {
    let whole = value / unit;
    let tenth = (value % unit) / (unit / 10);
    if tenth == 0 {
        format!("{whole}{suffix}")
    } else {
        format!("{whole}.{tenth}{suffix}")
    }
}

fn format_count(value: u64) -> String {
    let digits = value.to_string();
    let mut formatted = String::new();
    for (index, ch) in digits.chars().rev().enumerate() {
        if index > 0 && index % 3 == 0 {
            formatted.push(',');
        }
        formatted.push(ch);
    }
    formatted.chars().rev().collect()
}

fn tool_display_kind(tool: &ToolCall) -> ToolDisplayKind {
    tool.presentation.display_kind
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

fn tool_presentation(tool: &ToolCall, kind: ToolDisplayKind) -> ToolRenderPresentation {
    match kind {
        ToolDisplayKind::Shell | ToolDisplayKind::Generic => ToolRenderPresentation {
            heading: ToolHeading {
                title: tool.name.clone(),
                inline_summary: non_empty_summary(tool),
            },
            lead: None,
        },
        ToolDisplayKind::Web => ToolRenderPresentation {
            heading: web_heading(tool),
            lead: None,
        },
        ToolDisplayKind::Codebase => ToolRenderPresentation {
            heading: codebase_heading(tool),
            lead: codebase_lead(tool),
        },
        ToolDisplayKind::FileOpen => ToolRenderPresentation {
            heading: ToolHeading {
                title: "Opened file".to_string(),
                inline_summary: None,
            },
            lead: read_lead(tool),
        },
        ToolDisplayKind::FileChange => ToolRenderPresentation {
            heading: ToolHeading {
                title: file_change_title(&tool.name).to_string(),
                inline_summary: None,
            },
            lead: file_change_lead(tool),
        },
        ToolDisplayKind::FileSearch => ToolRenderPresentation {
            heading: ToolHeading {
                title: file_search_title(tool),
                inline_summary: None,
            },
            lead: file_search_lead(tool),
        },
        ToolDisplayKind::Todo => ToolRenderPresentation {
            heading: ToolHeading {
                title: tool.name.clone(),
                inline_summary: todo_inline_summary(tool).or_else(|| non_empty_summary(tool)),
            },
            lead: None,
        },
        ToolDisplayKind::Plan => ToolRenderPresentation {
            heading: ToolHeading {
                title: if tool.status == ToolStatus::Error {
                    tool.name.clone()
                } else {
                    "Submitted plan".to_string()
                },
                inline_summary: tool
                    .input
                    .plan_name
                    .clone()
                    .or_else(|| non_empty_summary(tool)),
            },
            lead: None,
        },
    }
}

fn codebase_heading(tool: &ToolCall) -> ToolHeading {
    ToolHeading {
        title: codebase_title(tool).to_string(),
        inline_summary: non_empty_summary(tool),
    }
}

fn codebase_title(tool: &ToolCall) -> &'static str {
    match tool.name.to_ascii_lowercase().as_str() {
        "find_code" if tool.status == ToolStatus::Running => "Searching code graph",
        "find_code" => "Searched code graph",
        "search_text" if tool.status == ToolStatus::Running => "Searching text",
        "search_text" => "Searched text",
        "open_symbol" if tool.status == ToolStatus::Running => "Opening symbol",
        "open_symbol" => "Opened symbol",
        "trace_symbol" if tool.status == ToolStatus::Running => "Tracing symbol",
        "trace_symbol" => "Traced symbol",
        _ => "Codebase tool",
    }
}

fn codebase_lead(tool: &ToolCall) -> Option<String> {
    (tool.status == ToolStatus::Error).then(|| tool.name.clone())
}

fn non_empty_summary(tool: &ToolCall) -> Option<String> {
    if tool.input.summary.is_empty() {
        None
    } else {
        Some(tool.input.summary.clone())
    }
}

fn file_change_title(name: &str) -> &'static str {
    match name.to_ascii_lowercase().as_str() {
        "write" => "Wrote file",
        "applypatch" | "apply_patch" => "Applied patch",
        _ => "Edited file",
    }
}

fn web_heading(tool: &ToolCall) -> ToolHeading {
    match tool.name.to_ascii_lowercase().as_str() {
        "webfetch" => ToolHeading {
            title: if tool.status == ToolStatus::Running {
                "Fetching URL".to_string()
            } else {
                "Fetched URL".to_string()
            },
            inline_summary: tool.input.url.clone().or_else(|| non_empty_summary(tool)),
        },
        "websearch" | "exasearch" => ToolHeading {
            title: web_search_title(tool),
            inline_summary: None,
        },
        _ => ToolHeading {
            title: tool.name.clone(),
            inline_summary: non_empty_summary(tool),
        },
    }
}

fn web_search_title(tool: &ToolCall) -> String {
    let verb = if tool.status == ToolStatus::Running {
        "Searching web for"
    } else {
        "Searched web for"
    };
    tool.input
        .query
        .as_deref()
        .map_or_else(|| verb.to_string(), |query| format!("{verb} \"{query}\""))
}

fn file_search_title(tool: &ToolCall) -> String {
    if is_glob_tool(&tool.name) {
        return glob_title(tool);
    }

    let summary = tool
        .input
        .pattern
        .clone()
        .or_else(|| tool.input.query.clone())
        .or_else(|| non_empty_summary(tool));
    let verb = if tool.status == ToolStatus::Running {
        "Searching"
    } else if tool_result_is_no_matches(tool) {
        "No matches for"
    } else {
        "Searched"
    };
    summary.as_deref().map_or_else(
        || format!("{verb} files"),
        |summary| format!("{verb} \"{summary}\""),
    )
}

fn glob_title(tool: &ToolCall) -> String {
    let pattern = tool
        .input
        .pattern
        .clone()
        .or_else(|| non_empty_summary(tool));
    let title = if tool.status == ToolStatus::Running {
        "Matching files for"
    } else if tool_result_is_no_matches(tool) {
        "No files matched"
    } else {
        "Matched files for"
    };
    pattern.as_deref().map_or_else(
        || title.to_string(),
        |pattern| format!("{title} \"{pattern}\""),
    )
}

fn read_lead(tool: &ToolCall) -> Option<String> {
    let view = file_read_view(tool);
    let path = tool_path(tool)
        .or_else(|| view.map(|view| view.path))
        .map(ToOwned::to_owned)?;
    let mut lead = match read_line_range(tool) {
        Some((start, end)) => match view.and_then(|view| view.total_lines) {
            Some(total) => format!("{path} [{start} – {end} of {}]", format_count(total)),
            None => format!("{path} [{start} – {end}]"),
        },
        None => path,
    };
    if !tool.model_compactions.is_empty() {
        lead.push_str(" · compacted");
    }
    Some(lead)
}

fn read_line_range(tool: &ToolCall) -> Option<(usize, usize)> {
    profile_line_range(tool)
        .or_else(|| numbered_output_range(tool.output_full().unwrap_or_default()))
        .or_else(|| argument_line_range(tool))
}

fn file_read_view(tool: &ToolCall) -> Option<FileReadView<'_>> {
    match tool.output_profile.as_ref()? {
        ToolOutputProfile::FileRead {
            path,
            start_line,
            end_line,
            total_lines,
            requested_limit,
            ..
        } => Some(FileReadView {
            path,
            start_line: *start_line,
            end_line: *end_line,
            total_lines: *total_lines,
            requested_limit: *requested_limit,
        }),
        ToolOutputProfile::Generic | ToolOutputProfile::Retrieval(_) => None,
    }
}

fn profile_line_range(tool: &ToolCall) -> Option<(usize, usize)> {
    let view = file_read_view(tool)?;
    Some((
        usize::try_from(view.start_line?).ok()?,
        usize::try_from(view.end_line?).ok()?,
    ))
}

fn numbered_output_range(output: &str) -> Option<(usize, usize)> {
    let mut first = None;
    let mut last = None;
    for line in output.lines() {
        let Some((gutter, _)) = parse_numbered_line(&normalize_tool_output_line(line)) else {
            continue;
        };
        let Ok(number) = gutter.trim().parse::<usize>() else {
            continue;
        };
        first.get_or_insert(number);
        last = Some(number);
    }

    Some((first?, last?))
}

fn argument_line_range(tool: &ToolCall) -> Option<(usize, usize)> {
    let offset = tool.input.offset?;
    let limit = tool.input.limit?;
    if limit == 0 {
        return None;
    }
    let start = offset.saturating_add(1);
    Some((start, offset.saturating_add(limit)))
}

fn file_change_lead(tool: &ToolCall) -> Option<String> {
    if is_apply_patch_tool(&tool.name) && tool.input.patch.is_some() {
        return match tool.input.patch_paths.len() {
            0 => non_empty_summary(tool),
            1 => tool.input.patch_paths.first().cloned(),
            len => Some(format!("{len} files")),
        };
    }

    tool_path(tool).map(ToOwned::to_owned)
}

fn file_search_lead(tool: &ToolCall) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(path) = tool.input.search_path.as_deref() {
        parts.push(format!("in {path}"));
    }
    if let Some(glob) = tool.input.glob.as_deref() {
        parts.push(glob.to_string());
    }

    (!parts.is_empty()).then(|| parts.join(" • "))
}

fn todo_inline_summary(tool: &ToolCall) -> Option<String> {
    let todos = tool.input.todos.as_deref()?;
    if let Some(todo) = first_todo_with_status(todos, TodoStatus::InProgress) {
        return Some(format!("→ {}", todo.content));
    }
    if let Some(todo) = first_todo_with_status(todos, TodoStatus::Pending) {
        return Some(format!("○ {}", todo.content));
    }
    if let Some(todo) = first_todo_with_status(todos, TodoStatus::Cancelled) {
        return Some(format!("⊘ {}", todo.content));
    }
    todos.last().map(|todo| format!("✓ {}", todo.content))
}

fn todo_status_text(tool: &ToolCall) -> Option<String> {
    if tool.status == ToolStatus::Error {
        return tool
            .output_full()
            .map(str::trim)
            .filter(|output| !output.is_empty())
            .map(ToOwned::to_owned);
    }

    let todos = tool.input.todos.as_deref()?;
    if todos
        .iter()
        .any(|todo| todo.status == TodoStatus::InProgress)
    {
        return Some("◐ in progress".to_string());
    }
    if todos.iter().any(|todo| todo.status == TodoStatus::Pending) {
        return Some("○ pending".to_string());
    }
    if todos
        .iter()
        .all(|todo| todo.status == TodoStatus::Cancelled)
    {
        return Some("⊘ cancelled".to_string());
    }
    (!todos.is_empty()).then(|| "✓ completed".to_string())
}

fn first_todo_with_status(todos: &[TodoItem], status: TodoStatus) -> Option<&TodoItem> {
    todos.iter().find(|todo| todo.status == status)
}

fn is_glob_tool(name: &str) -> bool {
    name.eq_ignore_ascii_case("glob")
}

fn tool_result_is_no_matches(tool: &ToolCall) -> bool {
    tool.presentation.result_state == ToolResultState::NoMatches
}

fn is_apply_patch_tool(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "applypatch" | "apply_patch"
    )
}

fn tool_path(tool: &ToolCall) -> Option<&str> {
    tool.input
        .path
        .as_deref()
        .or_else(|| (!tool.input.summary.is_empty()).then_some(tool.input.summary.as_str()))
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

#[cfg(test)]
mod tests {
    use cersei::events::ToolResultCompactionStage;
    use cersei::tools::{ToolDisplayKind, ToolPresentation as SdkToolPresentation};
    use serde_json::json;

    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    fn tool(name: &str, summary: &str, output: Option<&str>) -> ToolCall {
        let input = if summary.is_empty() {
            serde_json::Value::Null
        } else {
            json!({ "command": summary })
        };
        tool_with_input(name, input, output)
    }

    #[expect(
        clippy::needless_pass_by_value,
        reason = "test helper accepts inline json! values for readable fixtures"
    )]
    fn tool_with_input(name: &str, input: serde_json::Value, output: Option<&str>) -> ToolCall {
        let mut tool = ToolCall::running(
            "tool-1",
            name,
            &input,
            SdkToolPresentation::new(ToolDisplayKind::for_tool_name(name)),
        );
        tool.status = ToolStatus::Done;
        if let Some(output) = output {
            tool.output_full = Some(output.to_string());
        }
        tool
    }

    fn no_match_tool(mut tool: ToolCall) -> ToolCall {
        tool.presentation = SdkToolPresentation::no_matches(ToolDisplayKind::FileSearch);
        tool
    }

    #[test]
    fn tool_status_block_uses_mimir_header_and_body() {
        let mut tool = tool("Bash", "cargo test", Some("ok"));
        tool.duration_ms = Some(12);

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Bash:  cargo test");
        assert_eq!(rendered[1], "  │ ok");
        assert!(!rendered[0].contains('✓'));
        assert!(!rendered[0].contains("12ms"));
    }

    #[test]
    fn todowrite_output_uses_active_todo_summary() {
        let tool = tool_with_input(
            "TodoWrite",
            json!({
                "todos": [
                    {
                        "content": "Map repository",
                        "status": "completed",
                        "activeForm": "Mapping repository"
                    },
                    {
                        "content": "Inspect Python package",
                        "status": "in_progress",
                        "activeForm": "Inspecting Python package"
                    }
                ]
            }),
            Some("Todos updated (2 items):\n1. [x] Map repository\n2. [>] Inspect Python package"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● TodoWrite:  → Inspect Python package");
        assert_eq!(rendered[1], "  │ ◐ in progress");
        assert!(!rendered.iter().any(|line| line.contains("Todos updated")));
    }

    #[test]
    fn todowrite_completed_output_is_compact() {
        let tool = tool_with_input(
            "TodoWrite",
            json!({
                "todos": [
                    {
                        "content": "Summarize findings",
                        "status": "completed",
                        "activeForm": "Summarizing findings"
                    }
                ]
            }),
            Some("Todos updated (1 items):\n1. [x] Summarize findings"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● TodoWrite:  ✓ Summarize findings");
        assert_eq!(rendered[1], "  │ ✓ completed");
    }

    #[test]
    fn submit_plan_output_is_compact() {
        let tool = tool_with_input(
            "SubmitPlan",
            json!({
                "name": "Structured plan",
                "proposal": [
                    {"title": "Requirements", "body": "A long requirements section"},
                    {"title": "Technical Design", "body": "A long technical design section"}
                ],
                "delivery_plan": [
                    {"title": "Stage one", "body": "Implement the tool"},
                    {"title": "Stage two", "body": "Verify the flow"}
                ]
            }),
            Some("Plan submitted: Structured plan\nTabs: 2\nDelivery stages: 2"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered, vec!["● Submitted plan:  Structured plan"]);
        assert!(!rendered.iter().any(|line| line.contains("Plan submitted")));
        assert!(!rendered.iter().any(|line| line.contains("requirements")));
    }

    #[test]
    fn failed_submit_plan_keeps_tool_name_and_error_output() {
        let mut tool = tool_with_input(
            "SubmitPlan",
            json!({
                "name": "Structured plan",
                "proposal": [{"body": "Missing a title"}],
                "delivery_plan": [{"title": "Verify", "body": "Run tests"}]
            }),
            Some("Invalid SubmitPlan input: missing field `title`"),
        );
        tool.status = ToolStatus::Error;

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● SubmitPlan:  Structured plan");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Invalid SubmitPlan input"))
        );
        assert!(!rendered.iter().any(|line| line.contains("Submitted plan")));
    }

    #[test]
    fn read_output_uses_muted_line_gutter_and_highlighted_code() {
        let tool = tool_with_input(
            "Read",
            json!({ "file_path": "src/lib.rs" }),
            Some("7  fn main() {}"),
        );

        let lines = tool_lines(&tool, 80, ToolOutputMode::Full);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Opened file");
        assert_eq!(rendered[1], "  src/lib.rs [7 – 7]");
        assert_eq!(rendered[2], "  │ 7  fn main() {}");
        assert_eq!(lines[2].spans[1].style.fg, Some(theme::MUTED_TEXT));
        assert!(
            lines[2]
                .spans
                .iter()
                .skip(2)
                .any(|span| span.style.fg.is_some())
        );
    }

    #[test]
    fn read_preview_shows_highlighted_snippet_and_total_range() {
        let mut tool = tool_with_input(
            "Read",
            json!({ "file_path": "big-file.ts", "offset": 0, "limit": 700 }),
            Some("1  const x = 1;\n2  const y = 2;"),
        );
        tool.output_profile = Some(ToolOutputProfile::FileRead {
            path: "/abs/big-file.ts".to_string(),
            start_line: Some(1),
            end_line: Some(700),
            total_lines: Some(5_000),
            lines_returned: Some(700),
            requested_offset: Some(0),
            requested_limit: Some(700),
        });

        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let first_code_line = lines
            .iter()
            .find(|line| line_text(line).contains("const x"))
            .expect("preview should include highlighted code");

        assert_eq!(rendered[0], "● Opened file");
        assert_eq!(rendered[1], "  big-file.ts [1 – 700 of 5,000]");
        assert!(rendered.iter().any(|line| line == "  │ 1  const x = 1;"));
        assert!(rendered.iter().any(|line| line == "  │ 2  const y = 2;"));
        assert!(
            first_code_line
                .spans
                .iter()
                .skip(2)
                .any(|span| span.style.fg.is_some())
        );
    }

    #[test]
    fn read_full_output_shows_model_visibility_notes() {
        let mut tool = tool_with_input(
            "Read",
            json!({ "file_path": "big-file.ts", "offset": 0, "limit": 700 }),
            Some("1  const x = 1;"),
        );
        tool.output_profile = Some(ToolOutputProfile::FileRead {
            path: "/abs/big-file.ts".to_string(),
            start_line: Some(1),
            end_line: Some(700),
            total_lines: Some(5_000),
            lines_returned: Some(700),
            requested_offset: Some(0),
            requested_limit: Some(700),
        });

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line == "  │ 1  const x = 1;"));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("read returned: lines 1-700 of 5,000"))
        );
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("read more: use offset=700 to continue"))
        );
    }

    #[test]
    fn full_output_shows_model_compaction_note() {
        let mut tool = tool("Bash", "run", Some("short"));
        tool.add_model_compaction(
            ToolResultCompaction::new(
                ToolResultCompactionStage::PreContextCap,
                "Bash",
                12_000,
                1_200,
                "generic-line-cap",
                "generic",
            )
            .with_tool_call_id("tool-1"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line.contains("sent compacted: 12KB -> 1.2KB before model"))
        );
    }

    #[test]
    fn read_preview_shows_only_short_returned_snippet() {
        let output = (1..=20)
            .map(|line| format!("{line}  const value{line} = {line};"))
            .collect::<Vec<_>>()
            .join("\n");
        let tool = tool_with_input(
            "Read",
            json!({ "file_path": "src/lib.ts", "offset": 0, "limit": 20 }),
            Some(&output),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.contains("value12")));
        assert!(!rendered.iter().any(|line| line.contains("value13")));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Ctrl+T to see the full transcript"))
        );
    }

    #[test]
    fn read_lead_uses_offset_and_limit_range_when_output_has_no_numbers() {
        let tool = tool_with_input(
            "Read",
            json!({
                "file_path": "pyproject.toml",
                "offset": 0,
                "limit": 120
            }),
            None,
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Opened file");
        assert_eq!(rendered[1], "  pyproject.toml [1 – 120]");
    }

    #[test]
    fn read_lead_uses_one_based_nonzero_offset_range() {
        let tool = tool_with_input(
            "Read",
            json!({
                "file_path": "src/lib.rs",
                "offset": 10,
                "limit": 20
            }),
            None,
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[1], "  src/lib.rs [11 – 30]");
    }

    #[test]
    fn read_lead_keeps_path_only_without_range_data() {
        let tool = tool_with_input("Read", json!({ "file_path": "src/lib.rs" }), None);

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[1], "  src/lib.rs");
    }

    #[test]
    fn numbered_read_output_wraps_under_content_column() {
        let tool = tool_with_input(
            "Read",
            json!({ "file_path": "src/lib.rs" }),
            Some("7  a very long line that wraps cleanly"),
        );

        let rendered = tool_lines(&tool, 24, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[2], "  │ 7  a very long");
        assert_eq!(rendered[3], "  │    line that wraps");
        assert_eq!(rendered[4], "  │    cleanly");
    }

    #[test]
    fn edit_output_uses_diff_styles() {
        let diff = "The file src/main.rs has been updated.\n--- old\n+++ new\n@@ -1 +1 @@\n-removed\n+added";
        let tool = tool_with_input("Edit", json!({ "file_path": "src/main.rs" }), Some(diff));

        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let removed = lines
            .iter()
            .find(|line| line_text(line).contains("-removed"))
            .expect("deletion line should render");
        let added = lines
            .iter()
            .find(|line| line_text(line).contains("+added"))
            .expect("addition line should render");

        assert_eq!(rendered[1], "  src/main.rs");
        assert_eq!(removed.spans[1].style.fg, Some(theme::RED));
        assert_eq!(added.spans[1].style.fg, Some(theme::GREEN));
    }

    #[test]
    fn apply_patch_renders_patch_argument_as_diff() {
        let tool = tool_with_input(
            "ApplyPatch",
            json!({
                "patch": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n"
            }),
            Some("Patch applied to 1 file(s):\n  README.md"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.contains("--- a/README.md")));
        assert!(rendered.iter().any(|line| line.contains("+new")));
        assert!(rendered.iter().any(|line| line.contains("Patch applied")));
    }

    #[test]
    fn apply_patch_lead_is_plural_for_multi_file_patch() {
        let tool = tool_with_input(
            "ApplyPatch",
            json!({
                "patch": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n--- a/Cargo.toml\n+++ b/Cargo.toml\n@@ -1 +1 @@\n-old\n+new\n"
            }),
            Some("Patch applied to 2 file(s):\n  README.md\n  Cargo.toml"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[1], "  2 files");
    }

    #[test]
    fn plain_bash_output_does_not_use_diff_kind_for_plus_text() {
        let tool = tool("Bash", "printf", Some("+ not a diff"));

        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview);

        assert_eq!(lines[1].spans[1].style.fg, Some(theme::TEXT));
    }

    #[test]
    fn shell_preview_uses_tighter_line_cap() {
        let output = (0..30)
            .map(|index| format!("line-{index}"))
            .collect::<Vec<_>>()
            .join("\n");
        let tool = tool("Bash", "ls -R", Some(&output));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line == "  │ line-15"));
        assert!(!rendered.iter().any(|line| line == "  │ line-16"));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Ctrl+T to see the full transcript"))
        );
    }

    #[test]
    fn grep_no_matches_uses_no_matches_heading() {
        let tool = no_match_tool(tool_with_input(
            "Grep",
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        ));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No matches for \"auto dream\"");
    }

    #[test]
    fn grep_no_matches_text_without_metadata_uses_normal_heading() {
        let tool = tool_with_input(
            "Grep",
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Searched \"auto dream\"");
    }

    #[test]
    fn sdk_display_kind_drives_search_rendering_for_unknown_tool_name() {
        let tool = no_match_tool(tool_with_input(
            "SearchInternal",
            json!({ "pattern": "auto dream" }),
            Some("No matches found."),
        ));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No matches for \"auto dream\"");
    }

    #[test]
    fn shell_full_output_keeps_lines_beyond_preview_cap() {
        let output = (0..30)
            .map(|index| format!("line-{index}"))
            .collect::<Vec<_>>()
            .join("\n");
        let tool = tool("Bash", "ls -R", Some(&output));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line == "  │ line-29"));
        assert!(
            !rendered
                .iter()
                .any(|line| line.contains("output clipped for terminal"))
        );
    }

    #[test]
    fn file_search_header_describes_no_match_result() {
        let tool = no_match_tool(tool("Grep", "auto dream", Some("No matches found.")));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No matches for \"auto dream\"");
        assert_eq!(rendered[1], "  │ No matches found.");
    }

    #[test]
    fn grep_search_lead_shows_path_and_glob_metadata() {
        let tool = tool_with_input(
            "Grep",
            json!({
                "pattern": "AutoDream",
                "path": "crates",
                "glob": "*.rs"
            }),
            Some("crates/x.rs:10:AutoDream"),
        );

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Searched \"AutoDream\"");
        assert_eq!(rendered[1], "  in crates • *.rs");
    }

    #[test]
    fn glob_header_describes_pattern_matching() {
        let tool = no_match_tool(tool_with_input(
            "Glob",
            json!({ "pattern": "**/*.rs" }),
            Some("No files matched the pattern."),
        ));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● No files matched \"**/*.rs\"");
        assert_eq!(rendered[1], "  │ No files matched the pattern.");
    }

    #[test]
    fn web_tools_get_specific_titles() {
        let fetch = tool_with_input(
            "WebFetch",
            json!({ "url": "https://example.com" }),
            Some("Example"),
        );
        let search = tool_with_input("WebSearch", json!({ "query": "rust tui" }), Some("result"));

        let fetch_rendered = tool_lines(&fetch, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        let search_rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(fetch_rendered[0], "● Fetched URL:  https://example.com");
        assert_eq!(search_rendered[0], "● Searched web for \"rust tui\"");
    }

    #[test]
    fn codebase_tools_get_specific_titles() {
        let find = tool_with_input(
            "find_code",
            json!({ "query": "provider routing" }),
            Some("find_code: query=\"provider routing\""),
        );
        let open = tool_with_input(
            "open_symbol",
            json!({ "qualified_name": "crate::provider::Router" }),
            Some("open_symbol: Router [Struct] src/provider.rs:10-20"),
        );
        let trace = tool_with_input(
            "trace_symbol",
            json!({ "function_name": "build_agent" }),
            Some("trace_symbol: build_agent (calls, both)."),
        );
        let search = tool_with_input(
            "search_text",
            json!({ "pattern": "connection refused" }),
            Some("search_text: pattern=\"connection refused\""),
        );

        let find_rendered = tool_lines(&find, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        let open_rendered = tool_lines(&open, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        let trace_rendered = tool_lines(&trace, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        let search_rendered = tool_lines(&search, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(find_rendered[0], "● Searched code graph:  provider routing");
        assert_eq!(
            open_rendered[0],
            "● Opened symbol:  crate::provider::Router"
        );
        assert_eq!(trace_rendered[0], "● Traced symbol:  build_agent");
        assert_eq!(search_rendered[0], "● Searched text:  connection refused");
    }

    #[test]
    fn codebase_open_symbol_renders_source_without_fences() {
        let tool = tool_with_input(
            "open_symbol",
            json!({ "qualified_name": "project.src.widget.Widget" }),
            Some(
                "Opened symbol\nname: Widget\nkind: Function\nfile: /repo/src/widget.rs:10-11\nread: Read file_path=\"/repo/src/widget.rs\" offset=9 limit=2\nopen: open_symbol qualified_name=\"project.src.widget.Widget\"\nsource:\n  10 | pub fn widget() {}\n  11 | ",
            ),
        );

        let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let name_line = lines
            .iter()
            .find(|line| line_text(line).contains("name: Widget"))
            .expect("semantic name line should render");
        let source_line = lines
            .iter()
            .find(|line| line_text(line).contains("pub fn widget"))
            .expect("source line should render");

        assert!(!rendered.iter().any(|line| line.contains("```")));
        assert_eq!(name_line.spans[1].style.fg, Some(theme::ORANGE));
        assert_eq!(source_line.spans[1].style.fg, Some(theme::MUTED_TEXT));
        assert!(
            source_line
                .spans
                .iter()
                .skip(2)
                .any(|span| span.style.fg.is_some())
        );
    }

    #[test]
    fn codebase_search_renders_semantic_rows() {
        let tool = tool_with_input(
            "find_code",
            json!({ "query": "widget builder" }),
            Some(
                "find_code results\nquery: \"widget builder\"\nmode: bm25\ntotal: 2\nshown: 1\n1.\nname: build_widget\nkind: Function\nfile: /repo/src/widget.rs:24-31\nread: Read file_path=\"/repo/src/widget.rs\" offset=23 limit=8\nopen: open_symbol qualified_name=\"project.src.widget.build_widget\"",
            ),
        );

        let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let query_line = lines
            .iter()
            .find(|line| line_text(line).contains("query: \"widget builder\""))
            .expect("query field should render");
        let open_line = lines
            .iter()
            .find(|line| line_text(line).contains("open_symbol qualified_name"))
            .expect("open command should render");

        assert!(rendered.iter().any(|line| line == "  │ 1."));
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("name: build_widget"))
        );
        assert_eq!(query_line.spans[1].style.fg, Some(theme::ORANGE));
        assert!(
            open_line
                .spans
                .iter()
                .any(|span| span.content.as_ref() == "qualified_name="
                    && span.style.fg == Some(theme::ORANGE))
        );
    }

    #[test]
    fn truncated_tool_preview_gets_footer_line() {
        let tool = tool("Bash", "", Some(&"x".repeat(PREVIEW_MAX_CHARS + 1)));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line.contains("Ctrl+T to see the full transcript"))
        );
    }

    #[test]
    fn full_output_gets_clipped_footer_at_guardrail() {
        let tool = tool("Bash", "", Some(&"x".repeat(FULL_MAX_CHARS + 1)));

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line.contains("output clipped for terminal"))
        );
    }
}
