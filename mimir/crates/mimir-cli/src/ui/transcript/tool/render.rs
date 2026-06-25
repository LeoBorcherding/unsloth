use std::path::Path;

use cersei::tools::{
    FileChangeFile, FileChangeHunk, FileChangeLine, FileChangeLineKind, FileChangeProfile,
    FileChangeStatus, RetrievalProfile, ToolDisplayKind, ToolOutputProfile,
};
use ratatui::{
    buffer::CellWidth,
    style::{Color, Modifier, Style},
    text::{Line, Span},
};

use crate::state::{ToolCall, ToolStatus};

use super::super::super::{
    highlight,
    text::{
        width::{pad_or_truncate_to_width, usable_content_width},
        wrap::{self, WrapOptions},
    },
    theme,
};
use super::super::formatting::{
    DiffLineKind, classify_diff_line, diff_continuation_indent, first_diff_path,
    normalize_tool_output_line, parse_numbered_line, prefixed_line, tool_body_continuation_indent,
};
use super::ToolOutputMode;
use super::metadata::{file_change_profile, file_read_path, format_count, tool_path};
use super::presentation::ToolHeading;

const ASSISTANT_CONTINUATION_MARKER: &str = "│ ";
const TOOL_HEADER_PREFIX: &str = "● ";
const TOOL_LEAD_PREFIX: &str = "│ ";
const TOOL_BODY_START_PREFIX: &str = "│ └ ";
const TOOL_BODY_PREFIX: &str = "│   ";
const TOOL_FOOTER_PREFIX: &str = "│ └ ";
const TOOL_LEAD_RESERVED_COLS: u16 = 2;
const TOOL_BODY_RESERVED_COLS: u16 = 4;
const DIFF_GUTTER_MIN_WIDTH: u16 = 56;
const DIFF_SPLIT_MIN_WIDTH: u16 = 120;
const DIFF_SPLIT_SEPARATOR: &str = " │ ";
const SEARCH_PREVIEW_MAX_ROWS: usize = 5;

pub(super) struct SearchResultOutput {
    pub(super) lines: Vec<Line<'static>>,
    pub(super) preview_hidden: bool,
}

pub(super) fn tool_output_lines(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    content: &str,
    width: u16,
) -> Vec<Line<'static>> {
    let mut lines = if kind == ToolDisplayKind::FileOpen {
        read_output_lines(content, file_read_path(tool), width)
    } else if kind == ToolDisplayKind::FileChange {
        if let Some(lines) = file_change_profile_output_lines(tool, width) {
            lines
        } else {
            let lang = diff_language(tool, content);
            diff_output_lines(content, lang.as_deref(), width)
        }
    } else {
        let style = if kind == ToolDisplayKind::Status {
            tool_lead_style()
        } else {
            theme::body_style()
        };
        plain_output_lines(content, width, style)
    };
    mark_first_tool_body_line(&mut lines);
    lines
}

pub(super) fn search_result_output_lines(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    output_mode: ToolOutputMode,
    width: u16,
) -> Option<SearchResultOutput> {
    let profile = search_result_profile(tool, kind)?;
    if profile.anchors.is_empty() {
        return None;
    }

    let rows = search_result_rows(profile, kind);
    if rows.is_empty() {
        return None;
    }

    let visible_count = match output_mode {
        ToolOutputMode::Preview => rows.len().min(SEARCH_PREVIEW_MAX_ROWS),
        ToolOutputMode::Full => rows.len(),
    };
    let total_count = search_result_total(profile, kind, rows.len());
    let more_count = total_count.saturating_sub(visible_count as u64);
    let preview_hidden =
        matches!(output_mode, ToolOutputMode::Preview) && visible_count < rows.len();

    let row_style = match output_mode {
        ToolOutputMode::Preview => tool_lead_style(),
        ToolOutputMode::Full => theme::body_style(),
    };

    let mut lines = rows
        .iter()
        .take(visible_count)
        .flat_map(|row| {
            search_result_display_lines(&search_result_row_line(row, row_style), output_mode, width)
        })
        .collect::<Vec<_>>();

    if more_count > 0 {
        lines.extend(search_result_display_lines(
            &Line::from(Span::styled("...", row_style)),
            output_mode,
            width,
        ));
        lines.extend(search_result_display_lines(
            &Line::from(Span::styled(
                search_result_more_label(more_count),
                row_style,
            )),
            output_mode,
            width,
        ));
    }

    if output_mode == ToolOutputMode::Full {
        mark_first_tool_body_line(&mut lines);
    }

    Some(SearchResultOutput {
        lines,
        preview_hidden,
    })
}

fn search_result_display_lines(
    line: &Line<'_>,
    output_mode: ToolOutputMode,
    width: u16,
) -> Vec<Line<'static>> {
    match output_mode {
        ToolOutputMode::Preview => styled_tool_lead_line(line, width, Some(0)),
        ToolOutputMode::Full => styled_body_lines(line, width, Some(0)),
    }
}

fn search_result_profile(tool: &ToolCall, kind: ToolDisplayKind) -> Option<&RetrievalProfile> {
    if !matches!(
        kind,
        ToolDisplayKind::FileContentSearch | ToolDisplayKind::FilePathSearch
    ) {
        return None;
    }
    let ToolOutputProfile::Retrieval(profile) = tool.output_profile.as_ref()? else {
        return None;
    };
    Some(profile)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SearchResultRow {
    path: String,
    start_line: Option<u64>,
    end_line: Option<u64>,
}

fn search_result_rows(profile: &RetrievalProfile, kind: ToolDisplayKind) -> Vec<SearchResultRow> {
    match kind {
        ToolDisplayKind::FileContentSearch => grouped_content_search_rows(profile),
        ToolDisplayKind::FilePathSearch => file_path_search_rows(profile),
        _ => Vec::new(),
    }
}

fn grouped_content_search_rows(profile: &RetrievalProfile) -> Vec<SearchResultRow> {
    let mut rows: Vec<SearchResultRow> = Vec::new();
    for anchor in &profile.anchors {
        let Some(path) = search_anchor_path(anchor) else {
            continue;
        };
        if let Some(row) = rows.iter_mut().find(|row| row.path == path) {
            merge_search_row_range(row, anchor.start_line, anchor.end_line);
        } else {
            rows.push(SearchResultRow {
                path: path.to_string(),
                start_line: anchor.start_line,
                end_line: anchor.end_line.or(anchor.start_line),
            });
        }
    }
    rows
}

fn file_path_search_rows(profile: &RetrievalProfile) -> Vec<SearchResultRow> {
    profile
        .anchors
        .iter()
        .filter_map(|anchor| {
            Some(SearchResultRow {
                path: search_anchor_path(anchor)?.to_string(),
                start_line: None,
                end_line: None,
            })
        })
        .collect()
}

fn search_anchor_path(anchor: &cersei::tools::RetrievalAnchor) -> Option<&str> {
    anchor
        .read_path
        .as_deref()
        .or(anchor.label.as_deref())
        .filter(|path| !path.is_empty())
}

fn merge_search_row_range(row: &mut SearchResultRow, start: Option<u64>, end: Option<u64>) {
    if let Some(start) = start {
        row.start_line = Some(row.start_line.map_or(start, |current| current.min(start)));
    }
    if let Some(end) = end.or(start) {
        row.end_line = Some(row.end_line.map_or(end, |current| current.max(end)));
    }
}

fn search_result_total(profile: &RetrievalProfile, kind: ToolDisplayKind, row_count: usize) -> u64 {
    if kind == ToolDisplayKind::FilePathSearch {
        return profile
            .total
            .unwrap_or(row_count as u64)
            .max(row_count as u64);
    }
    row_count as u64
}

fn search_result_row_line(row: &SearchResultRow, style: Style) -> Line<'static> {
    let mut spans = vec![Span::styled(row.path.clone(), style)];
    if let Some(range) = search_result_line_range(row) {
        spans.push(Span::styled(format!(" [{range}]"), style));
    }
    Line::from(spans)
}

fn search_result_line_range(row: &SearchResultRow) -> Option<String> {
    match (row.start_line, row.end_line) {
        (Some(start), Some(end)) if start != end => Some(format!("{start}—{end}")),
        (Some(line), _) | (_, Some(line)) => Some(line.to_string()),
        (None, None) => None,
    }
}

fn search_result_more_label(count: u64) -> String {
    if count == 1 {
        "1 file more".to_string()
    } else {
        format!("{} files more", format_count(count))
    }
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

fn diff_output_lines(content: &str, lang: Option<&str>, width: u16) -> Vec<Line<'static>> {
    let lines = parse_diff_render_lines(content);
    render_diff_lines(&lines, lang, width)
}

fn file_change_profile_output_lines(tool: &ToolCall, width: u16) -> Option<Vec<Line<'static>>> {
    let profile = file_change_profile(tool)?;
    Some(file_change_profile_lines(profile, width))
}

pub(super) fn file_change_profile_lines(
    profile: &cersei::tools::FileChangeProfile,
    width: u16,
) -> Vec<Line<'static>> {
    let multi_file = profile.files.len() > 1;
    let mut rendered = Vec::new();

    for file in &profile.files {
        if multi_file {
            rendered.extend(styled_body_lines(
                &file_change_summary_line(
                    file,
                    FileChangeStatusDisplay::Always,
                    theme::muted_style(),
                ),
                width,
                Some(0),
            ));
        }
        rendered.extend(file_change_file_output_lines(file, width));
    }

    rendered
}

pub(super) fn file_change_lead_lines(
    profile: &FileChangeProfile,
    width: u16,
) -> Option<Vec<Line<'static>>> {
    let lead = file_change_lead_line(profile)?;
    Some(styled_tool_lead_line(&lead, width, Some(0)))
}

fn file_change_lead_line(profile: &FileChangeProfile) -> Option<Line<'static>> {
    match profile.files.as_slice() {
        [] => None,
        [file] => Some(file_change_summary_line(
            file,
            FileChangeStatusDisplay::CreatedDeletedOnly,
            theme::body_style(),
        )),
        files => {
            let additions: u64 = files.iter().map(|file| file.additions).sum();
            let deletions: u64 = files.iter().map(|file| file.deletions).sum();
            let mut spans = vec![Span::styled(
                format!("{} files", files.len()),
                theme::body_style(),
            )];
            push_separator(&mut spans, theme::body_style());
            push_change_stats(&mut spans, additions, deletions);
            Some(Line::from(spans))
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FileChangeStatusDisplay {
    Always,
    CreatedDeletedOnly,
}

fn file_change_summary_line(
    file: &FileChangeFile,
    status_display: FileChangeStatusDisplay,
    base_style: Style,
) -> Line<'static> {
    let mut spans = vec![Span::styled(file.path.clone(), base_style)];
    if let Some(status) = file_change_status_label(file.status, status_display) {
        push_separator(&mut spans, base_style);
        spans.push(Span::styled(status, base_style));
    }
    push_separator(&mut spans, base_style);
    push_change_stats(&mut spans, file.additions, file.deletions);
    if let Some(replacements) = file.replacements {
        push_separator(&mut spans, base_style);
        spans.push(Span::styled(replacement_label(replacements), base_style));
    }
    Line::from(spans)
}

fn file_change_status_label(
    status: FileChangeStatus,
    display: FileChangeStatusDisplay,
) -> Option<&'static str> {
    match (status, display) {
        (FileChangeStatus::Created, _) => Some("created"),
        (FileChangeStatus::Updated, FileChangeStatusDisplay::Always) => Some("updated"),
        (FileChangeStatus::Updated, FileChangeStatusDisplay::CreatedDeletedOnly) => None,
        (FileChangeStatus::Deleted, _) => Some("deleted"),
    }
}

fn push_separator(spans: &mut Vec<Span<'static>>, style: Style) {
    spans.push(Span::styled(" · ", style));
}

fn push_change_stats(spans: &mut Vec<Span<'static>>, additions: u64, deletions: u64) {
    spans.push(Span::styled(
        format!("+{}", format_count(additions)),
        Style::default().fg(theme::GREEN),
    ));
    spans.push(Span::styled(" ", theme::body_style()));
    spans.push(Span::styled(
        format!("-{}", format_count(deletions)),
        Style::default().fg(theme::RED),
    ));
}

fn replacement_label(replacements: u64) -> String {
    if replacements == 1 {
        "1 replacement".to_string()
    } else {
        format!("{} replacements", format_count(replacements))
    }
}

fn file_change_file_output_lines(file: &FileChangeFile, width: u16) -> Vec<Line<'static>> {
    let lang = lang_for_path(&file.path);
    let mut rendered = Vec::new();
    for (index, hunk) in file.hunks.iter().enumerate() {
        if index > 0 {
            rendered.push(diff_hunk_gap_line());
        }
        rendered.extend(file_change_hunk_output_lines(hunk, lang, width));
    }
    rendered
}

fn file_change_hunk_output_lines(
    hunk: &FileChangeHunk,
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let lines = hunk
        .lines
        .iter()
        .map(diff_render_line_from_profile)
        .collect::<Vec<_>>();
    render_diff_lines(&lines, lang, width)
}

fn diff_render_line_from_profile(line: &FileChangeLine) -> DiffRenderLine {
    let (kind, prefix) = match line.kind {
        FileChangeLineKind::Context => (DiffLineKind::Context, " "),
        FileChangeLineKind::Added => (DiffLineKind::Insert, "+"),
        FileChangeLineKind::Removed => (DiffLineKind::Delete, "-"),
    };
    DiffRenderLine {
        text: format!("{prefix}{}", line.content.trim_end_matches('\n')),
        kind,
        old_line: line.old_line.and_then(u64_to_usize),
        new_line: line.new_line.and_then(u64_to_usize),
    }
}

fn u64_to_usize(value: u64) -> Option<usize> {
    usize::try_from(value).ok()
}

fn diff_hunk_gap_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
        Span::styled("...", theme::muted_style()),
    ])
}

fn render_diff_lines(
    lines: &[DiffRenderLine],
    lang: Option<&str>,
    width: u16,
) -> Vec<Line<'static>> {
    let gutter_width = diff_line_number_width(lines);
    if width >= DIFF_SPLIT_MIN_WIDTH
        && has_replacement_change(lines)
        && let Some(split_lines) = split_diff_output_lines(lines, gutter_width, width)
    {
        return split_lines;
    }

    let show_gutter = gutter_width > 0 && width >= DIFF_GUTTER_MIN_WIDTH;

    lines
        .iter()
        .flat_map(|line| {
            let rendered = diff_line(line, lang, gutter_width, show_gutter);
            let continuation_indent =
                diff_render_continuation_indent(line, gutter_width, show_gutter);
            styled_diff_body_lines(&rendered, width, Some(continuation_indent), line.kind)
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
struct SplitDiffLayout {
    line_number_width: usize,
    side_width: usize,
}

impl SplitDiffLayout {
    fn new(line_number_width: usize, width: u16) -> Option<Self> {
        let content_width = usable_content_width(width, TOOL_BODY_RESERVED_COLS)?;
        let line_number_width = line_number_width.max(2);
        let meta_width = split_meta_width(line_number_width);
        let fixed_width = meta_width
            .saturating_mul(2)
            .saturating_add(DIFF_SPLIT_SEPARATOR.chars().count());
        let remaining = content_width.checked_sub(fixed_width)?;
        let side_width = remaining / 2;
        (side_width >= 16).then_some(Self {
            line_number_width,
            side_width,
        })
    }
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

fn split_diff_output_lines(
    lines: &[DiffRenderLine],
    gutter_width: usize,
    width: u16,
) -> Option<Vec<Line<'static>>> {
    let layout = SplitDiffLayout::new(gutter_width, width)?;
    let mut rendered = Vec::new();
    let mut index = 0usize;
    while index < lines.len() {
        match lines[index].kind {
            DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => {
                rendered.extend(styled_body_lines(
                    &diff_line(&lines[index], None, gutter_width, false),
                    width,
                    Some(diff_continuation_indent(&lines[index].text)),
                ));
                index = index.saturating_add(1);
            }
            DiffLineKind::Context => {
                rendered.push(split_diff_body_line(
                    layout,
                    Some(&lines[index]),
                    Some(&lines[index]),
                ));
                index = index.saturating_add(1);
            }
            DiffLineKind::Delete => {
                let delete_start = index;
                while index < lines.len() && lines[index].kind == DiffLineKind::Delete {
                    index = index.saturating_add(1);
                }
                let insert_start = index;
                while index < lines.len() && lines[index].kind == DiffLineKind::Insert {
                    index = index.saturating_add(1);
                }
                let deletes = &lines[delete_start..insert_start];
                let inserts = &lines[insert_start..index];
                let pair_count = deletes.len().max(inserts.len());
                for pair_index in 0..pair_count {
                    rendered.push(split_diff_body_line(
                        layout,
                        deletes.get(pair_index),
                        inserts.get(pair_index),
                    ));
                }
            }
            DiffLineKind::Insert => {
                rendered.push(split_diff_body_line(layout, None, Some(&lines[index])));
                index = index.saturating_add(1);
            }
        }
    }
    Some(rendered)
}

fn has_replacement_change(lines: &[DiffRenderLine]) -> bool {
    let mut index = 0usize;
    while index < lines.len() {
        if lines[index].kind != DiffLineKind::Delete {
            index = index.saturating_add(1);
            continue;
        }

        let delete_start = index;
        while index < lines.len() && lines[index].kind == DiffLineKind::Delete {
            index = index.saturating_add(1);
        }
        let insert_start = index;
        while index < lines.len() && lines[index].kind == DiffLineKind::Insert {
            index = index.saturating_add(1);
        }

        if insert_start > delete_start && index > insert_start {
            return true;
        }
    }

    false
}

fn split_diff_body_line(
    layout: SplitDiffLayout,
    old_line: Option<&DiffRenderLine>,
    new_line: Option<&DiffRenderLine>,
) -> Line<'static> {
    let mut spans = vec![Span::styled(TOOL_BODY_PREFIX, theme::block_border_style())];
    spans.extend(split_diff_side(old_line, DiffSide::Old, layout));
    spans.push(Span::styled(
        DIFF_SPLIT_SEPARATOR,
        theme::block_border_style(),
    ));
    spans.extend(split_diff_side(new_line, DiffSide::New, layout));
    Line::from(spans).style(theme::body_style())
}

#[derive(Debug, Clone, Copy)]
enum DiffSide {
    Old,
    New,
}

fn split_diff_side(
    line: Option<&DiffRenderLine>,
    side: DiffSide,
    layout: SplitDiffLayout,
) -> Vec<Span<'static>> {
    let Some(line) = line else {
        return vec![
            Span::styled(
                " ".repeat(split_meta_width(layout.line_number_width)),
                theme::muted_style(),
            ),
            Span::styled(" ".repeat(layout.side_width), theme::body_style()),
        ];
    };

    let mut spans = Vec::new();
    let (line_number, text, kind) = match side {
        DiffSide::Old => (line.old_line, split_diff_text(line), line.kind),
        DiffSide::New => (line.new_line, split_diff_text(line), line.kind),
    };

    spans.push(Span::styled(
        split_diff_meta(line_number, side, kind, layout.line_number_width),
        split_diff_meta_style(kind),
    ));
    spans.push(Span::styled(
        pad_or_truncate_to_width(&text, layout.side_width),
        diff_line_style(kind),
    ));
    spans
}

fn split_diff_meta(
    line_number: Option<usize>,
    side: DiffSide,
    kind: DiffLineKind,
    width: usize,
) -> String {
    let number = line_number.map_or_else(String::new, |line| line.to_string());
    let sign = match (side, kind) {
        (DiffSide::Old, DiffLineKind::Delete) => '-',
        (DiffSide::New, DiffLineKind::Insert) => '+',
        _ => ' ',
    };
    if line_number.is_some() {
        format!("{sign}{number:>width$}  ")
    } else {
        format!(" {number:>width$}  ")
    }
}

fn split_meta_width(line_number_width: usize) -> usize {
    line_number_width.saturating_add(3)
}

fn split_diff_meta_style(kind: DiffLineKind) -> Style {
    match kind {
        DiffLineKind::Insert | DiffLineKind::Delete => diff_line_style(kind),
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Context | DiffLineKind::Plain => {
            theme::muted_style()
        }
    }
}

fn split_diff_text(line: &DiffRenderLine) -> String {
    match line.kind {
        DiffLineKind::Insert => line.text.trim_start_matches('+').to_string(),
        DiffLineKind::Delete => line.text.trim_start_matches('-').to_string(),
        DiffLineKind::Context => line
            .text
            .strip_prefix(' ')
            .unwrap_or(&line.text)
            .to_string(),
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => line.text.clone(),
    }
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
            diff_gutter(line, gutter_width),
            diff_gutter_style(line.kind),
        ));
    }

    match line.kind {
        DiffLineKind::Insert | DiffLineKind::Delete if show_gutter => {
            let content = line.text.get(1..).unwrap_or_default();
            let style = diff_line_style(line.kind);
            if let Some(highlighted) = highlighted_single_line(content, lang) {
                spans.extend(with_diff_background(highlighted, line.kind));
            } else if !content.is_empty() {
                spans.push(Span::styled(content.to_string(), style));
            }
        }
        DiffLineKind::Context if show_gutter => {
            let content = line.text.strip_prefix(' ').unwrap_or(&line.text);
            spans.push(Span::styled(
                content.to_string(),
                diff_line_style(line.kind),
            ));
        }
        DiffLineKind::Insert | DiffLineKind::Delete if line.text.len() > 1 => {
            let style = diff_line_style(line.kind);
            let (sign, content) = line.text.split_at(1);
            spans.push(Span::styled(
                sign.to_string(),
                style.add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(" ", style));
            if let Some(highlighted) = highlighted_single_line(content, lang) {
                spans.extend(with_diff_background(highlighted, line.kind));
            } else {
                spans.push(Span::styled(content.to_string(), style));
            }
        }
        kind => spans.push(Span::styled(line.text.clone(), diff_line_style(kind))),
    }

    Line::from(spans)
}

fn styled_diff_body_lines(
    line: &Line<'_>,
    width: u16,
    continuation_indent: Option<usize>,
    kind: DiffLineKind,
) -> Vec<Line<'static>> {
    let Some(background) = diff_line_background(kind) else {
        return styled_body_lines(line, width, continuation_indent);
    };
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    styled_body_lines(line, width, continuation_indent)
        .into_iter()
        .map(|mut line| {
            let body_width = line
                .spans
                .iter()
                .skip(1)
                .map(|span| usize::from(span.content.as_ref().cell_width()))
                .sum::<usize>();
            if body_width < content_width {
                line.spans.push(Span::styled(
                    " ".repeat(content_width - body_width),
                    Style::default().bg(background),
                ));
            }
            line
        })
        .collect()
}

fn diff_render_continuation_indent(
    line: &DiffRenderLine,
    gutter_width: usize,
    show_gutter: bool,
) -> usize {
    if show_gutter && (line.old_line.is_some() || line.new_line.is_some()) {
        return diff_gutter_width(gutter_width);
    }

    diff_continuation_indent(&line.text)
}

fn diff_gutter(line: &DiffRenderLine, width: usize) -> String {
    let (sign, number) = match line.kind {
        DiffLineKind::Insert => ('+', line.new_line),
        DiffLineKind::Delete => ('-', line.old_line),
        DiffLineKind::Context => (' ', line.new_line.or(line.old_line)),
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Plain => {
            (' ', line.new_line.or(line.old_line))
        }
    };
    let number = number.map_or_else(String::new, |line| line.to_string());
    format!("{sign}{number:>width$}  ")
}

fn diff_gutter_width(line_number_width: usize) -> usize {
    line_number_width.saturating_add(3)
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
        DiffLineKind::Insert => Style::default()
            .fg(theme::GREEN)
            .bg(theme::DIFF_ADDITION_BG),
        DiffLineKind::Delete => Style::default().fg(theme::RED).bg(theme::DIFF_DELETION_BG),
        DiffLineKind::Context | DiffLineKind::Plain => theme::body_style(),
    }
}

fn diff_gutter_style(kind: DiffLineKind) -> Style {
    match diff_line_background(kind) {
        Some(background) => theme::muted_style().bg(background),
        None => theme::muted_style(),
    }
}

fn with_diff_background(spans: Vec<Span<'static>>, kind: DiffLineKind) -> Vec<Span<'static>> {
    let Some(background) = diff_line_background(kind) else {
        return spans;
    };
    spans
        .into_iter()
        .map(|mut span| {
            span.style = span.style.bg(background);
            span
        })
        .collect()
}

fn diff_line_background(kind: DiffLineKind) -> Option<Color> {
    match kind {
        DiffLineKind::Insert => Some(theme::DIFF_ADDITION_BG),
        DiffLineKind::Delete => Some(theme::DIFF_DELETION_BG),
        DiffLineKind::Header | DiffLineKind::Hunk | DiffLineKind::Context | DiffLineKind::Plain => {
            None
        }
    }
}

fn plain_output_lines(content: &str, width: u16, style: Style) -> Vec<Line<'static>> {
    content
        .lines()
        .flat_map(|line| {
            let normalized = normalize_tool_output_line(line);
            styled_body_lines(
                &Line::from(Span::styled(normalized.clone(), style)),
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
        spans.push(Span::styled(": ", theme::muted_style()));
        spans.push(Span::styled(summary.clone(), theme::body_style()));
    }

    let mut lines = wrap::adaptive_wrap_line(
        &Line::from(spans),
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    );
    for line in lines.iter_mut().skip(1) {
        style_leading_prefix(
            line,
            ASSISTANT_CONTINUATION_MARKER,
            theme::block_border_style(),
        );
    }
    lines
}

pub(super) fn tool_lead_lines(content: &str, width: u16) -> Vec<Line<'static>> {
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

fn styled_tool_lead_line(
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

fn style_leading_prefix(line: &mut Line<'static>, prefix: &str, style: Style) {
    if let Some(span) = line.spans.first_mut()
        && span.content.as_ref() == prefix
    {
        span.style = style;
    }
}

fn mark_first_tool_body_line(lines: &mut [Line<'static>]) {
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
    tool_footer_line("ctrl+t to see the full output")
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
        ToolStatus::Error => theme::error_style(),
        ToolStatus::Running | ToolStatus::Done => theme::body_style().add_modifier(Modifier::BOLD),
    }
}

fn tool_lead_style() -> Style {
    theme::body_style().fg(theme::DIM_WHITE)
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
