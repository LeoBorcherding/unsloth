use std::{borrow::Cow, ops::Range};

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use ratatui_textarea::DataCursor;

use crate::{
    app::App,
    state::{ActiveRequest, InputMode, PromptComposer, TextEditor},
};

use super::{
    PLAN_PLACEHOLDER, PROMPT_BORDER_SYMBOL, PROMPT_BORDER_WIDTH, PROMPT_LEFT_PADDING,
    PROMPT_PLACEHOLDER, SHELL_PLACEHOLDER, USER_REQUEST_PLACEHOLDER,
};
use crate::ui::{
    text::wrap::{WrapOptions, adaptive_wrap_line},
    theme::{
        ACCENT, INFO, PROMPT_BG, SUBTLE_TEXT, TEXT, cursor_style, input_border_style,
        prompt_marker_style, prompt_style, shell_prompt_marker_style,
    },
};

pub(super) fn render_prompt_border(area: Rect, input_mode: InputMode, buf: &mut Buffer) {
    if area.width == 0 {
        return;
    }

    let style = prompt_border_style_for(input_mode).bg(PROMPT_BG);
    for y in area.y..area.bottom() {
        buf[(area.x, y)].set_symbol(PROMPT_BORDER_SYMBOL);
        buf[(area.x, y)].set_style(style);
    }
}

pub(super) fn render_prompt_marker(
    area: Rect,
    marker_y: u16,
    marker: &'static str,
    style: Style,
    buf: &mut Buffer,
) {
    let x = area
        .x
        .saturating_add(PROMPT_BORDER_WIDTH)
        .saturating_add(PROMPT_LEFT_PADDING);
    Paragraph::new(Span::styled(marker, style)).render(
        Rect::new(
            x,
            marker_y,
            area.width
                .saturating_sub(PROMPT_BORDER_WIDTH.saturating_add(PROMPT_LEFT_PADDING))
                .min(marker_width(marker)),
            1,
        ),
        buf,
    );
}

pub(super) fn prompt_marker_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Shell => shell_prompt_marker_style(),
        InputMode::Chat | InputMode::Plan => prompt_marker_style(),
    }
}

fn prompt_border_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Shell => shell_prompt_marker_style(),
        InputMode::Plan => prompt_marker_style(),
        InputMode::Chat => input_border_style(),
    }
}

pub(super) fn render_prompt_composer(
    composer: &PromptComposer,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    render_prompt_lines(composer, area, InputMode::Chat, false, cursor_visible, buf);
}

pub(super) fn render_text_editor(
    editor: &TextEditor,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    render_textarea(editor.textarea(), area, cursor_visible, buf);
}

fn render_textarea(
    editor: &ratatui_textarea::TextArea<'static>,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let mut prompt = editor.clone();
    prompt.set_style(prompt_style().fg(TEXT));
    if cursor_visible {
        prompt.set_cursor_style(cursor_style());
    } else {
        prompt.set_cursor_style(Style::default());
    }
    (&prompt).render(area, buf);
}

pub(super) fn render_prompt_composer_with_inline_marker(
    composer: &PromptComposer,
    area: Rect,
    input_mode: InputMode,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    render_prompt_lines(composer, area, input_mode, true, cursor_visible, buf);
}

fn render_prompt_lines(
    composer: &PromptComposer,
    area: Rect,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    let lines = prompt_lines(
        composer,
        area.width,
        input_mode,
        include_marker,
        cursor_visible,
    );
    let cursor_line = prompt_cursor_line(composer, area.width, input_mode, include_marker);
    let first_visible = first_visible_prompt_line(lines.len(), cursor_line, area.height);
    Paragraph::new(
        lines
            .into_iter()
            .skip(first_visible)
            .take(usize::from(area.height))
            .collect::<Vec<_>>(),
    )
    .render(area, buf);
}

pub(super) fn prompt_line_count(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
) -> usize {
    prompt_lines(composer, content_width, input_mode, include_marker, true)
        .len()
        .max(1)
}

fn prompt_lines(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
) -> Vec<Line<'static>> {
    let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
    let options = WrapOptions::new(usize::from(content_width.max(1))).preserve_break_spaces();
    let mut line_start = 0usize;
    let mut lines = Vec::new();
    let pending_paste_ranges = composer.pending_paste_ranges();

    for (row, text) in composer.textarea().lines().iter().enumerate() {
        let cursor_col = (cursor_visible && row == cursor_row).then_some(cursor_col);
        let style_ranges =
            prompt_style_ranges_for_line(composer, &pending_paste_ranges, line_start, text.len());
        let line = prompt_source_line(
            text,
            include_marker && row == 0,
            input_mode,
            cursor_col,
            &style_ranges,
        );
        let mut wrapped = adaptive_wrap_line(&line, &options);
        if cursor_col.is_some() && !wrapped.iter().any(line_contains_cursor) {
            let cursor = Span::styled(" ".to_string(), cursor_style());
            if let Some(line) = wrapped.last_mut()
                && line_width(line) < usize::from(content_width.max(1))
            {
                line.spans.push(cursor);
            } else {
                wrapped.push(Line::from(cursor));
            }
        }
        lines.extend(wrapped);
        line_start = line_start.saturating_add(text.len()).saturating_add(1);
    }

    lines
}

fn prompt_cursor_line(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
) -> Option<usize> {
    prompt_lines(composer, content_width, input_mode, include_marker, true)
        .iter()
        .position(line_contains_cursor)
}

fn first_visible_prompt_line(
    line_count: usize,
    cursor_line: Option<usize>,
    visible_height: u16,
) -> usize {
    let visible_height = usize::from(visible_height.max(1));
    let last_first = line_count.saturating_sub(visible_height);
    cursor_line.map_or_else(
        || line_count.saturating_sub(visible_height),
        |line| {
            line.saturating_add(1)
                .saturating_sub(visible_height)
                .min(last_first)
        },
    )
}

fn line_contains_cursor(line: &Line<'_>) -> bool {
    let cursor_style = cursor_style();
    line.spans.iter().any(|span| span.style == cursor_style)
}

fn line_width(line: &Line<'_>) -> usize {
    line.spans
        .iter()
        .map(|span| usize::from(span.content.as_ref().cell_width()))
        .sum()
}

fn prompt_style_ranges_for_line(
    composer: &PromptComposer,
    pending_paste_ranges: &[Range<usize>],
    line_start: usize,
    line_len: usize,
) -> Vec<StyledTextRange> {
    let line_end = line_start.saturating_add(line_len);
    let mut ranges = composer
        .skill_mention_ranges()
        .filter_map(|range| {
            let start = range.start.max(line_start);
            let end = range.end.min(line_end);
            (start < end).then(|| StyledTextRange {
                range: start.saturating_sub(line_start)..end.saturating_sub(line_start),
                style: skill_mention_style(),
            })
        })
        .collect::<Vec<_>>();
    ranges.extend(pending_paste_ranges.iter().filter_map(|range| {
        let start = range.start.max(line_start);
        let end = range.end.min(line_end);
        (start < end).then(|| StyledTextRange {
            range: start.saturating_sub(line_start)..end.saturating_sub(line_start),
            style: paste_placeholder_style(),
        })
    }));
    ranges
}

fn prompt_source_line(
    text: &str,
    include_marker: bool,
    input_mode: InputMode,
    cursor_col: Option<usize>,
    style_ranges: &[StyledTextRange],
) -> Line<'static> {
    let mut spans = Vec::new();
    if include_marker {
        spans.push(Span::styled(
            prompt_marker(input_mode).to_string(),
            prompt_marker_style_for(input_mode),
        ));
    }
    spans.extend(prompt_text_spans(text, cursor_col, style_ranges));
    Line::from(spans)
}

#[derive(Debug, Clone)]
struct StyledTextRange {
    range: Range<usize>,
    style: Style,
}

fn prompt_text_spans(
    text: &str,
    cursor_col: Option<usize>,
    style_ranges: &[StyledTextRange],
) -> Vec<Span<'static>> {
    let style = prompt_style().fg(TEXT);
    let cursor_range = cursor_col.map(|cursor_col| {
        byte_index_for_char(text, cursor_col)
            ..byte_index_for_char(text, cursor_col.saturating_add(1))
    });

    if cursor_range.is_none() && style_ranges.is_empty() {
        return vec![Span::styled(text.to_string(), style)];
    }

    let mut boundaries = vec![0, text.len()];
    for range in style_ranges {
        let start = range.range.start.min(text.len());
        let end = range.range.end.min(text.len());
        if start < end {
            boundaries.push(start);
            boundaries.push(end);
        }
    }
    if let Some(cursor_range) = cursor_range.as_ref()
        && cursor_range.start < cursor_range.end
    {
        boundaries.push(cursor_range.start);
        boundaries.push(cursor_range.end);
    }
    boundaries.sort_unstable();
    boundaries.dedup();

    let mut spans = Vec::new();
    for range in boundaries.windows(2) {
        let start = range[0];
        let end = range[1];
        if start == end {
            continue;
        }
        spans.push(Span::styled(
            text[start..end].to_string(),
            prompt_segment_style(start, end, cursor_range.as_ref(), style_ranges, style),
        ));
    }

    if let Some(cursor_range) = cursor_range
        && cursor_range.is_empty()
    {
        spans.push(Span::styled(" ".to_string(), cursor_style()));
    }
    spans
}

fn prompt_segment_style(
    start: usize,
    end: usize,
    cursor_range: Option<&Range<usize>>,
    style_ranges: &[StyledTextRange],
    base_style: Style,
) -> Style {
    if cursor_range.is_some_and(|range| range.start <= start && end <= range.end) {
        return cursor_style();
    }
    style_ranges
        .iter()
        .find(|range| range.range.start <= start && end <= range.range.end)
        .map_or(base_style, |range| range.style)
}

fn skill_mention_style() -> Style {
    prompt_style().fg(ACCENT).add_modifier(Modifier::BOLD)
}

fn paste_placeholder_style() -> Style {
    prompt_style().fg(INFO).add_modifier(Modifier::ITALIC)
}

fn byte_index_for_char(text: &str, col: usize) -> usize {
    text.char_indices()
        .nth(col)
        .map_or(text.len(), |(index, _)| index)
}

pub(super) fn prompt_uses_inline_marker(input_mode: InputMode) -> bool {
    matches!(input_mode, InputMode::Plan | InputMode::Shell)
}

pub(super) fn render_empty_prompt(
    area: Rect,
    cursor_visible: bool,
    placeholder: &str,
    buf: &mut Buffer,
) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    Paragraph::new(Span::styled(placeholder, prompt_style().fg(SUBTLE_TEXT))).render(
        Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(1),
            1,
        ),
        buf,
    );
}

pub(super) const fn prompt_marker(mode: InputMode) -> &'static str {
    match mode {
        InputMode::Chat => "> ",
        InputMode::Plan => "Plan > ",
        InputMode::Shell => "Shell ! ",
    }
}

pub(super) fn prompt_placeholder(
    app: &App,
    mode: InputMode,
    answering_user_request: bool,
) -> Cow<'static, str> {
    if answering_user_request {
        let title = app
            .state
            .transcript
            .active_user_request()
            .map(ActiveRequest::title)
            .filter(|title| !title.trim().is_empty())
            .unwrap_or_else(|| USER_REQUEST_PLACEHOLDER.to_string());
        return Cow::Owned(title);
    }
    match mode {
        InputMode::Chat => Cow::Borrowed(PROMPT_PLACEHOLDER),
        InputMode::Plan => Cow::Borrowed(PLAN_PLACEHOLDER),
        InputMode::Shell => Cow::Borrowed(SHELL_PLACEHOLDER),
    }
}

pub(super) fn marker_width(marker: &str) -> u16 {
    u16::try_from(marker.chars().count()).unwrap_or(u16::MAX)
}
