use std::{borrow::Cow, ops::Range, sync::Arc};

use ratatui::{
    buffer::Buffer,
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
    text::wrap::{WrapOptions, adaptive_wrap_line_with_ranges},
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
    let mut cache = PromptRenderCache::default();
    render_prompt_lines(
        &mut cache,
        composer,
        area,
        InputMode::Chat,
        false,
        cursor_visible,
        buf,
    );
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

fn render_prompt_lines(
    cache: &mut PromptRenderCache,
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

    let projection = prompt_projection(
        cache,
        composer,
        area.width,
        input_mode,
        include_marker,
        cursor_visible,
    );
    render_prompt_projection(&projection, area, buf);
}

pub(super) fn render_prompt_projection(
    projection: &PromptProjection,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    let first_visible =
        first_visible_prompt_line(projection.line_count(), projection.cursor_line, area.height);
    Paragraph::new(
        projection
            .lines
            .iter()
            .skip(first_visible)
            .take(usize::from(area.height))
            .cloned()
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
    let mut cache = PromptRenderCache::default();
    prompt_projection(
        &mut cache,
        composer,
        content_width,
        input_mode,
        include_marker,
        true,
    )
    .line_count()
}

#[derive(Debug, Default)]
pub(crate) struct PromptRenderCache {
    projection: Option<CachedPromptProjection>,
    #[cfg(test)]
    rebuild_count: usize,
}

#[derive(Debug, Clone)]
struct CachedPromptProjection {
    key: PromptProjectionKey,
    projection: PromptProjection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PromptProjectionKey {
    revision: u64,
    cursor_row: usize,
    cursor_col: usize,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
}

#[derive(Debug, Clone)]
pub(super) struct PromptProjection {
    lines: Arc<[Line<'static>]>,
    cursor_line: Option<usize>,
}

impl PromptProjection {
    pub(super) fn line_count(&self) -> usize {
        self.lines.len().max(1)
    }
}

impl PromptRenderCache {
    fn projection(
        &mut self,
        composer: &PromptComposer,
        content_width: u16,
        input_mode: InputMode,
        include_marker: bool,
        cursor_visible: bool,
    ) -> PromptProjection {
        let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
        let key = PromptProjectionKey {
            revision: composer.revision(),
            cursor_row,
            cursor_col,
            content_width,
            input_mode,
            include_marker,
            cursor_visible,
        };
        if let Some(cached) = &self.projection
            && cached.key == key
        {
            return cached.projection.clone();
        }

        let projection = build_prompt_projection(
            composer,
            content_width,
            input_mode,
            include_marker,
            cursor_visible,
        );
        self.projection = Some(CachedPromptProjection {
            key,
            projection: projection.clone(),
        });
        #[cfg(test)]
        {
            self.rebuild_count = self.rebuild_count.saturating_add(1);
        }
        projection
    }

    #[cfg(test)]
    pub(super) fn rebuild_count(&self) -> usize {
        self.rebuild_count
    }
}

pub(super) fn prompt_projection(
    cache: &mut PromptRenderCache,
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
) -> PromptProjection {
    cache.projection(
        composer,
        content_width,
        input_mode,
        include_marker,
        cursor_visible,
    )
}

fn build_prompt_projection(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    include_marker: bool,
    cursor_visible: bool,
) -> PromptProjection {
    let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
    let options = WrapOptions::new(usize::from(content_width.max(1))).preserve_break_spaces();
    let mut line_start = 0usize;
    let mut lines = Vec::new();
    let mut cursor_line = None;
    let inline_payload_ranges = composer.inline_payload_ranges();

    for (row, text) in composer.textarea().lines().iter().enumerate() {
        let include_marker = include_marker && row == 0;
        let render_cursor = cursor_visible && row == cursor_row;
        let cursor_col = render_cursor.then_some(cursor_col);
        let cursor_range = cursor_col
            .map(|cursor_col| cursor_render_range(text, include_marker, input_mode, cursor_col));
        let style_ranges =
            prompt_style_ranges_for_line(composer, &inline_payload_ranges, line_start, text.len());
        let line = prompt_source_line(text, include_marker, input_mode, cursor_col, &style_ranges);
        let wrapped = adaptive_wrap_line_with_ranges(&line, &options);
        if let Some(cursor_range) = cursor_range.as_ref()
            && let Some(index) = wrapped
                .iter()
                .position(|line| range_contains_cursor(&line.source_range, cursor_range))
        {
            cursor_line = Some(lines.len().saturating_add(index));
        }
        lines.extend(wrapped.into_iter().map(|wrapped| wrapped.line));
        line_start = line_start.saturating_add(text.len()).saturating_add(1);
    }

    PromptProjection {
        lines: Arc::from(lines.into_boxed_slice()),
        cursor_line,
    }
}

fn cursor_render_range(
    text: &str,
    include_marker: bool,
    input_mode: InputMode,
    cursor_col: usize,
) -> Range<usize> {
    let marker_offset = if include_marker {
        prompt_marker(input_mode).len()
    } else {
        0
    };
    let cursor_start = byte_index_for_char(text, cursor_col);
    let cursor_end = if cursor_start >= text.len() {
        cursor_start.saturating_add(1)
    } else {
        byte_index_for_char(text, cursor_col.saturating_add(1))
    };
    marker_offset.saturating_add(cursor_start)..marker_offset.saturating_add(cursor_end)
}

fn range_contains_cursor(line_range: &Range<usize>, cursor_range: &Range<usize>) -> bool {
    if cursor_range.is_empty() {
        return line_range.start <= cursor_range.start && cursor_range.start <= line_range.end;
    }
    line_range.start < cursor_range.end && cursor_range.start < line_range.end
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

fn prompt_style_ranges_for_line(
    composer: &PromptComposer,
    inline_payload_ranges: &[Range<usize>],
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
    ranges.extend(inline_payload_ranges.iter().filter_map(|range| {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn projected_lines(prompt: &PromptComposer, width: u16) -> PromptProjection {
        let mut cache = PromptRenderCache::default();
        prompt_projection(&mut cache, prompt, width, InputMode::Chat, false, true)
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn cursor_projection_tracks_wrapped_trailing_spaces() {
        let mut prompt = PromptComposer::new();
        prompt.insert_str("hello ");

        let projection = projected_lines(&prompt, 6);
        let lines = projection.lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(lines, ["hello ", " "]);
        assert_eq!(projection.cursor_line, Some(1));
    }

    #[test]
    fn cursor_projection_tracks_repeated_space_wrap_boundary() {
        let mut prompt = PromptComposer::new();
        prompt.insert_str("      ");

        let projection = projected_lines(&prompt, 3);
        let lines = projection.lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(lines, ["   ", "   ", " "]);
        assert_eq!(projection.cursor_line, Some(2));
    }

    #[test]
    fn cursor_projection_tracks_multiline_cursor() {
        let mut prompt = PromptComposer::new();
        prompt.insert_str("first");
        prompt.insert_newline();
        prompt.insert_str("second");

        let projection = projected_lines(&prompt, 80);
        let lines = projection.lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(lines, ["first", "second "]);
        assert_eq!(projection.cursor_line, Some(1));
    }

    #[test]
    fn cursor_projection_tracks_pasted_multiline_cursor() {
        let mut prompt = PromptComposer::new();
        prompt.insert_paste("first\r\nsecond");

        let projection = projected_lines(&prompt, 80);
        let lines = projection.lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(lines, ["first", "second "]);
        assert_eq!(projection.cursor_line, Some(1));
    }
}
