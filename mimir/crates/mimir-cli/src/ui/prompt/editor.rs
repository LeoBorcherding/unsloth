use std::borrow::Cow;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Position, Rect},
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use ratatui_textarea::DataCursor;

use crate::{
    app::App,
    state::{ActiveRequest, InputMode, PromptComposer, TextEditor},
};

use super::{
    BASH_PLACEHOLDER, PLAN_PLACEHOLDER, PROMPT_BORDER_SYMBOL, PROMPT_BORDER_WIDTH,
    PROMPT_LEFT_PADDING, PROMPT_PLACEHOLDER, USER_REQUEST_PLACEHOLDER,
};
use crate::ui::{
    text::wrap::{WrapOptions, adaptive_wrap_line},
    theme::{
        PROMPT_BG, SUBTLE_TEXT, TEXT, bash_prompt_marker_style, cursor_style, input_border_style,
        prompt_marker_style, prompt_style,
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
        InputMode::Bash => bash_prompt_marker_style(),
        InputMode::Chat | InputMode::Plan => prompt_marker_style(),
    }
}

fn prompt_border_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Bash => bash_prompt_marker_style(),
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
    render_textarea(composer.textarea(), area, cursor_visible, buf);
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
    if !cursor_visible {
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
    if area.is_empty() {
        return;
    }

    let lines = prompt_inline_lines(composer, area.width, input_mode, cursor_visible);
    let first_visible = lines.len().saturating_sub(usize::from(area.height));
    Paragraph::new(
        lines
            .into_iter()
            .skip(first_visible)
            .take(usize::from(area.height))
            .collect::<Vec<_>>(),
    )
    .render(area, buf);
}

pub(super) fn prompt_inline_line_count(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
) -> usize {
    prompt_inline_lines(composer, content_width, input_mode, false)
        .len()
        .max(1)
}

fn prompt_inline_lines(
    composer: &PromptComposer,
    content_width: u16,
    input_mode: InputMode,
    cursor_visible: bool,
) -> Vec<Line<'static>> {
    let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
    let options = WrapOptions::new(usize::from(content_width.max(1)));
    composer
        .textarea()
        .lines()
        .iter()
        .enumerate()
        .flat_map(|(row, text)| {
            let cursor_col = (cursor_visible && row == cursor_row).then_some(cursor_col);
            let line = prompt_inline_source_line(text, row == 0, input_mode, cursor_col);
            adaptive_wrap_line(&line, &options)
        })
        .collect()
}

pub(super) fn inline_prompt_cursor_position(
    composer: &PromptComposer,
    area: Rect,
    input_mode: InputMode,
) -> Option<Position> {
    let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
    let width = usize::from(area.width.max(1));
    let mut visual_row = 0usize;
    let marker_width = marker_width(prompt_marker(input_mode));
    for (row, text) in composer.textarea().lines().iter().enumerate() {
        let prefix_width = if row == 0 {
            usize::from(marker_width)
        } else {
            0
        };
        if row == cursor_row {
            let before_cursor = chars_prefix(text, cursor_col);
            let cursor_offset =
                prefix_width.saturating_add(usize::from(before_cursor.cell_width()));
            visual_row = visual_row.saturating_add(cursor_offset / width);
            let column = cursor_offset % width;
            return visible_cursor_position(
                area,
                visual_row,
                column,
                prompt_inline_line_count(composer, area.width, input_mode),
            );
        }
        visual_row = visual_row.saturating_add(prompt_line_visual_rows(
            text,
            width.saturating_sub(prefix_width).max(1),
        ));
    }
    None
}

pub(super) fn prompt_composer_cursor_position(
    composer: &PromptComposer,
    area: Rect,
) -> Option<Position> {
    let DataCursor(cursor_row, cursor_col) = composer.textarea().cursor();
    let width = usize::from(area.width.max(1));
    let mut visual_row = 0usize;
    for (row, text) in composer.textarea().lines().iter().enumerate() {
        if row == cursor_row {
            let before_cursor = chars_prefix(text, cursor_col);
            let cursor_offset = usize::from(before_cursor.cell_width());
            visual_row = visual_row.saturating_add(cursor_offset / width);
            let column = cursor_offset % width;
            return visible_cursor_position(
                area,
                visual_row,
                column,
                composer.visual_line_count(area.width),
            );
        }
        visual_row = visual_row.saturating_add(prompt_line_visual_rows(text, width));
    }
    None
}

fn visible_cursor_position(
    area: Rect,
    visual_row: usize,
    column: usize,
    total_visual_rows: usize,
) -> Option<Position> {
    let first_visible = total_visual_rows.saturating_sub(usize::from(area.height));
    if visual_row < first_visible {
        return None;
    }
    let visible_row = visual_row - first_visible;
    if visible_row >= usize::from(area.height) {
        return None;
    }
    Some(Position {
        x: area
            .x
            .saturating_add(u16::try_from(column).unwrap_or(u16::MAX)),
        y: area
            .y
            .saturating_add(u16::try_from(visible_row).unwrap_or(u16::MAX)),
    })
}

fn chars_prefix(text: &str, char_count: usize) -> &str {
    let end = byte_index_for_char(text, char_count);
    &text[..end]
}

fn prompt_line_visual_rows(text: &str, width: usize) -> usize {
    let width = width.max(1);
    let cell_width = usize::from(text.cell_width());
    if text.is_empty() || cell_width <= width {
        1
    } else {
        cell_width.div_ceil(width)
    }
}

fn prompt_inline_source_line(
    text: &str,
    include_marker: bool,
    input_mode: InputMode,
    cursor_col: Option<usize>,
) -> Line<'static> {
    let mut spans = Vec::new();
    if include_marker {
        spans.push(Span::styled(
            prompt_marker(input_mode).to_string(),
            prompt_marker_style_for(input_mode),
        ));
    }
    spans.extend(prompt_text_spans(text, cursor_col));
    Line::from(spans)
}

fn prompt_text_spans(text: &str, cursor_col: Option<usize>) -> Vec<Span<'static>> {
    let style = prompt_style().fg(TEXT);
    let Some(cursor_col) = cursor_col else {
        return vec![Span::styled(text.to_string(), style)];
    };

    let cursor_start = byte_index_for_char(text, cursor_col);
    let cursor_end = byte_index_for_char(text, cursor_col.saturating_add(1));
    let mut spans = Vec::new();
    if cursor_start > 0 {
        spans.push(Span::styled(text[..cursor_start].to_string(), style));
    }
    spans.push(Span::styled(
        text.get(cursor_start..cursor_end)
            .filter(|part| !part.is_empty())
            .unwrap_or(" ")
            .to_string(),
        cursor_style(),
    ));
    if cursor_end < text.len() {
        spans.push(Span::styled(text[cursor_end..].to_string(), style));
    }
    spans
}

fn byte_index_for_char(text: &str, col: usize) -> usize {
    text.char_indices()
        .nth(col)
        .map_or(text.len(), |(index, _)| index)
}

pub(super) fn prompt_uses_inline_marker(input_mode: InputMode) -> bool {
    matches!(input_mode, InputMode::Plan | InputMode::Bash)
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
        InputMode::Bash => "Bash ! ",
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
        InputMode::Bash => Cow::Borrowed(BASH_PLACEHOLDER),
    }
}

pub(super) fn marker_width(marker: &str) -> u16 {
    u16::try_from(marker.chars().count()).unwrap_or(u16::MAX)
}
