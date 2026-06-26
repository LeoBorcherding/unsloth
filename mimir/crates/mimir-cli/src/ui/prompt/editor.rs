use std::borrow::Cow;

use ratatui::{
    buffer::Buffer,
    layout::Rect,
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
