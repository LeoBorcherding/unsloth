use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, BorderType, Borders, Clear, HighlightSpacing, List, ListItem, ListState, Paragraph,
        StatefulWidget, Widget,
    },
};

use crate::state::PromptEditor;

use super::super::{
    layout::{centered_rect, pad_to_width},
    theme::{
        ACCENT, APP_BG, HIGHLIGHT_BG, MODAL_BG, MUTED_TEXT, SECONDARY, SUBTLE_TEXT, TEXT,
        cursor_style,
    },
};

pub(super) const COMMAND_HEADER_RUNES: &[char] = &['ᛝ', 'ᛟ', 'ᚱ', 'ᚾ'];
pub(super) const LOGIN_HEADER_RUNES: &[char] = &['ᛚ', 'ᛟ', 'ᚷ', 'ᛁ', 'ᚾ'];
pub(super) const MODEL_HEADER_RUNES: &[char] = &['ᛗ', 'ᛟ', 'ᛞ', 'ᛖ', 'ᛚ'];
pub(super) const SESSIONS_HEADER_RUNES: &[char] = &['ᛋ', 'ᛖ', 'ᛊ', 'ᛁ', 'ᛟ'];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DialogLayout {
    pub modal: Rect,
    pub header: Rect,
    pub input: Rect,
    pub list: Rect,
    pub footer: Rect,
}

pub(super) fn dialog_layout(
    area: Rect,
    width: u16,
    height: u16,
    visible_rows: u16,
) -> DialogLayout {
    let modal = centered_rect(area, width, height);
    let inner = modal_block().inner(modal);
    let content_x = inner.x.saturating_add(1);
    let content_width = inner.width.saturating_sub(2);

    DialogLayout {
        modal,
        header: Rect::new(content_x, inner.y, content_width, 1),
        input: Rect::new(content_x, inner.y.saturating_add(2), content_width, 1),
        list: Rect::new(
            content_x,
            inner.y.saturating_add(4),
            content_width,
            visible_rows,
        ),
        footer: Rect::new(
            content_x,
            inner.bottom().saturating_sub(1),
            content_width,
            1,
        ),
    }
}

pub(super) fn render_dialog_header(
    label: &'static str,
    runes: &'static [char],
    area: Rect,
    buf: &mut Buffer,
) {
    let mut spans = vec![Span::styled(
        label,
        Style::default()
            .fg(ACCENT)
            .bg(MODAL_BG)
            .add_modifier(Modifier::BOLD),
    )];

    let label_width = usize::from(label.cell_width());
    let remaining_width = usize::from(area.width).saturating_sub(label_width);
    if remaining_width > 1 {
        spans.push(Span::styled(" ", Style::default().bg(MODAL_BG)));
        spans.extend(header_ornament_spans(
            remaining_width.saturating_sub(1),
            runes,
        ));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::default().bg(MODAL_BG))
        .render(area, buf);
}

pub(super) fn render_field_label(label: &'static str, active: bool, area: Rect, buf: &mut Buffer) {
    let style = if active {
        Style::default()
            .fg(ACCENT)
            .bg(MODAL_BG)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(MUTED_TEXT).bg(MODAL_BG)
    };
    Paragraph::new(Span::styled(label, style)).render(area, buf);
}

pub(super) fn render_inline_editor(
    editor: &PromptEditor,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let mut spans = vec![
        Span::styled("> ", Style::default().fg(ACCENT).bg(MODAL_BG)),
        Span::styled(editor.text(), Style::default().fg(TEXT).bg(MODAL_BG)),
    ];
    if cursor_visible {
        spans.push(Span::styled(" ", cursor_style()));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::default().bg(MODAL_BG))
        .render(area, buf);
}

pub(super) fn render_editor(
    editor: &PromptEditor,
    area: Rect,
    active: bool,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    buf.set_style(area, Style::default().fg(TEXT).bg(MODAL_BG));
    Paragraph::new(Span::styled(">", Style::default().fg(ACCENT).bg(MODAL_BG)))
        .render(Rect::new(area.x.saturating_add(1), area.y, 2, 1), buf);
    let input_area = Rect::new(
        area.x.saturating_add(3),
        area.y,
        area.width.saturating_sub(4),
        1,
    );
    if editor.is_empty() {
        render_empty_editor(input_area, active && cursor_visible, placeholder, buf);
        return;
    }

    let mut textarea = editor.textarea().clone();
    textarea.set_style(Style::default().fg(TEXT).bg(MODAL_BG));
    if !active || !cursor_visible {
        textarea.set_cursor_style(Style::default().fg(TEXT).bg(MODAL_BG));
    }
    (&textarea).render(input_area, buf);
}

pub(super) fn render_modal_frame(modal: Rect, buf: &mut Buffer) -> Rect {
    Clear.render(modal, buf);
    let block = modal_block();
    let inner = block.inner(modal);
    block.render(modal, buf);
    inner
}

pub(super) fn render_selectable_list(
    lines: Vec<Line<'static>>,
    selected: Option<usize>,
    highlight_symbol: &'static str,
    area: Rect,
    base_style: Style,
    selected_style: Style,
    buf: &mut Buffer,
) {
    buf.set_style(area, base_style);
    let selected = selected.filter(|index| *index < lines.len());
    let items = lines.into_iter().map(ListItem::new).collect::<Vec<_>>();
    let list = List::new(items)
        .style(base_style)
        .highlight_style(selected_style)
        .highlight_symbol(highlight_symbol)
        .highlight_spacing(HighlightSpacing::Always);
    let mut state = ListState::default().with_selected(selected);
    StatefulWidget::render(list, area, buf, &mut state);
}

pub(super) fn modal_block() -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Plain)
        .border_style(Style::default().fg(ACCENT).bg(MODAL_BG))
        .style(Style::default().fg(TEXT).bg(MODAL_BG))
}

pub(super) fn empty_list_line(message: &str, row_width: u16) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
}

pub(super) fn selected_row_style() -> Style {
    Style::default()
        .fg(APP_BG)
        .bg(HIGHLIGHT_BG)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn justify_between(left: &str, right: &str, row_width: u16) -> String {
    let width = usize::from(row_width);
    let left_width = usize::from(left.cell_width());
    let right_width = usize::from(right.cell_width());

    if left_width + right_width >= width {
        return pad_to_width(format!("{left} {right}"), row_width);
    }

    let gap = width.saturating_sub(left_width + right_width);
    format!("{left}{}{right}", " ".repeat(gap))
}

fn header_ornament_spans(width: usize, runes: &[char]) -> Vec<Span<'static>> {
    const GOLD_STOPS: [Color; 4] = [
        SECONDARY,
        Color::Rgb(160, 122, 45),
        Color::Rgb(186, 143, 56),
        ACCENT,
    ];
    let runes = if runes.is_empty() {
        COMMAND_HEADER_RUNES
    } else {
        runes
    };

    (0..width)
        .map(|index| {
            let color = GOLD_STOPS[index * GOLD_STOPS.len() / width.max(1)];
            let rune = runes[index % runes.len()];
            Span::styled(rune.to_string(), Style::default().fg(color).bg(MODAL_BG))
        })
        .collect()
}

fn render_empty_editor(
    area: Rect,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    if let Some(placeholder) = placeholder {
        Paragraph::new(Span::styled(
            placeholder.to_string(),
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        ))
        .render(
            Rect::new(
                area.x.saturating_add(1),
                area.y,
                area.width.saturating_sub(1),
                1,
            ),
            buf,
        );
    }
}

#[cfg(test)]
pub(in crate::ui::overlays) mod test_support {
    use ratatui::{buffer::Buffer, layout::Rect};

    pub(in crate::ui::overlays) fn buffer_text(buffer: &Buffer) -> String {
        buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>()
    }

    pub(in crate::ui::overlays) fn buffer_row(buffer: &Buffer, area: Rect, y: u16) -> String {
        let row_start = usize::from(y.saturating_sub(area.y)) * usize::from(area.width);
        buffer.content[row_start..row_start + usize::from(area.width)]
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>()
    }
}
