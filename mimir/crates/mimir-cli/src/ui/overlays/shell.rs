use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{
        Block, BorderType, Borders, Clear, HighlightSpacing, List, ListItem, ListState, Paragraph,
        StatefulWidget, Widget,
    },
};

use crate::state::TextEditor;

use super::super::{
    layout::{centered_rect, pad_to_width},
    theme::{
        self, accent_color, app_bg, cursor_style, modal_bg, muted_color, subtle_color, text_color,
    },
};

// U+2571 keeps the dialog ornament geometric and terminal-native without the lore-heavy rune tone.
const DIALOG_HEADER_ORNAMENT: &str = "╱";
pub(super) const DIALOG_SELECTION_SYMBOL: &str = "→ ";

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

pub(super) fn render_dialog_header(label: &str, area: Rect, buf: &mut Buffer) {
    let mut spans = vec![Span::styled(label, theme::dialog_title_style())];

    let label_width = usize::from(label.cell_width());
    let remaining_width = usize::from(area.width).saturating_sub(label_width);
    if remaining_width > 1 {
        spans.push(Span::styled(" ", Style::default().bg(modal_bg())));
        spans.extend(header_ornament_spans(remaining_width.saturating_sub(1)));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::default().bg(modal_bg()))
        .render(area, buf);
}

pub(super) fn render_field_label(label: &'static str, active: bool, area: Rect, buf: &mut Buffer) {
    let style = if active {
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(muted_color()).bg(modal_bg())
    };
    Paragraph::new(Span::styled(label, style)).render(area, buf);
}

pub(super) fn render_inline_editor(
    editor: &TextEditor,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let mut spans = vec![
        Span::styled("> ", Style::default().fg(accent_color()).bg(modal_bg())),
        Span::styled(
            editor.text(),
            Style::default().fg(text_color()).bg(modal_bg()),
        ),
    ];
    if cursor_visible {
        spans.push(Span::styled(" ", cursor_style()));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::default().bg(modal_bg()))
        .render(area, buf);
}

pub(super) fn render_editor(
    editor: &TextEditor,
    area: Rect,
    active: bool,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    buf.set_style(area, Style::default().fg(text_color()).bg(modal_bg()));
    Paragraph::new(Span::styled(
        ">",
        Style::default().fg(accent_color()).bg(modal_bg()),
    ))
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
    textarea.set_style(Style::default().fg(text_color()).bg(modal_bg()));
    if !active || !cursor_visible {
        textarea.set_cursor_style(Style::default().fg(text_color()).bg(modal_bg()));
    }
    (&textarea).render(input_area, buf);
}

pub(in crate::ui) fn render_modal_frame(modal: Rect, buf: &mut Buffer) -> Rect {
    Clear.render(modal, buf);
    buf.set_style(modal, Style::default().fg(text_color()).bg(modal_bg()));
    let block = modal_block();
    let inner = block.inner(modal);
    block.render(modal, buf);
    buf.set_style(inner, Style::default().fg(text_color()).bg(modal_bg()));
    inner
}

pub(super) fn render_selectable_list(
    lines: Vec<Line<'static>>,
    selected: Option<usize>,
    highlight_symbol: &'static str,
    area: Rect,
    base_style: Style,
    buf: &mut Buffer,
) {
    buf.set_style(area, base_style);
    let selected = selected.filter(|index| *index < lines.len());
    let items = lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            ListItem::new(if Some(index) == selected {
                selected_line(line)
            } else {
                line
            })
        })
        .collect::<Vec<_>>();
    let list = List::new(items)
        .style(base_style)
        .highlight_style(selection_fill())
        .highlight_symbol(highlight_symbol)
        .highlight_spacing(HighlightSpacing::Always);
    let mut state = ListState::default().with_selected(selected);
    StatefulWidget::render(list, area, buf, &mut state);
}

pub(super) fn modal_block() -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(theme::modal_border_style())
        .style(Style::default().fg(text_color()).bg(modal_bg()))
}

pub(super) fn empty_list_line(message: &str, row_width: u16) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
}

/// A selected row is filled with the accent colour across its full width.
fn selection_fill() -> Style {
    Style::default().fg(app_bg()).bg(accent_color())
}

/// Puts a row on the selection fill. Every span turns readable on the accent; body text turns bold,
/// while secondary text (dim, or coloured other than body text) keeps plain weight.
pub(in crate::ui) fn selected_line(mut line: Line<'static>) -> Line<'static> {
    line.style = selection_fill();
    for span in &mut line.spans {
        let secondary = span.style.add_modifier.contains(Modifier::DIM)
            || span.style.fg.is_some_and(|fg| fg != text_color());
        let weight = if secondary {
            Modifier::empty()
        } else {
            Modifier::BOLD
        };
        span.style = span
            .style
            .patch(selection_fill())
            .add_modifier(weight)
            .remove_modifier(Modifier::DIM);
    }
    line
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

pub(super) fn dialog_content_row(inner: Rect, row: u16) -> Rect {
    Rect::new(
        inner.x.saturating_add(2),
        inner.y.saturating_add(row),
        inner.width.saturating_sub(4),
        1,
    )
}

/// `Tab tabs · / search`: each hint's key in the accent colour, its label and
/// the separators dim; an item without a label is dim throughout.
pub(in crate::ui) fn key_hints(text: &str, base: Style) -> Line<'static> {
    let dim = base.fg(subtle_color());
    let key = base.fg(accent_color());
    let mut spans = Vec::new();
    for (index, item) in text.split(" · ").enumerate() {
        if index > 0 {
            spans.push(Span::styled(" · ", dim));
        }
        match item.split_once(' ') {
            Some((hint, label)) => {
                spans.push(Span::styled(hint.to_string(), key));
                spans.push(Span::styled(format!(" {label}"), dim));
            }
            None => spans.push(Span::styled(item.to_string(), dim)),
        }
    }
    Line::from(spans)
}

pub(super) fn dialog_footer_row(inner: Rect) -> Rect {
    Rect::new(
        inner.x.saturating_add(2),
        inner.bottom().saturating_sub(1),
        inner.width.saturating_sub(4),
        1,
    )
}

pub(super) fn selectable_row_width(row_width: u16, highlight_symbol: &str) -> u16 {
    row_width.saturating_sub(highlight_symbol.cell_width())
}

fn header_ornament_spans(width: usize) -> Vec<Span<'static>> {
    (0..width)
        .map(|_| {
            Span::styled(
                DIALOG_HEADER_ORNAMENT,
                Style::default().fg(accent_color()).bg(modal_bg()),
            )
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
            Style::default().fg(subtle_color()).bg(modal_bg()),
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

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use super::*;

    #[test]
    fn modal_frame_resets_every_cell_before_painting() {
        let area = Rect::new(0, 0, 16, 8);
        let modal = Rect::new(3, 2, 10, 4);
        let mut buffer = Buffer::empty(area);
        for cell in &mut buffer.content {
            cell.set_symbol("界");
            cell.set_fg(ratatui::style::Color::Red);
            cell.set_bg(ratatui::style::Color::Blue);
            cell.set_style(Style::default().add_modifier(Modifier::DIM | Modifier::CROSSED_OUT));
            cell.set_diff_option(ratatui::buffer::CellDiffOption::AlwaysUpdate);
        }

        let inner = render_modal_frame(modal, &mut buffer);

        assert_eq!(inner, Rect::new(4, 3, 8, 2));
        for y in modal.y..modal.bottom() {
            for x in modal.x..modal.right() {
                let cell = &buffer[(x, y)];
                assert_ne!(cell.symbol(), "界");
                assert_eq!(cell.bg, modal_bg());
                assert!(
                    !cell
                        .modifier
                        .intersects(Modifier::DIM | Modifier::CROSSED_OUT)
                );
                assert_eq!(cell.diff_option, ratatui::buffer::CellDiffOption::None);
            }
        }
    }
}
