use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;

use crate::ui::theme::{app_bg, muted_color, subtle_color};

const SEPARATOR: &str = "  ·  ";

#[derive(Clone, Copy)]
struct HelpItem {
    key: &'static str,
    description: &'static str,
}

const SEND: HelpItem = HelpItem {
    key: "Enter",
    description: " send",
};
const NEWLINE: HelpItem = HelpItem {
    key: "Shift+Enter",
    description: " newline",
};
const INTERRUPT: HelpItem = HelpItem {
    key: "Esc",
    description: " interrupt",
};
const HELP: HelpItem = HelpItem {
    key: "/help",
    description: "",
};
const THINKING: HelpItem = HelpItem {
    key: "Ctrl+O",
    description: " thinking",
};

pub(in crate::ui) fn render_composer_help(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }

    buf.set_style(area, Style::default().bg(app_bg()));
    let active = app.state.view.is_streaming || app.is_compressing_context();
    let candidates: &[&[HelpItem]] = if active {
        &[
            &[SEND, NEWLINE, INTERRUPT, THINKING, HELP],
            &[SEND, INTERRUPT, THINKING, HELP],
            &[INTERRUPT, THINKING, HELP],
            &[INTERRUPT, HELP],
            &[HELP],
        ]
    } else {
        &[
            &[SEND, NEWLINE, THINKING, HELP],
            &[SEND, THINKING, HELP],
            &[SEND, HELP],
            &[HELP],
        ]
    };
    let items = candidates
        .iter()
        .copied()
        .find(|items| help_width(items) <= usize::from(area.width))
        .unwrap_or(&[HELP]);

    Paragraph::new(help_line(items)).render(area, buf);
}

fn help_width(items: &[HelpItem]) -> usize {
    items
        .iter()
        .map(|item| usize::from(item.key.cell_width()) + usize::from(item.description.cell_width()))
        .sum::<usize>()
        .saturating_add(
            usize::from(SEPARATOR.cell_width()).saturating_mul(items.len().saturating_sub(1)),
        )
}

fn help_line(items: &[HelpItem]) -> Line<'static> {
    let mut spans = Vec::new();
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            spans.push(Span::styled(
                SEPARATOR,
                Style::default().fg(muted_color()).bg(app_bg()),
            ));
        }
        spans.push(Span::styled(
            item.key,
            Style::default().fg(subtle_color()).bg(app_bg()),
        ));
        if !item.description.is_empty() {
            spans.push(Span::styled(
                item.description,
                Style::default().fg(subtle_color()).bg(app_bg()),
            ));
        }
    }
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_text(buffer: &Buffer, area: Rect) -> String {
        (area.left()..area.right())
            .map(|x| buffer[(x, area.y)].symbol())
            .collect()
    }

    #[tokio::test]
    async fn idle_help_uses_real_bindings_without_interrupt_or_button() {
        let app = App::new();
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);

        render_composer_help(&app, area, &mut buffer);

        let text = row_text(&buffer, area);
        assert!(text.contains("Enter send"));
        assert!(text.contains("Shift+Enter newline"));
        assert!(text.contains("/help"));
        assert!(!text.contains("Esc interrupt"));
        assert!(!text.contains("Send"));

        assert_eq!(buffer[(0, area.y)].fg, subtle_color());
        assert_eq!(buffer[(6, area.y)].fg, subtle_color());
        assert!(buffer.content.iter().all(|cell| cell.bg == app_bg()));
    }

    #[tokio::test]
    async fn active_and_narrow_help_prioritizes_interrupt_and_help() {
        let mut app = App::new();
        app.state.begin_stream();
        let wide = Rect::new(0, 0, 80, 1);
        let mut wide_buffer = Buffer::empty(wide);
        render_composer_help(&app, wide, &mut wide_buffer);
        assert!(row_text(&wide_buffer, wide).contains("Esc interrupt"));

        let narrow = Rect::new(0, 0, 24, 1);
        let mut narrow_buffer = Buffer::empty(narrow);
        render_composer_help(&app, narrow, &mut narrow_buffer);
        let text = row_text(&narrow_buffer, narrow);
        assert!(text.contains("Esc interrupt"), "{text:?}");
        assert!(text.contains("/help"), "{text:?}");
        assert!(!text.contains("Shift+Enter"), "{text:?}");
    }
}
