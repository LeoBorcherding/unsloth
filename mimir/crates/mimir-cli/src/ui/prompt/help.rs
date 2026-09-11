use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::ui::theme::{accent_color, app_bg, muted_color};

const SEPARATOR: &str = " | ";

#[derive(Clone, Copy)]
struct HelpItem {
    key: &'static str,
    description: &'static str,
}

const SEND: HelpItem = HelpItem {
    key: "Enter",
    description: "send",
};
const MODE: HelpItem = HelpItem {
    key: "Shift+Tab",
    description: "mode",
};
const NEWLINE: HelpItem = HelpItem {
    key: "Shift+Enter",
    description: "newline",
};
const INTERRUPT: HelpItem = HelpItem {
    key: "Esc",
    description: "interrupt",
};
const HELP: HelpItem = HelpItem {
    key: "/help",
    description: "shortcuts",
};
const THINKING: HelpItem = HelpItem {
    key: "Ctrl+O",
    description: "thinking",
};

pub(in crate::ui) fn render_composer_help(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }

    buf.set_style(area, Style::default().bg(app_bg()));
    Paragraph::new(help_line(
        app.state.view.is_streaming,
        app.is_compressing_context(),
        area.width,
    ))
    .render(area, buf);
}

fn help_line(streaming: bool, compressing: bool, width: u16) -> Line<'static> {
    // Keep actionable primary hints before optional editing and display hints.
    let items: &[HelpItem] = if compressing {
        &[INTERRUPT, HELP, NEWLINE, THINKING]
    } else if streaming {
        &[INTERRUPT, SEND, HELP, NEWLINE, THINKING]
    } else {
        &[SEND, MODE, HELP, NEWLINE, THINKING]
    };
    let mut spans = Vec::new();
    let mut used = 0;
    let description_style = Style::default().fg(muted_color()).bg(app_bg());
    for item in items {
        let separator_width = if spans.is_empty() {
            0
        } else {
            SEPARATOR.cell_width()
        };
        let item_width = item.key.cell_width() + 2 + item.description.cell_width();
        if used + separator_width + item_width > width {
            continue;
        }
        used += separator_width + item_width;
        if !spans.is_empty() {
            spans.push(Span::styled(SEPARATOR, description_style));
        }
        spans.push(Span::styled(
            item.key,
            Style::default()
                .fg(accent_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(": ", description_style));
        spans.push(Span::styled(item.description, description_style));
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
    async fn idle_help_uses_emphasized_real_bindings() {
        let app = App::new();
        let area = Rect::new(0, 0, 120, 1);
        let mut buffer = Buffer::empty(area);
        render_composer_help(&app, area, &mut buffer);
        let text = row_text(&buffer, area);
        assert!(text.starts_with("Enter: send | Shift+Tab: mode | /help: shortcuts"));
        assert!(text.contains("Shift+Enter: newline | Ctrl+O: thinking"));
        assert!(!text.contains("Esc"));
        assert_eq!(buffer[(0, 0)].fg, accent_color());
        assert!(buffer[(0, 0)].modifier.contains(Modifier::BOLD));
        assert_eq!(buffer[(7, 0)].fg, muted_color());
        assert!(!buffer[(7, 0)].modifier.contains(Modifier::BOLD));
        assert!(buffer.content.iter().all(|cell| cell.bg == app_bg()));
    }

    #[tokio::test]
    async fn streaming_prioritizes_interrupt_without_mode() {
        let mut app = App::new();
        app.state.begin_stream();
        let area = Rect::new(0, 0, 120, 1);
        let mut buffer = Buffer::empty(area);
        render_composer_help(&app, area, &mut buffer);
        let text = row_text(&buffer, area);
        assert!(text.starts_with("Esc: interrupt | Enter: send | /help: shortcuts"));
        assert!(!text.contains("Shift+Tab"));
    }

    #[test]
    fn compression_never_advertises_send() {
        for streaming in [false, true] {
            let text = help_line(streaming, true, 120).to_string();
            assert!(text.starts_with("Esc: interrupt | /help: shortcuts"));
            assert!(!text.contains("Enter: send"));
            assert!(!text.contains("Shift+Tab"));
        }
    }

    #[test]
    fn responsive_help_keeps_complete_prioritized_items() {
        assert_eq!(
            help_line(false, false, 48).to_string(),
            "Enter: send | Shift+Tab: mode | /help: shortcuts"
        );
        assert_eq!(
            help_line(false, false, 29).to_string(),
            "Enter: send | Shift+Tab: mode"
        );
        assert_eq!(
            help_line(true, false, 33).to_string(),
            "Esc: interrupt | Enter: send"
        );
        for streaming in [false, true] {
            for compressing in [false, true] {
                for width in 0..=120 {
                    let line = help_line(streaming, compressing, width);
                    assert!(line.width() <= usize::from(width));
                    assert!(!line.to_string().ends_with(SEPARATOR));
                }
            }
        }
        assert_eq!(help_line(false, false, 10).to_string(), "");
    }
}
