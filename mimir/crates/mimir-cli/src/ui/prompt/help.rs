use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::ui::theme::{app_bg, subtle_color, text_color};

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
const INTERRUPT: HelpItem = HelpItem {
    key: "Esc",
    description: "interrupt",
};

pub(in crate::ui) fn render_composer_help(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }

    buf.set_style(area, Style::default().bg(app_bg()));
    Paragraph::new(footer_line(
        app.state.view.is_streaming,
        app.is_compressing_context(),
        area.width,
        app.running_terminal_count(),
    ))
    .render(area, buf);
}

fn footer_line(streaming: bool, compressing: bool, width: u16, running: usize) -> Line<'static> {
    if running == 0 {
        return help_line(streaming, compressing, width);
    }
    let noun = if running == 1 {
        "terminal"
    } else {
        "terminals"
    };
    let summaries = [
        format!("{running} {noun} running · "),
        format!("{running} running · "),
        format!("{running} · "),
    ];
    let Some(summary) = summaries
        .into_iter()
        .find(|text| text.cell_width() + 3 <= width)
    else {
        return Line::default();
    };
    let summary_width = summary.cell_width() + 3;
    // This is the broker-owned Footer row below the composer. A plugin Footer
    // replacement still owns that region; no extra row or above-composer slot.
    let mut line = help_line(
        streaming,
        compressing,
        width.saturating_sub(summary_width + 2),
    );
    if !line.spans.is_empty() {
        let gap = usize::from(width - summary_width).saturating_sub(line.width());
        line.spans.push(Span::raw(" ".repeat(gap)));
    }
    line.spans.push(Span::styled(
        summary,
        Style::default().fg(subtle_color()).bg(app_bg()),
    ));
    line.spans.push(Span::styled(
        "/ps",
        Style::default()
            .fg(text_color())
            .bg(app_bg())
            .add_modifier(Modifier::BOLD),
    ));
    line
}

fn help_line(streaming: bool, compressing: bool, width: u16) -> Line<'static> {
    let items: &[HelpItem] = if compressing {
        &[INTERRUPT]
    } else if streaming {
        &[INTERRUPT, SEND]
    } else {
        &[SEND, MODE]
    };
    let mut spans = Vec::new();
    let mut used = 0;
    let description_style = Style::default().fg(subtle_color()).bg(app_bg());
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
                .fg(text_color())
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

    #[test]
    fn process_summary_prioritizes_complete_count_and_ps_at_narrow_widths() {
        for width in [40, 80, 120] {
            let text = footer_line(false, false, width, 2).to_string();
            assert!(text.contains("2 terminals running · /ps"));
            assert!(text.len() <= usize::from(width) + 2); // UTF-8 middle dot
        }
        assert_eq!(
            footer_line(false, false, 40, 2).to_string(),
            "Enter: send    2 terminals running · /ps"
        );
        assert!(
            footer_line(false, false, 80, 1)
                .to_string()
                .contains("1 terminal running")
        );
        assert_eq!(
            footer_line(false, false, 80, 0),
            help_line(false, false, 80)
        );
        for width in 0..=120 {
            for count in [1, 2, 32] {
                let line = footer_line(true, false, width, count);
                assert!(line.width() <= usize::from(width));
                if width >= 10 {
                    assert!(line.to_string().contains(&count.to_string()));
                    assert!(line.to_string().ends_with("/ps"));
                }
            }
        }
    }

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
        assert_eq!(text.trim_end(), "Enter: send | Shift+Tab: mode");
        assert_eq!(buffer[(0, 0)].fg, text_color());
        assert!(buffer[(0, 0)].modifier.contains(Modifier::BOLD));
        assert_eq!(buffer[(7, 0)].fg, subtle_color());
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
        assert_eq!(text.trim_end(), "Esc: interrupt | Enter: send");
    }

    #[test]
    fn compression_never_advertises_send() {
        for streaming in [false, true] {
            let text = help_line(streaming, true, 120).to_string();
            assert_eq!(text, "Esc: interrupt");
        }
    }

    #[test]
    fn responsive_help_keeps_complete_prioritized_items() {
        assert_eq!(
            help_line(false, false, 48).to_string(),
            "Enter: send | Shift+Tab: mode"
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
