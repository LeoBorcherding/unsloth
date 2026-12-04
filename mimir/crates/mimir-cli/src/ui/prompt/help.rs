use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::ui::theme::{app_bg, muted_color, subtle_color, text_color, warning_color};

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
const STEER: HelpItem = HelpItem {
    key: "Enter",
    description: "steer",
};
const QUEUE: HelpItem = HelpItem {
    key: "Tab",
    description: "queue",
};
const MODE: HelpItem = HelpItem {
    key: "Shift+Tab",
    description: "mode",
};
const INTERRUPT: HelpItem = HelpItem {
    key: "Esc",
    description: "interrupt",
};
const DETAILS: HelpItem = HelpItem {
    key: "Ctrl+O",
    description: "details",
};
/// The warnings view's own keys, in place of the composer's.
const WARNINGS_VIEW: [HelpItem; 3] = [
    HelpItem {
        key: "Esc",
        description: "back",
    },
    HelpItem {
        key: "←/→",
        description: "warning",
    },
    HelpItem {
        key: "↑/↓",
        description: "scroll",
    },
];

pub(in crate::ui) fn render_composer_help(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }

    buf.set_style(area, Style::default().bg(app_bg()));
    let viewing_warnings = matches!(app.state.view.overlay, crate::state::Overlay::Warnings(_));
    let notice = (!viewing_warnings)
        .then(|| warnings_notice(app.state.view.warnings.len(), area))
        .flatten();
    let help_width = notice
        .as_ref()
        .map_or(area.width, |(notice, _)| notice.x - area.x - 1);
    let mut line = if app.state.view.quit_armed {
        quit_hint_line()
    } else if viewing_warnings {
        item_line(&WARNINGS_VIEW, help_width)
    } else if app.session_navigation_label().is_some() {
        item_line(
            &[HelpItem {
                key: "Esc",
                description: "cancel open",
            }],
            help_width,
        )
    } else {
        help_line(
            app.state.view.is_streaming || app.stream_escape_is_available(),
            app.is_compressing_context(),
            help_width,
        )
    };
    if app.state.view.overlay.is_open() {
        for span in &mut line.spans {
            span.style = span
                .style
                .fg(subtle_color())
                .remove_modifier(Modifier::BOLD);
        }
    }
    Paragraph::new(line).render(
        Rect {
            width: help_width,
            ..area
        },
        buf,
    );
    if let Some((notice, line)) = notice {
        Paragraph::new(line).render(notice, buf);
    }
}

/// Where the footer's warnings notice sits, for pointer hits.
pub(in crate::ui) fn warnings_notice_area(count: usize, area: Rect) -> Option<Rect> {
    warnings_notice(count, area).map(|(notice, _)| notice)
}

/// Right-aligned `⚠ 3 warnings · F2`, narrowing to `⚠ 3 · F2` and then `⚠ 3`;
/// one cell always separates it from the help.
fn warnings_notice(count: usize, area: Rect) -> Option<(Rect, Line<'static>)> {
    if count == 0 || area.is_empty() {
        return None;
    }
    let count_style = Style::default().fg(warning_color()).bg(app_bg());
    let key_style = Style::default().fg(muted_color()).bg(app_bg());
    let noun = if count == 1 { "warning" } else { "warnings" };
    let line = [
        vec![
            Span::styled(format!("⚠ {count} {noun}"), count_style),
            Span::styled(" · F2", key_style),
        ],
        vec![
            Span::styled(format!("⚠ {count}"), count_style),
            Span::styled(" · F2", key_style),
        ],
        vec![Span::styled(format!("⚠ {count}"), count_style)],
    ]
    .into_iter()
    .map(Line::from)
    .find(|line| line.width() < usize::from(area.width))?;
    let width = u16::try_from(line.width()).ok()?;
    let notice = Rect::new(area.right() - width, area.y, width, 1);
    Some((notice, line))
}

/// Replaces the help after a first Ctrl+C, until any other input disarms quit.
fn quit_hint_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(
            "Ctrl+C",
            Style::default()
                .fg(text_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            " again to quit",
            Style::default().fg(subtle_color()).bg(app_bg()),
        ),
    ])
}

fn help_line(active: bool, compressing: bool, width: u16) -> Line<'static> {
    let items: &[HelpItem] = if compressing {
        &[INTERRUPT]
    } else if active {
        &[INTERRUPT, STEER, QUEUE, DETAILS]
    } else {
        &[SEND, MODE, DETAILS]
    };
    item_line(items, width)
}

fn item_line(items: &[HelpItem], width: u16) -> Line<'static> {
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
        assert_eq!(
            text.trim_end(),
            "Enter: send | Shift+Tab: mode | Ctrl+O: details"
        );
        assert_eq!(buffer[(0, 0)].fg, text_color());
        assert!(buffer[(0, 0)].modifier.contains(Modifier::BOLD));
        assert_eq!(buffer[(7, 0)].fg, subtle_color());
        assert!(!buffer[(7, 0)].modifier.contains(Modifier::BOLD));
        assert!(buffer.content.iter().all(|cell| cell.bg == app_bg()));
    }

    #[tokio::test]
    async fn composer_chrome_is_quiet_behind_a_dialog() {
        let mut app = App::new();
        app.state.view.overlay = crate::state::Overlay::Sessions(Box::new(
            crate::state::SessionsOverlay::loading(1, "open"),
        ));
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);
        render_composer_help(&app, area, &mut buffer);
        assert_eq!(buffer[(0, 0)].fg, subtle_color());
        assert!(!buffer[(0, 0)].modifier.contains(Modifier::BOLD));

        let area = Rect::new(0, 0, 80, 3);
        let mut buffer = Buffer::empty(area);
        let mut cache = crate::ui::prompt::PromptRenderCache::default();
        crate::ui::prompt::render_prompt_area_cached(&app, area, &mut cache, &mut buffer);
        assert_eq!(buffer[(0, 0)].symbol(), "╭");
        assert_eq!(buffer[(0, 0)].fg, subtle_color());
    }

    #[tokio::test]
    async fn warnings_notice_is_right_aligned_and_narrows() {
        let mut app = App::new();
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);
        render_composer_help(&app, area, &mut buffer);
        assert!(!row_text(&buffer, area).contains('⚠'));

        app.state.add_warning("first");
        let mut buffer = Buffer::empty(area);
        render_composer_help(&app, area, &mut buffer);
        let text = row_text(&buffer, area);
        assert!(text.ends_with(" ⚠ 1 warning · F2"), "{text}");
        assert!(text.starts_with("Enter: send"), "{text}");
        assert_eq!(buffer[(64, 0)].fg, warning_color());
        assert_eq!(buffer[(79, 0)].fg, muted_color());

        app.state.add_warning("second");
        let notice = |width| {
            warnings_notice(app.state.view.warnings.len(), Rect::new(0, 0, width, 1))
                .map(|(_, line)| line.to_string())
        };
        assert_eq!(notice(80).as_deref(), Some("⚠ 2 warnings · F2"));
        assert_eq!(notice(12).as_deref(), Some("⚠ 2 · F2"));
        assert_eq!(notice(6).as_deref(), Some("⚠ 2"));
        assert_eq!(notice(3), None);
        assert_eq!(
            warnings_notice_area(2, Rect::new(4, 9, 80, 1)),
            Some(Rect::new(67, 9, 17, 1))
        );
    }

    #[tokio::test]
    async fn armed_quit_replaces_help_until_disarmed() {
        let mut app = App::new();
        app.state.add_warning("first");
        let area = Rect::new(0, 0, 80, 1);
        let render = |app: &App| {
            let mut buffer = Buffer::empty(area);
            render_composer_help(app, area, &mut buffer);
            row_text(&buffer, area)
        };

        app.state.view.quit_armed = true;
        let text = render(&app);
        assert!(text.starts_with("Ctrl+C again to quit "), "{text}");
        assert!(!text.contains("Enter: send"), "{text}");
        assert!(text.ends_with(" ⚠ 1 warning · F2"), "{text}");

        app.state.view.quit_armed = false;
        let text = render(&app);
        assert!(text.starts_with("Enter: send"), "{text}");
        assert!(!text.contains("again to quit"), "{text}");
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
            "Enter: send | Shift+Tab: mode | Ctrl+O: details"
        );
        assert_eq!(
            help_line(false, false, 46).to_string(),
            "Enter: send | Shift+Tab: mode"
        );
        assert_eq!(
            help_line(false, false, 29).to_string(),
            "Enter: send | Shift+Tab: mode"
        );
        assert_eq!(
            help_line(true, false, 33).to_string(),
            "Esc: interrupt | Enter: steer"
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
