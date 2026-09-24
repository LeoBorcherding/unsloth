//! The warnings view shown in place of the composer: one warning at a time,
//! wrapped in full, scrolled with the arrows.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::Line,
    widgets::{Paragraph, Widget},
};

use crate::state::WarningsOverlay;
use crate::ui::text::wrap::{WrapOptions, adaptive_wrap_line};
use crate::ui::theme::{app_bg, text_color, warning_color};

/// Title, gap and ten rows of text.
pub(super) const WARNINGS_VIEW_HEIGHT: u16 = 12;
const WARNINGS_VIEW_MARGIN: u16 = 2;

pub(super) fn render_warnings_view(warnings: &WarningsOverlay, area: Rect, buf: &mut Buffer) {
    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
    let area = Rect {
        x: area.x + WARNINGS_VIEW_MARGIN,
        width: area.width.saturating_sub(WARNINGS_VIEW_MARGIN * 2),
        ..area
    };
    if area.is_empty() {
        return;
    }
    let title = match warnings.warnings.len() {
        0 => "Warnings".to_string(),
        count => format!("⚠ Warnings · {} of {count}", warnings.current + 1),
    };
    Paragraph::new(Line::styled(
        title,
        Style::default()
            .fg(warning_color())
            .add_modifier(Modifier::BOLD),
    ))
    .render(Rect { height: 1, ..area }, buf);

    let body = Rect {
        y: area.y + 2,
        height: area.height.saturating_sub(2),
        ..area
    };
    let text = warnings
        .warnings
        .get(warnings.current)
        .map_or("No warnings", String::as_str);
    let options = WrapOptions::new(usize::from(body.width.max(1)));
    let lines: Vec<Line<'static>> = text
        .lines()
        .flat_map(|line| adaptive_wrap_line(&Line::raw(line), &options))
        .collect();
    let rows = usize::from(body.height);
    warnings
        .max_offset
        .set(lines.len().saturating_sub(rows.max(1)));
    let offset = warnings.offset.min(warnings.max_offset.get());
    Paragraph::new(
        lines
            .into_iter()
            .skip(offset)
            .take(rows)
            .collect::<Vec<_>>(),
    )
    .render(body, buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(buffer: &Buffer) -> String {
        let area = buffer.area;
        (area.y..area.bottom())
            .map(|y| {
                (area.x..area.right())
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn shows_one_warning_wrapped_in_full_and_scrolls_to_its_end() {
        let long = "dev.mimir.loop · linking: unsupported Component import \
                    wasi:http/outgoing-handler@0.2.0 in the plugin artifact";
        let mut warnings = WarningsOverlay::new(vec!["first".into(), long.into()]);
        warnings.show_next();
        let area = Rect::new(0, 0, 30, 5);
        let mut buffer = Buffer::empty(area);

        render_warnings_view(&warnings, area, &mut buffer);
        let shown = text(&buffer);
        assert!(shown.contains("⚠ Warnings · 2 of 2"), "{shown}");
        assert!(shown.contains("dev.mimir.loop"), "{shown}");
        assert!(!shown.contains("first"), "{shown}");

        warnings.scroll(100);
        let mut buffer = Buffer::empty(area);
        render_warnings_view(&warnings, area, &mut buffer);
        let shown = text(&buffer);
        assert!(shown.contains("artifact"), "{shown}");
        assert_eq!(warnings.offset, warnings.max_offset.get());

        warnings.show_previous();
        assert_eq!((warnings.current, warnings.offset), (0, 0));
    }
}
