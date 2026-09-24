use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

use crate::state::WarningsOverlay;

use super::super::{
    layout::centered_rect,
    text::width::truncate_to_width_with_ellipsis,
    theme::{modal_bg, muted_color, subtle_color, text_color, warning_color},
};
use super::shell::{
    dialog_content_row, dialog_footer_row, render_dialog_header, render_modal_frame,
    render_selectable_list,
};

const WARNINGS_DIALOG_WIDTH: u16 = 84;
const WARNINGS_MAX_VISIBLE_ROWS: usize = 8;
const WARNINGS_DETAIL_ROWS: u16 = 6;
const WARNING_MARKER: &str = "⚠ ";

pub(super) fn render(warnings: &WarningsOverlay, area: Rect, buf: &mut Buffer) {
    let list_rows =
        u16::try_from(warnings.warnings.len().clamp(1, WARNINGS_MAX_VISIBLE_ROWS)).unwrap_or(1);
    // Header, gap, list, gap, details, gap, footer, plus the border.
    let height = list_rows + WARNINGS_DETAIL_ROWS + 7;
    let modal = centered_rect(area, WARNINGS_DIALOG_WIDTH, height);
    let inner = render_modal_frame(modal, buf);
    if inner.is_empty() {
        return;
    }
    render_dialog_header("Warnings", dialog_content_row(inner, 0), buf);

    let list = Rect {
        height: list_rows,
        ..dialog_content_row(inner, 2)
    };
    let width = usize::from(list.width.saturating_sub(WARNING_MARKER.cell_width()));
    let lines = if warnings.warnings.is_empty() {
        vec![Line::from(Span::styled(
            "No warnings",
            Style::default().fg(subtle_color()),
        ))]
    } else {
        warnings
            .warnings
            .iter()
            .map(|warning| {
                let summary = warning.lines().next().unwrap_or_default();
                Line::from(vec![
                    Span::styled(WARNING_MARKER, Style::default().fg(warning_color())),
                    Span::styled(
                        truncate_to_width_with_ellipsis(summary, width),
                        Style::default().fg(text_color()),
                    ),
                ])
            })
            .collect()
    };
    render_selectable_list(
        lines,
        (!warnings.warnings.is_empty()).then_some(warnings.selected),
        "",
        list,
        Style::default().fg(text_color()).bg(modal_bg()),
        buf,
    );

    if let Some(warning) = warnings.warnings.get(warnings.selected) {
        let details = Rect {
            height: WARNINGS_DETAIL_ROWS,
            ..dialog_content_row(inner, list_rows + 3)
        };
        Paragraph::new(warning.as_str())
            .style(Style::default().fg(muted_color()).bg(modal_bg()))
            .wrap(Wrap { trim: false })
            .render(details, buf);
    }

    Paragraph::new(Span::styled(
        "↑/↓ choose · esc close",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(dialog_footer_row(inner), buf);
}

#[cfg(test)]
mod tests {
    use super::super::shell::test_support::buffer_text;
    use super::*;

    #[test]
    fn lists_summaries_and_wraps_the_selected_warning_in_full() {
        let area = Rect::new(0, 0, 60, 24);
        let mut buffer = Buffer::empty(area);
        let long = "dev.mimir.loop · linking: unsupported Component import wasi:http/outgoing-handler@0.2.0 in the plugin artifact";
        let mut overlay = WarningsOverlay::new(vec![
            "Ignoring subagents.widget: expected background or off".into(),
            long.into(),
        ]);
        overlay.select_next();

        render(&overlay, area, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("Warnings"));
        assert!(text.contains("⚠ Ignoring subagents.widget"));
        assert!(text.contains("⚠ dev.mimir.loop · linking: unsupported"));
        // The summary row is truncated; the details show the rest.
        assert!(text.contains("outgoing-handler@0.2.0"));
        assert!(text.contains("artifact"));
        assert!(text.contains("esc close"));
    }
}
