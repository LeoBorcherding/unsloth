use cersei_tools::status_update::{StatusItem, StatusItemStatus};
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::StatusState;

use super::theme::{
    accent_color, app_bg, muted_color, subtle_color, success_color, text_color, warning_color,
};

pub(super) const MAX_STATUS_HEIGHT: u16 = 6;

pub(super) fn render_status_band(state: &StatusState, area: Rect, buf: &mut Buffer) {
    if state.is_empty() || area.height == 0 {
        return;
    }

    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
    render_header(state, area, buf);

    let row_capacity = usize::from(area.height.saturating_sub(1));
    if row_capacity == 0 {
        return;
    }

    let rows = visible_rows(state.items(), row_capacity);
    for (row_index, row) in rows.iter().enumerate() {
        let y = area
            .y
            .saturating_add(1)
            .saturating_add(u16::try_from(row_index).unwrap_or(u16::MAX));
        if y >= area.bottom() {
            break;
        }

        let connector = if row_index + 1 == rows.len() {
            "└─ "
        } else {
            "├─ "
        };
        render_row(connector, row, area, y, buf);
    }
}

fn render_header(state: &StatusState, area: Rect, buf: &mut Buffer) {
    let title = format!(
        " Work Status ({}/{})",
        state.completed_count(),
        state.total_count()
    );
    let padding =
        usize::from(area.width).saturating_sub(usize::from("●".cell_width() + title.cell_width()));
    Paragraph::new(Line::from(vec![
        Span::styled(
            "●",
            Style::default()
                .fg(accent_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            title,
            Style::default()
                .fg(text_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            " ".repeat(padding),
            Style::default().fg(text_color()).bg(app_bg()),
        ),
    ]))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}

fn render_row(connector: &str, row: &StatusRow<'_>, area: Rect, y: u16, buf: &mut Buffer) {
    let line = match row {
        StatusRow::Item { index, status } => status_line(connector, *index, status),
        StatusRow::Overflow { hidden } => Line::from(vec![
            Span::styled(
                connector.to_string(),
                Style::default().fg(muted_color()).bg(app_bg()),
            ),
            Span::styled(
                format!("... {hidden} more"),
                Style::default().fg(subtle_color()).bg(app_bg()),
            ),
        ]),
    };
    Paragraph::new(line).render(Rect::new(area.x, y, area.width, 1), buf);
}

fn status_line(connector: &str, index: usize, status: &StatusItem) -> Line<'static> {
    let (icon, style) = match status.status {
        StatusItemStatus::Completed => ("✓", Style::default().fg(success_color()).bg(app_bg())),
        StatusItemStatus::InProgress => (
            "◐",
            Style::default()
                .fg(warning_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
        StatusItemStatus::Pending => ("○", Style::default().fg(subtle_color()).bg(app_bg())),
        StatusItemStatus::Cancelled => ("⊘", Style::default().fg(muted_color()).bg(app_bg())),

        StatusItemStatus::Failed => (
            "!",
            Style::default()
                .fg(warning_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
    };
    let text_style = match status.status {
        StatusItemStatus::Completed | StatusItemStatus::Cancelled | StatusItemStatus::Failed => {
            Style::default().fg(muted_color()).bg(app_bg())
        }
        StatusItemStatus::InProgress => Style::default().fg(text_color()).bg(app_bg()),
        StatusItemStatus::Pending => Style::default().fg(subtle_color()).bg(app_bg()),
    };

    Line::from(vec![
        Span::styled(
            connector.to_string(),
            Style::default().fg(muted_color()).bg(app_bg()),
        ),
        Span::styled(icon.to_string(), style),
        Span::raw(" "),
        Span::styled(
            format!("#{} ", index + 1),
            Style::default().fg(accent_color()).bg(app_bg()),
        ),
        Span::styled(status.step.clone(), text_style),
    ])
}

#[derive(Debug, Clone, Copy)]
enum StatusRow<'a> {
    Item {
        index: usize,
        status: &'a StatusItem,
    },
    Overflow {
        hidden: usize,
    },
}

fn visible_rows(items: &[StatusItem], row_capacity: usize) -> Vec<StatusRow<'_>> {
    if row_capacity == 0 {
        return Vec::new();
    }
    if items.len() <= row_capacity {
        return items
            .iter()
            .enumerate()
            .map(|(index, status)| StatusRow::Item { index, status })
            .collect();
    }

    let item_capacity = row_capacity.saturating_sub(1);
    let mut selected = Vec::new();
    push_matching(
        items,
        StatusItemStatus::InProgress,
        item_capacity,
        &mut selected,
    );
    push_matching(
        items,
        StatusItemStatus::Pending,
        item_capacity,
        &mut selected,
    );

    push_matching(
        items,
        StatusItemStatus::Failed,
        item_capacity,
        &mut selected,
    );
    push_matching(
        items,
        StatusItemStatus::Completed,
        item_capacity,
        &mut selected,
    );
    push_matching(
        items,
        StatusItemStatus::Cancelled,
        item_capacity,
        &mut selected,
    );

    let mut rows = selected
        .iter()
        .filter_map(|index| {
            items.get(*index).map(|status| StatusRow::Item {
                index: *index,
                status,
            })
        })
        .collect::<Vec<_>>();
    rows.push(StatusRow::Overflow {
        hidden: items.len().saturating_sub(rows.len()),
    });
    rows
}

fn push_matching(
    items: &[StatusItem],
    target_status: StatusItemStatus,
    item_capacity: usize,
    selected: &mut Vec<usize>,
) {
    if selected.len() >= item_capacity {
        return;
    }

    for (index, item) in items.iter().enumerate() {
        if selected.len() >= item_capacity {
            break;
        }
        if item.status == target_status && !selected.contains(&index) {
            selected.push(index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(content: &str, status: StatusItemStatus) -> StatusItem {
        StatusItem {
            step: content.to_string(),
            status,
        }
    }

    #[test]
    fn renders_header_and_rows() {
        let state = StatusState::from_items(vec![
            status("Map repository", StatusItemStatus::Completed),
            status("Inspect package", StatusItemStatus::InProgress),
            status("Summarize findings", StatusItemStatus::Pending),
        ]);
        let area = Rect::new(0, 0, 80, 4);
        let mut buffer = Buffer::empty(area);

        render_status_band(&state, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("● Work Status (1/3)"));
        assert!(text.contains("✓ #1 Map repository"));
        assert!(text.contains("◐ #2 Inspect package"));
        assert!(text.contains("○ #3 Summarize findings"));
        assert_eq!(buffer[(0, 0)].fg, accent_color());
        assert_eq!(buffer[(2, 0)].fg, text_color());
    }

    #[test]
    fn visible_rows_prefers_active_and_pending_when_capped() {
        let items = vec![
            status("Done A", StatusItemStatus::Completed),
            status("Active", StatusItemStatus::InProgress),
            status("Pending", StatusItemStatus::Pending),
            status("Done B", StatusItemStatus::Completed),
            status("Failed", StatusItemStatus::Failed),
        ];

        let rows = visible_rows(&items, 4);

        assert_eq!(rows.len(), 4);
        assert!(matches!(rows[0], StatusRow::Item { index: 1, .. }));
        assert!(matches!(rows[1], StatusRow::Item { index: 2, .. }));
        assert!(matches!(rows[2], StatusRow::Item { index: 4, .. }));
        assert!(matches!(rows[3], StatusRow::Overflow { hidden: 2 }));
    }
}
