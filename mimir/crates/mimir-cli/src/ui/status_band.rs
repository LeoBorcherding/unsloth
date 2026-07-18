use cersei_tools::status_update::{StatusItem, StatusItemStatus};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::StatusState;

use super::{
    text::width::{truncate_to_width, truncate_to_width_with_ellipsis},
    theme::{
        accent_color, app_bg, muted_color, subtle_color, success_color, text_color, warning_color,
    },
};

pub(super) const MAX_STATUS_HEIGHT: u16 = 6;

pub(super) fn render_status_band(state: &StatusState, area: Rect, buf: &mut Buffer) {
    if state.is_empty() || area.height == 0 {
        return;
    }

    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
    render_header(state, area, buf);

    let row_capacity = usize::from(area.height.saturating_sub(1));
    for (row_index, row) in visible_rows(state.items(), row_capacity).iter().enumerate() {
        let y = area
            .y
            .saturating_add(1)
            .saturating_add(u16::try_from(row_index).unwrap_or(u16::MAX));
        if y >= area.bottom() {
            break;
        }
        render_row(row, Rect::new(area.x, y, area.width, 1), buf);
    }
}

pub(super) fn render_compact_status(state: &StatusState, area: Rect, buf: &mut Buffer) {
    if state.is_empty() || area.height == 0 {
        return;
    }

    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
    let mut summary = header_summary(state);
    if let Some(active) = state
        .items()
        .iter()
        .find(|item| item.status == StatusItemStatus::InProgress)
    {
        summary.push_str(" · ● ");
        summary.push_str(&active.step);
    } else if state.completed_count() == state.total_count() {
        summary.push_str(" · done");
    }
    let summary = truncate_to_width_with_ellipsis(&summary, usize::from(area.width));
    Paragraph::new(Line::from(Span::styled(
        summary,
        Style::default()
            .fg(text_color())
            .bg(app_bg())
            .add_modifier(Modifier::BOLD),
    )))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}

fn render_header(state: &StatusState, area: Rect, buf: &mut Buffer) {
    let title = truncate_to_width_with_ellipsis(&header_summary(state), usize::from(area.width));
    Paragraph::new(Line::from(Span::styled(
        title,
        Style::default()
            .fg(text_color())
            .bg(app_bg())
            .add_modifier(Modifier::BOLD),
    )))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}

fn header_summary(state: &StatusState) -> String {
    let mut summary = format!("Tasks  {}/{}", state.completed_count(), state.total_count());
    let failed = status_count(state.items(), StatusItemStatus::Failed);
    let cancelled = status_count(state.items(), StatusItemStatus::Cancelled);
    if failed > 0 {
        summary.push_str(&format!(" · {failed} failed"));
    }
    if cancelled > 0 {
        summary.push_str(&format!(" · {cancelled} cancelled"));
    }
    summary
}

fn status_count(items: &[StatusItem], target: StatusItemStatus) -> usize {
    items.iter().filter(|item| item.status == target).count()
}

fn render_row(row: &StatusRow<'_>, area: Rect, buf: &mut Buffer) {
    let line = match row {
        StatusRow::Item(status) => status_line(status, usize::from(area.width)),
        StatusRow::Earlier(hidden) => overflow_line(*hidden, "earlier", usize::from(area.width)),
        StatusRow::More(hidden) => overflow_line(*hidden, "more", usize::from(area.width)),
    };
    Paragraph::new(line).render(area, buf);
}

fn overflow_line(hidden: usize, direction: &str, width: usize) -> Line<'static> {
    Line::from(Span::styled(
        truncate_to_width_with_ellipsis(&format!("… {hidden} {direction}"), width),
        Style::default().fg(subtle_color()).bg(app_bg()),
    ))
}

fn status_line(status: &StatusItem, width: usize) -> Line<'static> {
    let (icon, icon_style) = match status.status {
        StatusItemStatus::Completed => ("✓", Style::default().fg(success_color()).bg(app_bg())),
        StatusItemStatus::InProgress => (
            "●",
            Style::default()
                .fg(accent_color())
                .bg(app_bg())
                .add_modifier(Modifier::BOLD),
        ),
        StatusItemStatus::Pending => ("○", Style::default().fg(subtle_color()).bg(app_bg())),
        StatusItemStatus::Cancelled => ("-", Style::default().fg(muted_color()).bg(app_bg())),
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
    let icon = truncate_to_width(icon, width);
    let separator = if width > 1 { " " } else { "" };
    let text_width = width.saturating_sub(2);
    let step = truncate_to_width_with_ellipsis(&status.step, text_width);

    Line::from(vec![
        Span::styled(icon, icon_style),
        Span::raw(separator),
        Span::styled(step, text_style),
    ])
}

#[derive(Debug, Clone, Copy)]
enum StatusRow<'a> {
    Item(&'a StatusItem),
    Earlier(usize),
    More(usize),
}

fn visible_rows(items: &[StatusItem], row_capacity: usize) -> Vec<StatusRow<'_>> {
    if row_capacity == 0 {
        return Vec::new();
    }
    if items.len() <= row_capacity {
        return items.iter().map(StatusRow::Item).collect();
    }

    let Some(active) = items
        .iter()
        .position(|item| item.status == StatusItemStatus::InProgress)
    else {
        if row_capacity == 1 {
            return vec![StatusRow::Item(&items[0])];
        }
        let visible = row_capacity.saturating_sub(1).min(items.len());
        let mut rows = items[..visible]
            .iter()
            .map(StatusRow::Item)
            .collect::<Vec<_>>();
        rows.push(StatusRow::More(items.len().saturating_sub(visible)));
        return rows;
    };
    if row_capacity == 1 {
        return vec![StatusRow::Item(&items[active])];
    }
    if row_capacity == 2 {
        return if active == 0 {
            vec![
                StatusRow::Item(&items[active]),
                StatusRow::More(items.len().saturating_sub(1)),
            ]
        } else {
            vec![StatusRow::Earlier(active), StatusRow::Item(&items[active])]
        };
    }

    let (start, end) = active_window(items.len(), active, row_capacity);
    let mut rows = Vec::with_capacity(row_capacity);
    if start > 0 {
        rows.push(StatusRow::Earlier(start));
    }
    rows.extend(items[start..end].iter().map(StatusRow::Item));
    if end < items.len() {
        rows.push(StatusRow::More(items.len().saturating_sub(end)));
    }
    rows
}

fn active_window(len: usize, active: usize, row_capacity: usize) -> (usize, usize) {
    let initial_markers = usize::from(active > 0) + usize::from(active.saturating_add(1) < len);
    let initial_visible = row_capacity.saturating_sub(initial_markers).max(1).min(len);
    let (start, end) = centered_window(len, active, initial_visible);
    let actual_markers = usize::from(start > 0) + usize::from(end < len);
    if actual_markers == initial_markers {
        return (start, end);
    }

    let visible = row_capacity.saturating_sub(actual_markers).max(1).min(len);
    centered_window(len, active, visible)
}

fn centered_window(len: usize, active: usize, visible: usize) -> (usize, usize) {
    let start = active
        .saturating_sub(visible / 2)
        .min(len.saturating_sub(visible));
    (start, start.saturating_add(visible))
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

    fn rendered_rows(state: &StatusState, width: u16, height: u16) -> Vec<String> {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        render_status_band(state, area, &mut buffer);
        (area.top()..area.bottom())
            .map(|row| {
                (area.left()..area.right())
                    .map(|column| buffer[(column, row)].symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn renders_tasks_in_source_order_without_connectors_or_numbers() {
        let state = StatusState::from_items(vec![
            status("Map repository", StatusItemStatus::Completed),
            status("Inspect package", StatusItemStatus::InProgress),
            status("Summarize findings", StatusItemStatus::Pending),
        ]);

        assert_eq!(
            rendered_rows(&state, 80, 4),
            vec![
                "Tasks  1/3",
                "✓ Map repository",
                "● Inspect package",
                "○ Summarize findings",
            ]
        );
    }

    #[test]
    fn header_reports_failed_and_cancelled_outcomes() {
        let state = StatusState::from_items(vec![
            status("Done", StatusItemStatus::Completed),
            status("Broken", StatusItemStatus::Failed),
            status("Stopped", StatusItemStatus::Cancelled),
            status("Later", StatusItemStatus::Pending),
        ]);

        assert_eq!(
            rendered_rows(&state, 80, 5)[0],
            "Tasks  1/4 · 1 failed · 1 cancelled"
        );
    }

    #[test]
    fn active_and_failed_icons_use_distinct_theme_colors() {
        let state = StatusState::from_items(vec![
            status("Active", StatusItemStatus::InProgress),
            status("Failed", StatusItemStatus::Failed),
        ]);
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_status_band(&state, area, &mut buffer);

        assert_eq!(buffer[(0, 1)].fg, accent_color());
        assert_eq!(buffer[(0, 2)].fg, warning_color());
    }

    #[test]
    fn capped_rows_are_contiguous_and_centered_on_active_task() {
        let state = StatusState::from_items(
            (0..9)
                .map(|index| {
                    status(
                        &format!("Task {index}"),
                        if index == 4 {
                            StatusItemStatus::InProgress
                        } else {
                            StatusItemStatus::Pending
                        },
                    )
                })
                .collect(),
        );

        assert_eq!(
            rendered_rows(&state, 80, MAX_STATUS_HEIGHT),
            vec![
                "Tasks  0/9",
                "… 3 earlier",
                "○ Task 3",
                "● Task 4",
                "○ Task 5",
                "… 3 more",
            ]
        );
    }

    #[test]
    fn centered_window_keeps_both_overflow_markers_near_an_edge() {
        let state = StatusState::from_items(
            (0..6)
                .map(|index| {
                    status(
                        &format!("Task {index}"),
                        if index == 3 {
                            StatusItemStatus::InProgress
                        } else {
                            StatusItemStatus::Pending
                        },
                    )
                })
                .collect(),
        );

        assert_eq!(
            rendered_rows(&state, 80, MAX_STATUS_HEIGHT),
            vec![
                "Tasks  0/6",
                "… 2 earlier",
                "○ Task 2",
                "● Task 3",
                "○ Task 4",
                "… 1 more",
            ]
        );
    }

    #[test]
    fn capped_rows_without_active_task_start_at_the_beginning() {
        let state = StatusState::from_items(
            (0..7)
                .map(|index| status(&format!("Task {index}"), StatusItemStatus::Pending))
                .collect(),
        );

        assert_eq!(
            rendered_rows(&state, 80, MAX_STATUS_HEIGHT),
            vec![
                "Tasks  0/7",
                "○ Task 0",
                "○ Task 1",
                "○ Task 2",
                "○ Task 3",
                "… 3 more",
            ]
        );
    }

    #[test]
    fn rows_and_header_are_truncated_with_ellipsis() {
        let state = StatusState::from_items(vec![status(
            "A task description that is too wide",
            StatusItemStatus::InProgress,
        )]);

        assert_eq!(
            rendered_rows(&state, 12, 2),
            vec!["Tasks  0/1", "● A task ..."]
        );
    }

    #[test]
    fn active_task_remains_visible_at_small_row_capacities() {
        let items = vec![
            status("Before", StatusItemStatus::Pending),
            status("Active", StatusItemStatus::InProgress),
            status("After", StatusItemStatus::Pending),
        ];

        let one_row = visible_rows(&items, 1);
        assert_eq!(one_row.len(), 1);
        assert!(matches!(one_row[0], StatusRow::Item(item) if item.step == "Active"));

        let two_rows = visible_rows(&items, 2);
        assert_eq!(two_rows.len(), 2);
        assert!(matches!(two_rows[0], StatusRow::Earlier(1)));
        assert!(matches!(two_rows[1], StatusRow::Item(item) if item.step == "Active"));
    }

    #[test]
    fn compact_status_shows_active_task_and_done_state() {
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);
        let active = StatusState::from_items(vec![
            status("Done", StatusItemStatus::Completed),
            status("Patch reminder logic", StatusItemStatus::InProgress),
        ]);
        render_compact_status(&active, area, &mut buffer);
        let active_text = (0..area.width)
            .map(|column| buffer[(column, 0)].symbol())
            .collect::<String>();
        assert_eq!(
            active_text.trim_end(),
            "Tasks  1/2 · ● Patch reminder logic"
        );

        let mut done_buffer = Buffer::empty(area);
        let done = StatusState::from_items(vec![status("Done", StatusItemStatus::Completed)]);
        render_compact_status(&done, area, &mut done_buffer);
        let done_text = (0..area.width)
            .map(|column| done_buffer[(column, 0)].symbol())
            .collect::<String>();
        assert_eq!(done_text.trim_end(), "Tasks  1/1 · done");
    }
}
