use cersei::tools::todo_write::{TodoItem, TodoStatus};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::TodoState;

use super::{
    layout::pad_to_width,
    theme::{ACCENT, APP_BG, GREEN, MUTED_TEXT, SUBTLE_TEXT, TEXT, YELLOW},
};

pub(super) const MAX_TODO_HEIGHT: u16 = 6;

pub(super) fn render_todo_band(state: &TodoState, area: Rect, buf: &mut Buffer) {
    if state.is_empty() || area.height == 0 {
        return;
    }

    buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));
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

fn render_header(state: &TodoState, area: Rect, buf: &mut Buffer) {
    let header = format!(
        "● Todos ({}/{})",
        state.completed_count(),
        state.total_count()
    );
    Paragraph::new(Span::styled(
        pad_to_width(header, area.width),
        Style::default()
            .fg(ACCENT)
            .bg(APP_BG)
            .add_modifier(Modifier::BOLD),
    ))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}

fn render_row(connector: &str, row: &TodoRow<'_>, area: Rect, y: u16, buf: &mut Buffer) {
    let line = match row {
        TodoRow::Item { index, todo } => todo_line(connector, *index, todo),
        TodoRow::Overflow { hidden } => Line::from(vec![
            Span::styled(
                connector.to_string(),
                Style::default().fg(MUTED_TEXT).bg(APP_BG),
            ),
            Span::styled(
                format!("... {hidden} more"),
                Style::default().fg(SUBTLE_TEXT).bg(APP_BG),
            ),
        ]),
    };
    Paragraph::new(line).render(Rect::new(area.x, y, area.width, 1), buf);
}

fn todo_line(connector: &str, index: usize, todo: &TodoItem) -> Line<'static> {
    let (icon, style) = match todo.status {
        TodoStatus::Completed => ("✓", Style::default().fg(GREEN).bg(APP_BG)),
        TodoStatus::InProgress => (
            "◐",
            Style::default()
                .fg(YELLOW)
                .bg(APP_BG)
                .add_modifier(Modifier::BOLD),
        ),
        TodoStatus::Pending => ("○", Style::default().fg(SUBTLE_TEXT).bg(APP_BG)),
        TodoStatus::Cancelled => ("⊘", Style::default().fg(MUTED_TEXT).bg(APP_BG)),
    };
    let text_style = match todo.status {
        TodoStatus::Completed | TodoStatus::Cancelled => Style::default().fg(MUTED_TEXT).bg(APP_BG),
        TodoStatus::InProgress => Style::default().fg(TEXT).bg(APP_BG),
        TodoStatus::Pending => Style::default().fg(SUBTLE_TEXT).bg(APP_BG),
    };
    let active = if todo.status == TodoStatus::InProgress && !todo.active_form.trim().is_empty() {
        format!(" ({})", todo.active_form.trim())
    } else {
        String::new()
    };

    Line::from(vec![
        Span::styled(
            connector.to_string(),
            Style::default().fg(MUTED_TEXT).bg(APP_BG),
        ),
        Span::styled(icon.to_string(), style),
        Span::raw(" "),
        Span::styled(
            format!("#{} ", index + 1),
            Style::default().fg(ACCENT).bg(APP_BG),
        ),
        Span::styled(format!("{}{}", todo.content, active), text_style),
    ])
}

#[derive(Debug, Clone, Copy)]
enum TodoRow<'a> {
    Item { index: usize, todo: &'a TodoItem },
    Overflow { hidden: usize },
}

fn visible_rows(items: &[TodoItem], row_capacity: usize) -> Vec<TodoRow<'_>> {
    if row_capacity == 0 {
        return Vec::new();
    }
    if items.len() <= row_capacity {
        return items
            .iter()
            .enumerate()
            .map(|(index, todo)| TodoRow::Item { index, todo })
            .collect();
    }

    let item_capacity = row_capacity.saturating_sub(1);
    let mut selected = Vec::new();
    push_matching(items, TodoStatus::InProgress, item_capacity, &mut selected);
    push_matching(items, TodoStatus::Pending, item_capacity, &mut selected);
    push_matching(items, TodoStatus::Completed, item_capacity, &mut selected);
    push_matching(items, TodoStatus::Cancelled, item_capacity, &mut selected);

    let mut rows = selected
        .iter()
        .filter_map(|index| {
            items.get(*index).map(|todo| TodoRow::Item {
                index: *index,
                todo,
            })
        })
        .collect::<Vec<_>>();
    rows.push(TodoRow::Overflow {
        hidden: items.len().saturating_sub(rows.len()),
    });
    rows
}

fn push_matching(
    items: &[TodoItem],
    status: TodoStatus,
    item_capacity: usize,
    selected: &mut Vec<usize>,
) {
    if selected.len() >= item_capacity {
        return;
    }

    for (index, todo) in items.iter().enumerate() {
        if selected.len() >= item_capacity {
            break;
        }
        if todo.status == status && !selected.contains(&index) {
            selected.push(index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn todo(content: &str, status: TodoStatus) -> TodoItem {
        TodoItem {
            content: content.to_string(),
            status,
            active_form: format!("Doing {content}"),
        }
    }

    #[test]
    fn renders_header_and_rows() {
        let state = TodoState::from_items(vec![
            todo("Map repository", TodoStatus::Completed),
            todo("Inspect package", TodoStatus::InProgress),
            todo("Summarize findings", TodoStatus::Pending),
        ]);
        let area = Rect::new(0, 0, 80, 4);
        let mut buffer = Buffer::empty(area);

        render_todo_band(&state, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("● Todos (1/3)"));
        assert!(text.contains("✓ #1 Map repository"));
        assert!(text.contains("◐ #2 Inspect package (Doing Inspect package)"));
        assert!(text.contains("○ #3 Summarize findings"));
    }

    #[test]
    fn visible_rows_prefers_active_and_pending_when_capped() {
        let items = vec![
            todo("Done A", TodoStatus::Completed),
            todo("Active", TodoStatus::InProgress),
            todo("Pending", TodoStatus::Pending),
            todo("Done B", TodoStatus::Completed),
        ];

        let rows = visible_rows(&items, 3);

        assert_eq!(rows.len(), 3);
        assert!(matches!(rows[0], TodoRow::Item { index: 1, .. }));
        assert!(matches!(rows[1], TodoRow::Item { index: 2, .. }));
        assert!(matches!(rows[2], TodoRow::Overflow { hidden: 2 }));
    }
}
