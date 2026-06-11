use cersei::prelude::Message;
use cersei::tools::todo_write::{TodoItem, TodoStatus};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TodoState {
    items: Vec<TodoItem>,
}

impl TodoState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_items(items: Vec<TodoItem>) -> Self {
        Self { items }
    }

    pub fn from_messages(messages: &[Message]) -> Self {
        Self::from_items(cersei::tools::todo_write::latest_todos_from_messages(
            messages,
        ))
    }

    pub fn set_items(&mut self, items: Vec<TodoItem>) {
        self.items = items;
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn items(&self) -> &[TodoItem] {
        &self.items
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn total_count(&self) -> usize {
        self.items.len()
    }

    pub fn completed_count(&self) -> usize {
        self.items
            .iter()
            .filter(|todo| todo.status == TodoStatus::Completed)
            .count()
    }

    pub fn incomplete_count(&self) -> usize {
        self.items
            .iter()
            .filter(|todo| !todo.status.is_terminal())
            .count()
    }

    pub fn visible_height(&self, max_height: u16) -> u16 {
        if self.is_empty() || max_height == 0 {
            return 0;
        }

        let desired = self.total_count().saturating_add(1);
        u16::try_from(desired).unwrap_or(u16::MAX).min(max_height)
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
    fn counts_completed_and_incomplete_items() {
        let state = TodoState::from_items(vec![
            todo("A", TodoStatus::Completed),
            todo("B", TodoStatus::InProgress),
            todo("C", TodoStatus::Pending),
            todo("D", TodoStatus::Cancelled),
        ]);

        assert_eq!(state.total_count(), 4);
        assert_eq!(state.completed_count(), 1);
        assert_eq!(state.incomplete_count(), 2);
    }

    #[test]
    fn empty_state_has_no_visible_height() {
        let state = TodoState::new();

        assert_eq!(state.visible_height(6), 0);
    }
}
