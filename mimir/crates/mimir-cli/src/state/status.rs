use cersei_tools::status_update::{StatusItem, StatusItemStatus};
use cersei_types::Message;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatusState {
    items: Vec<StatusItem>,
}

impl StatusState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_items(items: Vec<StatusItem>) -> Self {
        Self { items }
    }

    pub fn from_messages(messages: &[Message]) -> Self {
        Self::from_items(
            cersei_tools::status_update::latest_status_from_messages(messages)
                .map(|snapshot| snapshot.items)
                .unwrap_or_default(),
        )
    }

    pub fn set_items(&mut self, items: Vec<StatusItem>) {
        self.items = items;
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn items(&self) -> &[StatusItem] {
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
            .filter(|item| item.status == StatusItemStatus::Completed)
            .count()
    }

    pub fn incomplete_count(&self) -> usize {
        self.items
            .iter()
            .filter(|item| !item.status.is_terminal())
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

    fn item(step: &str, status: StatusItemStatus) -> StatusItem {
        StatusItem {
            step: step.to_string(),
            status,
        }
    }

    #[test]
    fn counts_completed_and_incomplete_items() {
        let state = StatusState::from_items(vec![
            item("A", StatusItemStatus::Completed),
            item("B", StatusItemStatus::InProgress),
            item("C", StatusItemStatus::Pending),
            item("D", StatusItemStatus::Cancelled),
            item("E", StatusItemStatus::Failed),
        ]);

        assert_eq!(state.total_count(), 5);
        assert_eq!(state.completed_count(), 1);
        assert_eq!(state.incomplete_count(), 2);
    }

    #[test]
    fn empty_state_has_no_visible_height() {
        let state = StatusState::new();

        assert_eq!(state.visible_height(6), 0);
    }
}
