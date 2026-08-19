use std::time::{Duration, Instant};

use cersei_tools::status_update::{StatusItem, StatusItemStatus};
use cersei_types::Message;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveTaskMetrics {
    pub(crate) task_index: usize,
    pub(crate) step: String,
    pub(crate) elapsed: Duration,
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveTaskIdentity {
    task_index: usize,
    step: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveTaskMeasurement {
    identity: ActiveTaskIdentity,
    started_at: Instant,
    input_token_baseline: u64,
    output_token_baseline: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatusState {
    items: Vec<StatusItem>,
    parent_execution_active: bool,
    active_task: Option<ActiveTaskMeasurement>,
}

impl StatusState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_items(items: Vec<StatusItem>) -> Self {
        Self {
            items,
            ..Self::default()
        }
    }

    pub fn from_messages(messages: &[Message]) -> Self {
        Self::from_items(
            cersei_tools::status_update::latest_status_from_messages(messages)
                .map(|snapshot| snapshot.items)
                .unwrap_or_default(),
        )
    }

    pub fn set_items(&mut self, items: Vec<StatusItem>, input_tokens: u64, output_tokens: u64) {
        self.set_items_at(items, input_tokens, output_tokens, Instant::now());
    }

    fn set_items_at(
        &mut self,
        items: Vec<StatusItem>,
        input_tokens: u64,
        output_tokens: u64,
        now: Instant,
    ) {
        self.items = items;
        if self.parent_execution_active {
            self.refresh_active_task(input_tokens, output_tokens, now);
        } else {
            self.active_task = None;
        }
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.active_task = None;
    }

    pub fn begin_parent_execution(&mut self, input_tokens: u64, output_tokens: u64) {
        self.begin_parent_execution_at(input_tokens, output_tokens, Instant::now());
    }

    fn begin_parent_execution_at(&mut self, input_tokens: u64, output_tokens: u64, now: Instant) {
        self.parent_execution_active = true;
        self.active_task = None;
        self.refresh_active_task(input_tokens, output_tokens, now);
    }

    pub fn end_parent_execution(&mut self) {
        self.parent_execution_active = false;
        self.active_task = None;
    }

    pub(crate) fn active_task_metrics(
        &self,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Option<ActiveTaskMetrics> {
        self.active_task_metrics_at(input_tokens, output_tokens, Instant::now())
    }

    fn active_task_metrics_at(
        &self,
        input_tokens: u64,
        output_tokens: u64,
        now: Instant,
    ) -> Option<ActiveTaskMetrics> {
        let measurement = self.active_task.as_ref()?;
        Some(ActiveTaskMetrics {
            task_index: measurement.identity.task_index,
            step: measurement.identity.step.clone(),
            elapsed: now.saturating_duration_since(measurement.started_at),
            input_tokens: input_tokens.saturating_sub(measurement.input_token_baseline),
            output_tokens: output_tokens.saturating_sub(measurement.output_token_baseline),
        })
    }

    fn refresh_active_task(&mut self, input_tokens: u64, output_tokens: u64, now: Instant) {
        let identity = self.active_task_identity();
        if self.active_task.as_ref().map(|task| &task.identity) == identity.as_ref() {
            return;
        }
        self.active_task = identity.map(|identity| ActiveTaskMeasurement {
            identity,
            started_at: now,
            input_token_baseline: input_tokens,
            output_token_baseline: output_tokens,
        });
    }

    fn active_task_identity(&self) -> Option<ActiveTaskIdentity> {
        let mut active = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| item.status == StatusItemStatus::InProgress);
        let (index, item) = active.next()?;
        if active.next().is_some() {
            return None;
        }
        Some(ActiveTaskIdentity {
            task_index: index.saturating_add(1),
            step: item.step.clone(),
        })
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
        item_with_active_form(step, step, status)
    }

    fn item_with_active_form(
        step: &str,
        active_form: &str,
        status: StatusItemStatus,
    ) -> StatusItem {
        StatusItem {
            step: step.to_string(),
            active_form: active_form.to_string(),
            status,
            blocked_by: vec![],
        }
    }

    #[test]
    fn empty_state_has_no_visible_height() {
        let state = StatusState::new();

        assert_eq!(state.visible_height(6), 0);
    }

    #[test]
    fn parent_execution_begins_metrics_and_end_leaves_task_idle() {
        let started_at = Instant::now();
        let mut state = StatusState::from_items(vec![item(
            "Inspect status state",
            StatusItemStatus::InProgress,
        )]);

        assert!(state.active_task_metrics_at(10, 20, started_at).is_none());
        state.begin_parent_execution_at(10, 20, started_at);

        assert_eq!(
            state.active_task_metrics_at(16, 29, started_at + Duration::from_secs(3)),
            Some(ActiveTaskMetrics {
                task_index: 1,
                step: "Inspect status state".to_string(),
                elapsed: Duration::from_secs(3),
                input_tokens: 6,
                output_tokens: 9,
            })
        );

        state.end_parent_execution();
        assert!(
            state
                .active_task_metrics_at(16, 29, started_at + Duration::from_secs(4))
                .is_none()
        );
        assert_eq!(state.items()[0].status, StatusItemStatus::InProgress);
    }

    #[test]
    fn changing_active_task_resets_timer_and_usage_baselines() {
        let started_at = Instant::now();
        let changed_at = started_at + Duration::from_secs(5);
        let mut state = StatusState::from_items(vec![
            item("First", StatusItemStatus::InProgress),
            item("Second", StatusItemStatus::Pending),
        ]);
        state.begin_parent_execution_at(100, 200, started_at);

        state.set_items_at(
            vec![
                item("First", StatusItemStatus::Completed),
                item("Second", StatusItemStatus::InProgress),
            ],
            130,
            240,
            changed_at,
        );

        assert_eq!(
            state.active_task_metrics_at(135, 247, changed_at + Duration::from_secs(2)),
            Some(ActiveTaskMetrics {
                task_index: 2,
                step: "Second".to_string(),
                elapsed: Duration::from_secs(2),
                input_tokens: 5,
                output_tokens: 7,
            })
        );
    }

    #[test]
    fn active_form_only_update_preserves_metrics() {
        let started_at = Instant::now();
        let mut state = StatusState::from_items(vec![item_with_active_form(
            "Stable step",
            "Starting stable step",
            StatusItemStatus::InProgress,
        )]);
        state.begin_parent_execution_at(10, 20, started_at);

        state.set_items_at(
            vec![item_with_active_form(
                "Stable step",
                "Finishing stable step",
                StatusItemStatus::InProgress,
            )],
            14,
            25,
            started_at + Duration::from_secs(2),
        );

        let metrics = state
            .active_task_metrics_at(17, 29, started_at + Duration::from_secs(4))
            .expect("same task should remain measured");
        assert_eq!(metrics.elapsed, Duration::from_secs(4));
        assert_eq!(metrics.input_tokens, 7);
        assert_eq!(metrics.output_tokens, 9);
    }

    #[test]
    fn later_parent_execution_resets_same_task_metrics() {
        let first_start = Instant::now();
        let second_start = first_start + Duration::from_secs(8);
        let mut state =
            StatusState::from_items(vec![item("Resume task", StatusItemStatus::InProgress)]);
        state.begin_parent_execution_at(50, 60, first_start);

        state.end_parent_execution();
        state.begin_parent_execution_at(80, 90, second_start);

        let metrics = state
            .active_task_metrics_at(83, 94, second_start + Duration::from_secs(1))
            .expect("resumed execution should measure the task");
        assert_eq!(metrics.elapsed, Duration::from_secs(1));
        assert_eq!(metrics.input_tokens, 3);
        assert_eq!(metrics.output_tokens, 4);
    }

    #[test]
    fn status_introduced_during_execution_starts_metrics_then() {
        let execution_start = Instant::now();
        let status_start = execution_start + Duration::from_secs(3);
        let mut state = StatusState::new();
        state.begin_parent_execution_at(10, 20, execution_start);
        assert!(state.active_task_metrics_at(12, 23, status_start).is_none());

        state.set_items_at(
            vec![item("Late task", StatusItemStatus::InProgress)],
            12,
            23,
            status_start,
        );

        let metrics = state
            .active_task_metrics_at(15, 28, status_start + Duration::from_secs(2))
            .expect("new status should start measurement");
        assert_eq!(metrics.elapsed, Duration::from_secs(2));
        assert_eq!(metrics.input_tokens, 3);
        assert_eq!(metrics.output_tokens, 5);
    }

    #[test]
    fn concurrent_tasks_do_not_receive_aggregate_parent_metrics() {
        let started_at = Instant::now();
        let mut state = StatusState::from_items(vec![
            item("Lane one", StatusItemStatus::InProgress),
            item("Lane two", StatusItemStatus::InProgress),
        ]);
        state.begin_parent_execution_at(10, 20, started_at);

        assert!(
            state
                .active_task_metrics_at(30, 40, started_at + Duration::from_secs(2))
                .is_none()
        );
    }

    #[test]
    fn usage_deltas_saturate_when_cumulative_counters_decrease() {
        let started_at = Instant::now();
        let mut state =
            StatusState::from_items(vec![item("Measure safely", StatusItemStatus::InProgress)]);
        state.begin_parent_execution_at(100, 200, started_at);

        let metrics = state
            .active_task_metrics_at(90, 150, started_at + Duration::from_secs(1))
            .expect("active task should have metrics");
        assert_eq!(metrics.input_tokens, 0);
        assert_eq!(metrics.output_tokens, 0);
    }
}
