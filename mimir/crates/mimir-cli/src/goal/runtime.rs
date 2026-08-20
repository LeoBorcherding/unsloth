use std::time::Duration;

use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput};
use mimir_types::{GoalDuration, GoalId, GoalTask, PromptIntent, TaskIntent};

#[derive(Debug, Clone)]
struct ActiveGoal {
    task: GoalTask,
    window: Option<ExecutionWindow>,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedGoal {
    active: ActiveGoal,
    input: RunInput,
}

impl PreparedGoal {
    pub(crate) fn input(&self) -> RunInput {
        self.input.clone()
    }
}

#[derive(Debug, Default)]
pub(crate) struct GoalRuntime {
    active: Option<ActiveGoal>,
}

impl GoalRuntime {
    pub(crate) const fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub(crate) fn active_id(&self) -> Option<&GoalId> {
        self.active.as_ref().map(|active| &active.task.id)
    }

    pub(crate) fn remaining(&self) -> Option<Duration> {
        self.active
            .as_ref()
            .and_then(|active| active.window.as_ref())
            .map(ExecutionWindow::remaining)
    }

    pub(crate) fn prepare(
        &self,
        input: RunInput,
        duration: Option<GoalDuration>,
        outer_timeout: Option<Duration>,
    ) -> Result<PreparedGoal, &'static str> {
        if self.active.is_some() {
            return Err("A goal is already active; use /goal stop before starting another");
        }
        let task = GoalTask::new(
            GoalId::new(format!("goal-{}", mimir_memory::new_session_id())),
            duration,
        );
        let window = execution_window(duration, outer_timeout);
        let mut input = input.with_task_intent(TaskIntent::Goal { goal: task.clone() });
        if let Some(window) = &window {
            input = input.with_execution_window(window.clone());
        }
        Ok(PreparedGoal {
            active: ActiveGoal { task, window },
            input,
        })
    }

    pub(crate) fn commit(&mut self, prepared: PreparedGoal) {
        debug_assert!(self.active.is_none());
        self.active = Some(prepared.active);
    }

    pub(crate) fn preserve(&self, input: RunInput) -> RunInput {
        let Some(active) = &self.active else {
            return input;
        };
        let mut input = input
            .with_task_intent(TaskIntent::Goal {
                goal: active.task.clone(),
            })
            .with_prompt_intent(PromptIntent::RealtimeFollowUp);
        if let Some(window) = &active.window {
            input = input.with_execution_window(window.clone());
        }
        input
    }

    pub(crate) fn finish(&mut self) -> Option<GoalId> {
        self.active.take().map(|active| active.task.id)
    }

    pub(crate) fn clear(&mut self) {
        self.active = None;
    }
}

fn execution_window(
    duration: Option<GoalDuration>,
    outer_timeout: Option<Duration>,
) -> Option<ExecutionWindow> {
    match (duration.map(GoalDuration::as_duration), outer_timeout) {
        (None, None) => None,
        (Some(goal), None) => Some(ExecutionWindow::new(goal, ExecutionBudgetSource::Goal)),
        (None, Some(outer)) => Some(ExecutionWindow::new(
            outer,
            ExecutionBudgetSource::ConfiguredRoot,
        )),
        (Some(goal), Some(outer)) if goal <= outer => {
            Some(ExecutionWindow::new(goal, ExecutionBudgetSource::Goal))
        }
        (Some(_), Some(outer)) => Some(ExecutionWindow::new(
            outer,
            ExecutionBudgetSource::ConfiguredRoot,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_goal_uses_earlier_window_and_preserves_it_for_steering() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(
                RunInput::new("deliver"),
                GoalDuration::from_seconds(1_800),
                Some(Duration::from_secs(30)),
            )
            .unwrap();
        let input = prepared.input();
        runtime.commit(prepared);
        let window = input.execution_window().unwrap();
        assert_eq!(window.source(), ExecutionBudgetSource::ConfiguredRoot);
        assert!(window.remaining() <= Duration::from_secs(30));
        let follow_up = runtime.preserve(RunInput::new("also verify"));
        assert_eq!(follow_up.task_intent(), input.task_intent());
        assert_eq!(follow_up.execution_window(), input.execution_window());
        assert!(
            runtime
                .prepare(RunInput::new("duplicate"), None, None)
                .unwrap_err()
                .contains("already active")
        );
        runtime.clear();
        assert!(!runtime.is_active());
    }
}
