use std::time::Duration;

use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput};
use mimir_types::{
    GoalCause, GoalContext, GoalController, GoalDuration, GoalId, GoalPhase, GoalRecord,
    PromptIntent, TaskIntent,
};

#[derive(Debug, Clone)]
struct ActiveGoal {
    context: GoalContext,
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
    pub(crate) fn is_active(&self) -> bool {
        self.record()
            .is_some_and(|record| !record.phase.is_terminal())
    }

    pub(crate) fn context(&self) -> Option<GoalContext> {
        self.active.as_ref().map(|active| active.context.clone())
    }

    pub(crate) fn remaining(&self) -> Option<Duration> {
        self.active
            .as_ref()
            .filter(|_| {
                self.record()
                    .is_some_and(|record| record.phase.is_running())
            })
            .and_then(|active| active.window.as_ref())
            .map(ExecutionWindow::remaining)
    }

    pub(crate) fn active_id(&self) -> Option<&GoalId> {
        self.active.as_ref().map(|active| &active.context.id)
    }

    pub(crate) fn record(&self) -> Option<GoalRecord> {
        self.active
            .as_ref()
            .and_then(|active| active.context.controller.snapshot())
    }

    pub(crate) fn restore_projection(&mut self, record: Option<GoalRecord>) {
        let Some(record) = record else {
            self.active = None;
            return;
        };
        let id = record.id.clone();
        let duration = record.requested_duration;
        let controller = GoalController::restored(record);
        if let Some(record) = controller.snapshot()
            && matches!(record.phase, GoalPhase::Active | GoalPhase::Checking)
        {
            let cause = if record.phase == GoalPhase::Checking {
                GoalCause::CompletionCheckInterrupted
            } else {
                GoalCause::Restart
            };
            let reason = if record.phase == GoalPhase::Checking {
                "Completion checking was interrupted by restart"
            } else {
                "Goal execution was interrupted by restart"
            };
            let _ = controller.pause(record.revision, cause, Some(reason.to_string()));
        }
        self.active = Some(ActiveGoal {
            context: GoalContext::with_controller(id, duration, controller),
            window: None,
        });
    }

    pub(crate) fn prepare(
        &self,
        input: RunInput,
        duration: Option<GoalDuration>,
        outer_timeout: Option<Duration>,
    ) -> Result<PreparedGoal, &'static str> {
        if self.is_active() {
            return Err("A nonterminal goal already exists; use /goal to inspect it");
        }
        let objective = input.visible_text().trim().to_string();
        if objective.is_empty() {
            return Err("Goal objective must not be empty");
        }
        let id = GoalId::new(format!("goal-{}", mimir_memory::new_session_id()));
        let record = GoalRecord {
            id: id.clone(),
            revision: 1,
            objective,
            phase: GoalPhase::Active,
            cause: GoalCause::Started,
            reason: None,
            check_feedback: None,
            work_rounds_started: 1,
            proposal: None,
            completion: None,
            requested_duration: duration,
        };
        let context = GoalContext::with_controller(id, duration, GoalController::new(record));
        Ok(prepared(
            context,
            execution_window(duration, outer_timeout),
            input.with_prompt_intent(PromptIntent::Ask),
        ))
    }

    pub(crate) fn resume(
        &self,
        duration: Option<GoalDuration>,
        outer_timeout: Option<Duration>,
    ) -> Result<PreparedGoal, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to resume")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if !matches!(record.phase, GoalPhase::Paused | GoalPhase::Blocked) {
            return Err("Only a paused or blocked goal can be resumed");
        }
        let selected_duration = duration.or(record.requested_duration);
        let controller = GoalController::restored(record.clone());
        controller
            .resume(record.revision, selected_duration)
            .map_err(|_| "Goal resume transition failed")?;
        Ok(prepared(
            GoalContext::with_controller(record.id, selected_duration, controller),
            execution_window(selected_duration, outer_timeout),
            RunInput::new("").with_prompt_intent(PromptIntent::Continue),
        ))
    }

    pub(crate) fn route_prompt(&self, input: RunInput) -> RunInput {
        if self
            .record()
            .is_some_and(|record| record.phase == GoalPhase::Active)
        {
            self.preserve(input)
        } else {
            input
        }
    }

    pub(crate) fn edit(&self, objective: String) -> Result<GoalRecord, &'static str> {
        let objective = if objective.trim().len() == objective.len() {
            objective
        } else {
            objective.trim().to_owned()
        };
        if objective.is_empty() {
            return Err("Goal objective must not be empty");
        }
        let active = self.active.as_ref().ok_or("No goal is available to edit")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        active
            .context
            .controller
            .edit(record.revision, objective)
            .map_err(|_| "Goal edit transition failed")
    }

    pub(crate) fn pause(&self) -> Result<GoalRecord, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to pause")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        active
            .context
            .controller
            .pause(record.revision, GoalCause::UserPaused, None)
            .map_err(|_| "Goal pause transition failed")
    }

    pub(crate) fn clear_record(&self) -> Result<GoalRecord, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to clear")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        active
            .context
            .controller
            .clear(record.revision)
            .map_err(|_| "Goal clear transition failed")
    }

    pub(crate) fn pause_for_manual_cancel(&self) -> Result<(), &'static str> {
        let Some(active) = &self.active else {
            return Ok(());
        };
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if !record.phase.is_running() {
            return Ok(());
        }
        active
            .context
            .controller
            .pause(record.revision, GoalCause::Manual, None)
            .map(|_| ())
            .map_err(|_| "Goal cancellation transition failed")
    }

    pub(crate) fn commit(&mut self, prepared: PreparedGoal) {
        self.active = Some(prepared.active);
    }

    pub(crate) fn preserve(&self, input: RunInput) -> RunInput {
        let Some(active) = &self.active else {
            return input;
        };
        let mut input = input
            .with_task_intent(TaskIntent::Goal {
                goal: active.context.clone(),
            })
            .with_prompt_intent(PromptIntent::RealtimeFollowUp);
        if let Some(window) = &active.window {
            input = input.with_execution_window(window.clone());
        }
        input
    }

    pub(crate) fn finish(&mut self) -> Option<GoalId> {
        self.active
            .as_ref()
            .filter(|_| {
                self.record()
                    .is_some_and(|record| record.phase.is_terminal())
            })
            .map(|active| active.context.id.clone())
    }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) {
        self.active = None;
    }
}

fn prepared(
    context: GoalContext,
    window: Option<ExecutionWindow>,
    input: RunInput,
) -> PreparedGoal {
    let mut input = input.with_task_intent(TaskIntent::Goal {
        goal: context.clone(),
    });
    if let Some(window) = &window {
        input = input.with_execution_window(window.clone());
    }
    PreparedGoal {
        active: ActiveGoal { context, window },
        input,
    }
}

fn execution_window(
    duration: Option<GoalDuration>,
    outer_timeout: Option<Duration>,
) -> Option<ExecutionWindow> {
    match (duration.map(GoalDuration::as_duration), outer_timeout) {
        (None, None) => None,
        (Some(goal), None) => Some(ExecutionWindow::new(goal, ExecutionBudgetSource::Goal)),
        (Some(goal), Some(outer)) if goal <= outer => {
            Some(ExecutionWindow::new(goal, ExecutionBudgetSource::Goal))
        }
        (None | Some(_), Some(outer)) => Some(ExecutionWindow::new(
            outer,
            ExecutionBudgetSource::ConfiguredRoot,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::GoalCompletionProposal;

    #[test]
    fn creation_starts_active_and_uses_the_earlier_outer_window() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(
                RunInput::new("deliver"),
                GoalDuration::from_seconds(1_800),
                Some(Duration::from_secs(30)),
            )
            .unwrap();
        assert_eq!(
            prepared.input().execution_window().unwrap().source(),
            ExecutionBudgetSource::ConfiguredRoot
        );
        runtime.commit(prepared);
        let record = runtime.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Active);
        assert_eq!(record.work_rounds_started, 1);
    }

    #[test]
    fn ordinary_active_prompt_steers_without_editing_objective() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        runtime.commit(prepared);
        let input = runtime.route_prompt(RunInput::new("Preserve JSON"));
        assert_eq!(runtime.record().unwrap().objective, "deliver");
        assert_eq!(input.prompt_intent(), PromptIntent::RealtimeFollowUp);
    }

    #[test]
    fn interrupted_check_restores_paused_and_resume_rechecks_proposal() {
        let mut source = GoalRuntime::default();
        let prepared = source
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        source.commit(prepared);
        let context = source.context().unwrap();
        context
            .controller
            .propose(
                1,
                GoalCompletionProposal {
                    outcome: "done".to_string(),
                    verification: "tested".to_string(),
                },
            )
            .unwrap();

        let mut restored = GoalRuntime::default();
        restored.restore_projection(source.record());
        assert_eq!(restored.record().unwrap().phase, GoalPhase::Paused);
        let resumed = restored.resume(None, None).unwrap();
        restored.commit(resumed.clone());
        assert_eq!(restored.record().unwrap().phase, GoalPhase::Checking);
        assert!(resumed.input().visible_text().is_empty());
        assert_eq!(resumed.input().prompt_intent(), PromptIntent::Continue);
    }

    #[test]
    fn explicit_edit_replaces_objective_and_invalidates_proposal() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime.edit("deliver safely".to_string()).unwrap();
        let record = runtime.record().unwrap();
        assert_eq!(record.objective, "deliver safely");
        assert_eq!(record.cause, GoalCause::Edited);
        assert!(record.proposal.is_none());
    }

    #[test]
    fn editing_a_paused_goal_keeps_it_paused_until_resume() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime.pause().unwrap();

        let edited = runtime.edit("deliver safely".to_string()).unwrap();

        assert_eq!(edited.phase, GoalPhase::Paused);
        assert_eq!(edited.objective, "deliver safely");
        assert!(runtime.resume(None, None).is_ok());
    }

    #[test]
    fn resume_is_hidden_and_request_local_by_intent() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime.pause().unwrap();

        let resumed = runtime.resume(None, None).unwrap();

        assert!(resumed.input().visible_text().is_empty());
        assert_eq!(resumed.input().prompt_intent(), PromptIntent::Continue);
    }

    #[test]
    fn restored_running_goal_stays_paused_for_restart_after_cancel_cleanup() {
        let mut source = GoalRuntime::default();
        let prepared = source
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        source.commit(prepared);

        let mut restored = GoalRuntime::default();
        restored.restore_projection(source.record());
        restored.pause_for_manual_cancel().unwrap();

        let record = restored.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Paused);
        assert_eq!(record.cause, GoalCause::Restart);
        assert_eq!(
            record.reason.as_deref(),
            Some("Goal execution was interrupted by restart")
        );
    }

    #[test]
    fn explicit_pause_and_clear_causes_survive_cancel_cleanup() {
        let mut paused = GoalRuntime::default();
        let prepared = paused
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        paused.commit(prepared);
        paused.pause().unwrap();
        paused.pause_for_manual_cancel().unwrap();
        assert_eq!(paused.record().unwrap().cause, GoalCause::UserPaused);

        let mut cleared = GoalRuntime::default();
        let prepared = cleared
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        cleared.commit(prepared);
        cleared.clear_record().unwrap();
        cleared.pause_for_manual_cancel().unwrap();
        let record = cleared.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Cleared);
        assert_eq!(record.cause, GoalCause::Cleared);
    }
}
