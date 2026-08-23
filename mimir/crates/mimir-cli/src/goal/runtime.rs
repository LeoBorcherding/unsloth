use std::time::Duration;

use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput};
use mimir_types::{
    GoalContext, GoalController, GoalDuration, GoalId, GoalPhase, GoalRecord, PendingGoalAmendment,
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

pub(crate) enum GoalPromptDisposition {
    Continue(RunInput),
    Reconcile(PreparedGoal),
    Saved(GoalRecord),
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
        if controller
            .snapshot()
            .is_some_and(|record| record.phase == GoalPhase::Active)
        {
            let revision = controller
                .snapshot()
                .expect("restored goal exists")
                .revision;
            let _ = controller.change(revision, |record| {
                record.phase = GoalPhase::Paused;
                record.last_stop_reason = Some(mimir_types::GoalStopReason::Restart);
                Ok(())
            });
        }
        self.active = Some(ActiveGoal {
            context: GoalContext::with_controller(id, duration, controller),
            window: None,
        });
    }

    pub(crate) fn remaining(&self) -> Option<Duration> {
        if !self
            .record()
            .is_some_and(|record| matches!(record.phase, GoalPhase::Planning | GoalPhase::Active))
        {
            return None;
        }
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
            pending_amendments: Vec::new(),
            phase: GoalPhase::Planning,
            plan: None,
            acceptance: Vec::new(),
            checkpoint: String::new(),
            work_rounds_started: 0,
            blocker: None,
            last_stop_reason: None,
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
        if !matches!(
            record.phase,
            GoalPhase::Planning
                | GoalPhase::AwaitingConfirmation
                | GoalPhase::Paused
                | GoalPhase::Blocked
        ) {
            return Err("Only a planning, awaiting, paused, or blocked goal can be resumed");
        }
        let has_pending_amendments = !record.pending_amendments.is_empty();
        let selected_duration = duration.or(record.requested_duration);
        let restoring_planning = record.plan.is_none();
        let controller = GoalController::restored(record.clone());
        controller
            .change(record.revision, |record| {
                if restoring_planning {
                    record.phase = GoalPhase::Planning;
                } else {
                    if record.phase == GoalPhase::AwaitingConfirmation
                        && record
                            .plan
                            .as_ref()
                            .is_none_or(|plan| plan.kind != mimir_types::PlanKind::Planned)
                    {
                        return Err("Only a Planned goal awaits confirmation".to_string());
                    }
                    record.phase = GoalPhase::Active;
                    record.work_rounds_started =
                        record.work_rounds_started.saturating_add(1).max(1);
                }
                record.requested_duration = selected_duration;
                record.last_stop_reason = None;
                record.blocker = None;
                Ok(())
            })
            .map_err(|_| "Goal resume transition failed")?;
        let instruction = if restoring_planning {
            "[GOAL_RESUME] Resume bounded Planning from the canonical goal state and classify Direct or Planned."
        } else if has_pending_amendments {
            "[GOAL_AMENDMENT_RECONCILIATION] Reconcile every pending amendment by calling set_goal_plan once with the complete replacement plan and acceptance contract, then continue implementation in this same run from the updated canonical state."
        } else {
            "[GOAL_RESUME] Continue from the canonical goal state."
        };
        Ok(prepared(
            GoalContext::with_controller(record.id, selected_duration, controller),
            execution_window(selected_duration, outer_timeout),
            RunInput::new(instruction),
        ))
    }

    pub(crate) fn route_prompt(
        &self,
        input: RunInput,
        outer_timeout: Option<Duration>,
    ) -> Result<GoalPromptDisposition, &'static str> {
        let Some(record) = self.record() else {
            return Ok(GoalPromptDisposition::Continue(input));
        };
        match record.phase {
            GoalPhase::Planning | GoalPhase::Active => {
                self.amend(input.visible_text().trim().to_string())?;
                Ok(GoalPromptDisposition::Continue(self.preserve(input)))
            }
            GoalPhase::AwaitingConfirmation => {
                self.amend(input.visible_text().trim().to_string())?;
                self.reconciliation(GoalDuration::from_seconds(300), outer_timeout)
                    .map(GoalPromptDisposition::Reconcile)
            }
            GoalPhase::Paused | GoalPhase::Blocked => self
                .amend(input.visible_text().trim().to_string())
                .map(GoalPromptDisposition::Saved),
            GoalPhase::Complete | GoalPhase::Abandoned => {
                Ok(GoalPromptDisposition::Continue(input))
            }
        }
    }

    pub(super) fn reconciliation(
        &self,
        duration: Option<GoalDuration>,
        outer_timeout: Option<Duration>,
    ) -> Result<PreparedGoal, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to amend")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if record.pending_amendments.is_empty() || record.phase.is_terminal() {
            return Err("No pending goal amendment needs reconciliation");
        }
        Ok(prepared(
            active.context.clone(),
            execution_window(duration, outer_timeout),
            RunInput::new(
                "[GOAL_AMENDMENT_RECONCILIATION] Replace the complete acceptance contract and remaining steps with set_goal_plan using the exact revision, then follow the resulting phase in this same run; continue implementation only when it is Active.",
            ),
        ))
    }

    pub(crate) fn amend(&self, text: String) -> Result<GoalRecord, &'static str> {
        if text.trim().is_empty() {
            return Err("Goal amendment must not be empty");
        }
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to amend")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if record.phase.is_terminal() {
            return Err("A terminal goal cannot be amended");
        }
        active
            .context
            .controller
            .change(record.revision, |record| {
                record.objective.push_str("\n\nAmendment: ");
                record.objective.push_str(&text);
                record
                    .pending_amendments
                    .push(PendingGoalAmendment { text });
                record.completion = None;
                Ok(())
            })
            .map_err(|_| "Goal amendment transition failed")
    }

    pub(crate) fn abandon(&self) -> Result<GoalRecord, &'static str> {
        let active = self
            .active
            .as_ref()
            .ok_or("No goal is available to abandon")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        if record.phase.is_terminal() {
            return Err("A terminal goal cannot be abandoned");
        }
        active
            .context
            .controller
            .change(record.revision, |record| {
                record.phase = GoalPhase::Abandoned;
                record.last_stop_reason = None;
                Ok(())
            })
            .map_err(|_| "Goal abandon transition failed")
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
        if !matches!(record.phase, GoalPhase::Planning | GoalPhase::Active) {
            return Ok(());
        }
        active
            .context
            .controller
            .change(record.revision, |record| {
                record.phase = GoalPhase::Paused;
                record.last_stop_reason = Some(mimir_types::GoalStopReason::Manual);
                Ok(())
            })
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
    use mimir_types::{DeliveryStep, DeliveryStepStatus, GoalPlan, PlanKind};

    #[test]
    fn creation_is_unclassified_and_bounded_by_outer_window() {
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
        assert_eq!(record.phase, GoalPhase::Planning);
        assert!(record.plan.is_none());
        assert_eq!(record.work_rounds_started, 0);
    }

    #[test]
    fn resume_confirms_a_planned_goal_and_starts_round_one() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(
                RunInput::new("redesign configuration"),
                GoalDuration::from_seconds(1_800),
                None,
            )
            .unwrap();
        runtime.commit(prepared);
        let controller = runtime.active.as_ref().unwrap().context.controller.clone();
        controller
            .change(1, |record| {
                record.plan = Some(GoalPlan {
                    kind: PlanKind::Planned,
                    steps: vec![DeliveryStep {
                        text: "change runtime".to_string(),
                        status: DeliveryStepStatus::Pending,
                    }],
                });
                record.phase = GoalPhase::AwaitingConfirmation;
                Ok(())
            })
            .unwrap();

        let before = runtime.record().unwrap();
        let resumed = runtime.resume(None, None).unwrap();
        assert_eq!(runtime.record().unwrap(), before);
        runtime.commit(resumed.clone());
        let record = runtime.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Active);
        assert_eq!(record.work_rounds_started, 1);
        assert!(resumed.input().visible_text().contains("[GOAL_RESUME]"));
        assert!(runtime.remaining().is_some());
    }

    #[test]
    fn amendment_updates_objective_and_reconciles_atomically() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("redesign configuration"), None, None)
            .unwrap();
        runtime.commit(prepared);
        let controller = runtime.active.as_ref().unwrap().context.controller.clone();
        controller
            .change(1, |record| {
                record.plan = Some(GoalPlan {
                    kind: PlanKind::Planned,
                    steps: vec![DeliveryStep {
                        text: "change runtime".to_string(),
                        status: DeliveryStepStatus::Pending,
                    }],
                });
                record.phase = GoalPhase::AwaitingConfirmation;
                Ok(())
            })
            .unwrap();

        let disposition = runtime
            .route_prompt(RunInput::new("Require JSON output"), None)
            .unwrap();
        let GoalPromptDisposition::Reconcile(reconciliation) = disposition else {
            panic!("awaiting amendments must start reconciliation");
        };
        assert!(
            reconciliation
                .input()
                .visible_text()
                .contains("[GOAL_AMENDMENT_RECONCILIATION]")
        );
        let record = runtime.record().unwrap();
        assert!(record.objective.contains("Amendment: Require JSON output"));
        assert_eq!(record.pending_amendments[0].text, "Require JSON output");

        let revision = record.revision;
        controller
            .change(revision, |record| {
                record.pending_amendments.clear();
                Ok(())
            })
            .unwrap();
        let resumed = runtime.resume(None, None).unwrap();
        runtime.commit(resumed);
        assert_eq!(runtime.record().unwrap().phase, GoalPhase::Active);
    }
    #[test]
    fn paused_amended_goal_resumes_once_into_reconciliation_window() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(
                RunInput::new("deliver"),
                GoalDuration::from_seconds(300),
                None,
            )
            .unwrap();
        runtime.commit(prepared);
        let controller = runtime.active.as_ref().unwrap().context.controller.clone();
        controller
            .change(1, |record| {
                record.phase = GoalPhase::Paused;
                record.work_rounds_started = 1;
                record.plan = Some(GoalPlan {
                    kind: PlanKind::Direct,
                    steps: vec![DeliveryStep {
                        text: "deliver".to_string(),
                        status: DeliveryStepStatus::InProgress,
                    }],
                });
                record.pending_amendments.push(PendingGoalAmendment {
                    text: "also support JSON".to_string(),
                });
                Ok(())
            })
            .unwrap();

        let before = runtime.record().unwrap();
        let resumed = runtime
            .resume(GoalDuration::from_seconds(600), None)
            .unwrap();
        assert_eq!(runtime.record().unwrap(), before);
        runtime.commit(resumed.clone());
        let record = runtime.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Active);
        assert_eq!(record.work_rounds_started, 2);
        assert_eq!(record.requested_duration.unwrap().seconds(), 600);
        assert!(
            resumed
                .input()
                .visible_text()
                .contains("[GOAL_AMENDMENT_RECONCILIATION]")
        );
    }

    #[test]
    fn manual_cancel_pauses_an_active_goal_for_resume() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        runtime.commit(prepared);
        let controller = runtime.active.as_ref().unwrap().context.controller.clone();
        controller
            .change(1, |record| {
                record.phase = GoalPhase::Active;
                Ok(())
            })
            .unwrap();

        runtime.pause_for_manual_cancel().unwrap();
        let record = runtime.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Paused);
        assert_eq!(
            record.last_stop_reason,
            Some(mimir_types::GoalStopReason::Manual)
        );
        assert!(runtime.resume(None, None).is_ok());
    }

    #[test]
    fn restoring_active_goal_pauses_it_for_explicit_resume() {
        let mut source = GoalRuntime::default();
        let prepared = source
            .prepare(RunInput::new("deliver"), None, None)
            .unwrap();
        source.commit(prepared);
        let mut record = source.record().unwrap();
        record.phase = GoalPhase::Active;

        let mut restored = GoalRuntime::default();
        restored.restore_projection(Some(record));
        let record = restored.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Paused);
        assert_eq!(
            record.last_stop_reason,
            Some(mimir_types::GoalStopReason::Restart)
        );
    }
}
