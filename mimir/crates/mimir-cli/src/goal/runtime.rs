use std::time::Duration;

use mimir_agent::{ExecutionBudgetSource, ExecutionWindow, RunInput};

use crate::commands::GoalGuidance;
use mimir_types::{
    GoalCause, GoalContext, GoalController, GoalCriterion, GoalId, GoalPhase, GoalRecord,
    GoalTerms, PromptIntent, TaskIntent,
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

    pub(crate) fn window(&self) -> Option<ExecutionWindow> {
        self.active
            .as_ref()
            .and_then(|active| active.window.clone())
    }

    #[cfg(test)]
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
        let controller = GoalController::restored(record);
        if let Some(record) = controller.snapshot()
            && record.phase == GoalPhase::Active
        {
            let _ = controller.pause(
                record.revision,
                GoalCause::Restart,
                Some("Goal execution was interrupted by restart".to_string()),
            );
        }
        self.active = Some(ActiveGoal {
            context: GoalContext::with_controller(id, controller),
            window: None,
        });
    }

    pub(crate) fn prepare(
        &self,
        input: RunInput,
        done_when: Vec<String>,
        max_rounds: Option<std::num::NonZeroU32>,
        outer_timeout: Option<Duration>,
    ) -> Result<PreparedGoal, &'static str> {
        if let Some(reason) = mimir_types::GoalControlAction::Start.refusal(self.record().as_ref())
        {
            return Err(reason);
        }
        let terms = GoalTerms::new(input.visible_text(), done_when, max_rounds)?;
        let id = GoalId::new(format!("goal-{}", mimir_memory::new_session_id()));
        let record = GoalRecord {
            id: id.clone(),
            revision: 1,
            objective: terms.objective().to_string(),
            done_when: terms
                .done_when()
                .iter()
                .map(|criterion| GoalCriterion::unmet(criterion.as_str()))
                .collect(),
            phase: GoalPhase::Active,
            cause: GoalCause::Started,
            reason: None,
            review_gap: None,
            work_rounds_started: 1,
            completion: None,
            max_rounds: terms.max_rounds(),
            started_at: chrono::Utc::now().to_rfc3339(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        };
        let context = GoalContext::with_controller(id, GoalController::new(record));
        Ok(prepared(
            context,
            execution_window(outer_timeout),
            input.with_prompt_intent(PromptIntent::Ask),
        ))
    }

    pub(crate) fn resume(
        &self,
        guidance: Option<GoalGuidance>,
        outer_timeout: Option<Duration>,
        expected_revision: Option<u64>,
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
        if let Some(reason) = mimir_types::GoalControlAction::Resume.refusal(Some(&record)) {
            return Err(reason);
        }
        let controller = GoalController::restored(record.clone());
        let revision = expected_revision.unwrap_or(record.revision);
        let text = match guidance {
            None => controller.resume(revision).map(|_| String::new()),
            Some(GoalGuidance::Text(text)) => controller.resume(revision).map(|_| text),
            Some(GoalGuidance::AcceptAlternative) => {
                controller.accept_alternative(revision).map(|resumed| {
                    format!(
                        "I accept your alternative: {}. Carry it out and continue the goal on that basis.",
                        resumed.accepted_alternatives.last().expect("accepted alternative")
                    )
                })
            }
        }
        .map_err(|_| "Goal resume transition failed")?;
        Ok(prepared(
            GoalContext::with_controller(record.id, controller),
            execution_window(outer_timeout),
            RunInput::new(text).with_prompt_intent(PromptIntent::Continue),
        ))
    }

    pub(crate) fn route_prompt(&self, input: RunInput) -> RunInput {
        if self
            .record()
            .is_some_and(|record| record.phase == GoalPhase::Active)
            && self.active.as_ref().is_some_and(|active| {
                active
                    .window
                    .as_ref()
                    .is_none_or(|window| !window.remaining().is_zero())
            })
        {
            self.preserve(input)
        } else if input.prompt_intent() == PromptIntent::RealtimeFollowUp
            && matches!(input.task_intent(), TaskIntent::Goal { .. })
        {
            input.with_task_intent(TaskIntent::Task)
        } else {
            input
        }
    }

    /// Replaces the goal's terms with those `edit` derives from the current goal.
    pub(crate) fn edit(
        &self,
        edit: impl FnOnce(&GoalRecord) -> Result<GoalTerms, &'static str>,
        expected_revision: Option<u64>,
    ) -> Result<GoalRecord, &'static str> {
        let active = self.active.as_ref().ok_or("No goal is available to edit")?;
        let record = active
            .context
            .controller
            .snapshot()
            .ok_or("Goal state is unavailable")?;
        let terms = edit(&record)?;
        active
            .context
            .controller
            .edit(expected_revision.unwrap_or(record.revision), terms)
            .map_err(|_| "Goal edit transition failed")
    }

    pub(crate) fn pause(&self, expected_revision: Option<u64>) -> Result<GoalRecord, &'static str> {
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
            .pause(
                expected_revision.unwrap_or(record.revision),
                GoalCause::UserPaused,
                None,
            )
            .map_err(|_| "Goal pause transition failed")
    }

    pub(crate) fn clear_record(
        &self,
        expected_revision: Option<u64>,
    ) -> Result<GoalRecord, &'static str> {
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
            .clear(expected_revision.unwrap_or(record.revision))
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
        if record.phase != mimir_types::GoalPhase::Active {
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
        if let Some(window) = &active.window
            && input
                .execution_window()
                .is_none_or(|explicit| window.deadline() < explicit.deadline())
        {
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

fn execution_window(outer_timeout: Option<Duration>) -> Option<ExecutionWindow> {
    outer_timeout.map(|outer| ExecutionWindow::new(outer, ExecutionBudgetSource::ConfiguredRoot))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gap(text: &str) -> mimir_types::GoalVerdict {
        mimir_types::GoalVerdict::new(Vec::new(), Some(text.into()))
    }

    fn objective_only(record: &GoalRecord, objective: &str) -> Result<GoalTerms, &'static str> {
        GoalTerms::new(objective, Vec::new(), record.max_rounds)
    }

    fn completion() -> mimir_types::GoalCompletion {
        mimir_types::GoalCompletion {
            checklist: Vec::new(),
            limitations: None,
            completed_at: "2026-09-28T10:30:00Z".into(),
        }
    }

    #[test]
    fn creation_starts_active_with_the_outer_window_and_round_limit() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(
                RunInput::new("deliver"),
                Vec::new(),
                std::num::NonZeroU32::new(30),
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
        assert_eq!(record.max_rounds, std::num::NonZeroU32::new(30));
    }

    #[test]
    fn ordinary_active_prompt_steers_without_editing_objective() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        runtime.commit(prepared);
        let input = runtime.route_prompt(RunInput::new("Preserve JSON"));
        assert_eq!(runtime.record().unwrap().objective, "deliver");
        assert_eq!(input.prompt_intent(), PromptIntent::RealtimeFollowUp);
    }

    #[test]
    fn restart_during_work_restores_paused_and_resume_keeps_the_review_gap() {
        let mut source = GoalRuntime::default();
        let prepared = source
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        source.commit(prepared);
        let context = source.context().unwrap();
        context
            .controller
            .review(1, gap("run the CLI"), completion())
            .unwrap();

        let mut restored = GoalRuntime::default();
        restored.restore_projection(source.record());
        let paused = restored.record().unwrap();
        assert_eq!(paused.phase, GoalPhase::Paused);
        assert_eq!(paused.cause, GoalCause::Restart);
        let resumed = restored.resume(None, None, None).unwrap();
        restored.commit(resumed.clone());
        let record = restored.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Active);
        assert_eq!(record.review_gap.as_deref(), Some("run the CLI"));
        assert!(resumed.input().visible_text().is_empty());
        assert_eq!(resumed.input().prompt_intent(), PromptIntent::Continue);
    }

    #[test]
    fn explicit_edit_replaces_objective_and_drops_the_review_gap() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime
            .context()
            .unwrap()
            .controller
            .review(1, gap("run the CLI"), completion())
            .unwrap();
        runtime
            .edit(|record| objective_only(record, "deliver safely"), None)
            .unwrap();
        let record = runtime.record().unwrap();
        assert_eq!(record.objective, "deliver safely");
        assert_eq!(record.cause, GoalCause::Edited);
        assert!(record.review_gap.is_none());
    }

    #[test]
    fn editing_a_paused_goal_keeps_it_paused_until_resume() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime.pause(None).unwrap();

        let edited = runtime
            .edit(|record| objective_only(record, "deliver safely"), None)
            .unwrap();

        assert_eq!(edited.phase, GoalPhase::Paused);
        assert_eq!(edited.objective, "deliver safely");
        assert!(runtime.resume(None, None, None).is_ok());
    }

    #[test]
    fn resume_is_hidden_and_request_local_by_intent() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        runtime.commit(prepared);
        runtime.pause(None).unwrap();

        let resumed = runtime.resume(None, None, None).unwrap();

        assert!(resumed.input().visible_text().is_empty());
        assert_eq!(resumed.input().prompt_intent(), PromptIntent::Continue);
    }

    #[test]
    fn restored_running_goal_stays_paused_for_restart_after_cancel_cleanup() {
        let mut source = GoalRuntime::default();
        let prepared = source
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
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
    fn checked_controls_do_not_overwrite_a_concurrent_native_goal_change() {
        let mut runtime = GoalRuntime::default();
        runtime.commit(
            runtime
                .prepare(RunInput::new("deliver"), Vec::new(), None, None)
                .unwrap(),
        );
        let stale = runtime.record().unwrap().revision;
        runtime
            .context()
            .unwrap()
            .controller
            .review(stale, gap("check entry point"), completion())
            .unwrap();
        let latest = runtime.record().unwrap();
        assert!(
            runtime
                .edit(|record| objective_only(record, "wrong"), Some(stale))
                .is_err()
        );
        assert!(runtime.pause(Some(stale)).is_err());
        assert!(runtime.clear_record(Some(stale)).is_err());
        assert_eq!(runtime.record(), Some(latest.clone()));
        runtime.pause(Some(latest.revision)).unwrap();
        assert!(runtime.resume(None, None, Some(stale)).is_err());
        assert_eq!(runtime.record().unwrap().phase, GoalPhase::Paused);
    }

    #[test]
    fn explicit_pause_and_clear_causes_survive_cancel_cleanup() {
        let mut paused = GoalRuntime::default();
        let prepared = paused
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        paused.commit(prepared);
        paused.pause(None).unwrap();
        paused.pause_for_manual_cancel().unwrap();
        assert_eq!(paused.record().unwrap().cause, GoalCause::UserPaused);

        let mut cleared = GoalRuntime::default();
        let prepared = cleared
            .prepare(RunInput::new("deliver"), Vec::new(), None, None)
            .unwrap();
        cleared.commit(prepared);
        cleared.clear_record(None).unwrap();
        cleared.pause_for_manual_cancel().unwrap();
        let record = cleared.record().unwrap();
        assert_eq!(record.phase, GoalPhase::Cleared);
        assert_eq!(record.cause, GoalCause::Cleared);
    }

    #[test]
    fn resume_guidance_reaches_the_model_as_the_users_decision() {
        let mut runtime = GoalRuntime::default();
        runtime.commit(
            runtime
                .prepare(RunInput::new("deliver"), Vec::new(), None, None)
                .unwrap(),
        );
        let ask = |runtime: &GoalRuntime| {
            let record = runtime.record().unwrap();
            runtime
                .context()
                .unwrap()
                .controller
                .ask_user(
                    record.revision,
                    mimir_types::GoalStop::Block,
                    "The gated model needs a token".into(),
                    Some("Test against the public mirror".into()),
                )
                .unwrap();
        };
        ask(&runtime);
        let accepted = runtime
            .resume(Some(GoalGuidance::AcceptAlternative), None, None)
            .unwrap();
        runtime.commit(accepted.clone());
        assert_eq!(
            accepted.input().visible_text(),
            "I accept your alternative: Test against the public mirror. Carry it out and continue the goal on that basis."
        );
        assert_eq!(accepted.input().prompt_intent(), PromptIntent::Continue);
        let record = runtime.record().unwrap();
        assert_eq!(record.cause, GoalCause::AlternativeAccepted);
        assert_eq!(
            record.accepted_alternatives,
            ["Test against the public mirror"]
        );

        ask(&runtime);
        let own = runtime
            .resume(
                Some(GoalGuidance::Text("Use my staging token".into())),
                None,
                None,
            )
            .unwrap();
        assert_eq!(own.input().visible_text(), "Use my staging token");
        runtime.commit(own);
        assert_eq!(runtime.record().unwrap().cause, GoalCause::Resumed);
    }
}
