use std::time::Duration;

use mimir_agent::RunInput;
use mimir_types::GoalRecord;

use super::runtime::{GoalRuntime, PreparedGoal};
use crate::commands::GoalCommand;

pub(crate) enum GoalAction {
    Start(PreparedGoal),
    Resume(PreparedGoal),
    Show(Option<GoalRecord>),
    Amended(GoalRecord),
}

pub(crate) fn lower(
    runtime: &mut GoalRuntime,
    command: GoalCommand,
    start_input: Option<RunInput>,
    outer_timeout: Option<Duration>,
) -> Result<GoalAction, &'static str> {
    match command {
        GoalCommand::Start { duration, .. } => runtime
            .prepare(
                start_input.expect("goal start has structured input"),
                duration,
                outer_timeout,
            )
            .map(GoalAction::Start),
        GoalCommand::Show => Ok(GoalAction::Show(runtime.record())),
        GoalCommand::Resume { duration } => runtime
            .resume(duration, outer_timeout)
            .map(GoalAction::Resume),
        GoalCommand::Amend { edits } => {
            let record = runtime.amend(edits)?;
            if record.phase == mimir_types::GoalPhase::AwaitingConfirmation {
                runtime
                    .reconciliation(None, outer_timeout)
                    .map(GoalAction::Resume)
            } else {
                Ok(GoalAction::Amended(record))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use mimir_types::{DeliveryStep, DeliveryStepStatus, GoalPhase, GoalPlan, PlanKind};

    use super::*;

    #[test]
    fn amend_keeps_planned_confirmation_gate() {
        let mut runtime = GoalRuntime::default();
        let prepared = runtime
            .prepare(RunInput::new("deliver"), None, None)
            .expect("goal should prepare");
        runtime.commit(prepared);
        let context = runtime.context().expect("goal context");
        context
            .controller
            .change(1, |record| {
                record.phase = GoalPhase::AwaitingConfirmation;
                record.plan = Some(GoalPlan {
                    kind: PlanKind::Planned,
                    steps: vec![DeliveryStep {
                        text: "deliver".to_string(),
                        status: DeliveryStepStatus::Pending,
                    }],
                });
                Ok(())
            })
            .expect("planned goal should be staged");

        let action = lower(
            &mut runtime,
            GoalCommand::Amend {
                edits: "also support JSON".to_string(),
            },
            None,
            None,
        )
        .expect("amendment should start reconciliation");
        let GoalAction::Resume(prepared) = action else {
            panic!("awaiting amendment should run reconciliation");
        };
        assert!(
            prepared
                .input()
                .visible_text()
                .contains("[GOAL_AMENDMENT_RECONCILIATION]")
        );
        let record = runtime.record().expect("goal record");
        assert_eq!(record.phase, GoalPhase::AwaitingConfirmation);
        assert_eq!(record.work_rounds_started, 0);
        assert_eq!(record.pending_amendments.len(), 1);
    }
}
