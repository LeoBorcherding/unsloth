use std::time::Duration;

use mimir_agent::RunInput;
use mimir_types::GoalRecord;

use super::runtime::{GoalRuntime, PreparedGoal};
use crate::commands::GoalCommand;

pub(crate) enum GoalAction {
    Start(PreparedGoal),
    Resume(PreparedGoal),
    Show(Option<GoalRecord>),
    Changed(GoalRecord),
    Cleared(GoalRecord),
}

pub(crate) fn lower(
    runtime: &mut GoalRuntime,
    command: GoalCommand,
    start_input: Option<RunInput>,
    outer_timeout: Option<Duration>,
    expected_revision: Option<u64>,
) -> Result<GoalAction, &'static str> {
    match command {
        GoalCommand::Start {
            done_when,
            duration,
            ..
        } => runtime
            .prepare(
                start_input.expect("goal start has structured input"),
                done_when,
                duration,
                outer_timeout,
            )
            .map(GoalAction::Start),
        GoalCommand::Show => Ok(GoalAction::Show(runtime.record())),
        GoalCommand::Resume { duration } => runtime
            .resume(duration, outer_timeout, expected_revision)
            .map(GoalAction::Resume),
        GoalCommand::Edit { objective } => runtime
            .edit(objective, expected_revision)
            .map(GoalAction::Changed),
        GoalCommand::Pause => runtime.pause(expected_revision).map(GoalAction::Changed),
        GoalCommand::Clear => runtime
            .clear_record(expected_revision)
            .map(GoalAction::Cleared),
    }
}
