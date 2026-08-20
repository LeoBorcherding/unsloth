use std::time::Duration;

use mimir_agent::RunInput;

use crate::commands::GoalCommand;

use super::runtime::{GoalRuntime, PreparedGoal};

pub(crate) enum GoalAction {
    Start(PreparedGoal),
    Stop(mimir_types::GoalId),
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
        GoalCommand::Stop if runtime.is_active() => {
            let goal_id = runtime
                .active_id()
                .expect("active goal has an identity")
                .clone();
            runtime.clear();
            Ok(GoalAction::Stop(goal_id))
        }
        GoalCommand::Stop => Err("No goal is active"),
    }
}
