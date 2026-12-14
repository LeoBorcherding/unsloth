use std::time::Duration;

use mimir_agent::RunInput;
use mimir_types::{GoalRecord, GoalTerms};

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
            max_rounds,
            ..
        } => runtime
            .prepare(
                start_input.expect("goal start has structured input"),
                done_when,
                max_rounds,
                outer_timeout,
            )
            .map(GoalAction::Start),
        GoalCommand::Show => Ok(GoalAction::Show(runtime.record())),
        GoalCommand::Resume { guidance } => runtime
            .resume(guidance, outer_timeout, expected_revision)
            .map(GoalAction::Resume),
        GoalCommand::Edit {
            objective,
            max_rounds,
        } => runtime
            .edit(
                |record| {
                    GoalTerms::new(
                        objective.unwrap_or_else(|| record.objective.clone()),
                        record
                            .done_when
                            .iter()
                            .map(|criterion| criterion.text.clone()),
                        max_rounds.or(record.max_rounds),
                    )
                },
                expected_revision,
            )
            .map(GoalAction::Changed),
        GoalCommand::EditTerms {
            objective,
            done_when,
            max_rounds,
        } => runtime
            .edit(
                |_| GoalTerms::new(objective, done_when, max_rounds),
                expected_revision,
            )
            .map(GoalAction::Changed),
        GoalCommand::Pause => runtime.pause(expected_revision).map(GoalAction::Changed),
        GoalCommand::Clear => runtime
            .clear_record(expected_revision)
            .map(GoalAction::Cleared),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::parse_goal_command;

    fn goal(runtime: &mut GoalRuntime, tail: &str) -> Result<GoalAction, &'static str> {
        let command = parse_goal_command(tail).unwrap();
        let input = command.start_objective().map(RunInput::new);
        lower(runtime, command, input, None, None)
    }

    fn resumed(runtime: &mut GoalRuntime, tail: &str) {
        match goal(runtime, tail) {
            Ok(GoalAction::Resume(prepared)) => runtime.commit(prepared),
            Ok(_) => panic!("`/goal {tail}` did not resume"),
            Err(reason) => panic!("`/goal {tail}` was refused: {reason}"),
        }
    }

    #[test]
    fn a_last_round_stop_resumes_and_an_edit_raises_the_turn_limit() {
        let mut runtime = GoalRuntime::default();
        let Ok(GoalAction::Start(prepared)) = goal(&mut runtime, "2t deliver") else {
            panic!("the goal should start");
        };
        runtime.commit(prepared);
        let controller = runtime.context().unwrap().controller;
        let last = controller.start_round(1).unwrap();
        controller
            .ask_user(
                last.revision,
                mimir_types::GoalStop::Block,
                "A token".into(),
                None,
            )
            .unwrap();
        resumed(&mut runtime, "resume use the read-only token");

        let controller = runtime.context().unwrap().controller;
        let record = runtime.record().unwrap();
        assert_eq!(record.work_rounds_started, 2);
        controller
            .pause(record.revision, mimir_types::GoalCause::RoundLimit, None)
            .unwrap();
        assert_eq!(
            goal(&mut runtime, "resume").err(),
            Some("The goal used all its rounds; raise its round limit before resuming")
        );

        let Ok(GoalAction::Changed(raised)) = goal(&mut runtime, "edit 4t") else {
            panic!("the turn limit edit should apply");
        };
        assert_eq!(raised.objective, "deliver");
        assert_eq!(raised.max_rounds, std::num::NonZeroU32::new(4));
        resumed(&mut runtime, "resume");
    }
}
