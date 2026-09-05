use mimir_agent::ExecutionSnapshot;

use super::super::{AgentTurnInterruption, App};
use crate::session::ActiveStreamKind;

impl App {
    pub(super) fn handle_execution_finished(&mut self, stream_kind: Option<ActiveStreamKind>) {
        if stream_kind.unwrap_or(ActiveStreamKind::AgentTurn) == ActiveStreamKind::AgentTurn {
            self.state.end_parent_agent_execution();
        }
    }

    pub(super) fn handle_execution_started(&mut self, _snapshot: &ExecutionSnapshot) {
        self.refresh_status_from_session();
    }

    pub(super) fn handle_run_error(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        message: &str,
    ) {
        let stream_kind = stream_kind.unwrap_or(ActiveStreamKind::AgentTurn);
        if stream_kind == ActiveStreamKind::TreeNavigation {
            self.fail_tree_navigation(message);
            return;
        }

        self.settle_finished_goal();

        self.settle_stopped_goal();

        self.state.end_parent_agent_execution();
        self.active_agent_turn_interruption = AgentTurnInterruption::None;
        if self.continue_stream_rewind_after_cancel() || self.finish_agent_turn_cancel() {
            return;
        }
        self.mark_agent_turn_cancelled();
        self.restore_plan_review_after_refinement_failure();
        self.subagent_wait_eligible = false;
        self.state.transcript.set_subagent_waiting(0);
        self.state.fail_stream(message);
    }

    pub(super) async fn handle_run_complete(
        &mut self,
        stream_kind: Option<ActiveStreamKind>,
        output: &mimir_agent::AgentOutput,
    ) {
        match stream_kind.unwrap_or(ActiveStreamKind::AgentTurn) {
            ActiveStreamKind::AgentTurn => self.complete_agent_run(output).await,
            ActiveStreamKind::TreeNavigation => self.complete_tree_navigation_run(output),
        }
    }

    async fn complete_agent_run(&mut self, output: &mimir_agent::AgentOutput) {
        self.subagent_wait_eligible = output.stop_reason == mimir_types::StopReason::EndTurn;
        self.settle_finished_goal();

        self.settle_stopped_goal();
        if self.continue_stream_rewind_after_cancel() {
            return;
        }
        let cancelled = output.stop_reason == mimir_types::StopReason::Cancelled;
        if output.stop_reason == mimir_types::StopReason::EndTurn && !self.state.is_plan_mode() {
            self.complete_implementing_plan().await;
        }
        if output.goal_completion.is_some() {
            self.state
                .transcript
                .replace_progressing_text(output.text());
            let subagents = &self.host.subagents;
            self.pending_subagent_completions
                .retain(|run_id| subagents.completion_is_pending(run_id));
            self.cancel_pending_goal_follow_ups().await;
        }

        self.finish_agent_turn();
        if cancelled {
            self.state.set_status("Operation aborted");
            self.mark_agent_turn_cancelled();
        } else {
            self.clear_stream_control();
            if output.stop_reason == mimir_types::StopReason::Deadline {
                self.state.set_status("Deadline reached");
            }
        }
    }

    fn complete_tree_navigation_run(&mut self, output: &mimir_agent::AgentOutput) {
        let (status, overlay_error) = match output.stop_reason {
            mimir_types::StopReason::Cancelled => {
                ("Operation aborted", Some("Tree navigation cancelled"))
            }
            mimir_types::StopReason::Deadline => (
                "Deadline reached",
                Some("Tree navigation reached its deadline"),
            ),
            _ => ("Ready", None),
        };
        self.state.view.finish_stream(status);
        if let Some(error) = overlay_error {
            self.restore_tree_overlay_after_operation(error);
        }
    }

    pub(crate) fn settle_stopped_goal(&mut self) {
        let Some(record) = self.host.session.goal_record().filter(|record| {
            matches!(
                record.phase,
                mimir_types::GoalPhase::Paused | mimir_types::GoalPhase::Blocked
            )
        }) else {
            return;
        };
        self.host.subagents.settle_goal(&record.id);
        let subagents = &self.host.subagents;
        self.pending_subagent_completions
            .retain(|run_id| subagents.completion_is_pending(run_id));
    }

    pub(super) fn settle_finished_goal(&mut self) {
        let Some(goal_id) = self.host.session.take_finished_goal() else {
            return;
        };
        self.host.subagents.settle_goal(&goal_id);
        let subagents = &self.host.subagents;
        self.pending_subagent_completions
            .retain(|run_id| subagents.completion_is_pending(run_id));
    }

    fn restore_plan_review_after_refinement_failure(&mut self) {
        if self.state.plan.restore_review_pending_after_refinement() {
            self.sync_runtime_plan_artifact();
        }
    }
}
