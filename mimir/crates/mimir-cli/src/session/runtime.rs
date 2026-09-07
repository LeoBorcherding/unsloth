use std::fmt;
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};
use mimir_agent::events::{RunEvent, SessionEvent, TreeEvent};
use mimir_agent::{Agent, AgentStream, RunInput, SessionMode, TreeNavigationRequest};
#[cfg(test)]
use mimir_tools::PlanFileArtifact;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveStreamKind {
    AgentTurn,
    TreeNavigation,
}

#[derive(Default)]
pub struct MimirSession {
    agent: Option<Arc<Agent>>,
    stream_control: Option<mimir_agent::AgentStreamControl>,
    stream_kind: Option<ActiveStreamKind>,

    stream_goal: Option<mimir_types::GoalId>,

    last_prompt: Option<String>,
    cancelling_stream: bool,

    goal: crate::goal::GoalRuntime,

    finished_goal: Option<mimir_types::GoalId>,
}

impl MimirSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn attach_agent(&mut self, agent: Arc<Agent>) {
        self.hard_cancel();
        self.clear_plan_artifact();
        self.agent = Some(agent);
    }

    pub const fn has_agent(&self) -> bool {
        self.agent.is_some()
    }

    pub(crate) fn agent(&self) -> Option<Arc<Agent>> {
        self.agent.clone()
    }

    pub fn set_mode(&self, mode: SessionMode) {
        if let Some(agent) = &self.agent {
            agent.set_mode(mode);
        }
    }

    pub(crate) fn lower_goal(
        &mut self,
        command: crate::commands::GoalCommand,
        start_input: Option<mimir_agent::RunInput>,
        outer_timeout: Option<std::time::Duration>,
    ) -> Result<crate::goal::GoalAction, &'static str> {
        let preempts_root = matches!(
            &command,
            crate::commands::GoalCommand::Pause | crate::commands::GoalCommand::Clear
        );
        let edits_root = matches!(&command, crate::commands::GoalCommand::Edit { .. });
        let action = crate::goal::lower(&mut self.goal, command, start_input, outer_timeout)?;
        let affected_goal = match &action {
            crate::goal::GoalAction::Changed(record) | crate::goal::GoalAction::Cleared(record) => {
                Some(record)
            }
            crate::goal::GoalAction::Start(_)
            | crate::goal::GoalAction::Resume(_)
            | crate::goal::GoalAction::Show(_) => None,
        };
        if let Some(record) = affected_goal
            && self.stream_goal.as_ref() == Some(&record.id)
        {
            if preempts_root {
                self.hard_cancel_active_stream();
            } else if edits_root {
                self.steer_active(mimir_agent::RunInput::new(format!(
                    "The user explicitly edited this Goal. Continue only with the new objective: {}",
                    record.objective
                )));
            }
        }
        Ok(action)
    }
    pub(crate) async fn pause_goal_for_manual_cancel(&self) -> Result<()> {
        self.goal
            .pause_for_manual_cancel()
            .map_err(|error| eyre!(error))?;
        if let Some(agent) = &self.agent {
            agent.flush_goal_changes().await?;
        }
        Ok(())
    }

    pub(crate) fn restore_goal_projection(&mut self, record: Option<mimir_types::GoalRecord>) {
        self.goal.restore_projection(record);
    }

    pub(crate) fn commit_goal(&mut self, goal: crate::goal::PreparedGoal) {
        self.finished_goal = None;
        self.goal.commit(goal);
    }

    pub(crate) fn has_active_goal(&self) -> bool {
        self.goal.is_active()
    }

    pub(crate) fn goal_record(&self) -> Option<mimir_types::GoalRecord> {
        self.goal.record()
    }

    pub(crate) fn goal_window(&self) -> Option<mimir_agent::ExecutionWindow> {
        self.goal.window()
    }

    pub(crate) fn route_goal_prompt(&self, input: RunInput) -> RunInput {
        self.goal.route_prompt(input)
    }

    pub(crate) fn goal_context(&self) -> Option<mimir_types::GoalContext> {
        self.goal.context()
    }

    #[cfg(test)]
    pub(crate) fn active_goal_id(&self) -> Option<&mimir_types::GoalId> {
        self.goal.active_id()
    }

    pub(crate) fn settle_terminal_goal(&mut self) -> Option<mimir_types::GoalId> {
        let goal_id = self.goal.finish();
        self.finished_goal.clone_from(&goal_id);
        goal_id
    }

    pub(crate) fn take_finished_goal(&mut self) -> Option<mimir_types::GoalId> {
        self.finished_goal.take()
    }

    pub(crate) fn preserve_active_goal(&self, input: RunInput) -> RunInput {
        self.goal.preserve(input)
    }

    pub async fn active_leaf_target(&self) -> Result<mimir_memory::SessionLeafTarget> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.active_session_leaf_target().await?)
    }

    pub fn clear_plan_artifact(&self) {
        if let Some(agent) = &self.agent {
            agent.clear_plan_file_artifact();
        }
    }

    #[cfg(test)]
    pub fn plan_artifact(&self) -> Option<PlanFileArtifact> {
        self.agent
            .as_ref()
            .and_then(|agent| agent.plan_file_artifact())
    }

    pub const fn is_streaming(&self) -> bool {
        self.stream_kind.is_some()
    }

    #[cfg(test)]
    pub(crate) const fn is_cancelling_stream(&self) -> bool {
        self.stream_kind.is_some() && self.cancelling_stream
    }

    pub(crate) fn stream_control(&self) -> Option<mimir_agent::AgentStreamControl> {
        self.stream_control.clone()
    }

    pub(crate) fn steer_active(&self, message: mimir_agent::RunInput) -> bool {
        self.stream_control
            .as_ref()
            .is_some_and(|control| control.steer(message))
    }

    pub(crate) const fn active_stream_kind(&self) -> Option<ActiveStreamKind> {
        self.stream_kind
    }

    pub(crate) fn active_stream_goal_id(&self) -> Option<&mimir_types::GoalId> {
        self.stream_goal.as_ref()
    }

    pub fn last_prompt(&self) -> Option<&str> {
        self.last_prompt.as_deref()
    }

    pub fn start(&mut self, input: RunInput) -> Result<AgentStream> {
        if self.stream_kind.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let stream_goal = match input.task_intent() {
            mimir_types::TaskIntent::Goal { goal } => Some(goal.id.clone()),
            _ => None,
        };

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        self.last_prompt = Some(input.visible_text().to_string());
        let stream = agent.run_stream(input);
        self.stream_control = Some(stream.control().clone());
        self.stream_kind = Some(ActiveStreamKind::AgentTurn);

        self.stream_goal = stream_goal;
        self.cancelling_stream = false;
        Ok(stream)
    }

    pub async fn compress_context(
        &self,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Result<mimir_agent::HistoryCompressionOutcome> {
        if self.stream_kind.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.compress_history(cancel).await?)
    }

    pub fn navigate_tree(&mut self, request: TreeNavigationRequest) -> Result<AgentStream> {
        if self.stream_kind.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        let stream = agent.navigate_tree_stream(request);
        self.stream_control = Some(stream.control().clone());
        self.stream_kind = Some(ActiveStreamKind::TreeNavigation);
        self.cancelling_stream = false;
        Ok(stream)
    }

    pub async fn append_prompt_command(
        &self,
        command: mimir_memory::SessionPromptCommand,
    ) -> Result<String> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.append_prompt_command(command).await?)
    }

    pub async fn append_plan_lifecycle(
        &self,
        lifecycle: mimir_memory::SessionPlanLifecycle,
    ) -> Result<String> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.append_plan_lifecycle(lifecycle).await?)
    }

    pub(crate) fn clear_if_stream_finished(&mut self, event: Option<&SessionEvent>) {
        if matches!(
            event,
            None | Some(SessionEvent::Run(
                RunEvent::Error(_) | RunEvent::Complete(_)
            ))
        ) {
            self.finished_goal = self.goal.finish();
        }
        let stream_finished = matches!(
            (self.stream_kind, event),
            (
                Some(ActiveStreamKind::TreeNavigation),
                Some(SessionEvent::Tree(TreeEvent::NavigationFinished(_))) | None,
            ) | (
                _,
                None | Some(SessionEvent::Run(
                    RunEvent::Complete(_) | RunEvent::Error(_)
                )),
            )
        );
        if stream_finished {
            self.clear_active_stream();
        }
    }

    pub(crate) fn hard_cancel_active_stream(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        if let Some(control) = &self.stream_control {
            control.cancel();
            self.cancelling_stream = true;
        }
    }

    fn clear_active_stream(&mut self) {
        self.stream_control = None;
        self.stream_kind = None;

        self.stream_goal = None;
        self.cancelling_stream = false;
    }

    pub(crate) fn hard_cancel(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        self.clear_active_stream();
    }
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "agent and stream internals are intentionally summarized for readable app debug output"
)]
impl fmt::Debug for MimirSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MimirSession")
            .field("has_agent", &self.has_agent())
            .field("is_streaming", &self.is_streaming())
            .field("stream_kind", &self.stream_kind)
            .field("stream_goal", &self.stream_goal)
            .field("last_prompt", &self.last_prompt)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_session_has_no_agent_or_stream() {
        let session = MimirSession::new();

        assert!(!session.has_agent());
        assert!(!session.is_streaming());
        assert_eq!(session.last_prompt(), None);
    }

    fn start_without_agent_returns_error() {
        let mut session = MimirSession::new();

        let error = session
            .start(RunInput::new("hello"))
            .err()
            .expect("missing agent should error");

        assert!(
            error
                .to_string()
                .contains("no Mimir session agent is attached")
        );
        assert!(!session.is_streaming());
    }

    fn cancel_without_stream_is_safe() {
        let mut session = MimirSession::new();

        session.hard_cancel();

        assert!(!session.is_streaming());
    }

    #[test]
    fn terminal_error_and_eof_preserve_nonterminal_goal_for_resume() {
        let mut session = MimirSession::new();
        for event in [
            Some(SessionEvent::Run(RunEvent::Error(
                "provider failed".to_string(),
            ))),
            None,
        ] {
            let prepared = session
                .goal
                .prepare(mimir_agent::RunInput::new("deliver"), None, None)
                .expect("goal should prepare");
            session.commit_goal(prepared);
            let goal_id = session.active_goal_id().cloned().unwrap();

            session.clear_if_stream_finished(event.as_ref());

            assert!(session.has_active_goal());
            assert_eq!(session.active_goal_id(), Some(&goal_id));
            assert_eq!(session.take_finished_goal(), None);
            session.goal.clear();
        }
    }

    #[test]
    fn empty_session_lifecycle() {
        let cases: [(&str, fn()); 3] = [
            (
                "default_session_has_no_agent_or_stream",
                default_session_has_no_agent_or_stream,
            ),
            (
                "start_without_agent_returns_error",
                start_without_agent_returns_error,
            ),
            (
                "cancel_without_stream_is_safe",
                cancel_without_stream_is_safe,
            ),
        ];
        for (label, run) in cases {
            assert!(
                std::panic::catch_unwind(run).is_ok(),
                "empty-session-lifecycle case `{label}` failed"
            );
        }
    }
}
