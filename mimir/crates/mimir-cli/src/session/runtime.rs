use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use color_eyre::eyre::{Result, eyre};
use mimir_agent::events::{RunEvent, SessionEvent, TreeEvent};
use mimir_agent::{Agent, AgentStream, RunInput, SessionMode, TreeNavigationRequest};
use mimir_tools::PlanFileArtifact;
use mimir_types::Message;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveStreamKind {
    AgentTurn,
    TreeNavigation,
}

#[derive(Debug, Clone)]
pub(crate) struct QueuedFollowUp {
    session_id: String,

    command_id: String,
    input: RunInput,
    persisted: bool,
    displayed: bool,
}

impl QueuedFollowUp {
    pub(crate) fn new(session_id: String, command_id: String, input: RunInput) -> Self {
        debug_assert_eq!(input.prompt_command_id(), Some(command_id.as_str()));
        Self {
            session_id,
            command_id,
            input,
            persisted: false,
            displayed: true,
        }
    }

    pub(crate) fn restored(session_id: String, input: RunInput) -> Self {
        let command_id = input
            .prompt_command_id()
            .expect("restored follow-up prompt command must carry its command id")
            .to_string();
        Self {
            session_id,
            command_id,
            input,
            persisted: true,
            displayed: false,
        }
    }

    pub(crate) fn session_id(&self) -> &str {
        &self.session_id
    }

    pub(crate) fn command_id(&self) -> &str {
        &self.command_id
    }

    pub(crate) fn input(&self) -> &RunInput {
        &self.input
    }

    pub(crate) fn into_input(self) -> RunInput {
        self.input
    }

    pub(crate) const fn persisted(&self) -> bool {
        self.persisted
    }

    pub(crate) const fn displayed(&self) -> bool {
        self.displayed
    }
}
#[derive(Debug, Clone)]
pub(crate) enum QueuedFollowUpPersistence {
    Queued,
    CancelAfterPersist(Box<QueuedFollowUp>),
}

#[derive(Default)]
pub struct MimirSession {
    agent: Option<Arc<Agent>>,
    stream: Option<AgentStream>,
    stream_kind: Option<ActiveStreamKind>,

    stream_goal: Option<mimir_types::GoalId>,

    active_tool_operation: Option<u64>,
    last_prompt: Option<String>,
    cancelling_stream: bool,
    pending_follow_ups: VecDeque<QueuedFollowUp>,
    late_cancelled_follow_ups: VecDeque<QueuedFollowUp>,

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

    pub fn detach_agent(&mut self) {
        self.hard_cancel();
        self.clear_plan_artifact();
        self.agent = None;
        self.last_prompt = None;
        self.pending_follow_ups.clear();
        self.goal.clear();

        self.finished_goal = None;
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

    pub fn mode(&self) -> Option<SessionMode> {
        self.agent.as_ref().map(|agent| agent.mode())
    }

    pub fn status_items(&self) -> Vec<mimir_tools::status_update::StatusItem> {
        self.agent
            .as_ref()
            .map(|agent| agent.status_items())
            .unwrap_or_default()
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
                self.steer_active(format!(
                    "The user explicitly edited this Goal. Continue only with the new objective: {}",
                    record.objective
                ));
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

    pub(crate) fn goal_phase_is_active(&self) -> bool {
        self.goal
            .record()
            .is_some_and(|record| record.phase == mimir_types::GoalPhase::Active)
    }

    pub(crate) fn goal_record(&self) -> Option<mimir_types::GoalRecord> {
        self.goal.record()
    }

    pub(crate) fn goal_remaining(&self) -> Option<std::time::Duration> {
        self.goal.remaining()
    }

    pub(crate) fn route_goal_prompt(&self, input: RunInput) -> RunInput {
        self.goal.route_prompt(input)
    }

    pub(crate) fn goal_context(&self) -> Option<mimir_types::GoalContext> {
        self.goal.context()
    }

    pub(crate) fn active_goal_id(&self) -> Option<&mimir_types::GoalId> {
        self.goal.active_id()
    }

    pub(crate) fn settle_terminal_goal(&mut self) -> Option<mimir_types::GoalId> {
        let goal_id = self.goal.finish();
        self.finished_goal = goal_id.clone();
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

    pub fn set_plan_artifact(&self, artifact: PlanFileArtifact) {
        if let Some(agent) = &self.agent {
            agent.set_plan_file_artifact(artifact);
        }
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

    pub fn answer_user_question(&self, response: mimir_tools::ask_user::AskUserResponse) -> bool {
        self.agent
            .as_ref()
            .is_some_and(|agent| agent.answer_user_question(response))
    }

    pub const fn is_streaming(&self) -> bool {
        self.stream.is_some()
    }

    pub(crate) const fn is_cancelling_stream(&self) -> bool {
        (self.stream.is_some() || self.active_tool_operation.is_some()) && self.cancelling_stream
    }

    #[cfg(test)]
    pub(crate) fn pending_follow_up_count(&self) -> usize {
        self.pending_follow_ups.len()
    }

    pub(crate) fn has_pending_follow_ups(&self) -> bool {
        !self.pending_follow_ups.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn pending_follow_up(&self) -> Option<&QueuedFollowUp> {
        self.pending_follow_ups.front()
    }

    #[cfg(test)]
    pub(crate) fn late_cancelled_follow_up_count(&self) -> usize {
        self.late_cancelled_follow_ups.len()
    }

    pub(crate) fn push_follow_up(&mut self, follow_up: QueuedFollowUp) {
        self.pending_follow_ups.push_back(follow_up);
    }

    pub(crate) fn steer_active(&self, message: impl Into<String>) -> bool {
        self.stream
            .as_ref()
            .is_some_and(|stream| stream.steer(message))
    }

    pub(crate) fn set_pending_follow_ups(
        &mut self,
        follow_ups: impl IntoIterator<Item = QueuedFollowUp>,
    ) {
        self.pending_follow_ups = follow_ups.into_iter().collect();
    }

    pub(crate) fn mark_follow_up_persisted(
        &mut self,
        command_id: &str,
    ) -> Option<QueuedFollowUpPersistence> {
        if let Some(index) = follow_up_index(&self.pending_follow_ups, command_id) {
            self.pending_follow_ups[index].persisted = true;
            return Some(QueuedFollowUpPersistence::Queued);
        }

        remove_follow_up(&mut self.late_cancelled_follow_ups, command_id)
            .map(Box::new)
            .map(QueuedFollowUpPersistence::CancelAfterPersist)
    }

    pub(crate) fn remove_follow_up(&mut self, command_id: &str) -> Option<QueuedFollowUp> {
        remove_follow_up(&mut self.pending_follow_ups, command_id)
            .or_else(|| remove_follow_up(&mut self.late_cancelled_follow_ups, command_id))
    }

    pub(crate) fn drain_follow_ups_for_cancel(&mut self) -> Vec<QueuedFollowUp> {
        self.pending_follow_ups.drain(..).collect()
    }

    pub(crate) fn drain_goal_follow_ups_for_cancel(&mut self) -> Vec<QueuedFollowUp> {
        let queued = std::mem::take(&mut self.pending_follow_ups);
        let (goal, ordinary) = queued.into_iter().partition(|follow_up| {
            matches!(
                follow_up.input().task_intent(),
                mimir_types::TaskIntent::Goal { .. }
            )
        });
        self.pending_follow_ups = ordinary;
        goal.into()
    }

    pub(crate) fn retain_late_cancelled_follow_up(&mut self, follow_up: QueuedFollowUp) {
        self.late_cancelled_follow_ups.push_back(follow_up);
    }

    pub(crate) fn pop_next_ready_follow_up(&mut self) -> Option<QueuedFollowUp> {
        let follow_up = self.pending_follow_ups.front()?;
        if !follow_up.persisted {
            return None;
        }
        self.pending_follow_ups.pop_front()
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

    pub fn start(&mut self, input: RunInput) -> Result<()> {
        if self.stream.is_some() {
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
        self.stream = Some(agent.run_stream(input));
        self.stream_kind = Some(ActiveStreamKind::AgentTurn);

        self.stream_goal = stream_goal;
        self.cancelling_stream = false;
        Ok(())
    }

    pub async fn compress_context(
        &self,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Result<mimir_agent::HistoryCompressionOutcome> {
        if self.stream.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.compress_history(cancel).await?)
    }

    pub fn navigate_tree(&mut self, request: TreeNavigationRequest) -> Result<()> {
        if self.stream.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        self.stream = Some(agent.navigate_tree_stream(request));
        self.stream_kind = Some(ActiveStreamKind::TreeNavigation);
        self.cancelling_stream = false;
        Ok(())
    }

    pub async fn append_message(&self, message: Message) -> Result<()> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        agent.append_message(message).await?;
        Ok(())
    }
    pub async fn release_unpersisted_artifacts(&self, messages: &[Message]) -> Result<()> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        agent.release_unpersisted_artifacts(messages).await;
        Ok(())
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

    pub(crate) fn begin_tool_operation(&mut self, operation_id: u64) -> Result<Arc<Agent>> {
        if self.stream.is_some() || self.active_tool_operation.is_some() {
            return Err(eyre!("an agent operation is already active"));
        }
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?
            .clone();
        self.active_tool_operation = Some(operation_id);
        self.cancelling_stream = false;
        Ok(agent)
    }

    pub(crate) fn finish_tool_operation(&mut self, operation_id: u64) -> bool {
        if self.active_tool_operation != Some(operation_id) {
            return false;
        }
        self.active_tool_operation = None;
        if self.stream.is_none() {
            self.cancelling_stream = false;
        }
        true
    }

    pub async fn next_event(&mut self) -> Option<SessionEvent> {
        let event = match self.stream.as_mut() {
            Some(stream) => stream.next().await,
            None => return None,
        };
        self.clear_if_stream_finished(event.as_ref());
        event
    }

    pub(crate) fn try_next_event(
        &mut self,
    ) -> Result<SessionEvent, tokio::sync::mpsc::error::TryRecvError> {
        let result = self
            .stream
            .as_mut()
            .ok_or(tokio::sync::mpsc::error::TryRecvError::Disconnected)?
            .try_next();
        match result {
            Ok(event) => {
                self.clear_if_stream_finished(Some(&event));
                Ok(event)
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                self.clear_active_stream();
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
            }
            Err(error) => Err(error),
        }
    }

    fn clear_if_stream_finished(&mut self, event: Option<&SessionEvent>) {
        let goal_continuation_pending = self.pending_follow_ups.iter().any(|follow_up| {
            matches!(
                follow_up.input().task_intent(),
                mimir_types::TaskIntent::Goal { .. }
            )
        });
        let goal_is_terminal = match event {
            None | Some(SessionEvent::Run(RunEvent::Error(_))) => true,
            Some(SessionEvent::Run(RunEvent::Complete(output))) => {
                output.goal_completion.is_some() || !goal_continuation_pending
            }
            _ => false,
        };
        if goal_is_terminal {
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

    pub fn cancel(&mut self) {
        if self.active_tool_operation.is_some()
            && let Some(agent) = &self.agent
        {
            agent.cancel();
            self.cancelling_stream = true;
        }
        if let Some(stream) = &self.stream {
            stream.cancel();
            self.cancelling_stream = true;
        }
    }

    pub(crate) fn hard_cancel_active_stream(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        if let Some(stream) = &self.stream {
            stream.cancel();
            self.cancelling_stream = true;
        }
    }

    fn clear_active_stream(&mut self) {
        self.stream = None;
        self.stream_kind = None;

        self.stream_goal = None;
        self.cancelling_stream = false;
    }

    pub(crate) fn hard_cancel(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        self.active_tool_operation = None;
        self.clear_active_stream();
    }
}

fn remove_follow_up(
    follow_ups: &mut VecDeque<QueuedFollowUp>,
    command_id: &str,
) -> Option<QueuedFollowUp> {
    let index = follow_up_index(follow_ups, command_id)?;
    follow_ups.remove(index)
}

fn follow_up_index(follow_ups: &VecDeque<QueuedFollowUp>, command_id: &str) -> Option<usize> {
    follow_ups
        .iter()
        .position(|follow_up| follow_up.command_id == command_id)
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
            .expect_err("missing agent should error");

        assert!(
            error
                .to_string()
                .contains("no Mimir session agent is attached")
        );
        assert!(!session.is_streaming());
    }

    fn cancel_without_stream_is_safe() {
        let mut session = MimirSession::new();

        session.cancel();

        assert!(!session.is_streaming());
    }

    #[test]
    fn goal_settlement_preserves_ordinary_follow_ups() {
        let mut session = MimirSession::new();
        let goal = mimir_types::GoalContext::new(mimir_types::GoalId::new("goal-test"), None);
        session.push_follow_up(QueuedFollowUp::new(
            "session".to_string(),
            "goal-command".to_string(),
            RunInput::new("continue the goal")
                .with_task_intent(mimir_types::TaskIntent::Goal { goal })
                .with_prompt_command_id("goal-command"),
        ));
        session.push_follow_up(QueuedFollowUp::new(
            "session".to_string(),
            "ordinary-command".to_string(),
            RunInput::new("new ordinary request").with_prompt_command_id("ordinary-command"),
        ));

        let cancelled = session.drain_goal_follow_ups_for_cancel();

        assert_eq!(cancelled.len(), 1);
        assert_eq!(cancelled[0].input().visible_text(), "continue the goal");
        assert_eq!(session.pending_follow_up_count(), 1);
        assert_eq!(
            session.pending_follow_up().unwrap().input().visible_text(),
            "new ordinary request"
        );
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
