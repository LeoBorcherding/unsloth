use std::fmt;
use std::sync::Arc;

use cersei_agent::events::{RunEvent, SessionEvent};
use cersei_agent::{
    Agent, AgentStream, RunInput, SessionMode, ToolCallRecord, TreeNavigationRequest,
};
use cersei_tools::PlanFileArtifact;
use cersei_types::Message;
use color_eyre::eyre::{Result, eyre};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveStreamKind {
    AgentTurn,
    ContextCompaction,
    TreeNavigation,
}

#[derive(Default)]
pub struct MimirSession {
    agent: Option<Arc<Agent>>,
    stream: Option<AgentStream>,
    stream_kind: Option<ActiveStreamKind>,
    last_prompt: Option<String>,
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
        self.stream = None;
        self.stream_kind = None;
        self.agent = None;
        self.last_prompt = None;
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

    pub fn status_items(&self) -> Vec<cersei_tools::status_update::StatusItem> {
        self.agent
            .as_ref()
            .map(|agent| agent.status_items())
            .unwrap_or_default()
    }

    pub async fn active_leaf_target(&self) -> Result<cersei_memory::SessionLeafTarget> {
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

    pub fn answer_user_question(&self, response: impl Into<String>) -> bool {
        self.agent
            .as_ref()
            .is_some_and(|agent| agent.answer_user_question(response))
    }

    pub const fn is_streaming(&self) -> bool {
        self.stream.is_some()
    }

    pub(crate) const fn active_stream_kind(&self) -> Option<ActiveStreamKind> {
        self.stream_kind
    }

    pub fn last_prompt(&self) -> Option<&str> {
        self.last_prompt.as_deref()
    }

    pub fn start(&mut self, input: RunInput) -> Result<()> {
        if self.stream.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        self.last_prompt = Some(input.visible_text().to_string());
        self.stream = Some(agent.run_stream(input));
        self.stream_kind = Some(ActiveStreamKind::AgentTurn);
        Ok(())
    }

    pub fn compact_context(&mut self) -> Result<()> {
        self.compact_context_with_instructions(None)
    }

    pub fn compact_context_with_instructions(
        &mut self,
        custom_instructions: Option<String>,
    ) -> Result<()> {
        if self.stream.is_some() {
            return Err(eyre!("an agent stream is already active"));
        }

        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;

        self.stream = Some(agent.compact_stream_with_instructions(custom_instructions));
        self.stream_kind = Some(ActiveStreamKind::ContextCompaction);
        Ok(())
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

    pub async fn append_prompt_command(
        &self,
        command: cersei_memory::SessionPromptCommand,
    ) -> Result<String> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.append_prompt_command(command).await?)
    }

    pub async fn append_plan_lifecycle(
        &self,
        lifecycle: cersei_memory::SessionPlanLifecycle,
    ) -> Result<String> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.append_plan_lifecycle(lifecycle).await?)
    }

    pub async fn execute_tool_once(
        &self,
        tool_name: impl Into<String>,
        input: serde_json::Value,
    ) -> Result<ToolCallRecord> {
        let agent = self
            .agent
            .as_ref()
            .ok_or_else(|| eyre!("no Mimir session agent is attached"))?;
        Ok(agent.execute_tool_once(tool_name, input).await?)
    }

    pub async fn next_event(&mut self) -> Option<SessionEvent> {
        let event = match self.stream.as_mut() {
            Some(stream) => stream.next().await,
            None => return None,
        };

        if matches!(
            event,
            None | Some(SessionEvent::Run(
                RunEvent::Complete(_) | RunEvent::Error(_)
            ))
        ) {
            self.stream = None;
            self.stream_kind = None;
        }

        event
    }

    pub fn cancel(&mut self) {
        if let Some(stream) = &self.stream {
            stream.cancel();
        }
    }

    pub(crate) fn hard_cancel(&mut self) {
        if let Some(agent) = &self.agent {
            agent.cancel();
        }
        self.stream = None;
        self.stream_kind = None;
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
            .field("last_prompt", &self.last_prompt)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_session_has_no_agent_or_stream() {
        let session = MimirSession::new();

        assert!(!session.has_agent());
        assert!(!session.is_streaming());
        assert_eq!(session.last_prompt(), None);
    }

    #[test]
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

    #[test]
    fn cancel_without_stream_is_safe() {
        let mut session = MimirSession::new();

        session.cancel();

        assert!(!session.is_streaming());
    }
}
