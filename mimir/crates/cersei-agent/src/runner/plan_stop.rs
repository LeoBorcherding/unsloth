use tokio::sync::mpsc;

use crate::{Agent, ToolCallRecord, events::AgentEvent};

use super::{
    guidance::GuidanceQueue,
    stop::{StopDecision, send_status},
};

const REPO_TASK_ACTION_WORDS: &[&str] = &[
    "add",
    "address",
    "build",
    "change",
    "decompose",
    "fix",
    "implement",
    "integrate",
    "migrate",
    "refactor",
    "update",
];

#[derive(Debug, Default)]
pub(super) struct PlanStopState {
    submit_nudge_sent: bool,
    todo_nudge_sent: bool,
    exploration_nudge_sent: bool,
}

impl PlanStopState {
    pub(super) async fn handle(
        &mut self,
        agent: &Agent,
        prompt: &str,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<AgentEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        if agent.mode() != crate::SessionMode::Plan {
            return None;
        }
        if !agent_has_submit_plan(agent) {
            return None;
        }

        if has_successful_submit_plan(tool_calls) {
            return Some(StopDecision::Break);
        }

        if has_incomplete_plan_todos(agent) && !self.todo_nudge_sent {
            self.todo_nudge_sent = true;
            guidance.push_plan_todo();
            send_status(
                agent,
                event_tx,
                "Plan Mode: continuing incomplete planning tasks",
            )
            .await;
            return Some(StopDecision::Continue);
        }

        if is_non_trivial_repo_task(agent, prompt)
            && !has_meaningful_plan_exploration(tool_calls)
            && !self.exploration_nudge_sent
        {
            self.exploration_nudge_sent = true;
            guidance.push_plan_exploration();
            send_status(agent, event_tx, "Plan Mode: nudging targeted investigation").await;
            return Some(StopDecision::Continue);
        }

        if !self.submit_nudge_sent {
            self.submit_nudge_sent = true;
            guidance.push_plan_submit();
            send_status(agent, event_tx, "Plan Mode: nudging SubmitPlan").await;
            return Some(StopDecision::Continue);
        }

        Some(StopDecision::Break)
    }
}

fn has_successful_submit_plan(tool_calls: &[ToolCallRecord]) -> bool {
    tool_calls.iter().any(|tool_call| {
        tool_call.name == cersei_tools::tool_names::SUBMIT_PLAN && !tool_call.is_error
    })
}

fn agent_has_submit_plan(agent: &Agent) -> bool {
    agent
        .tools
        .iter()
        .any(|tool| tool.name() == cersei_tools::tool_names::SUBMIT_PLAN)
}

fn has_incomplete_plan_todos(agent: &Agent) -> bool {
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    agent
        .runtime
        .tool_runtime
        .get_todos(session_id)
        .iter()
        .any(|todo| todo.status != cersei_tools::todo_write::TodoStatus::Completed)
}

fn has_meaningful_plan_exploration(tool_calls: &[ToolCallRecord]) -> bool {
    tool_calls
        .iter()
        .any(|tool_call| !tool_call.is_error && is_plan_exploration_tool(tool_call.name.as_str()))
}

fn is_plan_exploration_tool(name: &str) -> bool {
    matches!(
        name,
        cersei_tools::tool_names::READ
            | cersei_tools::tool_names::GREP
            | cersei_tools::tool_names::GLOB
            | cersei_tools::tool_names::CODE_SEARCH
            | cersei_tools::tool_names::LSP
            | cersei_tools::tool_names::TOOL_SEARCH
            | cersei_tools::tool_names::SKILL
            | cersei_tools::tool_names::WEB_FETCH
            | cersei_tools::tool_names::WEB_SEARCH
            | cersei_tools::tool_names::EXA_SEARCH
    )
}

fn is_non_trivial_repo_task(agent: &Agent, prompt: &str) -> bool {
    if !is_repo_like(agent) {
        return false;
    }

    action_tokens(prompt).any(|token| REPO_TASK_ACTION_WORDS.contains(&token.as_str()))
}

fn is_repo_like(agent: &Agent) -> bool {
    let cwd = &agent.runtime.working_dir;
    cwd.join(".git").exists()
        || cwd.join("Cargo.toml").exists()
        || cwd.join("package.json").exists()
        || cwd.join("pyproject.toml").exists()
        || cwd.join("go.mod").exists()
}

fn action_tokens(prompt: &str) -> impl Iterator<Item = String> + '_ {
    prompt
        .split(|ch: char| !ch.is_ascii_alphabetic())
        .filter(|token| !token.is_empty())
        .map(str::to_ascii_lowercase)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use std::time::Duration;

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            4096
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            Err(cersei_types::CerseiError::Provider(
                "noop provider should not run".to_string(),
            ))
        }
    }

    fn tool_call(name: &str, is_error: bool) -> ToolCallRecord {
        ToolCallRecord {
            name: name.to_string(),
            id: format!("{name}-1"),
            input: serde_json::Value::Null,
            result: String::new(),
            is_error,
            duration: Duration::ZERO,
        }
    }

    fn plan_agent() -> Agent {
        plan_agent_in(std::env::temp_dir())
    }

    fn plan_agent_in(cwd: impl Into<std::path::PathBuf>) -> Agent {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .working_dir(cwd)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent
    }

    #[tokio::test]
    async fn plan_mode_nudges_submit_plan_once_after_exploration() {
        let agent = plan_agent();
        let mut state = PlanStopState::default();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::READ, false)];
        let (event_tx, _event_rx) = mpsc::channel(8);

        let decision = state
            .handle(
                &agent,
                "implement structured plans",
                &tool_calls,
                &event_tx,
                &mut guidance,
            )
            .await;

        assert_eq!(decision, Some(StopDecision::Continue));
        let system = guidance
            .drain_into_system(None)
            .expect("submit nudge should be queued");
        assert!(system.contains("SubmitPlan"));

        let decision = state
            .handle(
                &agent,
                "implement structured plans",
                &tool_calls,
                &event_tx,
                &mut guidance,
            )
            .await;

        assert_eq!(decision, Some(StopDecision::Break));
        assert_eq!(guidance.drain_into_system(None), None);
    }

    #[tokio::test]
    async fn plan_mode_breaks_after_successful_submit_plan() {
        let agent = plan_agent();
        let mut state = PlanStopState::default();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];
        let (event_tx, _event_rx) = mpsc::channel(8);

        let decision = state
            .handle(
                &agent,
                "implement structured plans",
                &tool_calls,
                &event_tx,
                &mut guidance,
            )
            .await;

        assert_eq!(decision, Some(StopDecision::Break));
        assert_eq!(guidance.drain_into_system(None), None);
    }

    #[test]
    fn repo_task_nudge_matches_action_word_boundaries() {
        let tmp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            tmp.path().join("Cargo.toml"),
            "[package]\nname = \"demo\"\n",
        )
        .expect("repo marker should be written");
        let agent = plan_agent_in(tmp.path());

        assert!(is_non_trivial_repo_task(&agent, "address findings"));
        assert!(is_non_trivial_repo_task(&agent, "add retry handling"));
        assert!(!is_non_trivial_repo_task(&agent, "additional context"));
    }
}
