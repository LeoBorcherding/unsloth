use tokio::sync::mpsc;

use crate::{
    Agent, ToolCallRecord,
    events::AgentEvent,
    plan_mode::{PlanModeContract, PlanModeProgress, PlanModeStopAction},
};

use super::{
    guidance::GuidanceQueue,
    stop::{StopDecision, send_status},
};

#[derive(Debug, Default)]
pub(super) struct PlanStopState {
    progress: PlanModeProgress,
}

impl PlanStopState {
    pub(super) async fn handle(
        &mut self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<AgentEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        match PlanModeContract::new().stop_action(agent, tool_calls)? {
            PlanModeStopAction::Break => Some(StopDecision::Break),
            PlanModeStopAction::Continue(nudge) => {
                guidance.push_plan_nudge(nudge);
                send_status(agent, event_tx, nudge.status()).await;
                Some(StopDecision::Continue)
            }
        }
    }

    pub(super) fn handle_after_tool_use(
        &mut self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        match PlanModeContract::new().after_tool_use_action(
            agent,
            tool_calls,
            &mut self.progress,
        )? {
            PlanModeStopAction::Break => Some(StopDecision::Break),
            PlanModeStopAction::Continue(nudge) => {
                guidance.push_plan_nudge(nudge);
                Some(StopDecision::Continue)
            }
        }
    }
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
    async fn plan_mode_nudges_submit_plan_on_model_stop_without_submit_plan() {
        let agent = plan_agent();
        let mut state = PlanStopState::default();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::READ, false)];
        let (event_tx, _event_rx) = mpsc::channel(8);

        let decision = state
            .handle(&agent, &tool_calls, &event_tx, &mut guidance)
            .await;

        assert_eq!(decision, Some(StopDecision::Continue));
        let system = guidance
            .drain_into_system(None)
            .expect("submit nudge should be queued");
        assert!(system.contains("SubmitPlan"));
        assert!(system.contains("stopped without"));

        let decision = state
            .handle(&agent, &tool_calls, &event_tx, &mut guidance)
            .await;

        assert_eq!(decision, Some(StopDecision::Continue));
        let system = guidance
            .drain_into_system(None)
            .expect("second submit nudge should be queued");
        assert!(system.contains("SubmitPlan"));
    }

    #[tokio::test]
    async fn plan_mode_breaks_after_successful_submit_plan() {
        let agent = plan_agent();
        let mut state = PlanStopState::default();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];
        let (event_tx, _event_rx) = mpsc::channel(8);

        let decision = state
            .handle(&agent, &tool_calls, &event_tx, &mut guidance)
            .await;

        assert_eq!(decision, Some(StopDecision::Break));
        assert_eq!(guidance.drain_into_system(None), None);
    }

    #[test]
    fn plan_mode_breaks_after_successful_submit_plan_tool_use() {
        let agent = plan_agent();
        let mut state = PlanStopState::default();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];

        let decision = state.handle_after_tool_use(&agent, &tool_calls, &mut guidance);

        assert_eq!(decision, Some(StopDecision::Break));
    }

    #[test]
    fn plan_mode_nudges_after_activity_thresholds() {
        let agent = plan_agent();
        let mut state = PlanStopState::default();
        let mut guidance = GuidanceQueue::new();
        let mut tool_calls = (0..15)
            .map(|_| tool_call(cersei_tools::tool_names::READ, false))
            .collect::<Vec<_>>();

        let decision = state.handle_after_tool_use(&agent, &tool_calls, &mut guidance);

        assert_eq!(decision, Some(StopDecision::Continue));
        let system = guidance
            .drain_into_system(None)
            .expect("activity nudge should be queued");
        assert!(system.contains("15 non-submit"));

        assert_eq!(
            state.handle_after_tool_use(&agent, &tool_calls, &mut guidance),
            None
        );

        tool_calls.extend((0..15).map(|_| tool_call(cersei_tools::tool_names::READ, false)));

        let decision = state.handle_after_tool_use(&agent, &tool_calls, &mut guidance);

        assert_eq!(decision, Some(StopDecision::Continue));
        let system = guidance
            .drain_into_system(None)
            .expect("strong activity nudge should be queued");
        assert!(system.contains("30 non-submit"));
    }
}
