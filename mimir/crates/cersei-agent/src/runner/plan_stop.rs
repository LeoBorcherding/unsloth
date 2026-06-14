use tokio::sync::mpsc;

use crate::{
    Agent, ToolCallRecord,
    events::{PlanModeNudgeEvent, PlanModeNudgeKind, SessionEvent},
    plan_mode::{PlanModeContract, PlanModeStopAction},
};

use super::{
    guidance::GuidanceQueue,
    stop::{StopDecision, send_status},
};

// Counts repeated attempts to finish without SubmitPlan, not investigation/tool-use turns.
// This prevents silent prose loops while leaving hard plans free to inspect more context.
const MAX_PLAN_SUBMIT_NUDGES: u32 = 2;

#[derive(Debug, Default)]
pub(super) struct PlanStopState {
    submit_nudges: u32,
}

impl PlanStopState {
    pub(super) async fn handle(
        &mut self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<SessionEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        match PlanModeContract::stop_action(agent, tool_calls)? {
            PlanModeStopAction::Break => Some(StopDecision::Break),
            PlanModeStopAction::Continue(nudge) => {
                if self.submit_nudges >= MAX_PLAN_SUBMIT_NUDGES {
                    send_plan_error(agent, event_tx, self.terminal_error()).await;
                    return Some(StopDecision::Break);
                }
                self.submit_nudges = self.submit_nudges.saturating_add(1);
                guidance.push_plan_nudge(nudge);
                send_plan_nudge(agent, event_tx, self.submit_nudges).await;
                send_status(agent, event_tx, nudge.status()).await;
                Some(StopDecision::Continue)
            }
        }
    }

    pub(super) fn handle_after_tool_use(
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        match PlanModeContract::after_tool_use_action(agent, tool_calls)? {
            PlanModeStopAction::Break => Some(StopDecision::Break),
            PlanModeStopAction::Continue(nudge) => {
                guidance.push_plan_nudge(nudge);
                Some(StopDecision::Continue)
            }
        }
    }

    fn terminal_error(&self) -> String {
        format!(
            "Plan Mode stopped without SubmitPlan after {} submit-plan nudges",
            self.submit_nudges
        )
    }
}

async fn send_plan_nudge(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, count: u32) {
    let event = SessionEvent::PlanModeNudged(PlanModeNudgeEvent {
        kind: PlanModeNudgeKind::SubmitPlan,
        count,
        max: MAX_PLAN_SUBMIT_NUDGES,
    });
    send_event(agent, event_tx, event).await;
}

async fn send_plan_error(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, message: String) {
    send_event(agent, event_tx, SessionEvent::Error(message)).await;
}

async fn send_event(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, event: SessionEvent) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unnecessary_literal_bound)]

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
            details: serde_json::Value::Null,
            presentation: cersei_tools::ToolPresentation::new(
                cersei_tools::ToolDisplayKind::for_tool_name(name),
            ),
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
        assert!(system.contains("call SubmitPlan now"));
        assert!(system.contains("Do not answer in prose"));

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
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];

        let decision = PlanStopState::handle_after_tool_use(&agent, &tool_calls, &mut guidance);

        assert_eq!(decision, Some(StopDecision::Break));
    }

    #[test]
    fn plan_mode_does_not_nudge_after_tool_activity() {
        let agent = plan_agent();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = (0..30)
            .map(|_| tool_call(cersei_tools::tool_names::READ, false))
            .collect::<Vec<_>>();

        let decision = PlanStopState::handle_after_tool_use(&agent, &tool_calls, &mut guidance);

        assert_eq!(decision, None);
        assert_eq!(guidance.drain_into_system(None), None);
    }
}
