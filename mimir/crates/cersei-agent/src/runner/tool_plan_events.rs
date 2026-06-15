use cersei_tools::ToolResult;

use crate::{
    Agent, SessionMode,
    events::{PlanEvent, SessionEvent},
};

use super::tool_state::ToolExecutionState;

pub(super) fn plan_event_after_tool_end(
    agent: &Agent,
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
) -> Option<SessionEvent> {
    if tool_name != cersei_tools::tool_names::SUBMIT_PLAN
        || result.is_error
        || agent.mode() != SessionMode::Plan
    {
        return None;
    }

    let plan = result.plan_submission()?.clone().normalized();
    if !plan.is_reviewable() {
        return None;
    }
    let id = tool_id.to_string();
    let session_id = state.tool_ctx.session_id.clone();
    let event = if state.plan_submitted {
        SessionEvent::Plan(PlanEvent::Updated {
            id,
            session_id,
            plan,
        })
    } else {
        state.plan_submitted = true;
        SessionEvent::Plan(PlanEvent::Submitted {
            id,
            session_id,
            plan,
        })
    };
    Some(event)
}
