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
    details: &serde_json::Value,
) -> Option<SessionEvent> {
    if agent.mode() != SessionMode::Plan || result.is_error {
        return None;
    }

    if tool_name == cersei_tools::tool_names::INTERMEDIATE_ANSWER {
        state.plan_terminal_tool_seen = true;
        return None;
    }

    if tool_name != cersei_tools::tool_names::SUBMIT {
        return None;
    }
    let plan = cersei_tools::submit::proposal_from_details(details)?;
    state.plan_terminal_tool_seen = true;
    let session_id = state.tool_ctx.session_id.clone();
    let event = if state.plan_submitted {
        SessionEvent::Plan(PlanEvent::Updated {
            id: tool_id.to_string(),
            session_id,
            plan,
        })
    } else {
        state.plan_submitted = true;
        SessionEvent::Plan(PlanEvent::Submitted {
            id: tool_id.to_string(),
            session_id,
            plan,
        })
    };
    Some(event)
}
