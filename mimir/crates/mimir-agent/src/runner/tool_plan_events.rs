use mimir_tools::ToolResult;

use crate::{
    SessionMode,
    events::{PlanEvent, SessionEvent},
};

use super::tool_state::ToolExecutionState;

pub(super) fn plan_event_after_tool_end(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_id: &str,
    result: &ToolResult,
    details: &serde_json::Value,
) -> Option<SessionEvent> {
    if state.tool_ctx.session_mode != SessionMode::Plan || result.is_error {
        return None;
    }

    if tool_name == mimir_tools::tool_names::INTERMEDIATE_ANSWER {
        return None;
    }

    if tool_name != mimir_tools::tool_names::SUBMIT {
        return None;
    }
    let plan = mimir_tools::submit::proposal_from_details(details)?;
    let session_id = state.tool_ctx.session_id.clone();
    let event = if let Some(path) = details
        .get("updated_artifact_path")
        .and_then(serde_json::Value::as_str)
    {
        SessionEvent::Plan(PlanEvent::Updated {
            artifact_path: path.into(),
            id: tool_id.to_string(),
            session_id,
            plan,
        })
    } else {
        SessionEvent::Plan(PlanEvent::Submitted {
            id: tool_id.to_string(),
            session_id,
            plan,
        })
    };
    Some(event)
}
