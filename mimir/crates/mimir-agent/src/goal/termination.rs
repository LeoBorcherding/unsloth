use crate::FinishedTool;
use mimir_types::GoalId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalCompletion {
    pub goal_id: GoalId,
    pub summary: String,
}

pub(crate) fn completion(tool_calls: &[FinishedTool]) -> Option<GoalCompletion> {
    let call = tool_calls.iter().rev().find(|call| {
        call.name == mimir_tools::tool_names::FINISH_GOAL
            && !call.is_error
            && call
                .details
                .get("accepted")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
    })?;
    Some(GoalCompletion {
        goal_id: GoalId::new(call.details.get("goalId")?.as_str()?),
        summary: call.details.get("summary")?.as_str()?.to_string(),
    })
}

pub(crate) const CONTINUE_GUIDANCE: &str = "[GOAL_CONTINUATION] The goal remains active. Continue direct root work from canonical goal state, reconcile amendments, and update criterion evidence. Do not merely summarize or stop early.";
