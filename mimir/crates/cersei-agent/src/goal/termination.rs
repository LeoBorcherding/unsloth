use crate::FinishedTool;
use cersei_types::{GoalId, Message};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalCompletion {
    pub goal_id: GoalId,
    pub summary: String,
}

pub(crate) fn completion(tool_calls: &[FinishedTool]) -> Option<GoalCompletion> {
    let call = tool_calls
        .iter()
        .rev()
        .find(|call| call.name == cersei_tools::tool_names::FINISH_GOAL && !call.is_error)?;
    Some(GoalCompletion {
        goal_id: GoalId::new(call.details.get("goalId")?.as_str()?),
        summary: call.details.get("summary")?.as_str()?.to_string(),
    })
}

pub(crate) fn authoritative_message(completion: &GoalCompletion) -> Message {
    Message::assistant(completion.summary.clone())
}

pub(crate) const CONTINUE_GUIDANCE: &str = "The goal remains active. Continue coordinating the objective, or call finish_goal with the complete user-facing summary when it is satisfied.";
