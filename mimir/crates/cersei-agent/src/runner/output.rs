use cersei_types::{Message, Role, StopReason};

use crate::{Agent, AgentOutput, ExecutionSummary, FinishedTool};

pub(super) fn build_output(
    agent: &Agent,
    stop_reason: StopReason,
    turns: u32,
    tool_calls: Vec<FinishedTool>,
    execution: ExecutionSummary,
) -> AgentOutput {
    let goal_completion = crate::goal::termination::completion(&tool_calls);
    let last_message = goal_completion.as_ref().map_or_else(
        || {
            agent
                .conversation
                .messages
                .lock()
                .iter()
                .rev()
                .find(|message| message.role() == Role::Assistant)
                .cloned()
                .unwrap_or_else(|| Message::assistant(""))
        },
        crate::goal::termination::authoritative_message,
    );

    AgentOutput {
        message: last_message,
        usage: agent.conversation.cumulative_usage.lock().clone(),
        stop_reason,
        turns,
        tool_calls,
        execution,

        goal_completion,
    }
}
