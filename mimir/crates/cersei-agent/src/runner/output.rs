use cersei_types::{Message, Role, StopReason};

use crate::{Agent, AgentOutput, ExecutionSummary, ToolCallRecord};

pub(super) fn build_output(
    agent: &Agent,
    stop_reason: StopReason,
    turns: u32,
    tool_calls: Vec<ToolCallRecord>,
    execution: ExecutionSummary,
) -> AgentOutput {
    let last_message = agent
        .conversation
        .messages
        .lock()
        .iter()
        .rev()
        .find(|message| message.role() == Role::Assistant)
        .cloned()
        .unwrap_or_else(|| Message::assistant(""));

    AgentOutput {
        message: last_message,
        usage: agent.conversation.cumulative_usage.lock().clone(),
        stop_reason,
        turns,
        tool_calls,
        execution,
    }
}
