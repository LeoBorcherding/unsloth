use cersei_types::{Message, Role, StopReason};

use crate::{Agent, AgentOutput, ToolCallRecord};

pub(super) async fn build_output_and_report(
    agent: &Agent,
    stop_reason: StopReason,
    turns: u32,
    tool_calls: Vec<ToolCallRecord>,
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

    let output = AgentOutput {
        message: last_message,
        usage: agent.conversation.cumulative_usage.lock().clone(),
        stop_reason,
        turns,
        tool_calls,
    };

    for reporter in &agent.integrations.reporters {
        reporter.on_complete(&output).await;
    }

    output
}
