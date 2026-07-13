use cersei_types::{ContentBlock, Message, Result};
use tokio::sync::mpsc;

use crate::{
    Agent,
    events::{SessionEvent, ToolEvent},
};

use super::{
    context_events::emit_required_agent_event,
    tool_invocation::{ToolUseBlock, tool_presentation},
};

pub(super) fn tool_use_blocks(message: &Message) -> Vec<ToolUseBlock> {
    message
        .content_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => Some((id, name, arguments)),
            ContentBlock::Text { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}

pub(super) async fn emit_tool_starts(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_use_blocks: &[ToolUseBlock],
) -> Result<()> {
    for (tool_id, tool_name, tool_input) in tool_use_blocks {
        let event = SessionEvent::Tool(ToolEvent::Started {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            presentation: tool_presentation(agent, tool_name, tool_input),
        });
        emit_required_agent_event(agent, event_tx, event).await?;
    }
    Ok(())
}
