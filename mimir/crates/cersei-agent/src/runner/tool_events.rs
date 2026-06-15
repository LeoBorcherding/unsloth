use cersei_tools::ToolPresentation;
use cersei_types::{ContentBlock, Message};
use tokio::sync::mpsc;

use crate::{
    Agent,
    events::{SessionEvent, ToolEvent},
};

use super::{
    context_events::emit_agent_event,
    tool_invocation::{ToolUseBlock, tool_display_kind},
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
            | ContentBlock::Image { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}

pub(super) async fn emit_tool_starts(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    tool_use_blocks: &[ToolUseBlock],
) {
    for (tool_id, tool_name, tool_input) in tool_use_blocks {
        let event = SessionEvent::Tool(ToolEvent::Started {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: tool_input.clone(),
            presentation: ToolPresentation::new(tool_display_kind(agent, tool_name)),
        });
        emit_agent_event(agent, event_tx, event).await;
    }
}
