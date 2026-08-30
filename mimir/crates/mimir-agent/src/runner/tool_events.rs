use mimir_types::{ContentBlock, Message, Result};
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
            | ContentBlock::RedactedThinking { .. } => None,
        })
        .collect()
}

fn started_tool_input(
    agent: &Agent,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> serde_json::Value {
    if tool_name != mimir_tools::tool_names::SHELL
        || !matches!(
            tool_input.get("action").and_then(serde_json::Value::as_str),
            Some("inspect" | "terminate")
        )
        || tool_input.get("command").is_some()
    {
        return tool_input.clone();
    }
    let Some(session_id) = tool_input
        .get("session_id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
    else {
        return tool_input.clone();
    };
    let command = agent
        .runtime
        .tool_runtime
        .retained_terminal_snapshots(100)
        .into_iter()
        .find(|terminal| terminal.session_id == session_id)
        .map(|terminal| terminal.command);
    let Some(command) = command else {
        return tool_input.clone();
    };
    let mut enriched = tool_input.clone();
    if let Some(object) = enriched.as_object_mut() {
        object.insert("command".to_string(), command.into());
    }
    enriched
}

pub(super) async fn emit_tool_starts(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,

    snapshot: &mimir_tools::ToolCatalogSnapshot,
    tool_use_blocks: &[ToolUseBlock],
) -> Result<()> {
    for (tool_id, tool_name, tool_input) in tool_use_blocks {
        let event_input = started_tool_input(agent, tool_name, tool_input);
        let event = SessionEvent::Tool(ToolEvent::Started {
            name: tool_name.clone(),
            id: tool_id.clone(),
            input: event_input.clone(),
            presentation: tool_presentation(snapshot, tool_name, &event_input),
        });
        emit_required_agent_event(agent, event_tx, event).await?;
    }
    Ok(())
}
