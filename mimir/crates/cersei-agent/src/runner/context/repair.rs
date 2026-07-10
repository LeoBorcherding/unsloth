use std::collections::HashMap;

use cersei_types::{ContentBlock, Message};

pub(super) struct RepairOutcome {
    pub(super) repaired: bool,
}

pub(super) fn ensure_tool_results_follow_tool_use(messages: &mut Vec<Message>) -> RepairOutcome {
    let mut repaired = false;
    let original = std::mem::take(messages);
    let mut repaired_messages = Vec::with_capacity(original.len());
    let mut original = original.into_iter().peekable();

    while let Some(message) = original.next() {
        let tool_calls = assistant_tool_calls(&message);
        if tool_calls.is_empty() {
            if matches!(message, Message::ToolResult(_)) {
                repaired = true;
            } else {
                repaired_messages.push(message);
            }
            continue;
        }

        repaired_messages.push(message);

        let mut following_results = Vec::new();
        while matches!(original.peek(), Some(Message::ToolResult(_))) {
            let Some(Message::ToolResult(result)) = original.next() else {
                break;
            };
            following_results.push(result);
        }

        let mut by_id = following_results
            .into_iter()
            .map(|result| (result.tool_call_id.clone(), result))
            .collect::<HashMap<_, _>>();
        for (tool_call_id, tool_name) in tool_calls {
            if let Some(result) = by_id.remove(&tool_call_id) {
                repaired_messages.push(Message::ToolResult(result));
            } else {
                repaired = true;
                repaired_messages.push(Message::tool_result(
                    tool_call_id,
                    tool_name,
                    "Tool result unavailable after context repair.",
                    true,
                ));
            }
        }
        if !by_id.is_empty() {
            repaired = true;
        }
    }

    *messages = repaired_messages;
    RepairOutcome { repaired }
}
fn assistant_tool_calls(message: &Message) -> Vec<(String, String)> {
    message
        .get_tool_call_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall { id, name, .. } => Some((id.clone(), name.clone())),
            ContentBlock::Text { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}
