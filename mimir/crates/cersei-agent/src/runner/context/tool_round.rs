use std::collections::HashSet;

use cersei_types::{ContentBlock, Message};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::runner) struct ContextToolRound {
    pub(in crate::runner) assistant_index: usize,
    pub(in crate::runner) result_indices: Vec<usize>,
    pub(in crate::runner) tool_call_ids: Vec<String>,
}

impl ContextToolRound {
    pub(super) fn from_messages(messages: &[Message]) -> Vec<Self> {
        let mut rounds = Vec::new();
        let mut index = 0usize;
        while index < messages.len() {
            let tool_call_ids = assistant_tool_call_ids(&messages[index]);
            if tool_call_ids.is_empty() {
                index = index.saturating_add(1);
                continue;
            }

            let assistant_index = index;
            index = index.saturating_add(1);
            let mut result_indices = Vec::new();
            while matches!(messages.get(index), Some(Message::ToolResult(_))) {
                result_indices.push(index);
                index = index.saturating_add(1);
            }
            rounds.push(Self {
                assistant_index,
                result_indices,
                tool_call_ids,
            });
        }
        rounds
    }
}

pub(super) fn protected_tool_round_result_indices(rounds: &[ContextToolRound]) -> HashSet<usize> {
    rounds
        .iter()
        .rev()
        .take(2)
        .flat_map(|round| round.result_indices.iter().copied())
        .collect()
}

fn assistant_tool_call_ids(message: &Message) -> Vec<String> {
    assistant_tool_calls(message)
        .into_iter()
        .map(|(id, _name)| id)
        .collect()
}

pub(super) fn assistant_tool_calls(message: &Message) -> Vec<(String, String)> {
    message
        .get_tool_call_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall { id, name, .. } => Some((id.clone(), name.clone())),
            ContentBlock::Text { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}
