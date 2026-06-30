use cersei_types::{AssistantMessage, ContentBlock, Message, MessageContent, StopReason, Usage};

#[must_use]
pub fn persisted_usage_from_messages(messages: &[Message]) -> Usage {
    let mut cumulative = Usage::default();
    for message in messages {
        let Message::Assistant(assistant) = message else {
            continue;
        };
        let Some(usage) = &assistant.usage else {
            continue;
        };
        let usage = assistant.model.as_deref().map_or_else(
            || usage.clone(),
            |model| crate::cost::usage_with_model_cost(usage, model),
        );
        cumulative.merge(&usage);
    }
    cumulative
}

pub(crate) fn push_message(messages: &mut Vec<Message>, message: Message) {
    if let Some(Message::Assistant(existing)) = messages.last_mut()
        && let Message::Assistant(incoming) = message
    {
        merge_assistant_content(existing, incoming);
    } else {
        messages.push(message);
    }
}

pub(crate) fn normalize_cancelled_tool_call_artifacts(messages: &mut [Message]) {
    for message in messages {
        let Message::Assistant(assistant) = message else {
            continue;
        };
        if assistant.stop_reason != Some(StopReason::Cancelled) {
            continue;
        }
        let MessageContent::Blocks(blocks) = &mut assistant.content else {
            continue;
        };
        blocks.retain(|block| !matches!(block, ContentBlock::ToolCall { .. }));
        if blocks.is_empty() {
            assistant.content = MessageContent::Text(String::new());
        }
    }
}

fn merge_assistant_content(existing: &mut AssistantMessage, incoming: AssistantMessage) {
    let mut existing_blocks = non_empty_blocks(std::mem::replace(
        &mut existing.content,
        MessageContent::Blocks(Vec::new()),
    ));
    let incoming_blocks = non_empty_blocks(incoming.content);

    if !existing_blocks.is_empty() && visible_text_blocks(&existing_blocks, &incoming_blocks) {
        existing_blocks.push(ContentBlock::Text {
            text: "\n\n".to_string(),
        });
    }
    existing_blocks.extend(incoming_blocks);
    existing.content = MessageContent::Blocks(existing_blocks);

    if incoming.model.is_some() {
        existing.model = incoming.model;
    }
    if incoming.usage.is_some() {
        existing.usage = incoming.usage;
    }
    if incoming.stop_reason.is_some() {
        existing.stop_reason = incoming.stop_reason;
    }
    if !incoming.provider_data.is_null() {
        existing.provider_data = incoming.provider_data;
    }
}

fn non_empty_blocks(content: MessageContent) -> Vec<ContentBlock> {
    match content {
        MessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![ContentBlock::Text { text }]
            }
        }
        MessageContent::Blocks(blocks) => blocks
            .into_iter()
            .filter(|block| !matches!(block, ContentBlock::Text { text } if text.is_empty()))
            .collect(),
    }
}

fn visible_text_blocks(existing: &[ContentBlock], incoming: &[ContentBlock]) -> bool {
    has_visible_text(existing) && has_visible_text(incoming)
}

fn has_visible_text(blocks: &[ContentBlock]) -> bool {
    blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::Text { text } if !text.is_empty()))
}

#[cfg(test)]
mod tests {
    use cersei_types::{Message, MessageContent, MessageMetadata, Role, Usage};

    use super::*;

    #[test]
    fn merges_consecutive_assistant_text_messages() {
        let mut messages = vec![Message::user("start"), Message::assistant("first")];

        push_message(&mut messages, Message::assistant("second"));

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role(), Role::Assistant);
        assert_eq!(messages[1].display_text(), "first\n\nsecond");
    }

    #[test]
    fn drops_empty_consecutive_assistant_message() {
        let mut messages = vec![Message::user("start"), Message::assistant("first")];

        push_message(&mut messages, Message::assistant(""));

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].display_text(), "first");
    }

    #[test]
    fn persisted_usage_sums_assistant_usage_entries_with_costs() {
        let messages = vec![
            Message::user("start"),
            Message::assistant_with_metadata(
                MessageContent::Text("first".to_string()),
                MessageMetadata {
                    model: Some("claude-sonnet-4-6".to_string()),
                    usage: Some(Usage {
                        input_tokens: 10,
                        output_tokens: 5,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ),
            Message::assistant_with_metadata(
                MessageContent::Text("second".to_string()),
                MessageMetadata {
                    usage: Some(Usage {
                        input_tokens: 7,
                        output_tokens: 3,
                        reasoning_tokens: 2,
                        cost_usd: Some(0.5),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ),
        ];

        let usage = persisted_usage_from_messages(&messages);

        assert_eq!(usage.input_tokens, 17);
        assert_eq!(usage.output_tokens, 8);
        assert_eq!(usage.reasoning_tokens, 2);
        assert!((usage.cost_usd.unwrap_or_default() - 0.500_105).abs() < 1e-12);
    }

    #[test]
    fn normalization_drops_tool_calls_from_cancelled_assistants() {
        let mut messages = vec![
            Message::assistant_with_metadata(
                MessageContent::Blocks(vec![
                    ContentBlock::Text {
                        text: "partial".to_string(),
                    },
                    ContentBlock::ToolCall {
                        id: "call-1".to_string(),
                        name: "submit".to_string(),
                        arguments: serde_json::json!({}),
                        provider_data: serde_json::Value::Null,
                    },
                ]),
                MessageMetadata {
                    stop_reason: Some(StopReason::Cancelled),
                    ..Default::default()
                },
            ),
            Message::assistant_with_metadata(
                MessageContent::Blocks(vec![ContentBlock::ToolCall {
                    id: "call-2".to_string(),
                    name: "submit".to_string(),
                    arguments: serde_json::json!({}),
                    provider_data: serde_json::Value::Null,
                }]),
                MessageMetadata {
                    stop_reason: Some(StopReason::ToolUse),
                    ..Default::default()
                },
            ),
        ];

        normalize_cancelled_tool_call_artifacts(&mut messages);

        assert_eq!(messages[0].display_text(), "partial");
        assert!(!messages[0].has_tool_call());
        assert!(messages[1].has_tool_call());
    }
}
