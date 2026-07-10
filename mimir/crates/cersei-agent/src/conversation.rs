use cersei_types::{ContentBlock, Message, MessageContent, StopReason, Usage};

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

#[cfg(test)]
mod tests {
    use cersei_types::{Message, MessageContent, MessageMetadata, Usage};

    use super::*;

    #[test]
    fn persisted_usage_sums_provider_reported_costs() {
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
        assert!((usage.cost_usd.unwrap_or_default() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn normalization_drops_tool_calls_from_cancelled_assistants() {
        let mut messages = vec![
            Message::assistant_with_metadata(
                MessageContent::Blocks(vec![
                    ContentBlock::Text {
                        text: "partial".to_string(),

                        provider_metadata: cersei_types::ProviderMetadata::default(),
                    },
                    ContentBlock::ToolCall {
                        id: "call-1".to_string(),
                        name: "submit".to_string(),
                        arguments: serde_json::json!({}),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: cersei_types::ProviderMetadata::default(),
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

                    provider_metadata: cersei_types::ProviderMetadata::default(),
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
