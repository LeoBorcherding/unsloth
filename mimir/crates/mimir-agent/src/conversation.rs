use mimir_types::{ContentBlock, Message, MessageContent, StopReason, Usage};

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
        cumulative.merge(usage);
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
    }
}

#[cfg(test)]
mod tests {
    use mimir_types::{Message, MessageContent, MessageMetadata, Usage};

    use super::*;

    #[test]
    fn persisted_usage_merges_all_assistant_turns() {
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
    }

    #[test]
    fn normalization_preserves_empty_cancelled_assistant_blocks_and_metadata() {
        let metadata = MessageMetadata {
            model: Some("test-model".into()),
            usage: Some(Usage {
                input_tokens: 11,
                output_tokens: 3,
                ..Usage::default()
            }),
            stop_reason: Some(StopReason::Cancelled),
            ..MessageMetadata::default()
        };
        for blocks in [
            Vec::new(),
            vec![ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: "unexecuted-call".into(),
                name: "shell".into(),
                arguments: serde_json::json!({}),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            }],
        ] {
            let mut messages = [Message::assistant_with_metadata(
                MessageContent::Blocks(blocks),
                metadata.clone(),
            )];
            normalize_cancelled_tool_call_artifacts(&mut messages);
            assert_eq!(
                messages[0],
                Message::assistant_with_metadata(
                    MessageContent::Blocks(Vec::new()),
                    metadata.clone(),
                )
            );
        }
    }

    #[test]
    fn normalization_drops_tool_calls_from_cancelled_assistants() {
        let mut messages = vec![
            Message::assistant_with_metadata(
                MessageContent::Blocks(vec![
                    ContentBlock::Text {
                        text: "partial".to_string(),

                        provider_metadata: mimir_types::ProviderMetadata::default(),
                    },
                    ContentBlock::ToolCall {
                        raw_arguments: None,
                        invocation: None,
                        id: "call-1".to_string(),
                        name: "shell".to_string(),
                        arguments: serde_json::json!({}),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: mimir_types::ProviderMetadata::default(),
                    },
                ]),
                MessageMetadata {
                    stop_reason: Some(StopReason::Cancelled),
                    ..Default::default()
                },
            ),
            Message::assistant_with_metadata(
                MessageContent::Blocks(vec![ContentBlock::ToolCall {
                    raw_arguments: None,
                    invocation: None,
                    id: "call-2".to_string(),
                    name: "shell".to_string(),
                    arguments: serde_json::json!({}),
                    provider_data: serde_json::Value::Null,

                    provider_metadata: mimir_types::ProviderMetadata::default(),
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
