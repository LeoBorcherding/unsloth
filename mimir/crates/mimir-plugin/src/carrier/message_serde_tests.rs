//! Host and SDK generators must agree on Message JSON, including nested variants.
use super::mimir::{
    agent::agent_types as wit, json::types as json, presentation::types as display,
};

fn arbitrary_json() -> json::JsonValue {
    json::JsonValue {
        root: 0,
        nodes: vec![
            json::JsonNode::Object(vec![json::JsonField {
                key: "é\"\\".into(),
                value: 1,
            }]),
            json::JsonNode::Array(vec![2, 3, 4, 5, 6, 7]),
            json::JsonNode::Null,
            json::JsonNode::Boolean(true),
            json::JsonNode::Signed(i64::MIN),
            json::JsonNode::Unsigned(u64::MAX),
            json::JsonNode::Float(1.25),
            json::JsonNode::StringValue("🦀\n".into()),
        ],
    }
}

fn image() -> display::ImageSource {
    display::ImageSource {
        source_type: "url".into(),
        media_type: None,
        data: None,
        url: Some("https://example.invalid/image".into()),
        detail: Some(display::ImageDetail::High),
    }
}

fn presentation() -> display::ToolPresentation {
    display::ToolPresentation {
        title: "Read".into(),
        display_kind: display::ToolDisplayKind::FileContentSearch,
        summary: Some("summary".into()),
        locations: vec![display::ToolLocation {
            path: "src/lib.rs".into(),
            line: Some(5),
        }],
        result_state: display::ToolResultState::NoMatches,
        preview: display::ToolPreviewPolicy::Compact,
        subagent: Some(display::SubagentRunPresentation {
            attempt: Some(1),
            agent_id: "agent-id".into(),
            agent: "review".into(),
            model: Some("model".into()),
            description: "Review".into(),
            status: display::SubagentRunStatus::Interrupted,
            continued: true,
            background: false,
            turns: 2,
            timeout_ms: Some(3000),
            remaining_ms: None,
            phase: "done".into(),
            tool_uses: 5,
            tokens: 100,
            context_percent: Some(50),
            compactions: 0,
            elapsed_ms: 60,
        }),
    }
}

fn metadata() -> wit::ProviderMetadata {
    wit::ProviderMetadata {
        openai_responses: Some(wit::OpenaiResponsesMetadata {
            item_id: "item".into(),
            phase: Some(wit::OpenaiResponsesPhase::FinalAnswer),
        }),
    }
}

fn blocks() -> Vec<wit::ContentBlock> {
    vec![
        wit::ContentBlock::Text(wit::TextBlock {
            text: "é🦀\n\"\\".into(),
            provider_metadata: metadata(),
        }),
        wit::ContentBlock::DisplayText("display".into()),
        wit::ContentBlock::ModelContext("context".into()),
        wit::ContentBlock::Image(image()),
        wit::ContentBlock::ToolCall(wit::ToolCallBlock {
            invocation: Some(display::ToolInvocation {
                id: "invocation".into(),
                start: presentation(),
            }),
            id: "call".into(),
            name: "read".into(),
            arguments: arbitrary_json(),
            raw_arguments: Some("{}".into()),
            provider_data: arbitrary_json(),
            provider_metadata: metadata(),
        }),
        wit::ContentBlock::Thinking(wit::ThinkingBlock {
            thinking: "thinking".into(),
            signature: "signature".into(),
            kind: wit::ThinkingKind::Summary,
            duration_ms: 5,
            provider_metadata: metadata(),
        }),
        wit::ContentBlock::RedactedThinking("redacted".into()),
    ]
}

#[test]
fn host_message_json_matches_sdk_serde_exactly() {
    let messages = [
        wit::Message::User(wit::UserMessage {
            content: wit::MessageContent::Blocks(blocks()),
            details: arbitrary_json(),
        }),
        wit::Message::Assistant(wit::AssistantMessage {
            content: wit::MessageContent::Blocks(blocks()),
            model: Some("model".into()),
            usage: Some(wit::Usage {
                input_tokens: 1,
                output_tokens: 2,
                reasoning_tokens: 3,
                cache_read_tokens: 4,
                cache_write_tokens: 5,
                total_tokens: u64::MAX,
                provider_usage: arbitrary_json(),
            }),
            request_token_anchor: Some(wit::RequestTokenAnchor {
                confirmed_prompt_tokens: 1,
                local_prompt_tokens: 2,
                local_messages_tokens: 3,
            }),
            stop_reason: Some(wit::StopReason::ToolUse),
            provider_data: arbitrary_json(),
        }),
        wit::Message::System(wit::SystemMessage {
            content: wit::MessageContent::Text("system".into()),
        }),
        wit::Message::ToolResult(wit::ToolResultMessage {
            invocation_id: Some("invocation".into()),
            presentation: Some(presentation()),
            display_content: vec![
                display::DisplayContent::Text("text".into()),
                display::DisplayContent::Image(image()),
                display::DisplayContent::Audio(display::DisplayAudio {
                    data: "audio".into(),
                    mime_type: "audio/wav".into(),
                }),
                display::DisplayContent::ResourceText(display::DisplayResourceText {
                    uri: "text".into(),
                    mime_type: None,
                    text: "text".into(),
                }),
                display::DisplayContent::ResourceBlob(display::DisplayResourceBlob {
                    uri: "blob".into(),
                    mime_type: Some("image/png".into()),
                    blob: "blob".into(),
                }),
                display::DisplayContent::ResourceLink(display::DisplayResourceLink {
                    uri: "link".into(),
                    name: "name".into(),
                    title: Some("title".into()),
                    description: None,
                    mime_type: None,
                    size: Some(5),
                }),
            ],
            tool_call_id: "call".into(),
            tool_name: "read".into(),
            content: wit::ToolResultContent::Blocks(blocks()),
            is_error: true,
            details: arbitrary_json(),
        }),
    ];
    for message in messages {
        let host = serde_json::to_vec(&message).unwrap();
        let sdk: mimir_plugin_sdk::raw::agent_types::Message =
            serde_json::from_slice(&host).unwrap();
        assert_eq!(host, serde_json::to_vec(&sdk).unwrap());
        // pstack's previous sizing converts the SDK value to JSON Value first.
        assert_eq!(
            host.len(),
            serde_json::to_vec(&serde_json::to_value(&sdk).unwrap())
                .unwrap()
                .len()
        );
    }
}
