use super::*;

#[tokio::test]
async fn parses_text_thinking_tool_usage_and_stop() {
    let provider_name = ProviderToolNameMapper::to_provider_name("lookup-weather.v2");
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp-1", "model": "gpt-5.4" }
        }),
        serde_json::json!({
            "type": "response.reasoning_text.delta",
            "delta": "Need a tool."
        }),
        serde_json::json!({
            "type": "response.output_text.delta",
            "delta": "Checking."
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "id": "fc-1",
                "call_id": "call-1",
                "name": provider_name,
                "arguments": ""
            }
        }),
        serde_json::json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": "{\"query\":\"weather\"}"
        }),
        serde_json::json!({
            "type": "response.completed",
            "response": {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                    "input_tokens_details": {
                        "cached_tokens": 8
                    },
                    "output_tokens_details": { "reasoning_tokens": 4 }
                }
            }
        }),
    ];
    let stream = event_stream(events);
    let (tx, rx) = mpsc::channel(32);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    let response = collect_response(rx).await;
    let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
        panic!("response should contain content blocks");
    };
    assert!(matches!(
        &blocks[0],
        ContentBlock::Thinking { thinking, kind, .. }
            if thinking == "Need a tool." && *kind == ThinkingKind::Hidden
    ));
    assert!(matches!(
        &blocks[1],
        ContentBlock::Text { text, .. } if text == "Checking."
    ));
    assert!(matches!(
        &blocks[2],
        ContentBlock::ToolCall { id, name, arguments, .. }
            if id == "call-1" && name == "lookup-weather.v2" && arguments["query"] == "weather"
    ));
    assert_eq!(response.usage.input_tokens, 2);
    assert_eq!(response.usage.output_tokens, 20);
    assert_eq!(response.usage.reasoning_tokens, 4);
    assert_eq!(response.usage.provider_usage["cache_prompt_tokens"], 10);
    assert_eq!(response.usage.cache_read_tokens(), 8);
    assert_eq!(response.usage.cache_write_tokens(), 0);
    assert_eq!(response.stop_reason, StopReason::ToolUse);
}

#[expect(
    clippy::too_many_lines,
    reason = "This regression test keeps the Responses stream event order visible."
)]
#[tokio::test]
async fn reasoning_between_tool_calls_preserves_group_break_order() {
    let provider_name = ProviderToolNameMapper::to_provider_name("read_file");
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp-1", "model": "gpt-5.5" }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call-1",
                "name": provider_name,
                "arguments": ""
            }
        }),
        serde_json::json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "item_id": "fc_1",
            "delta": "{\"file_path\":\"a.rs\"}"
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call-1",
                "name": provider_name,
                "arguments": "{\"file_path\":\"a.rs\"}"
            }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": []
            }
        }),
        serde_json::json!({
            "type": "response.reasoning_text.delta",
            "output_index": 1,
            "delta": "raw hidden chain"
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 1,
            "delta": "Need the second file."
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [
                    { "type": "summary_text", "text": "Need the second file." }
                ],
                "encrypted_content": "encrypted"
            }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "id": "fc_2",
                "call_id": "call-2",
                "name": provider_name,
                "arguments": "{\"file_path\":\"b.rs\"}"
            }
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "id": "fc_2",
                "call_id": "call-2",
                "name": provider_name,
                "arguments": "{\"file_path\":\"b.rs\"}"
            }
        }),
        serde_json::json!({
            "type": "response.completed",
            "response": { "usage": { "input_tokens": 1, "output_tokens": 1 } }
        }),
    ];
    let stream = event_stream(events);
    let (tx, rx) = mpsc::channel(64);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    let response = collect_response(rx).await;
    let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
        panic!("response should contain content blocks");
    };
    assert!(matches!(
        &blocks[0],
        ContentBlock::ToolCall {
            id,
            provider_metadata,
            ..
        } if id == "call-1"
            && provider_metadata
                .openai_responses
                .as_ref()
                .is_some_and(|metadata| metadata.item_id == "fc_1")
    ));
    assert!(matches!(
        &blocks[1],
        ContentBlock::Thinking {
            thinking,
            signature,
            kind,
            ..
        }
            if thinking == "Need the second file."
                && signature.contains("\"encrypted_content\":\"encrypted\"")
                && *kind == ThinkingKind::Summary
    ));
    assert!(matches!(
        &blocks[2],
        ContentBlock::ToolCall {
            id,
            provider_metadata,
            ..
        } if id == "call-2"
            && provider_metadata
                .openai_responses
                .as_ref()
                .is_some_and(|metadata| metadata.item_id == "fc_2")
    ));
}

#[tokio::test]
async fn tool_call_waits_for_final_item_name() {
    let provider_name = ProviderToolNameMapper::to_provider_name("read_file");
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp-1", "model": "gpt-5.5" }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call-1",
                "arguments": ""
            }
        }),
        serde_json::json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "item_id": "fc_1",
            "delta": "{\"file_path\":\"a.rs\"}"
        }),
        serde_json::json!({
            "type": "response.function_call_arguments.done",
            "output_index": 0,
            "item_id": "fc_1",
            "arguments": "{\"file_path\":\"a.rs\"}"
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call-1",
                "name": provider_name,
                "arguments": "{\"file_path\":\"a.rs\"}"
            }
        }),
        serde_json::json!({
            "type": "response.completed",
            "response": { "usage": { "input_tokens": 1, "output_tokens": 1 } }
        }),
    ];
    let stream = event_stream(events);
    let (tx, rx) = mpsc::channel(64);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    let response = collect_response(rx).await;
    let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
        panic!("response should contain content blocks");
    };
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert!(matches!(
        &blocks[0],
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            provider_metadata,
            ..
        } if id == "call-1"
            && name == "read_file"
            && arguments["file_path"] == "a.rs"
            && provider_metadata
                .openai_responses
                .as_ref()
                .is_some_and(|metadata| metadata.item_id == "fc_1")
    ));
}

#[tokio::test]
async fn interleaved_slot_aliases_preserve_creation_order() {
    let provider_name = ProviderToolNameMapper::to_provider_name("read_file");
    let events = vec![
        serde_json::json!({
            "type": "response.output_item.added", "output_index": 2,
            "item": { "type": "message", "id": "msg_a", "content": [] }
        }),
        serde_json::json!({
            "type": "response.output_text.delta", "item_id": "msg_a", "delta": "A"
        }),
        serde_json::json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": { "type": "function_call", "id": "fc_a", "call_id": "call_a", "name": provider_name, "arguments": "{}" }
        }),
        serde_json::json!({
            "type": "response.output_item.added", "output_index": 1,
            "item": { "type": "message", "id": "msg_b", "content": [] }
        }),
        serde_json::json!({
            "type": "response.output_text.delta", "item_id": "msg_b", "delta": "B"
        }),
        serde_json::json!({
            "type": "response.completed", "response": { "usage": {} }
        }),
    ];
    let (tx, mut rx) = mpsc::channel(32);
    parse_byte_stream(event_stream(events), tx, Duration::from_secs(1)).await;

    let mut starts = Vec::new();
    let mut text = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            StreamEvent::ContentBlockStart {
                index, block_type, ..
            } => starts.push((index, block_type)),
            StreamEvent::TextDelta { index, text: delta } => text.push((index, delta)),
            StreamEvent::MessageStop => break,
            _ => {}
        }
    }
    assert_eq!(
        starts,
        vec![
            (0, "text".into()),
            (1, "tool_use".into()),
            (2, "text".into())
        ]
    );
    assert_eq!(text, vec![(0, "A".into()), (2, "B".into())]);
}
