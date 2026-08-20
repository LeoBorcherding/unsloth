use super::*;

#[tokio::test]
async fn reasoning_summary_deltas_without_indexes_use_active_reasoning_item() {
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp-1", "model": "gpt-5.5" }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": []
            }
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.delta",
            "delta": "Thinking: Inspecting"
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.delta",
            "delta": " CLI modules"
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "Thinking: Inspecting CLI modules"
                    }
                ],
                "encrypted_content": "encrypted"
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
    assert_eq!(blocks.len(), 1);
    assert!(matches!(
        &blocks[0],
        ContentBlock::Thinking {
            thinking,
            signature,
            kind,
            ..
        } if thinking == "Thinking: Inspecting CLI modules"
            && signature.contains("\"encrypted_content\":\"encrypted\"")
            && *kind == ThinkingKind::Summary
    ));
}

#[tokio::test]
async fn reasoning_summary_part_done_streams_separator_without_final_duplicate() {
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp-1", "model": "gpt-5.5" }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": []
            }
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "delta": "Thinking: Looking"
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.done",
            "output_index": 0,
            "text": "Thinking: Looking for memory file"
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_part.done",
            "output_index": 0,
            "part": {
                "type": "summary_text",
                "text": "Thinking: Looking for memory file"
            }
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_part.added",
            "output_index": 0,
            "part": { "type": "summary_text", "text": "" }
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "delta": "I need to avoid writing to a file."
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.done",
            "output_index": 0,
            "text": "I need to avoid writing to a file."
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_part.done",
            "output_index": 0,
            "part": {
                "type": "summary_text",
                "text": "I need to avoid writing to a file."
            }
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "Thinking: Looking for memory file"
                    },
                    {
                        "type": "summary_text",
                        "text": "I need to avoid writing to a file."
                    }
                ],
                "encrypted_content": "encrypted"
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
    assert_eq!(blocks.len(), 1);
    assert!(matches!(
        &blocks[0],
        ContentBlock::Thinking {
            thinking,
            signature,
            kind,
            ..
        } if thinking == "Thinking: Looking for memory file\n\nI need to avoid writing to a file."
            && signature.contains("\"encrypted_content\":\"encrypted\"")
            && *kind == ThinkingKind::Summary
    ));
}
