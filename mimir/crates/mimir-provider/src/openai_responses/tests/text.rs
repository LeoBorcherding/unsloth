use super::*;

#[tokio::test]
async fn text_item_id_and_phase_survive_stream_accumulation() {
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp_1", "model": "gpt-5.5" }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "phase": "final_answer",
                "content": []
            }
        }),
        serde_json::json!({
            "type": "response.output_text.delta",
            "output_index": 0,
            "delta": "Done."
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_1",
                "phase": "final_answer",
                "content": [{ "type": "output_text", "text": "Done." }]
            }
        }),
        serde_json::json!({
            "type": "response.completed",
            "response": { "usage": {} }
        }),
    ];
    let (tx, rx) = mpsc::channel(16);

    parse_byte_stream(event_stream(events), tx, Duration::from_secs(1)).await;
    let response = collect_response(rx).await;
    let MessageContent::Blocks(blocks) = response.message.content().unwrap() else {
        panic!("response should contain blocks");
    };
    let ContentBlock::Text {
        provider_metadata, ..
    } = &blocks[0]
    else {
        panic!("response should contain text");
    };
    let metadata = provider_metadata
        .openai_responses
        .as_ref()
        .expect("Responses metadata should be retained");
    assert_eq!(metadata.item_id, "msg_1");
    assert_eq!(metadata.phase, Some(OpenAiResponsesPhase::FinalAnswer));
}
