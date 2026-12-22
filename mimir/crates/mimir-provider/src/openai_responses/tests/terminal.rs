use super::*;

#[tokio::test]
async fn usage_is_emitted_before_terminal_events() {
    let events = vec![serde_json::json!({
        "type": "response.completed",
        "response": { "usage": { "input_tokens": 3, "output_tokens": 4 } }
    })];
    let (tx, mut rx) = mpsc::channel(8);
    parse_byte_stream(event_stream(events), tx, Duration::from_secs(1)).await;

    assert!(
        matches!(rx.recv().await, Some(StreamEvent::MessageDelta { usage: Some(usage), stop_reason: None }) if usage.total_tokens == 7)
    );
    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::MessageDelta {
            usage: None,
            stop_reason: Some(StopReason::EndTurn)
        })
    ));
    assert!(matches!(rx.recv().await, Some(StreamEvent::MessageStop)));
}
