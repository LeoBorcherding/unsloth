use super::*;

use super::super::event::{
    response_cache_read_tokens, response_cache_write_tokens, responses_provider_usage,
};

#[test]
fn responses_provider_usage_uses_documented_cached_tokens() {
    let usage = serde_json::json!({
        "input_tokens": 20,
        "output_tokens": 1,
        "input_tokens_details": {
            "cached_tokens": 5,
            "cache_write_tokens": 3
        }
    });
    let provider_usage = responses_provider_usage(
        &usage,
        response_cache_read_tokens(&usage),
        response_cache_write_tokens(&usage),
    );

    assert_eq!(provider_usage["cache_prompt_tokens"], 20);
    assert_eq!(provider_usage["cache_read_tokens"], 5);
    assert_eq!(provider_usage["cache_write_tokens"], 3);
    assert_eq!(provider_usage["openai"]["input_tokens"], 20);
}

#[tokio::test]
async fn response_done_finishes_like_completed() {
    let events = vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp_1", "model": "gpt-5.5" }
        }),
        serde_json::json!({
            "type": "response.done",
            "response": { "usage": { "input_tokens": 1, "output_tokens": 2 } }
        }),
    ];
    let stream = event_stream(events);
    let (tx, mut rx) = mpsc::channel(8);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::MessageStart { .. })
    ));
    assert!(
        matches!(rx.recv().await, Some(StreamEvent::MessageDelta { usage: Some(usage), .. }) if usage.input_tokens == 1 && usage.output_tokens == 2)
    );
    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::EndTurn),
            ..
        })
    ));
    assert!(matches!(rx.recv().await, Some(StreamEvent::MessageStop)));
}

#[tokio::test]
async fn incomplete_reason_maps_max_tokens_and_fallback() {
    for (reason, expected) in [
        ("max_output_tokens", StopReason::MaxTokens),
        ("content_filter", StopReason::ContentFilter),
        ("unknown_reason", StopReason::EndTurn),
    ] {
        let events = vec![serde_json::json!({
            "type": "response.incomplete",
            "response": {
                "usage": {},
                "incomplete_details": { "reason": reason }
            }
        })];
        let (tx, mut rx) = mpsc::channel(8);
        parse_byte_stream(event_stream(events), tx, Duration::from_secs(1)).await;
        assert!(matches!(
            rx.recv().await,
            Some(StreamEvent::MessageDelta {
                stop_reason: None,
                usage: Some(_)
            })
        ));

        assert!(
            matches!(rx.recv().await, Some(StreamEvent::MessageDelta { stop_reason: Some(actual), usage: None }) if actual == expected)
        );
        assert!(matches!(rx.recv().await, Some(StreamEvent::MessageStop)));
    }
}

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
