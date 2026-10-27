use super::*;

#[test]
fn parses_all_documented_provider_error_message_shapes() {
    let cases = [
        (
            serde_json::json!({
                "type": "response.failed",
                "response": { "error": { "message": "nested response error" } }
            }),
            "nested response error",
        ),
        (
            serde_json::json!({
                "type": "error",
                "error": { "message": "top-level error.message" }
            }),
            "top-level error.message",
        ),
        (
            serde_json::json!({ "type": "error", "message": "top-level message" }),
            "top-level message",
        ),
        (
            serde_json::json!({ "type": "response.failed", "response": {} }),
            "OpenAI Responses stream failed",
        ),
    ];

    for (payload, expected) in cases {
        let mut state = OpenAiResponsesStreamState::default();
        let parsed = parse_json_stream_event(&payload, &mut state);
        assert!(parsed.terminal);
        let mut events = parsed.events.into_iter();
        assert!(matches!(
            events.next(),
            Some(StreamEvent::Error { failure })
                if failure.message == expected && !failure.is_retryable()
        ));
        assert!(events.next().is_none());
    }
}

#[tokio::test]
async fn stream_end_without_terminal_event_is_error() {
    let stream = event_stream(vec![serde_json::json!({
        "type": "response.created",
        "response": { "id": "resp_1", "model": "gpt-5.5" }
    })]);
    let (tx, mut rx) = mpsc::channel(8);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::MessageStart { .. })
    ));
    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::Error { failure })
            if failure.message == "OpenAI Responses stream ended before a terminal response event"
                && failure.is_retryable()
    ));
}

#[test]
fn malformed_event_payloads_are_ignored_without_fabricating_output() {
    let mut state = OpenAiResponsesStreamState::default();
    for event in [
        serde_json::json!({"type": "response.output_text.delta", "delta": {"bad": true}}),
        serde_json::json!({"type": "response.output_item.added", "item": null}),
        serde_json::json!({"type": "response.completed", "response": null}),
        serde_json::json!({"type": 42}),
        serde_json::json!({"unknown": true}),
    ] {
        let parsed = parse_json_stream_event(&event, &mut state);
        assert!(!parsed.terminal);
        assert!(parsed.events.is_empty());
    }
}
#[tokio::test]
async fn malformed_terminal_payload_ends_as_missing_terminal_without_completion() {
    let stream = event_stream(vec![
        serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp_1", "model": "gpt-5.5" }
        }),
        serde_json::json!({ "type": "response.completed", "response": null }),
    ]);
    let (tx, mut rx) = mpsc::channel(8);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::MessageStart { .. })
    ));
    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::Error { failure })
            if failure.message == "OpenAI Responses stream ended before a terminal response event"
                && failure.is_retryable()
    ));
    assert!(rx.recv().await.is_none());
}

#[tokio::test]
async fn done_marker_before_terminal_is_missing_terminal_error() {
    let stream = futures::stream::iter([Ok::<_, String>(b"data: [DONE]\n".to_vec())]);
    let (tx, mut rx) = mpsc::channel(4);

    parse_byte_stream(stream, tx, Duration::from_secs(1)).await;

    assert!(matches!(
        rx.recv().await,
        Some(StreamEvent::Error { failure })
            if failure.message == "OpenAI Responses stream ended before a terminal response event"
                && failure.is_retryable()
    ));
    assert!(rx.recv().await.is_none());
}

#[test]
fn late_and_duplicate_item_events_do_not_reopen_stopped_blocks() {
    let mut state = OpenAiResponsesStreamState::default();
    let events = [
        serde_json::json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": { "type": "message", "id": "msg_1", "content": [] }
        }),
        serde_json::json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": { "type": "message", "id": "msg_1", "content": [] }
        }),
        serde_json::json!({
            "type": "response.output_text.delta", "output_index": 0, "delta": "late"
        }),
        serde_json::json!({
            "type": "response.output_item.added", "output_index": 1,
            "item": { "type": "reasoning", "id": "rs_1", "summary": [] }
        }),
        serde_json::json!({
            "type": "response.output_item.done", "output_index": 1,
            "item": { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "original" }
        }),
        serde_json::json!({
            "type": "response.reasoning_summary_text.delta", "output_index": 1,
            "delta": "late reasoning"
        }),
        serde_json::json!({
            "type": "response.output_item.done", "output_index": 1,
            "item": {
                "type": "reasoning", "id": "rs_1", "summary": [],
                "encrypted_content": "replacement"
            }
        }),
    ];
    let mut emitted = Vec::new();
    for event in events {
        let parsed = parse_json_stream_event(&event, &mut state);
        assert!(!parsed.terminal);
        emitted.extend(parsed.events);
    }
    let mut emitted = emitted.into_iter();

    assert!(matches!(
        emitted.next(),
        Some(StreamEvent::ContentBlockStart { index: 0, ref block_type, .. })
            if block_type == "text"
    ));
    assert!(matches!(
        emitted.next(),
        Some(StreamEvent::ContentBlockStop { index: 0 })
    ));
    assert!(matches!(
        emitted.next(),
        Some(StreamEvent::ContentBlockStart { index: 1, ref block_type, .. })
            if block_type == "thinking"
    ));
    assert!(matches!(
        emitted.next(),
        Some(StreamEvent::ThinkingSignatureDelta { index: 1, .. })
    ));
    assert!(matches!(
        emitted.next(),
        Some(StreamEvent::ContentBlockStop { index: 1 })
    ));
    assert!(emitted.next().is_none());
    assert_eq!(state.completed_items.len(), 2);
    assert_eq!(state.completed_items[0]["id"], "msg_1");
    assert_eq!(state.completed_items[1]["id"], "rs_1");
    assert_eq!(state.completed_items[1]["encrypted_content"], "replacement");
}
#[tokio::test]
async fn consumer_closure_completes_and_drops_pending_source_within_bound() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct DropObservedPending {
        dropped: Arc<AtomicBool>,
    }

    impl futures::Stream for DropObservedPending {
        type Item = std::result::Result<Vec<u8>, String>;

        fn poll_next(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            std::task::Poll::Pending
        }
    }

    impl Drop for DropObservedPending {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    let dropped = Arc::new(AtomicBool::new(false));
    let stream = DropObservedPending {
        dropped: Arc::clone(&dropped),
    };
    let (tx, rx) = mpsc::channel(1);
    drop(rx);

    tokio::time::timeout(
        Duration::from_millis(100),
        parse_byte_stream(stream, tx, Duration::from_mins(1)),
    )
    .await
    .expect("parser must observe receiver closure instead of waiting for provider data");
    assert!(
        dropped.load(Ordering::SeqCst),
        "receiver closure must release the pending provider source"
    );
}
