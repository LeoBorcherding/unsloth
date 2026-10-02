use super::super::*;
use super::support::*;
use serde_json::json;

fn session_fixture(id: &str, timestamp: &str, content: &str) -> String {
    jsonl_lines([
        json!({
            "type": "session", "version": TREE_SESSION_VERSION,
            "id": id, "timestamp": timestamp, "cwd": "/workspace/app"
        }),
        json!({
            "type": "message", "id": "m1", "parentId": null,
            "timestamp": timestamp, "payload": Message::user(content)
        }),
    ])
}

// These listing-policy tests moved from the frontend when listing became a
// single cancellable summary scan instead of a summary plus full-transcript read.
#[tokio::test]
async fn loads_sessions_from_runtime_metadata() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(
        temp.path().join("session-a.jsonl"),
        jsonl_lines([
            json!({
                "type": "session", "version": TREE_SESSION_VERSION,
                "id": "session-a", "timestamp": "2026-06-08T10:00:00Z",
                "cwd": "/workspace/app"
            }),
            json!({
                "type": "message", "id": "m1", "parentId": null,
                "timestamp": "2026-06-08T10:02:00Z",
                "payload": Message::user_blocks(vec![
                    ContentBlock::DisplayText { text: "  build   a sessions list  ".into() },
                    ContentBlock::ModelContext { text: "private model context".into() },
                ])
            }),
        ]),
    )
    .unwrap();
    let listing = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .sessions(CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(listing.sessions.len(), 1);
    assert_eq!(listing.sessions[0].id, "session-a");
    assert_eq!(listing.sessions[0].title, "build a sessions list");
    assert_eq!(listing.sessions[0].message_count, 1);
}

#[tokio::test]
async fn listing_context_uses_the_last_confirmed_request_on_the_active_branch() {
    let temp = tempfile::tempdir().unwrap();
    let anchored = |tokens| {
        let mut message = Message::assistant("answer");
        let Message::Assistant(assistant) = &mut message else {
            unreachable!()
        };
        assistant.request_token_anchor = Some(Box::new(mimir_types::RequestTokenAnchor {
            provider_id: Some("test".into()),
            model_id: Some("test-model".into()),
            local_accounting: None,
            confirmed_prompt_tokens: tokens,
            local_prompt_tokens: 0,
            local_messages_tokens: 0,
        }));
        message
    };
    std::fs::write(temp.path().join("session-a.jsonl"), jsonl_lines([
        json!({"type":"session", "version":TREE_SESSION_VERSION, "id":"session-a", "timestamp":"2026-06-08T10:00:00Z", "cwd":"/workspace/app"}),
        json!({"type":"message", "id":"root", "parentId":null, "timestamp":"2026-06-08T10:00:01Z", "payload":Message::user("Context details")}),
        json!({"type":"message", "id":"selected", "parentId":"root", "timestamp":"2026-06-08T10:00:02Z", "payload":anchored(42_000)}),
        json!({"type":"message", "id":"no-usage", "parentId":"selected", "timestamp":"2026-06-08T10:00:03Z", "payload":Message::assistant("No usage reported")}),
        json!({"type":"active_leaf", "id":"active", "parentId":null, "timestamp":"2026-06-08T10:00:04Z", "payload":"no-usage"}),
        json!({"type":"message", "id":"other", "parentId":"root", "timestamp":"2026-06-08T10:00:05Z", "payload":anchored(99_000)}),
    ])).unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let listing = store.sessions(CancellationToken::new()).await.unwrap();
    let value = serde_json::to_value(&listing.sessions[0]).unwrap();
    assert_eq!(value["last_request_tokens"], json!(42_000));
}

#[tokio::test]
async fn hides_creation_only_sessions_without_hiding_rewound_conversations() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .append_entries(
            "creation-only",
            SessionAppendParent::Active,
            &[SessionAppendItem::SelectedMode(
                mimir_types::SelectedMode::new(
                    mimir_types::TurnMode::Build(mimir_types::BuildSubmode::Code),
                    mimir_types::ModeSelectionOrigin::Requested,
                ),
            )],
        )
        .await
        .unwrap();
    memory
        .append_entries(
            "rewound-conversation",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("real request"))],
        )
        .await
        .unwrap();
    memory
        .move_active_leaf("rewound-conversation", SessionLeafTarget::Root, None)
        .await
        .unwrap();
    let sessions = memory
        .sessions(CancellationToken::new())
        .await
        .unwrap()
        .sessions;
    assert_eq!(
        sessions
            .iter()
            .map(|session| session.id.as_str())
            .collect::<Vec<_>>(),
        ["rewound-conversation"]
    );
    assert!(
        !memory
            .session_entries("creation-only")
            .await
            .unwrap()
            .is_empty(),
        "filtering must not delete creation metadata"
    );
}

#[tokio::test]
async fn sorts_sessions_by_last_message_timestamp() {
    let temp = tempfile::tempdir().unwrap();
    for (id, timestamp) in [
        ("older", "2026-06-08T10:00:00Z"),
        ("newer", "2026-06-08T11:00:00Z"),
    ] {
        std::fs::write(
            temp.path().join(format!("{id}.jsonl")),
            session_fixture(id, timestamp, id),
        )
        .unwrap();
    }
    let listing = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .sessions(CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(listing.sessions[0].id, "newer");
    assert_eq!(listing.sessions[1].id, "older");
}

#[tokio::test]
async fn cancellation_settles_listing_while_another_process_holds_the_writer_lock() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    std::fs::write(
        temp.path().join("session-a.jsonl"),
        session_fixture("session-a", "2026-06-08T10:00:00Z", "unchanged"),
    )
    .unwrap();
    let original = std::fs::read(temp.path().join("session-a.jsonl")).unwrap();
    let writer = memory.lock_session_write("session-a").await.unwrap();
    let cancellation = CancellationToken::new();
    let query_memory = memory.clone();
    let query_cancellation = cancellation.clone();
    let query = tokio::spawn(async move { query_memory.sessions(query_cancellation).await });
    // Reach actual shared-lock contention, not an earlier filesystem await.
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        memory.query_lock_contended.notified(),
    )
    .await
    .unwrap();
    assert!(!query.is_finished());
    cancellation.cancel();
    assert!(matches!(
        tokio::time::timeout(std::time::Duration::from_secs(1), query)
            .await
            .unwrap()
            .unwrap(),
        Err(MimirError::Cancelled)
    ));
    drop(writer);
    assert_eq!(
        std::fs::read(temp.path().join("session-a.jsonl")).unwrap(),
        original
    );
    assert_eq!(
        memory
            .sessions(CancellationToken::new())
            .await
            .unwrap()
            .sessions
            .len(),
        1
    );
}

#[tokio::test]
async fn cancelled_summary_scan_stops_before_parsing_and_leaves_bytes_intact() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    // A cancelled scan must not report a parse diagnostic instead of cancellation.
    let original = b"{not valid json\n";
    std::fs::write(&path, original).unwrap();
    let file = tokio::fs::File::open(&path).await.unwrap();
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    assert!(matches!(
        read_session_summary_file(file, Some(cancellation)).await,
        Err(MimirError::Cancelled)
    ));
    assert_eq!(std::fs::read(path).unwrap(), original);
}
