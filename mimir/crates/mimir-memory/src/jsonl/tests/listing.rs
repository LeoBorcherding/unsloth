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
            &[SessionAppendItem::Mode(mimir_types::SessionMode::Build)],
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
async fn listing_repairs_independent_journals_while_one_writer_is_held() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    for index in 0..24 {
        let id = format!("saved-{index:02}");
        std::fs::write(
            memory.session_path(&id),
            session_fixture(&id, "2026-06-08T10:00:00Z", &id),
        )
        .unwrap();
    }
    let first = memory
        .root(false)
        .unwrap()
        .unwrap()
        .entry_names("")
        .unwrap()
        .into_iter()
        .find(|name| {
            Path::new(name)
                .extension()
                .is_some_and(|ext| ext == "jsonl")
        })
        .unwrap();
    let first_id = Path::new(&first).file_stem().unwrap().to_str().unwrap();
    let writer = memory.lock_session_write(first_id).await.unwrap();
    let cancellation = CancellationToken::new();
    let reader = memory.clone();
    let token = cancellation.clone();
    let query = tokio::spawn(async move { reader.sessions(token).await });
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        memory.query_lock_contended.notified(),
    )
    .await
    .unwrap();
    let repair_count = || {
        std::fs::read_dir(temp.path())
            .unwrap()
            .filter(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".summary.json")
            })
            .count()
    };
    let repaired = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            let count = repair_count();
            if count == 23 {
                break count;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| repair_count());
    cancellation.cancel();
    let settled = tokio::time::timeout(std::time::Duration::from_secs(5), query)
        .await
        .unwrap()
        .unwrap();
    drop(writer);
    assert!(matches!(settled, Err(MimirError::Cancelled)));
    assert_eq!(
        repaired, 23,
        "a held writer must not stall admission of unrelated index repairs"
    );
    let listing = memory.sessions(CancellationToken::new()).await.unwrap();
    assert_eq!(listing.sessions.len(), 24);
    assert!(listing.diagnostics.is_empty());
}

#[tokio::test]
async fn listing_bounds_admitted_repairs_and_settles_them_on_cancellation() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let mut writers = Vec::new();
    for index in 0..SESSION_LIST_CONCURRENCY * 3 {
        let id = format!("saved-{index:02}");
        std::fs::write(
            memory.session_path(&id),
            session_fixture(&id, "2026-06-08T10:00:00Z", &id),
        )
        .unwrap();
        writers.push(memory.lock_session_write(&id).await.unwrap());
    }
    let cancellation = CancellationToken::new();
    let reader = memory.clone();
    let token = cancellation.clone();
    let query = tokio::spawn(async move { reader.sessions(token).await });
    let admitted = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if memory.session_locks.lock().len() >= SESSION_LIST_CONCURRENCY {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
    cancellation.cancel();
    let settled = tokio::time::timeout(std::time::Duration::from_secs(5), query)
        .await
        .unwrap()
        .unwrap();
    assert!(admitted.is_ok(), "the bounded repair window must fill");
    assert!(matches!(settled, Err(MimirError::Cancelled)));
    {
        let locks = memory.session_locks.lock();
        assert_eq!(locks.len(), SESSION_LIST_CONCURRENCY);
        assert!(locks.values().all(|lock| lock.try_lock().is_ok()));
    }
    assert!(std::fs::read_dir(temp.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".summary.json")
    }));
    drop(writers);
    let listing = memory.sessions(CancellationToken::new()).await.unwrap();
    assert_eq!(listing.sessions.len(), SESSION_LIST_CONCURRENCY * 3);
    assert!(listing.diagnostics.is_empty());
}

#[tokio::test]
async fn concurrent_listing_preserves_identity_cwd_and_malformed_diagnostics() {
    let temp = tempfile::tempdir().unwrap();
    for index in 0..32 {
        let id = format!("saved-{index:02}");
        let timestamp = format!("2026-06-08T10:00:{index:02}Z");
        let source = match index % 4 {
            0 => session_fixture(&id, &timestamp, &id),
            1 => session_fixture("different-id", &timestamp, "wrong identity"),
            2 => session_fixture(&id, &timestamp, "wrong cwd")
                .replace("/workspace/app", "/workspace/other"),
            _ => "{bad json\n".to_string(),
        };
        std::fs::write(temp.path().join(format!("{id}.jsonl")), source).unwrap();
    }
    let store = || JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let cold = store().sessions(CancellationToken::new()).await.unwrap();
    assert_eq!(
        cold.sessions
            .iter()
            .map(|session| session.id.as_str())
            .collect::<Vec<_>>(),
        [
            "saved-28", "saved-24", "saved-20", "saved-16", "saved-12", "saved-08", "saved-04",
            "saved-00"
        ]
    );
    assert_eq!(cold.diagnostics.len(), 24);
    for index in 0..32 {
        if index % 4 == 0 {
            continue;
        }
        let path = temp.path().join(format!("saved-{index:02}.jsonl"));
        let diagnostic = cold
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.path == path)
            .unwrap();
        let expected = match index % 4 {
            1 => "does not match session id",
            2 => "does not match",
            _ => "line 1",
        };
        assert!(diagnostic.message.contains(expected), "{diagnostic:?}");
    }
    assert_eq!(
        store().sessions(CancellationToken::new()).await.unwrap(),
        cold
    );
    for index in (0..32).step_by(4) {
        std::fs::write(
            temp.path().join(format!("saved-{index:02}.summary.json")),
            "not JSON",
        )
        .unwrap();
    }
    assert_eq!(
        store().sessions(CancellationToken::new()).await.unwrap(),
        cold
    );
}

#[tokio::test]
async fn listing_restores_enumeration_order_for_timestamp_ties_and_diagnostics() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let mut valid_ids = HashSet::new();
    for index in 0..32 {
        let id = format!("saved-{index:02}");
        let source = if index % 2 == 0 {
            valid_ids.insert(id.clone());
            session_fixture(&id, "2026-06-08T10:00:00Z", &id)
        } else {
            "{bad json\n".to_string()
        };
        std::fs::write(memory.session_path(&id), source).unwrap();
    }
    for _ in 0..3 {
        let ids = memory
            .root(false)
            .unwrap()
            .unwrap()
            .entry_names("")
            .unwrap()
            .into_iter()
            .filter(|name| {
                Path::new(name)
                    .extension()
                    .is_some_and(|ext| ext == "jsonl")
            })
            .map(|name| {
                Path::new(&name)
                    .file_stem()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string()
            })
            .collect::<Vec<_>>();
        let expected_sessions = ids
            .iter()
            .filter(|id| valid_ids.contains(*id))
            .collect::<Vec<_>>();
        let expected_diagnostics = ids
            .iter()
            .filter(|id| !valid_ids.contains(*id))
            .map(|id| memory.session_path(id))
            .collect::<Vec<_>>();
        let listing = memory.sessions(CancellationToken::new()).await.unwrap();
        assert_eq!(
            listing
                .sessions
                .iter()
                .map(|session| &session.id)
                .collect::<Vec<_>>(),
            expected_sessions
        );
        assert_eq!(
            listing
                .diagnostics
                .iter()
                .map(|diagnostic| diagnostic.path.clone())
                .collect::<Vec<_>>(),
            expected_diagnostics
        );
    }
}

#[test]
fn cancelled_summary_scan_stops_before_parsing_and_leaves_bytes_intact() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    // A cancelled scan must not report a parse diagnostic instead of cancellation.
    let original = b"{not valid json\n";
    std::fs::write(&path, original).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    assert!(matches!(
        scan_session_summary_file(file, Some(&cancellation)),
        Err(MimirError::Cancelled)
    ));
    assert_eq!(std::fs::read(path).unwrap(), original);
}
