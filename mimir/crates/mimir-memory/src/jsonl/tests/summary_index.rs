use super::super::*;
use super::support::*;
use serde_json::json;

fn fixture(id: &str, title: &str) -> String {
    jsonl_lines([
        json!({"type":"session", "version":TREE_SESSION_VERSION, "id":id,
            "timestamp":"2026-06-08T10:00:00Z", "cwd":"/workspace/app"}),
        json!({"type":"message", "id":"m1", "parentId":null,
            "timestamp":"2026-06-08T10:00:01Z", "payload":Message::user(title)}),
    ])
}

#[tokio::test]
async fn fresh_stores_reuse_indexes_and_repair_corruption_without_changing_history() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("saved.jsonl");
    let source = fixture("saved", "stored request");
    std::fs::write(&path, &source).unwrap();
    let store = || JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let first = store().sessions(CancellationToken::new()).await.unwrap();
    let index = temp.path().join("saved.summary.json");
    let cached = std::fs::read(&index).unwrap();
    let second = store().sessions(CancellationToken::new()).await.unwrap();
    assert_eq!(first, second);
    assert_eq!(std::fs::read(&index).unwrap(), cached);
    assert_eq!(second.sessions[0].title, "stored request");
    assert_eq!(second.sessions[0].message_count, 1);
    for corrupt in [
        b"not JSON".to_vec(),
        {
            let mut record: serde_json::Value = serde_json::from_slice(&cached).unwrap();
            record["version"] = json!(0);
            serde_json::to_vec(&record).unwrap()
        },
        {
            let mut record: serde_json::Value = serde_json::from_slice(&cached).unwrap();
            record["facts"]["Ok"]["info"]["id"] = json!("another-id");
            serde_json::to_vec(&record).unwrap()
        },
    ] {
        std::fs::write(&index, corrupt).unwrap();
        assert_eq!(
            store().sessions(CancellationToken::new()).await.unwrap(),
            first
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn same_size_rewrites_with_restored_mtime_and_replacements_invalidate_indexes() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("saved.jsonl");
    std::fs::write(&path, fixture("saved", "old request")).unwrap();
    let store = || JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(
        store().session_info("saved").await.unwrap().unwrap().title,
        "old request"
    );
    let metadata = std::fs::metadata(&path).unwrap();
    let modified = metadata.modified().unwrap();
    std::fs::write(&path, fixture("saved", "new request")).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().len(), metadata.len());
    assert_eq!(
        store().session_info("saved").await.unwrap().unwrap().title,
        "new request"
    );
    let replacement = temp.path().join("replacement");
    std::fs::write(&replacement, fixture("saved", "third title")).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&replacement)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(modified))
        .unwrap();
    std::fs::rename(replacement, &path).unwrap();
    assert_eq!(
        store().session_info("saved").await.unwrap().unwrap().title,
        "third title"
    );
}

#[tokio::test]
async fn committed_mutations_publish_indexes_for_cold_and_cached_stores() {
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let first = store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("first request"))],
        )
        .await
        .unwrap();
    let index = temp.path().join("saved.summary.json");
    assert!(index.exists());
    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    cold.append_entries(
        "saved",
        SessionAppendParent::Active,
        &[SessionAppendItem::Message(Message::assistant("answer"))],
    )
    .await
    .unwrap();
    let read = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let info = read.session_info("saved").await.unwrap().unwrap();
    assert_eq!(info.title, "first request");
    assert_eq!(info.message_count, 2);
    store
        .move_active_leaf("saved", SessionLeafTarget::Root, None)
        .await
        .unwrap();
    let info = read.session_info("saved").await.unwrap().unwrap();
    assert_eq!(info.title, "Untitled session");
    assert_eq!(info.message_count, 0);
    assert_eq!(
        read.sessions(CancellationToken::new())
            .await
            .unwrap()
            .sessions
            .len(),
        1
    );
    store
        .fork(
            "saved",
            &first.entry_ids[0],
            "forked",
            SessionLeafTarget::entry(&first.entry_ids[0]),
        )
        .await
        .unwrap();
    assert!(temp.path().join("forked.summary.json").exists());
    assert_eq!(
        read.session_info("forked").await.unwrap().unwrap().title,
        "first request"
    );
    store.delete_session("saved").await.unwrap();
    assert!(!index.exists());
    assert!(read.session_info("saved").await.unwrap().is_none());
}

#[tokio::test]
async fn cache_publication_failure_does_not_fail_committed_appends() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::create_dir(temp.path().join("saved.summary.json")).unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user(
                "durable despite cache failure",
            ))],
        )
        .await
        .unwrap();
    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let listing = cold.sessions(CancellationToken::new()).await.unwrap();
    assert!(listing.diagnostics.is_empty());
    assert_eq!(listing.sessions[0].title, "durable despite cache failure");
    assert_eq!(
        cold.load("saved").await.unwrap()[0].get_text(),
        Some("durable despite cache failure")
    );
    std::fs::remove_dir(temp.path().join("saved.summary.json")).unwrap();
    assert_eq!(
        cold.sessions(CancellationToken::new()).await.unwrap(),
        listing
    );
    assert!(temp.path().join("saved.summary.json").is_file());
    assert!(std::fs::read_dir(temp.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[tokio::test]
async fn cancelled_listing_waits_for_no_writer_and_leaves_history_unchanged() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("saved.jsonl");
    let source = fixture("saved", "pending writer");
    std::fs::write(&path, &source).unwrap();
    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let guard = writer.lock_session_write("saved").await.unwrap();
    let reader = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let cancellation = CancellationToken::new();
    let query = reader.sessions(cancellation.clone());
    tokio::pin!(query);
    tokio::select! {
        result = &mut query => panic!("listing ignored the writer lock: {result:?}"),
        () = tokio::time::sleep(std::time::Duration::from_millis(20)) => {}
    }
    cancellation.cancel();
    assert!(matches!(query.await, Err(MimirError::Cancelled)));
    assert!(!temp.path().join("saved.summary.json").exists());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
    drop(guard);
    assert_eq!(
        reader.session_info("saved").await.unwrap().unwrap().title,
        "pending writer"
    );
}
#[tokio::test]
async fn malformed_session_diagnostics_are_stable_across_cached_reads_and_repairs() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("saved.jsonl");
    std::fs::write(&path, "{bad json\n").unwrap();
    let store = || JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let first = store().sessions(CancellationToken::new()).await.unwrap();
    assert!(first.sessions.is_empty());
    assert_eq!(first.diagnostics.len(), 1);
    assert_eq!(
        store().sessions(CancellationToken::new()).await.unwrap(),
        first
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{bad json\n");
    std::fs::write(&path, fixture("saved", "repaired externally")).unwrap();
    let repaired = store().sessions(CancellationToken::new()).await.unwrap();
    assert!(repaired.diagnostics.is_empty());
    assert_eq!(repaired.sessions[0].title, "repaired externally");
}

#[cfg(unix)]
#[tokio::test]
async fn linked_cache_leaves_never_modify_their_external_targets() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let external = outside.path().join("external");
    std::fs::write(&external, "unrelated bytes").unwrap();
    std::fs::write(
        temp.path().join("saved.jsonl"),
        fixture("saved", "safe history"),
    )
    .unwrap();
    let cache = temp.path().join("saved.summary.json");
    for hard_link in [false, true] {
        if hard_link {
            std::fs::hard_link(&external, &cache).unwrap();
        } else {
            symlink(&external, &cache).unwrap();
        }
        let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        assert_eq!(
            store.session_info("saved").await.unwrap().unwrap().title,
            "safe history"
        );
        assert_eq!(
            std::fs::read_to_string(&external).unwrap(),
            "unrelated bytes"
        );
        std::fs::remove_file(&cache).unwrap();
    }
}
