use mimir_memory::{JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionLeafTarget};
use mimir_types::{Message, metrics};

#[tokio::test]
async fn repeated_control_reads_and_linear_appends_do_not_rescan_history() {
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let journal = store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &(0..256)
                .map(|i| SessionAppendItem::Message(Message::user(format!("request {i}"))))
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
    let before = metrics::snapshot();
    let initial = store.control_state("saved").await.unwrap();
    let cold_work = metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries;
    let before = metrics::snapshot();
    assert_eq!(store.control_state("saved").await.unwrap(), initial);
    let repeat_work = metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries;
    eprintln!("control initial_entries={cold_work} repeated_entries={repeat_work}");
    assert_eq!(
        repeat_work, 0,
        "an unchanged state read must reuse the reduced state"
    );
    let before = metrics::snapshot();
    store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant("answer"))],
        )
        .await
        .unwrap();
    assert_eq!(store.control_state("saved").await.unwrap(), initial);
    let append_work = metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries;
    eprintln!("control appended_entries=1 reduced_entries={append_work}");
    assert_eq!(append_work, 1);
    store
        .move_active_leaf(
            "saved",
            SessionLeafTarget::entry(&journal.entry_ids[1]),
            None,
        )
        .await
        .unwrap();
    assert_eq!(store.control_state("saved").await.unwrap(), initial);
    let before = metrics::snapshot();
    assert_eq!(store.control_state("saved").await.unwrap(), initial);
    assert_eq!(
        metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries,
        0
    );
}
