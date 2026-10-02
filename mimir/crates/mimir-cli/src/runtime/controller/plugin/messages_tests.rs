use super::*;
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHost};
use mimir_memory::{
    SessionAppendItem, SessionAppendParent, SessionCompaction, SessionCompactionTrigger,
    SessionLeafTarget,
};
use mimir_plugin::session_control::PluginSession;
use mimir_types::Message;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

#[path = "messages_guest_tests.rs"]
mod guest;

struct Fixture {
    temp: tempfile::TempDir,
    runtime: RuntimeHost,
    controller: Arc<SessionController>,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "visible-messages");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
            SessionFrontend::Headless,
        );
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            SessionHost::for_test(config),
            Arc::new(Mutex::new(CancellationToken::new())),
        ));
        Self {
            temp,
            runtime,
            controller,
        }
    }

    async fn append(&self, items: &[SessionAppendItem]) -> Vec<String> {
        self.controller
            .memory
            .append_entries(
                &self.controller.session_id,
                SessionAppendParent::Active,
                items,
            )
            .await
            .unwrap()
            .entry_ids
    }

    async fn page(
        &self,
        start: Option<u64>,
        max_messages: u32,
        max_bytes: u32,
    ) -> Result<api::MessagePage, SessionError> {
        super::super::SessionAccess::Ambient(Arc::downgrade(&self.controller))
            .read_messages(api::MessageSelection {
                start,
                max_messages,
                max_bytes,
            })
            .await
    }

    async fn close(self) {
        self.controller.retire();
        self.controller.shutdown().await.unwrap();
        self.runtime.shutdown().await.unwrap();
    }
}

fn assert_page(page: &api::MessagePage, start: u64, total: u64, expected: &[Message]) {
    let expected: Vec<_> = expected
        .iter()
        .map(crate::agent::guest_interception_codec::message_to_wit)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        serde_json::to_value(&page.messages).unwrap(),
        serde_json::to_value(&expected).unwrap()
    );
    assert_eq!(page.start, start);
    assert_eq!(page.end, start + u64::try_from(expected.len()).unwrap());
    assert_eq!(page.total_messages, total);
    assert_eq!(
        page.bytes,
        expected
            .iter()
            .map(|m| u64::try_from(serde_json::to_vec(m).unwrap().len()).unwrap())
            .sum::<u64>()
    );
}

#[tokio::test]
async fn visible_history_page_does_not_import_entire_conversation() {
    let fixture = Fixture::new();
    let messages: Vec<_> = (0..512)
        .map(|i| Message::user(format!("message {i}: {}", "x".repeat(4096))))
        .collect();
    fixture
        .append(
            &messages
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
    let page = fixture.page(None, 4, 20_000).await.unwrap();
    assert_page(&page, 508, 512, &messages[508..]);
    assert!(page.bytes <= 20_000);
    fixture.close().await;
}

#[tokio::test]
async fn visible_pages_cover_empty_start_tail_and_count_bounds() {
    let fixture = Fixture::new();
    assert_page(&fixture.page(None, 1, 4096).await.unwrap(), 0, 0, &[]);
    let messages: Vec<_> = (0..7)
        .map(|i| Message::user(format!("message {i}")))
        .collect();
    fixture
        .append(
            &messages
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
    for (start, count, expected_start, expected_end) in [
        (None, 3, 4, 7),
        (None, 4096, 0, 7),
        (Some(0), 3, 0, 3),
        (Some(3), 3, 3, 6),
        (Some(6), 3, 6, 7),
        (Some(7), 3, 7, 7),
    ] {
        let page = fixture.page(start, count, 4 * 1024 * 1024).await.unwrap();
        assert_page(
            &page,
            u64::try_from(expected_start).unwrap(),
            7,
            &messages[expected_start..expected_end],
        );
    }
    for (start, count, bytes) in [
        (Some(8), 1, 4096),
        (Some(u64::MAX), 1, 4096),
        (None, 0, 4096),
        (None, 4097, 4096),
        (None, 1, 0),
        (None, 1, 4 * 1024 * 1024 + 1),
    ] {
        assert!(matches!(
            fixture.page(start, count, bytes).await,
            Err(SessionError::Invalid(_))
        ));
    }
    fixture.close().await;
}

#[tokio::test]
async fn visible_page_bytes_are_wit_json_utf8_and_stop_before_next_message() {
    let fixture = Fixture::new();
    let messages = [
        Message::user("é🦀\n\"\\"),
        Message::assistant("second"),
        Message::user("last"),
    ];
    fixture
        .append(
            &messages
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
    let sizes: Vec<_> = messages
        .iter()
        .map(|message| {
            u32::try_from(
                serde_json::to_vec(
                    &crate::agent::guest_interception_codec::message_to_wit(message).unwrap(),
                )
                .unwrap()
                .len(),
            )
            .unwrap()
        })
        .collect();
    assert_ne!(
        sizes[0] as usize,
        serde_json::to_vec(&messages[0]).unwrap().len(),
        "native JSON is not WIT JSON"
    );
    let page = fixture.page(Some(0), 3, sizes[0]).await.unwrap();
    assert_page(&page, 0, 3, &messages[..1]);
    let page = fixture.page(Some(0), 3, sizes[0] + sizes[1]).await.unwrap();
    assert_page(&page, 0, 3, &messages[..2]);
    assert!(matches!(
        fixture.page(Some(0), 3, sizes[0] - 1).await,
        Err(SessionError::Invalid(_))
    ));
    // Tail start is count-based, not a backwards byte-fill or an older fallback.
    let tail = fixture.page(None, 2, sizes[1]).await.unwrap();
    assert_page(&tail, 1, 3, &messages[1..2]);
    let next = fixture.page(Some(tail.end), 2, 4096).await.unwrap();
    assert_page(&next, 2, 3, &messages[2..]);
    fixture.close().await;
}

#[tokio::test]
async fn oversized_message_is_an_error_only_when_first_and_never_truncated() {
    let fixture = Fixture::new();
    let messages = [
        Message::user("small"),
        Message::user("x".repeat(4 * 1024 * 1024 + 1)),
        Message::user("after"),
    ];
    fixture
        .append(
            &messages
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
    assert_page(
        &fixture.page(Some(0), 3, 4096).await.unwrap(),
        0,
        3,
        &messages[..1],
    );
    assert!(matches!(
        fixture.page(Some(1), 1, 4 * 1024 * 1024).await,
        Err(SessionError::Invalid(_))
    ));
    assert!(matches!(
        fixture.page(None, 2, 4096).await,
        Err(SessionError::Invalid(_))
    ));
    assert_page(
        &fixture.page(Some(2), 1, 4096).await.unwrap(),
        2,
        3,
        &messages[2..],
    );
    fixture.close().await;
}

#[tokio::test]
async fn visible_pages_keep_pre_compaction_active_branch_order_and_revision() {
    let fixture = Fixture::new();
    let root_message = Message::user("pre-compaction original");
    let root = fixture
        .append(&[SessionAppendItem::Message(root_message.clone())])
        .await
        .remove(0);
    let source_revision = fixture
        .controller
        .memory
        .session_revision(&fixture.controller.session_id)
        .await
        .unwrap();
    fixture
        .append(&[SessionAppendItem::Compaction(SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision,
            source_boundary: root.clone(),
            usage: mimir_types::Usage::default(),
            messages: vec![Message::user("model-only summary")],
        })])
        .await;
    let tail = Message::assistant("after compaction");
    fixture
        .append(&[SessionAppendItem::Message(tail.clone())])
        .await;
    let original = fixture.page(Some(0), 4096, 4096).await.unwrap();
    assert_page(&original, 0, 2, &[root_message.clone(), tail.clone()]);
    let context = super::super::SessionAccess::Ambient(Arc::downgrade(&fixture.controller))
        .context_snapshot(api::ContextSelection {
            max_messages: 4096,
            max_bytes: 4096,
        })
        .await
        .unwrap();
    assert_ne!(
        serde_json::to_value(context.messages).unwrap(),
        serde_json::to_value(&original.messages).unwrap()
    );
    fixture
        .controller
        .memory
        .move_active_leaf(
            &fixture.controller.session_id,
            SessionLeafTarget::entry(&root),
            None,
        )
        .await
        .unwrap();
    let sibling = Message::assistant("active sibling");
    fixture
        .append(&[SessionAppendItem::Message(sibling.clone())])
        .await;
    let branch = fixture.page(Some(0), 4096, 4096).await.unwrap();
    assert_page(&branch, 0, 2, &[root_message.clone(), sibling]);
    assert!(branch.revision.generation > original.revision.generation);
    assert_ne!(branch.revision.leaf, original.revision.leaf);
    fixture
        .controller
        .memory
        .move_active_leaf(
            &fixture.controller.session_id,
            SessionLeafTarget::entry(original.revision.leaf.as_ref().unwrap()),
            None,
        )
        .await
        .unwrap();
    let restored = fixture.page(Some(0), 4096, 4096).await.unwrap();
    assert_page(&restored, 0, 2, &[root_message, tail]);
    let revision = fixture
        .controller
        .memory
        .session_revision(&fixture.controller.session_id)
        .await
        .unwrap();
    assert_eq!(restored.revision.generation, revision.generation);
    assert_eq!(
        restored.revision.leaf.as_deref(),
        revision.active_leaf.entry_id()
    );
    fixture.close().await;
}

#[tokio::test]
async fn visible_page_revision_and_indexes_are_coherent_during_appends() {
    let fixture = Fixture::new();
    let controller = fixture.controller.clone();
    let writer = tokio::spawn(async move {
        let mut revisions = Vec::new();
        for index in 0..32 {
            controller
                .memory
                .append_entries(
                    &controller.session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(Message::user(format!(
                        "message {index}"
                    )))],
                )
                .await
                .unwrap();
            revisions.push(
                controller
                    .memory
                    .session_revision(&controller.session_id)
                    .await
                    .unwrap(),
            );
            tokio::task::yield_now().await;
        }
        revisions
    });
    let mut pages = Vec::new();
    for _ in 0..64 {
        pages.push(fixture.page(None, 5, 4096).await.unwrap());
        tokio::task::yield_now().await;
    }
    let revisions = writer.await.unwrap();
    for page in pages {
        let expected: Vec<_> = (page.start..page.total_messages)
            .map(|index| Message::user(format!("message {index}")))
            .collect();
        assert_page(&page, page.start, page.total_messages, &expected);
        if page.total_messages == 0 {
            assert!(page.revision.leaf.is_none());
        } else {
            let revision = &revisions[usize::try_from(page.total_messages - 1).unwrap()];
            assert_eq!(page.revision.generation, revision.generation);
            assert_eq!(
                page.revision.leaf.as_deref(),
                revision.active_leaf.entry_id()
            );
        }
    }
    fixture.close().await;
}

#[tokio::test]
async fn visible_page_is_read_only_does_not_call_provider_and_rejects_closed_session() {
    let fixture = Fixture::new();
    fixture
        .append(&[SessionAppendItem::Message(Message::user("history"))])
        .await;
    let controller = &fixture.controller;
    for id in ["pending", "cancelled"] {
        controller
            .follow_ups
            .push(crate::session::QueuedFollowUp::new(
                id.into(),
                mimir_agent::RunInput::new(id).with_prompt_command_id(id),
            ));
        controller.follow_ups.mark_persisted(id);
    }
    assert!(controller.follow_ups.cancel_request("cancelled"));
    let path = controller.memory.session_path(&controller.session_id);
    let before = tokio::fs::read(&path).await.unwrap();
    let revision = controller
        .memory
        .session_revision(&controller.session_id)
        .await
        .unwrap();
    let mut events = controller.api_updates.subscribe();
    // The model/guidance path requires this lock. A provider-free read completes
    // while it is held, and must not flush the late cancellation to storage.
    let host = controller.host.lock().await;
    let page = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        fixture.page(None, 2, 4096),
    )
    .await
    .unwrap()
    .unwrap();
    drop(host);
    assert_page(&page, 0, 1, &[Message::user("history")]);
    assert_eq!(page.revision.generation, revision.generation);
    assert_eq!(
        page.revision.leaf.as_deref(),
        revision.active_leaf.entry_id()
    );
    assert_eq!(
        controller
            .memory
            .session_revision(&controller.session_id)
            .await
            .unwrap(),
        revision
    );
    assert_eq!(tokio::fs::read(path).await.unwrap(), before);
    assert_eq!(controller.follow_ups.ids(), ["pending"]);
    assert!(controller.follow_ups.front().unwrap().persisted());
    assert_eq!(controller.follow_ups.late_cancelled_count(), 1);
    assert!(matches!(
        events.try_recv(),
        Err(tokio::sync::broadcast::error::TryRecvError::Empty)
    ));
    controller.retire();
    assert!(matches!(
        fixture.page(None, 1, 4096).await,
        Err(SessionError::Closed)
    ));
    let stale = super::super::SessionAccess::Ambient(Arc::downgrade(controller));
    fixture.close().await;
    assert!(matches!(
        stale
            .read_messages(api::MessageSelection {
                start: None,
                max_messages: 1,
                max_bytes: 4096
            })
            .await,
        Err(SessionError::Closed)
    ));
}
