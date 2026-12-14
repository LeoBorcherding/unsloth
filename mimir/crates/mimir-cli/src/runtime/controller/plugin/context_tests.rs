use super::{SessionController, api};
use crate::runtime::{RuntimeHost, SessionFrontend, SessionHost};
use mimir_memory::{
    SessionAppendItem, SessionAppendParent, SessionCompaction, SessionCompactionTrigger,
    SessionLeafTarget,
};
use mimir_plugin::session_control::PluginSession;
use mimir_types::Message;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

struct Fixture {
    _temp: tempfile::TempDir,
    runtime: RuntimeHost,
    controller: Arc<SessionController>,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "bounded-context");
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
            _temp: temp,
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

    async fn snapshot(
        &self,
        max_messages: u32,
        max_bytes: u32,
    ) -> Result<api::ContextSnapshot, String> {
        super::super::SessionAccess::Ambient(Arc::downgrade(&self.controller))
            .context_snapshot(api::ContextSelection {
                max_messages,
                max_bytes,
            })
            .await
            .map_err(|error| error.message())
    }

    async fn compacted_branch(&self) -> (String, Vec<Message>) {
        let root = self
            .append(&[SessionAppendItem::Message(Message::user(
                "raw history, not model context",
            ))])
            .await
            .remove(0);
        let source_revision = self
            .controller
            .memory
            .session_revision(&self.controller.session_id)
            .await
            .unwrap();
        let mut messages = vec![Message::user("checkpoint summary")];
        self.append(&[SessionAppendItem::Compaction(SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision,
            source_boundary: root.clone(),
            usage: mimir_types::Usage::default(),
            messages: messages.clone(),
        })])
        .await;
        let tail: Vec<_> = (0..6)
            .map(|i| Message::assistant(format!("active answer {i}")))
            .collect();
        self.append(
            &tail
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
        messages.extend(tail);
        (root, messages)
    }

    async fn close(self) {
        self.controller.retire();
        self.controller.shutdown().await.unwrap();
        self.runtime.shutdown().await.unwrap();
    }
}

fn assert_messages(snapshot: &api::ContextSnapshot, expected: &[Message]) {
    let expected = expected
        .iter()
        .map(crate::agent::guest_interception_codec::message_to_wit)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    // Generated component records do not implement PartialEq.
    assert_eq!(format!("{:?}", snapshot.messages), format!("{expected:?}"));
}

#[tokio::test]
async fn bounded_snapshot_uses_compacted_projection_without_mutating_parent() {
    let fixture = Fixture::new();
    let (_, expected) = fixture.compacted_branch().await;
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
    let transcript = tokio::fs::read(&path).await.unwrap();
    let before = controller
        .memory
        .resume_session(&controller.session_id)
        .await
        .unwrap();
    // Holding the host lock proves snapshot does not enter the model/guidance path.
    let host_guard = controller.host.lock().await;
    for (limit, start) in [(4096, 0), (5, 2), (0, 7)] {
        let snapshot = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            fixture.snapshot(limit, 4 * 1024 * 1024),
        )
        .await
        .unwrap()
        .unwrap();
        assert_messages(&snapshot, &expected[start..]);
        assert_eq!(snapshot.session_id, controller.session_id);
        assert_eq!(snapshot.revision.generation, before.revision().generation);
        assert_eq!(
            snapshot.revision.leaf.as_deref(),
            before.revision().active_leaf.entry_id()
        );
        assert_eq!(snapshot.omitted_messages, u64::try_from(start).unwrap());
        assert_eq!(snapshot.incomplete_messages, 0);
        assert_eq!(
            snapshot.bytes,
            u64::try_from(
                expected[start..]
                    .iter()
                    .map(|message| serde_json::to_vec(message).unwrap().len())
                    .sum::<usize>()
            )
            .unwrap()
        );
    }
    let zero_bytes = fixture.snapshot(5, 0).await.unwrap();
    assert!(zero_bytes.messages.is_empty());
    assert_eq!(zero_bytes.bytes, 0);
    assert_eq!(zero_bytes.omitted_messages, 7);
    drop(host_guard);
    let after = controller
        .memory
        .resume_session(&controller.session_id)
        .await
        .unwrap();
    assert_eq!(before.revision(), after.revision());
    assert_eq!(before.model_messages, after.model_messages);
    assert_eq!(tokio::fs::read(path).await.unwrap(), transcript);
    assert_eq!(controller.follow_ups.ids(), ["pending"]);
    assert!(controller.follow_ups.front().unwrap().persisted());
    assert_eq!(controller.follow_ups.late_cancelled_count(), 1);
    fixture.close().await;
}

#[tokio::test]
async fn bounded_snapshot_tracks_active_branch_and_revision_not_latest_entry() {
    let fixture = Fixture::new();
    let (root, compacted) = fixture.compacted_branch().await;
    let controller = &fixture.controller;
    let original = fixture.snapshot(4096, 4 * 1024 * 1024).await.unwrap();
    controller
        .memory
        .move_active_leaf(
            &controller.session_id,
            SessionLeafTarget::entry(&root),
            None,
        )
        .await
        .unwrap();
    let sibling = Message::assistant("sibling answer");
    fixture
        .append(&[SessionAppendItem::Message(sibling.clone())])
        .await;
    let branched = fixture.snapshot(4096, 4 * 1024 * 1024).await.unwrap();
    assert_messages(
        &branched,
        &[Message::user("raw history, not model context"), sibling],
    );
    assert!(branched.revision.generation > original.revision.generation);
    assert_ne!(branched.revision.leaf, original.revision.leaf);
    controller
        .memory
        .move_active_leaf(
            &controller.session_id,
            SessionLeafTarget::entry(original.revision.leaf.as_ref().unwrap()),
            None,
        )
        .await
        .unwrap();
    let restored = fixture.snapshot(4096, 4 * 1024 * 1024).await.unwrap();
    assert_messages(&restored, &compacted);
    assert_eq!(restored.revision.leaf, original.revision.leaf);
    assert!(restored.revision.generation > branched.revision.generation);
    let revision = controller
        .memory
        .session_revision(&controller.session_id)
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
async fn bounded_snapshot_rejects_oversized_bounds_and_retired_incarnation() {
    let fixture = Fixture::new();
    fixture.compacted_branch().await;
    assert!(
        fixture
            .snapshot(4097, 1024)
            .await
            .unwrap_err()
            .contains("exceeds")
    );
    assert!(
        fixture
            .snapshot(5, 4 * 1024 * 1024 + 1)
            .await
            .unwrap_err()
            .contains("exceeds")
    );
    fixture.controller.retire();
    assert!(fixture.snapshot(5, 1024).await.is_err());
    fixture.close().await;
}

async fn append_rich_exchange(fixture: &Fixture) -> [Message; 2] {
    use mimir_types::{
        DisplayContent, ToolDisplayKind, ToolInvocation, ToolInvocationStart, ToolPresentation,
        ToolResultContent, ToolResultMessage,
    };

    let start = ToolInvocationStart {
        tool_call_id: "model-call".into(),
        tool_name: "read_file".into(),
        input: serde_json::json!({"path": "résumé.md"}),
        invocation: ToolInvocation {
            id: "durable-model-invocation".into(),
            start: ToolPresentation::new(ToolDisplayKind::FileRead, "Read résumé"),
        },
    };
    let result = ToolResultMessage {
        tool_call_id: start.tool_call_id.clone(),
        tool_name: start.tool_name.clone(),
        invocation_id: Some(start.invocation.id.clone()),
        presentation: Some(
            start
                .invocation
                .start
                .clone()
                .with_summary("display-only summary"),
        ),
        display_content: vec![DisplayContent::text("DISPLAY_ONLY_SENTINEL")],
        content: ToolResultContent::Text("model-visible result".into()),
        is_error: false,
        details: serde_json::json!({"opaque": [1, "é"]}),
        outcome: None,
    };
    let exchange = [start.message(), Message::ToolResult(result.clone())];
    fixture
        .append(
            &exchange
                .iter()
                .cloned()
                .map(SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await;
    let public = ToolInvocationStart {
        tool_call_id: "side-call".into(),
        invocation: ToolInvocation {
            id: "side-invocation".into(),
            ..start.invocation.clone()
        },
        ..start.clone()
    };
    fixture
        .append(&[
            SessionAppendItem::ToolStarted(public.clone()),
            SessionAppendItem::ToolFinished(ToolResultMessage {
                tool_call_id: public.tool_call_id.clone(),
                invocation_id: Some(public.invocation.id.clone()),
                content: ToolResultContent::Text("PUBLIC_ONLY_SENTINEL".into()),
                ..result
            }),
        ])
        .await;
    exchange
}

#[tokio::test]
async fn bounded_snapshot_preserves_rich_exchange_and_excludes_public_only_tools() {
    use mimir_types::ToolResultContent;

    let fixture = Fixture::new();
    fixture.compacted_branch().await;
    let exchange = append_rich_exchange(&fixture).await;
    let path = fixture
        .controller
        .memory
        .session_path(&fixture.controller.session_id);
    let before = tokio::fs::read(&path).await.unwrap();
    let bytes = u32::try_from(
        exchange
            .iter()
            .map(|m| serde_json::to_vec(m).unwrap().len())
            .sum::<usize>(),
    )
    .unwrap();
    let snapshot = fixture.snapshot(2, bytes).await.unwrap();
    assert_messages(&snapshot, &exchange);
    assert_eq!(snapshot.bytes, u64::from(bytes));
    assert_eq!(snapshot.omitted_messages, 7);
    assert_eq!(snapshot.incomplete_messages, 0);
    let decoded = snapshot
        .messages
        .into_iter()
        .map(crate::agent::guest_interception_codec::message_from_wit)
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(decoded, exchange);
    assert!(!format!("{decoded:?}").contains("PUBLIC_ONLY_SENTINEL"));
    let Message::ToolResult(result) = &decoded[1] else {
        panic!("tool result")
    };
    assert_eq!(
        result.content,
        ToolResultContent::Text("model-visible result".into())
    );
    assert!(!format!("{:?}", result.content).contains("DISPLAY_ONLY_SENTINEL"));
    assert!(
        fixture
            .snapshot(2, bytes - 1)
            .await
            .unwrap()
            .messages
            .is_empty()
    );
    assert!(
        fixture
            .snapshot(1, bytes)
            .await
            .unwrap()
            .messages
            .is_empty()
    );
    assert_eq!(tokio::fs::read(path).await.unwrap(), before);
    fixture.close().await;
}
