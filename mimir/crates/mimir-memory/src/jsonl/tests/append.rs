use super::super::*;
use super::support::*;
use crate::{
    SessionCompaction, SessionCompactionMeasurement, SessionCompactionMeasurementBasis,
    SessionCompactionTrigger, SessionDisplayItem, SessionRevisionLeaf, new_session_id,
    sanitize_session_cwd,
};
use mimir_types::SessionMode;

fn assert_authored_invocations(
    messages: &[&Message],
    model_messages: &[Message],
    expected: &[(mimir_types::ToolInvocation, Message)],
) {
    for (index, (invocation, result)) in expected.iter().enumerate() {
        let Some(mimir_types::MessageContent::Blocks(blocks)) = messages[index * 2 + 1].content()
        else {
            panic!("call blocks");
        };
        let mimir_types::ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: stored,
            arguments,
            ..
        } = &blocks[0]
        else {
            panic!("call");
        };
        assert_eq!(stored.as_ref(), Some(invocation));
        assert_eq!(arguments["path"], format!("effective-{index}.rs"));
        assert_eq!(blocks.len(), 1, "exactly one authored call per invocation");
        let Some(mimir_types::MessageContent::Blocks(model_blocks)) =
            model_messages[index * 2 + 1].content()
        else {
            panic!("model call blocks");
        };
        let mimir_types::ContentBlock::ToolCall { arguments, .. } = &model_blocks[0] else {
            panic!("model call");
        };
        assert_eq!(arguments["path"], "original.rs");
        assert_eq!(messages[index * 2 + 2], result);
    }
}

#[tokio::test]
async fn authored_invocations_and_rich_results_survive_cold_replay_with_reused_provider_ids() {
    use mimir_types::{
        DisplayContent, ToolDisplayKind, ToolInvocation, ToolInvocationStart, ToolLocation,
        ToolPresentation,
    };
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .checkpoint("semantics", &[Message::user("inspect")], &[])
        .await
        .unwrap();
    let mut expected = Vec::new();
    for index in 0..2 {
        let invocation = ToolInvocation {
            id: format!("host-invocation-{index}"),
            start: ToolPresentation::new(ToolDisplayKind::Web, format!("Plugin lookup {index}"))
                .with_locations(vec![ToolLocation {
                    path: format!("effective-{index}.rs"),
                    line: Some(3),
                }]),
        };
        let mut call = ToolInvocationStart {
            tool_call_id: "reused-provider-id".into(),
            tool_name: "read_file".into(),
            input: serde_json::json!({"path": format!("effective-{index}.rs")}),
            invocation: invocation.clone(),
        }
        .message();
        if let Some(mimir_types::MessageContent::Blocks(blocks)) = call.content_mut()
            && let mimir_types::ContentBlock::ToolCall {
                raw_arguments: _,
                invocation,
                arguments,
                ..
            } = &mut blocks[0]
        {
            *invocation = None;
            *arguments = serde_json::json!({"path": "original.rs"});
        }
        write_test_message_entry(&memory, "semantics", call, None)
            .await
            .unwrap();
        memory
            .append_entries(
                "semantics",
                SessionAppendParent::Active,
                &[SessionAppendItem::ToolStarted(ToolInvocationStart {
                    tool_call_id: "reused-provider-id".into(),
                    tool_name: "read_file".into(),
                    input: serde_json::json!({"path": format!("effective-{index}.rs")}),
                    invocation: invocation.clone(),
                })],
            )
            .await
            .unwrap();
        let mut message = Message::tool_result(
            "reused-provider-id",
            "read_file",
            "model-only result",
            false,
        );
        let Message::ToolResult(result) = &mut message else {
            unreachable!()
        };
        result.invocation_id = Some(invocation.id.clone());
        result.presentation = Some(ToolPresentation::new(
            ToolDisplayKind::Generic,
            format!("Plugin result {index}"),
        ));
        result.display_content = vec![DisplayContent::ResourceText {
            uri: "memory://result".into(),
            mime_type: Some("text/plain".into()),
            text: "public resource".into(),
        }];
        expected.push((invocation, message.clone()));
        write_test_message_entry(&memory, "semantics", message, None)
            .await
            .unwrap();
    }
    let before = memory
        .project_session("semantics", SessionLeafTarget::Default)
        .await
        .unwrap();
    drop(memory);
    let restored = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .project_session("semantics", SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(before.display_items, restored.display_items);
    assert_eq!(before.model_messages, restored.model_messages);
    assert_eq!(restored.model_messages.len(), 5);
    let messages = restored
        .display_items
        .iter()
        .filter_map(|entry| match &entry.item {
            SessionDisplayItem::Message(message) => Some(message),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(messages.len(), 5);
    assert_authored_invocations(&messages, &restored.model_messages, &expected);
}

#[tokio::test]
async fn cold_replay_keeps_text_beside_unadmitted_calls_without_empty_rows() {
    use mimir_types::{ContentBlock, MessageContent};
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .checkpoint("mixed", &[Message::user("inspect")], &[])
        .await
        .unwrap();
    let call = ContentBlock::ToolCall {
        raw_arguments: None,
        id: "provider".into(),
        name: "read_file".into(),
        arguments: serde_json::json!({"path": "original.rs"}),
        invocation: None,
        provider_data: serde_json::Value::Null,
        provider_metadata: mimir_types::ProviderMetadata::default(),
    };
    let text = ContentBlock::DisplayText {
        text: "Inspecting the file.".into(),
    };
    for blocks in [vec![call.clone()], vec![text.clone(), call]] {
        write_test_message_entry(&memory, "mixed", Message::assistant_blocks(blocks), None)
            .await
            .unwrap();
    }
    drop(memory);
    let restored = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .project_session("mixed", SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(
        restored.model_messages.len(),
        3,
        "model history remains intact"
    );
    assert_eq!(restored.display_items.len(), 2);
    let SessionDisplayItem::Message(message) = &restored.display_items[1].item else {
        panic!("visible text message")
    };
    assert_eq!(message.content(), Some(&MessageContent::Blocks(vec![text])));
}

#[tokio::test]
async fn resumed_session_reuses_own_appends_and_refreshes_external_writes() {
    let temp = tempfile::tempdir().unwrap();
    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    writer
        .checkpoint("live", &[Message::user("original")], &[])
        .await
        .unwrap();
    let live = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let restored = live.resume_session("live").await.unwrap();
    assert_eq!(restored.model_messages[0].display_text(), "original");
    for text in ["first", "second"] {
        write_test_message_entry(&live, "live", Message::assistant(text), None)
            .await
            .unwrap();
        let stamp = live.durable_file_stamp("live").await.unwrap();
        assert_eq!(live.cached.lock().get("live").unwrap().durable_stamp, stamp);
    }
    write_test_message_entry(&writer, "live", Message::user("external"), None)
        .await
        .unwrap();
    let refreshed = live.resume_session("live").await.unwrap();
    assert_eq!(
        refreshed.model_messages.last().unwrap().display_text(),
        "external"
    );
    assert_eq!(refreshed.model_messages.len(), 4);
}

#[test]
fn sanitizes_cwd_with_wrapping_hyphens() {
    let folder = sanitize_session_cwd(Path::new("/home/alice/code/unsloth"));

    assert_eq!(folder, "--home-alice-code-unsloth--");
}
#[test]
fn creates_timestamped_session_id() {
    let session_id = new_session_id();

    assert_ne!(
        Path::new(&session_id)
            .extension()
            .and_then(|extension| extension.to_str()),
        Some("jsonl")
    );
    assert_eq!(session_id.len(), "2026-06-02T08-23-48-917Z_".len() + 36);
    assert!(session_id.chars().nth(4).is_some_and(|ch| ch == '-'));
    assert!(session_id.contains('Z'));
    assert!(session_id.contains('_'));
}
#[tokio::test]
async fn mode_persists_on_active_branch_without_model_message() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let mode = SessionMode::Build;

    memory
        .checkpoint("session-a", &[Message::user("hello")], &[])
        .await
        .unwrap();
    let mode_id = write_test_mode_entry(&memory, "session-a", mode)
        .await
        .unwrap();

    let after_mode = memory.load("session-a").await.unwrap();
    assert_eq!(after_mode.len(), 1);
    assert_eq!(after_mode[0].display_text(), "hello");
    let transcript = memory.load_transcript("session-a").await.unwrap();
    assert_eq!(
        transcript.active_mode(&SessionLeafTarget::Default).unwrap(),
        Some(mode)
    );
    assert_eq!(
        transcript.default_leaf_id().as_deref(),
        Some(mode_id.as_str())
    );

    write_test_message_entry(&memory, "session-a", Message::assistant("hi"), None)
        .await
        .unwrap();

    let messages = memory.load("session-a").await.unwrap();
    assert_eq!(
        messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["hello", "hi"]
    );
    let transcript = memory.load_transcript("session-a").await.unwrap();
    assert_eq!(
        transcript.active_mode(&SessionLeafTarget::Default).unwrap(),
        Some(mode)
    );
}
#[tokio::test]
async fn append_entries_writes_mixed_batch_on_one_active_chain() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let outcome = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user("inspect src/lib.rs")),
                SessionAppendItem::FileContext(SessionFileContextRecord {
                    path: "/workspace/app/src/lib.rs".to_string(),
                    content_fingerprint: "hash-a".to_string(),
                    source: crate::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:03:00.000Z".to_string(),
                    requires_reread: false,
                }),
                SessionAppendItem::Message(Message::assistant("found it")),
            ],
        )
        .await
        .unwrap();

    let transcript = memory.load_transcript("session-a").await.unwrap();
    let active_path = transcript
        .active_path_entries(&SessionLeafTarget::Default)
        .unwrap();

    assert_eq!(outcome.entry_ids.len(), 3);
    assert_eq!(transcript.entries.len(), 3);
    assert_eq!(
        active_path
            .iter()
            .map(|entry| entry.id().to_string())
            .collect::<Vec<_>>(),
        outcome.entry_ids
    );
    assert_eq!(
        transcript.entries[1].parent_id(),
        Some(transcript.entries[0].id())
    );
    assert_eq!(
        transcript.entries[2].parent_id(),
        Some(transcript.entries[1].id())
    );
    assert_eq!(
        transcript
            .entries
            .get(1)
            .and_then(SessionEntry::file_context)
            .map(|context| context.path.as_str()),
        Some("/workspace/app/src/lib.rs")
    );
}
#[tokio::test]
async fn live_projection_keeps_full_display_while_model_and_tree_stay_bounded() {
    const LARGE_OUTPUT_CHARS: usize = 100_000;
    const BOUNDED_MODEL_CHARS: usize = 10_000;
    const BOUNDED_TREE_SNIPPET_CHARS: usize = 10_000;

    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let large_output = "x".repeat(LARGE_OUTPUT_CHARS);

    let mut parent = write_test_message_entry(&memory, "session-a", Message::user("start"), None)
        .await
        .unwrap();
    let mut latest_kept = parent.clone();
    for index in 0..3 {
        (parent, latest_kept) =
            write_large_tool_compaction_cycle(&memory, &parent, index, &large_output)
                .await
                .unwrap();
    }

    memory.tree_snapshot("session-a").await.unwrap();

    let active_leaf = memory.active_leaf_target("session-a").await.unwrap();
    let projection = memory
        .project_session("session-a", active_leaf.clone())
        .await
        .expect("live projection should use the indexed cache");
    let tree = memory
        .tree_snapshot("session-a")
        .await
        .expect("tree snapshot should use the indexed cache");
    let selection = memory
        .resolve_session_selection("session-a", &latest_kept)
        .await
        .expect("selection should use the indexed cache");

    let model_chars: usize = projection
        .model_messages
        .iter()
        .map(|message| message.display_text().len())
        .sum();
    let display_chars: usize = projection
        .display_items
        .iter()
        .map(display_item_text_len)
        .sum();
    let tree_snippet_chars: usize = tree
        .rows
        .iter()
        .map(|row| row.content.display_text().len())
        .sum();

    assert!(model_chars < BOUNDED_MODEL_CHARS);
    assert!(display_chars >= LARGE_OUTPUT_CHARS);
    assert!(tree_snippet_chars < BOUNDED_TREE_SNIPPET_CHARS);
    assert!(selection.editor_text.is_some());
    assert_eq!(
        projection
            .model_messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["summary 2", "kept request 2", "after compaction 2"]
    );
}
#[tokio::test]
async fn cold_resume_projection_and_append_do_not_cache_full_transcript() {
    const LARGE_OUTPUT_CHARS: usize = 100_000;

    let temp = tempfile::tempdir().unwrap();
    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let large_output = "x".repeat(LARGE_OUTPUT_CHARS);

    let mut parent = write_test_message_entry(&writer, "session-a", Message::user("start"), None)
        .await
        .unwrap();
    for index in 0..3 {
        (parent, _) = write_large_tool_compaction_cycle(&writer, &parent, index, &large_output)
            .await
            .unwrap();
    }

    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let active_leaf = cold.active_leaf_target("session-a").await.unwrap();
    assert!(!cold.cached.lock().contains_key("session-a"));

    let projection = cold
        .project_session("session-a", active_leaf)
        .await
        .expect("cold projection should hydrate the complete active display path");
    assert!(!cold.cached.lock().contains_key("session-a"));

    write_test_message_entry(&cold, "session-a", Message::user("follow up"), None)
        .await
        .expect("cold append should validate from summary without full cache");
    assert!(!cold.cached.lock().contains_key("session-a"));

    let display_chars: usize = projection
        .display_items
        .iter()
        .map(display_item_text_len)
        .sum();
    assert!(display_chars >= LARGE_OUTPUT_CHARS);
    assert!(projection.display_items.iter().any(
        |entry| matches!(&entry.item, SessionDisplayItem::Message(message) if message.display_text() == "start")
    ));
}
#[tokio::test]
async fn append_entries_validation_failure_writes_nothing() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let error = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user("before invalid context")),
                SessionAppendItem::FileContext(SessionFileContextRecord {
                    path: String::new(),
                    content_fingerprint: "hash-a".to_string(),
                    source: crate::SessionFileContextSource::ReadTool,
                    observed_at: "2026-06-24T12:03:00.000Z".to_string(),
                    requires_reread: false,
                }),
            ],
        )
        .await
        .expect_err("invalid batch should reject before writing");

    assert_eq!(error.appended_entries, 0);
    assert!(error.entry_ids.is_empty());
    assert!(error.to_string().contains("has an empty path"));
    assert!(!temp.path().join("session-a.jsonl").exists());
}
#[tokio::test]
async fn append_entries_finalize_failure_restores_the_original_file() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("durable"))],
        )
        .await
        .unwrap();
    let path = temp.path().join("session-a.jsonl");
    let original = tokio::fs::read(&path).await.unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Finalize);
    let error = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant(
                "rolled back",
            ))],
        )
        .await
        .expect_err("failed finalization should roll back the append");

    assert_eq!(error.appended_entries, 0);
    assert!(error.entry_ids.is_empty());
    assert!(error.to_string().contains(INJECTED_FINALIZE_ERROR));
    assert_eq!(tokio::fs::read(&path).await.unwrap(), original);
    assert_eq!(memory.load("session-a").await.unwrap().len(), 1);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        revision
    );
}

#[tokio::test]
async fn append_entries_write_failure_preserves_bytes_and_revision() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&memory, "session-a", Message::user("durable"), None)
        .await
        .unwrap();
    let path = memory.session_path("session-a");
    let bytes = tokio::fs::read(&path).await.unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Write);
    let error = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant(
                "not written",
            ))],
        )
        .await
        .expect_err("injected write failure should reject the append");

    assert!(error.to_string().contains(INJECTED_WRITE_ERROR));
    assert_eq!(tokio::fs::read(path).await.unwrap(), bytes);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        revision
    );
}

#[tokio::test]
async fn append_entries_reports_rollback_sync_failure_without_advancing_revision() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&memory, "session-a", Message::user("durable"), None)
        .await
        .unwrap();
    let path = memory.session_path("session-a");
    let bytes = tokio::fs::read(&path).await.unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Finalize);
    memory.inject_mutation_fault(TestMutationFault::RollbackSync);
    let error = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant(
                "rolled back",
            ))],
        )
        .await
        .expect_err("rollback sync failure should be surfaced");

    let message = error.to_string();
    assert!(message.contains(INJECTED_FINALIZE_ERROR));
    assert!(message.contains(INJECTED_ROLLBACK_SYNC_ERROR));
    assert_eq!(tokio::fs::read(path).await.unwrap(), bytes);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        revision
    );
}
#[tokio::test]
async fn concurrent_append_entries_share_one_active_chain() {
    let temp = tempfile::tempdir().unwrap();
    let memory = std::sync::Arc::new(JsonlSessionStore::with_cwd(temp.path(), "/workspace/app"));
    let first_memory = std::sync::Arc::clone(&memory);
    let second_memory = std::sync::Arc::clone(&memory);

    let first = tokio::spawn(async move {
        let entries = [SessionAppendItem::Message(Message::user("first"))];
        first_memory
            .append_entries("session-a", SessionAppendParent::Active, &entries)
            .await
            .unwrap()
    });
    let second = tokio::spawn(async move {
        let entries = [SessionAppendItem::Message(Message::user("second"))];
        second_memory
            .append_entries("session-a", SessionAppendParent::Active, &entries)
            .await
            .unwrap()
    });

    let (first, second) = tokio::join!(first, second);
    first.unwrap();
    second.unwrap();

    let transcript = memory.load_transcript("session-a").await.unwrap();
    let active_path = transcript
        .active_path_entries(&SessionLeafTarget::Default)
        .unwrap();
    let mut texts = active_path
        .iter()
        .filter_map(|entry| entry.message())
        .map(Message::display_text)
        .collect::<Vec<_>>();
    texts.sort();

    assert_eq!(active_path.len(), 2);
    assert_eq!(
        active_path[1].parent_id(),
        Some(active_path[0].id()),
        "concurrent appends should serialize onto one branch"
    );
    assert_eq!(texts, ["first", "second"]);
}
#[tokio::test]
async fn append_with_invalid_parent_does_not_create_header_only_session() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let error = write_test_message_entry(
        &memory,
        "session-a",
        Message::user("orphan"),
        Some("missing-parent"),
    )
    .await
    .expect_err("missing parent should be rejected");

    assert!(error.to_string().contains("missing-parent"));
    assert!(!temp.path().join("session-a.jsonl").exists());
}
#[tokio::test]
async fn setting_same_active_leaf_is_noop() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let root = write_test_message_entry(&memory, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    write_test_message_entry(&memory, "session-a", Message::assistant("new branch"), None)
        .await
        .unwrap();

    memory
        .move_active_leaf("session-a", SessionLeafTarget::Entry(root.clone()), None)
        .await
        .unwrap();
    memory
        .move_active_leaf("session-a", SessionLeafTarget::Entry(root), None)
        .await
        .unwrap();

    let transcript = memory.load_transcript("session-a").await.unwrap();
    let active_leaf_entries = transcript
        .entries
        .iter()
        .filter(|entry| entry.active_leaf_target().is_some())
        .count();

    assert_eq!(active_leaf_entries, 1);
}
#[tokio::test]
async fn load_transcript_exposes_entry_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    memory
        .checkpoint(
            "session-a",
            &[Message::user("hello"), Message::assistant("hi")],
            &[],
        )
        .await
        .unwrap();

    let transcript = memory.load_transcript("session-a").await.unwrap();

    assert_eq!(transcript.header.as_ref().unwrap().cwd, "/workspace/app");
    assert_eq!(transcript.entries.len(), 2);
    assert_eq!(
        transcript.entries[1].parent_id(),
        Some(transcript.entries[0].id())
    );
    assert_eq!(
        transcript.path.as_ref().unwrap(),
        &temp.path().join("session-a.jsonl")
    );
}
#[tokio::test]
async fn append_message_links_to_existing_leaf() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let user_id = write_test_message_entry(&memory, "session-a", Message::user("hello"), None)
        .await
        .unwrap();
    let assistant_id =
        write_test_message_entry(&memory, "session-a", Message::assistant("hi"), None)
            .await
            .unwrap();

    let content = tokio::fs::read_to_string(temp.path().join("session-a.jsonl"))
        .await
        .unwrap();
    let lines = content
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();

    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1]["id"], user_id);
    assert_eq!(lines[2]["id"], assistant_id);
    assert_eq!(lines[2]["parentId"], user_id);
}
#[tokio::test]
async fn applied_compaction_round_trips_identically_hot_and_cold() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let root = write_test_message_entry(&memory, "session-a", Message::user("old request"), None)
        .await
        .unwrap();
    let revision = memory.session_revision("session-a").await.unwrap();
    write_test_compaction_entry(
        &memory,
        "session-a",
        SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision: revision,
            source_boundary: root.clone(),
            usage: mimir_types::Usage::default(),
            messages: vec![Message::user("checkpoint summary")],
        },
        Some(&root),
    )
    .await
    .unwrap();

    let hot = memory
        .project_session("session-a", SessionLeafTarget::Default)
        .await
        .unwrap();
    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .project_session("session-a", SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(hot.model_messages, cold.model_messages);
    assert_eq!(hot.model_messages[0].display_text(), "checkpoint summary");
    let raw = tokio::fs::read_to_string(memory.session_path("session-a"))
        .await
        .unwrap();
    assert!(!raw.contains("compression_intent"));
    assert!(!raw.contains("tokensBefore"));
    assert!(!raw.contains("details"));
}

#[expect(
    clippy::too_many_lines,
    reason = "keeps hot/cold replay, duplicate measurement, and invalid append assertions together for both checkpoint bases"
)]
#[tokio::test]
async fn checkpoint_measurements_survive_cold_replay_without_duplicate_notices() {
    let temp = tempfile::tempdir().unwrap();
    for (session_id, trigger, basis) in [
        (
            "automatic",
            SessionCompactionTrigger::Automatic,
            SessionCompactionMeasurementBasis::AssembledRequest,
        ),
        (
            "manual",
            SessionCompactionTrigger::Manual,
            SessionCompactionMeasurementBasis::ProjectedMessages,
        ),
    ] {
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let root =
            write_test_message_entry(&memory, session_id, Message::user("old request"), None)
                .await
                .unwrap();
        let revision = memory.session_revision(session_id).await.unwrap();
        let checkpoint_id = write_test_compaction_entry(
            &memory,
            session_id,
            SessionCompaction {
                trigger,
                source_revision: revision,
                source_boundary: root.clone(),
                usage: mimir_types::Usage::default(),
                messages: vec![Message::user("exact checkpoint summary")],
            },
            Some(&root),
        )
        .await
        .unwrap();
        let measurement = SessionCompactionMeasurement {
            checkpoint_id: checkpoint_id.clone(),
            basis,
            before_tokens: 232_000,
            after_tokens: 12_000,
        };

        let revision_before_invalid = memory.session_revision(session_id).await.unwrap();
        let raw_before_invalid = tokio::fs::read(memory.session_path(session_id))
            .await
            .unwrap();
        for malformed_checkpoint_id in [format!(" {checkpoint_id}"), format!("{checkpoint_id} ")] {
            let error = memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::CompactionMeasurement(
                        SessionCompactionMeasurement {
                            checkpoint_id: malformed_checkpoint_id,
                            ..measurement.clone()
                        },
                    )],
                )
                .await
                .expect_err("noncanonical checkpoint ID must be rejected");
            assert!(error.to_string().contains("canonical compaction ID"));
            assert_eq!(
                memory.session_revision(session_id).await.unwrap(),
                revision_before_invalid
            );
            assert_eq!(
                tokio::fs::read(memory.session_path(session_id))
                    .await
                    .unwrap(),
                raw_before_invalid
            );
        }

        for _ in 0..2 {
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::CompactionMeasurement(
                        measurement.clone(),
                    )],
                )
                .await
                .unwrap();
        }

        for projection in [
            memory
                .project_session(session_id, SessionLeafTarget::Default)
                .await
                .unwrap(),
            JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
                .project_session(session_id, SessionLeafTarget::Default)
                .await
                .unwrap(),
        ] {
            let notices = projection
                .display_items
                .iter()
                .filter_map(|entry| match &entry.item {
                    SessionDisplayItem::Compaction(display) => Some(display),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(notices.len(), 1, "{session_id}");
            assert_eq!(notices[0].checkpoint_id, checkpoint_id);
            assert_eq!(
                notices[0].messages[0].display_text(),
                "exact checkpoint summary"
            );
            assert_eq!(notices[0].measurement.as_ref(), Some(&measurement));
        }
    }
}
#[tokio::test]
async fn realtime_follow_up_is_one_chronological_tree_row_on_active_branch() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .append_entries(
            "live",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user("start")),
                SessionAppendItem::Message(Message::assistant("working")),
            ],
        )
        .await
        .unwrap();
    let command = crate::SessionPromptCommand {
        command_id: "prompt-live".to_string(),
        status: crate::PromptCommandStatus::Queued,
        text: "Live Prompting — steer the agent mid-task".to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: Vec::new(),
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: mimir_types::PromptIntent::RealtimeFollowUp,
        task_intent: mimir_types::TaskIntent::Task,
        submission_key: None,
    };
    memory
        .append_entries(
            "live",
            SessionAppendParent::Active,
            &[SessionAppendItem::PromptCommand(command.clone())],
        )
        .await
        .unwrap();
    let mut started = command.clone();
    started.status = crate::PromptCommandStatus::Started;
    memory
        .append_entries(
            "live",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::PromptCommand(started),
                SessionAppendItem::Message(Message::user(command.text.clone())),
                SessionAppendItem::Message(Message::assistant("steered")),
            ],
        )
        .await
        .unwrap();
    let mut completed = command;
    completed.status = crate::PromptCommandStatus::Completed;
    memory
        .append_entries(
            "live",
            SessionAppendParent::Active,
            &[SessionAppendItem::PromptCommand(completed)],
        )
        .await
        .unwrap();

    let snapshot = memory.tree_snapshot("live").await.unwrap();
    let rows = snapshot
        .rows
        .iter()
        .map(|row| {
            (
                row.content.kind(),
                row.content.display_text(),
                row.parent_id.as_deref(),
            )
        })
        .collect::<Vec<_>>();

    assert_eq!(snapshot.rows.len(), 4);
    assert_eq!(
        snapshot
            .rows
            .iter()
            .filter(|row| row.content.display_text().contains("Live Prompting"))
            .count(),
        1
    );
    assert_eq!(rows[0].1, "start");
    assert_eq!(rows[1].1, "working");
    assert_eq!(rows[2].1, "Live Prompting — steer the agent mid-task");
    assert_eq!(rows[2].2, Some(snapshot.rows[1].entry_id.as_str()));
    assert_eq!(rows[3].1, "steered");
    assert!(snapshot.rows[3].on_active_path);
    assert_eq!(
        snapshot.selected_entry_id.as_deref(),
        Some(snapshot.rows[3].entry_id.as_str())
    );
    assert_eq!(
        snapshot
            .rows
            .iter()
            .filter(|row| row.parent_id.is_none())
            .count(),
        1
    );
}
#[tokio::test]
async fn conditional_append_matches_uncached_and_cached_revisions() {
    let temp = tempfile::tempdir().unwrap();
    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&writer, "session-a", Message::user("root"), None)
        .await
        .unwrap();

    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let cold_revision = cold.session_revision("session-a").await.unwrap();
    assert!(!cold.cached.lock().contains_key("session-a"));
    assert!(matches!(
        cold_revision.active_leaf,
        SessionRevisionLeaf::Entry { .. }
    ));
    let empty = cold
        .append_entries_if_revision("session-a", &cold_revision, &[])
        .await
        .unwrap();
    assert_eq!(
        empty,
        SessionRevisionAppendOutcome::Appended(SessionAppendOutcome::default())
    );
    assert!(!cold.cached.lock().contains_key("session-a"));

    let uncached = cold
        .append_entries_if_revision(
            "session-a",
            &cold_revision,
            &[SessionAppendItem::Message(Message::assistant("uncached"))],
        )
        .await
        .unwrap();
    assert!(matches!(
        uncached,
        SessionRevisionAppendOutcome::Appended(_)
    ));
    assert!(!cold.cached.lock().contains_key("session-a"));
    let after_uncached = cold.session_revision("session-a").await.unwrap();
    assert_eq!(after_uncached.generation, cold_revision.generation + 1);

    cold.tree_snapshot("session-a").await.unwrap();
    assert!(cold.cached.lock().contains_key("session-a"));
    assert_eq!(
        cold.session_revision("session-a").await.unwrap(),
        after_uncached
    );
}
#[tokio::test]
async fn conditional_append_rejects_leaf_move_and_same_leaf_new_generation() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let first = write_test_message_entry(&memory, "session-a", Message::user("first"), None)
        .await
        .unwrap();
    let second = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("second"),
        Some(&first),
    )
    .await
    .unwrap();
    let expected = memory.session_revision("session-a").await.unwrap();

    memory
        .move_active_leaf("session-a", SessionLeafTarget::Entry(first), None)
        .await
        .unwrap();
    assert!(matches!(
        memory
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::user("stale leaf"))],
            )
            .await
            .unwrap(),
        SessionRevisionAppendOutcome::Stale { .. }
    ));
    memory
        .move_active_leaf("session-a", SessionLeafTarget::Entry(second), None)
        .await
        .unwrap();
    let stale = memory
        .append_entries_if_revision(
            "session-a",
            &expected,
            &[SessionAppendItem::Message(Message::user(
                "stale generation",
            ))],
        )
        .await
        .unwrap();
    let SessionRevisionAppendOutcome::Stale { current } = stale else {
        panic!("returning to the same leaf must not revive an old revision");
    };
    assert_eq!(current.active_leaf, expected.active_leaf);
    assert!(current.generation > expected.generation);

    let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(
        reloaded.session_revision("session-a").await.unwrap(),
        current
    );
}
#[tokio::test]
async fn independent_stores_concurrent_conditional_appends_have_one_winner() {
    let temp = tempfile::tempdir().unwrap();
    let seed = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&seed, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    let expected = seed.session_revision("session-a").await.unwrap();
    let left = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let right = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let left_barrier = Arc::clone(&barrier);
    let left_expected = expected.clone();
    let left = tokio::spawn(async move {
        left_barrier.wait().await;
        left.append_entries_if_revision(
            "session-a",
            &left_expected,
            &[SessionAppendItem::Message(Message::assistant("left"))],
        )
        .await
        .unwrap()
    });
    let right_barrier = Arc::clone(&barrier);
    let right = tokio::spawn(async move {
        right_barrier.wait().await;
        right
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::assistant("right"))],
            )
            .await
            .unwrap()
    });

    barrier.wait().await;
    let outcomes = [left.await.unwrap(), right.await.unwrap()];
    assert_eq!(
        outcomes
            .iter()
            .filter(|outcome| matches!(outcome, SessionRevisionAppendOutcome::Appended(_)))
            .count(),
        1
    );
    assert_eq!(
        outcomes
            .iter()
            .filter(|outcome| matches!(outcome, SessionRevisionAppendOutcome::Stale { .. }))
            .count(),
        1
    );
    let verifier = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(
        verifier
            .load_transcript("session-a")
            .await
            .unwrap()
            .entries
            .len(),
        2
    );
}
#[tokio::test]
async fn independent_stores_append_and_conditional_append_are_linearizable() {
    let temp = tempfile::tempdir().unwrap();
    let seed = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&seed, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    let expected = seed.session_revision("session-a").await.unwrap();
    let normal_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let conditional_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let normal_barrier = Arc::clone(&barrier);
    let normal = tokio::spawn(async move {
        normal_barrier.wait().await;
        normal_store
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[SessionAppendItem::Message(Message::assistant("normal"))],
            )
            .await
            .unwrap()
    });
    let conditional_barrier = Arc::clone(&barrier);
    let conditional = tokio::spawn(async move {
        conditional_barrier.wait().await;
        conditional_store
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::assistant(
                    "conditional",
                ))],
            )
            .await
            .unwrap()
    });

    barrier.wait().await;
    normal.await.unwrap();
    let conditional = conditional.await.unwrap();
    let verifier = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let transcript = verifier.load_transcript("session-a").await.unwrap();
    let expected_len = if matches!(conditional, SessionRevisionAppendOutcome::Appended(_)) {
        3
    } else {
        2
    };
    assert_eq!(transcript.entries.len(), expected_len);
    transcript
        .active_path_entries(&SessionLeafTarget::Default)
        .expect("serialized appends must retain one valid active chain");
}
#[tokio::test]
async fn independent_stores_leaf_move_and_conditional_append_are_linearizable() {
    let temp = tempfile::tempdir().unwrap();
    let seed = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&seed, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    let expected = seed.session_revision("session-a").await.unwrap();
    let append_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let move_store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let append_barrier = Arc::clone(&barrier);
    let append = tokio::spawn(async move {
        append_barrier.wait().await;
        append_store
            .append_entries_if_revision(
                "session-a",
                &expected,
                &[SessionAppendItem::Message(Message::assistant(
                    "conditional",
                ))],
            )
            .await
            .unwrap()
    });
    let move_barrier = Arc::clone(&barrier);
    let move_leaf = tokio::spawn(async move {
        move_barrier.wait().await;
        move_store
            .move_active_leaf("session-a", SessionLeafTarget::Root, None)
            .await
            .unwrap();
    });

    barrier.wait().await;
    let outcome = append.await.unwrap();
    move_leaf.await.unwrap();
    let verifier = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let transcript = verifier.load_transcript("session-a").await.unwrap();
    let branch_entries = transcript
        .entries
        .iter()
        .filter(|entry| entry.is_branch_entry())
        .count();
    let expected_count = if matches!(outcome, SessionRevisionAppendOutcome::Appended(_)) {
        2
    } else {
        1
    };
    assert_eq!(branch_entries, expected_count);
    assert_eq!(
        verifier
            .session_revision("session-a")
            .await
            .unwrap()
            .active_leaf,
        SessionRevisionLeaf::Root
    );
}
#[tokio::test]
async fn cached_and_cold_stores_observe_the_same_durable_revision() {
    let temp = tempfile::tempdir().unwrap();
    let cached = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&cached, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    cached.tree_snapshot("session-a").await.unwrap();
    assert!(cached.cached.lock().contains_key("session-a"));

    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    writer
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant("external"))],
        )
        .await
        .unwrap();
    let cached_revision = cached.session_revision("session-a").await.unwrap();
    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let cold_revision = cold.session_revision("session-a").await.unwrap();

    assert_eq!(cached_revision, cold_revision);
    assert_eq!(cached_revision.generation, 2);
    assert_eq!(
        cached
            .cached
            .lock()
            .get("session-a")
            .map(|session| session.generation),
        Some(2)
    );
}
#[tokio::test]
async fn cached_live_reads_refresh_after_independent_appends_and_leaf_moves() {
    let temp = tempfile::tempdir().unwrap();
    let cached = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&cached, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    cached.tree_snapshot("session-a").await.unwrap();

    let external = writer
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant("external"))],
        )
        .await
        .unwrap()
        .entry_ids
        .into_iter()
        .next()
        .unwrap();
    let transcript = cached.load_transcript("session-a").await.unwrap();
    assert_eq!(transcript.entries.len(), 2);

    writer
        .move_active_leaf("session-a", SessionLeafTarget::Root, None)
        .await
        .unwrap();
    assert_eq!(
        cached.active_leaf_target("session-a").await.unwrap(),
        SessionLeafTarget::Root
    );

    let external_target = SessionLeafTarget::Entry(external.clone());
    writer
        .move_active_leaf("session-a", external_target.clone(), None)
        .await
        .unwrap();
    let tree = cached.tree_snapshot("session-a").await.unwrap();
    assert_eq!(tree.active_leaf, SessionLeafTarget::Entry(external));

    writer
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant("tail"))],
        )
        .await
        .unwrap();
    let projection = cached
        .project_session("session-a", SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(projection.generation, 5);
    assert_eq!(
        projection
            .model_messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["root", "external", "tail"]
    );

    writer
        .move_active_leaf("session-a", SessionLeafTarget::Root, None)
        .await
        .unwrap();
    assert!(
        cached
            .load_active_path("session-a")
            .await
            .unwrap()
            .is_empty()
    );

    writer
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::user("new root"))],
        )
        .await
        .unwrap();
    let revision = cached.session_revision("session-a").await.unwrap();
    assert_eq!(revision.generation, 7);
    assert!(matches!(
        revision.active_leaf,
        SessionRevisionLeaf::Entry { .. }
    ));
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cached_reads_never_observe_partial_concurrent_appends() {
    const APPENDS: usize = 64;

    let temp = tempfile::tempdir().unwrap();
    let cached = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let writer = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    write_test_message_entry(&cached, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    cached.load_transcript("session-a").await.unwrap();

    let write_task = tokio::spawn(async move {
        for index in 0..APPENDS {
            writer
                .append_entries(
                    "session-a",
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(Message::assistant(format!(
                        "message-{index}"
                    )))],
                )
                .await
                .unwrap();
            tokio::task::yield_now().await;
        }
    });
    let read_store = cached.clone();
    let read_task = tokio::spawn(async move {
        for _ in 0..APPENDS {
            let transcript = read_store.load_transcript("session-a").await.unwrap();
            transcript
                .active_path_entries(&SessionLeafTarget::Default)
                .unwrap();
            read_store.tree_snapshot("session-a").await.unwrap();
            read_store
                .project_session("session-a", SessionLeafTarget::Default)
                .await
                .unwrap();
            tokio::task::yield_now().await;
        }
    });

    write_task.await.unwrap();
    read_task.await.unwrap();
    assert_eq!(
        cached
            .load_transcript("session-a")
            .await
            .unwrap()
            .entries
            .len(),
        APPENDS + 1
    );
    assert_eq!(
        cached
            .session_revision("session-a")
            .await
            .unwrap()
            .generation,
        u64::try_from(APPENDS + 1).unwrap()
    );
}

fn prompt_command(text: &str, status: crate::PromptCommandStatus) -> SessionAppendItem {
    SessionAppendItem::PromptCommand(crate::SessionPromptCommand {
        command_id: format!("prompt-{text}"),
        status,
        text: text.to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: Vec::new(),
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: mimir_types::PromptIntent::Fresh,
        task_intent: mimir_types::TaskIntent::Task,
        submission_key: None,
    })
}

fn queued_prompt(text: &str) -> SessionAppendItem {
    prompt_command(text, crate::PromptCommandStatus::Queued)
}

/// A completed exchange and a manual checkpoint computed at its revision.
async fn checkpoint_source(memory: &JsonlSessionStore) -> (String, SessionCompaction) {
    let request = write_test_message_entry(memory, "session-a", Message::user("request"), None)
        .await
        .unwrap();
    let answer = write_test_message_entry(
        memory,
        "session-a",
        Message::assistant("answer"),
        Some(&request),
    )
    .await
    .unwrap();
    let compaction = SessionCompaction {
        trigger: SessionCompactionTrigger::Manual,
        source_revision: memory.session_revision("session-a").await.unwrap(),
        source_boundary: answer.clone(),
        usage: mimir_types::Usage::default(),
        messages: vec![Message::user("checkpoint summary")],
    };
    (answer, compaction)
}

#[tokio::test]
async fn compaction_extends_input_queued_after_its_source() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let (_, compaction) = checkpoint_source(&memory).await;
    let source = compaction.source_revision.clone();
    // Input queued while the summary call runs, from this writer and another.
    memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[queued_prompt("first follow-up")],
        )
        .await
        .unwrap();
    JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[queued_prompt("second follow-up")],
        )
        .await
        .unwrap();

    let SessionRevisionAppendOutcome::Appended(appended) = memory
        .append_compaction("session-a", compaction)
        .await
        .unwrap()
    else {
        panic!("input queued after the source must not invalidate the checkpoint");
    };

    let projection = memory
        .project_session("session-a", SessionLeafTarget::Default)
        .await
        .unwrap();
    let checkpoint = projection.latest_compaction.as_ref().unwrap();
    assert_eq!(checkpoint.entry_id, appended.entry_ids[0]);
    assert_eq!(checkpoint.compaction.source_revision, source);
    assert_eq!(
        projection
            .model_messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        ["checkpoint summary"]
    );
    // Both requests are still pending, in submission order.
    assert_eq!(
        projection
            .pending_prompt_commands
            .iter()
            .map(|command| command.text.as_str())
            .collect::<Vec<_>>(),
        ["first follow-up", "second follow-up"]
    );
    let cold = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .project_session("session-a", SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(cold.model_messages, projection.model_messages);
    assert_eq!(
        cold.pending_prompt_commands,
        projection.pending_prompt_commands
    );
}

/// The single entry another writer appends for `change`, or `None` for the
/// cases that change the checkpoint or the tree shape instead.
fn concurrent_entry(change: &str) -> Option<SessionAppendItem> {
    use crate::PromptCommandStatus as Status;
    Some(match change {
        "model history" => SessionAppendItem::Message(Message::user("concurrent request")),
        "tool completion" => {
            let Message::ToolResult(result) =
                Message::tool_result("call-1", "bash", "test result: ok", false)
            else {
                unreachable!()
            };
            SessionAppendItem::ToolFinished(result)
        }
        "plan lifecycle" => SessionAppendItem::PlanLifecycle(crate::SessionPlanLifecycle {
            artifact: mimir_types::PlanArtifactIdentity::new(
                "plan-b",
                "session-a-plan-b",
                "Revised plan",
            ),
            status: crate::PlanLifecycleStatus::ReviewPending,
            fingerprint: String::new(),
            markdown: Some("revised".into()),
        }),
        "mode" => SessionAppendItem::Mode(SessionMode::Plan),
        "file context" => SessionAppendItem::FileContext(crate::SessionFileContextRecord {
            path: "src/lib.rs".into(),
            content_fingerprint: "sha256:abc".into(),
            source: crate::SessionFileContextSource::ReadTool,
            observed_at: "2026-06-24T12:00:00.000Z".into(),
            requires_reread: false,
        }),
        "prompt started" => prompt_command("queued", Status::Started),
        "prompt cancelled" => prompt_command("queued", Status::Cancelled),
        "prompt completed" => prompt_command("other", Status::Completed),
        "prompt errored" => prompt_command("other", Status::Errored),
        "requeued command" => queued_prompt("queued"),
        "run lifecycle" => SessionAppendItem::RunLifecycle(crate::SessionRunLifecycle {
            run_id: "run-concurrent".into(),
            status: crate::RunLifecycleStatus::Started,
            prompt_command_id: "prompt-queued".into(),
            budget_source: mimir_types::ExecutionBudgetSource::InteractiveUnbounded,
            budget_limit_ms: None,
            started_at: "2026-06-24T12:00:00.000Z".into(),
            deadline_at: None,
            finished_at: None,
            terminal_cause: None,
            consumed_ms: 0,
            model_calls: 0,
            tool_calls: 0,
            auxiliary_usage: mimir_types::Usage::default(),
        }),
        _ => return None,
    })
}

#[tokio::test]
async fn compaction_stays_stale_unless_only_new_input_was_queued() {
    let cases = [
        "model history",
        "tool completion",
        "plan lifecycle",
        "mode",
        "file context",
        "prompt started",
        "prompt cancelled",
        "prompt completed",
        "prompt errored",
        "requeued command",
        "plan handoff",
        "run lifecycle",
        "branch",
        "leaf round trip",
    ];
    for change in cases {
        let temp = tempfile::tempdir().unwrap();
        let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        let (answer, mut compaction) = checkpoint_source(&memory).await;
        // Admissible queued input first, so only the change below can reject.
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Active,
                &[queued_prompt("queued")],
            )
            .await
            .unwrap();
        // Changes arrive through a second writer, as from another process.
        let other = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
        if let Some(item) = concurrent_entry(change) {
            other
                .append_entries("session-a", SessionAppendParent::Active, &[item])
                .await
                .unwrap();
        }
        match change {
            // Only the admissible queued input precedes a handoff checkpoint.
            "plan handoff" => compaction.trigger = SessionCompactionTrigger::PlanHandoff,
            "branch" => {
                // Queued input on a sibling branch, then the user switches to it.
                other
                    .append_entries(
                        "session-a",
                        SessionAppendParent::Target(SessionLeafTarget::Entry(answer.clone())),
                        &[queued_prompt("sibling")],
                    )
                    .await
                    .unwrap();
            }
            "leaf round trip" => {
                let current = other.session_revision("session-a").await.unwrap();
                other
                    .move_active_leaf("session-a", SessionLeafTarget::Entry(answer.clone()), None)
                    .await
                    .unwrap();
                other
                    .move_active_leaf(
                        "session-a",
                        SessionLeafTarget::Entry(
                            current.active_leaf.entry_id().unwrap().to_string(),
                        ),
                        None,
                    )
                    .await
                    .unwrap();
            }
            _ => {}
        }
        let before = tokio::fs::read_to_string(memory.session_path("session-a"))
            .await
            .unwrap();
        assert!(
            matches!(
                memory
                    .append_compaction("session-a", compaction)
                    .await
                    .unwrap(),
                SessionRevisionAppendOutcome::Stale { .. }
            ),
            "{change}"
        );
        assert_eq!(
            tokio::fs::read_to_string(memory.session_path("session-a"))
                .await
                .unwrap(),
            before,
            "{change}"
        );
    }
}

#[tokio::test]
async fn goal_changes_reload_as_transcript_events_and_stay_out_of_model_context() {
    use mimir_types::{
        GoalCause, GoalCompletion, GoalController, GoalCriterion, GoalEvent, GoalPhase, GoalTerms,
        GoalVerdict,
    };
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .checkpoint("goal", &[Message::user("ship it")], &[])
        .await
        .unwrap();
    let criteria = || {
        vec![
            GoalCriterion::unmet("Partial file survives"),
            GoalCriterion::unmet("Hub suite passes"),
        ]
    };
    let judged = |evidence: [Option<&str>; 2]| {
        criteria()
            .into_iter()
            .zip(evidence)
            .map(|(criterion, evidence)| GoalCriterion {
                evidence: evidence.map(Into::into),
                ..criterion
            })
            .collect::<Vec<_>>()
    };
    let completion = || GoalCompletion {
        checklist: Vec::new(),
        limitations: None,
        completed_at: "2026-09-28T10:30:00Z".into(),
    };
    let terms = |max| {
        GoalTerms::new(
            "ship it",
            ["Partial file survives".into(), "Hub suite passes".into()],
            std::num::NonZeroU32::new(max),
        )
        .unwrap()
    };
    let controller = GoalController::new(mimir_types::GoalRecord {
        id: mimir_types::GoalId::new("goal-events"),
        revision: 1,
        objective: "ship it".into(),
        done_when: criteria(),
        phase: GoalPhase::Active,
        cause: GoalCause::Started,
        reason: None,
        review_gap: None,
        work_rounds_started: 1,
        max_rounds: std::num::NonZeroU32::new(3),
        completion: None,
        started_at: "2026-09-28T10:00:00Z".into(),
        alternative: None,
        accepted_alternatives: Vec::new(),
    });
    let revision = || controller.snapshot().unwrap().revision;
    let gap = |evidence| GoalVerdict::new(judged(evidence), Some("run the hub suite".into()));
    controller.start_round(revision()).unwrap();
    controller
        .review(
            revision(),
            gap([Some("test_partial_kept passed"), None]),
            completion(),
        )
        .unwrap();
    controller
        .review(revision(), gap([Some("still passes"), None]), completion())
        .unwrap();
    controller.edit(revision(), terms(3)).unwrap();
    controller
        .pause(revision(), GoalCause::UserPaused, None)
        .unwrap();
    controller.resume(revision()).unwrap();
    controller
        .ask_user(
            revision(),
            mimir_types::GoalStop::Block,
            "needs a token".into(),
            Some("Test against the public mirror".into()),
        )
        .unwrap();
    controller.accept_alternative(revision()).unwrap();
    controller
        .pause(revision(), GoalCause::RoundLimit, None)
        .unwrap();
    controller.edit(revision(), terms(4)).unwrap();
    controller.resume(revision()).unwrap();
    let verdict = GoalVerdict::new(judged([Some("kept"), Some("9 passed")]), None);
    controller
        .review(revision(), verdict, completion())
        .unwrap();
    controller.clear(revision()).unwrap();
    memory
        .append_goal_changes(
            "goal",
            &mimir_types::GoalContext::with_controller(
                mimir_types::GoalId::new("goal-events"),
                controller,
            ),
        )
        .await
        .unwrap();
    drop(memory);

    let restored = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app")
        .project_session("goal", SessionLeafTarget::Default)
        .await
        .unwrap();
    let events = restored
        .display_items
        .iter()
        .filter_map(|entry| match &entry.item {
            SessionDisplayItem::Goal(goal) => Some((goal.event, goal.change.newly_met.clone())),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        events,
        [
            (GoalEvent::Started, vec![]),
            (GoalEvent::CriteriaMet, vec![0]),
            (GoalEvent::Edited, vec![]),
            (GoalEvent::Paused, vec![]),
            (GoalEvent::Resumed, vec![]),
            (GoalEvent::Blocked, vec![]),
            (GoalEvent::AlternativeAccepted, vec![]),
            (GoalEvent::RoundLimit, vec![]),
            (GoalEvent::Edited, vec![]),
            (GoalEvent::Resumed, vec![]),
            (GoalEvent::Verified, vec![1]),
            (GoalEvent::Cleared, vec![]),
        ]
    );
    assert!(
        restored
            .display_items
            .iter()
            .all(|entry| match &entry.item {
                SessionDisplayItem::Goal(goal) => goal.at.starts_with("20"),
                _ => true,
            })
    );
    assert_eq!(restored.model_messages, [Message::user("ship it")]);
}
