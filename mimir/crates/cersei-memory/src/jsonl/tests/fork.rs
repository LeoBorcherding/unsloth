use super::super::*;
use super::support::*;
use crate::{SessionBranchSummary, SessionCompaction, SessionCompactionTrigger};
use cersei_types::SelectedMode;
use serde_json::json;

#[tokio::test]
async fn load_returns_latest_active_path_by_default() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    let content = [
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "session-a",
            "timestamp": "2026-06-02T08:23:48.917Z",
            "cwd": "/workspace/app"
        }),
        json!({
            "type": "message",
            "id": "root",
            "parentId": null,
            "timestamp": "2026-06-02T08:23:49.000Z",
            "payload": Message::user("root")
        }),
        json!({
            "type": "message",
            "id": "old-leaf",
            "parentId": "root",
            "timestamp": "2026-06-02T08:23:50.000Z",
            "payload": Message::assistant("old")
        }),
        json!({
            "type": "message",
            "id": "new-leaf",
            "parentId": "root",
            "timestamp": "2026-06-02T08:23:51.000Z",
            "payload": Message::assistant("new")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    tokio::fs::write(&path, format!("{content}\n"))
        .await
        .unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let messages = memory.load("session-a").await.unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].display_text(), "root");
    assert_eq!(messages[1].display_text(), "new");
    let transcript = memory.load_transcript("session-a").await.unwrap();
    assert_eq!(transcript.entries[0].id(), "root");
    assert_eq!(transcript.entries[1].id(), "old-leaf");
    assert_eq!(transcript.entries[2].id(), "new-leaf");
}
#[tokio::test]
async fn set_active_leaf_replays_selected_branch_only() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("session-a.jsonl");
    let content = [
        json!({
            "type": "session",
            "version": TREE_SESSION_VERSION,
            "id": "session-a",
            "timestamp": "2026-06-02T08:23:48.917Z",
            "cwd": "/workspace/app"
        }),
        json!({
            "type": "message",
            "id": "root",
            "parentId": null,
            "timestamp": "2026-06-02T08:23:49.000Z",
            "payload": Message::user("root")
        }),
        json!({
            "type": "message",
            "id": "old-leaf",
            "parentId": "root",
            "timestamp": "2026-06-02T08:23:50.000Z",
            "payload": Message::assistant("old")
        }),
        json!({
            "type": "message",
            "id": "new-leaf",
            "parentId": "root",
            "timestamp": "2026-06-02T08:23:51.000Z",
            "payload": Message::assistant("new")
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    tokio::fs::write(&path, format!("{content}\n"))
        .await
        .unwrap();

    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    memory
        .set_active_leaf_target(
            "session-a",
            SessionLeafTarget::Entry("old-leaf".to_string()),
        )
        .await
        .unwrap();

    let messages = memory.load("session-a").await.unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].display_text(), "root");
    assert_eq!(messages[1].display_text(), "old");
}
#[tokio::test]
async fn user_selection_targets_its_parent_and_preserves_exact_text() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let root = write_test_message_entry(&memory, "session-a", Message::user("earlier"), None)
        .await
        .unwrap();
    let parent = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("earlier response"),
        Some(&root),
    )
    .await
    .unwrap();
    let request = "Investigate this bug\n\nPreserve formatting.";
    let user =
        write_test_message_entry(&memory, "session-a", Message::user(request), Some(&parent))
            .await
            .unwrap();

    let selection = memory
        .resolve_session_selection("session-a", &user)
        .await
        .unwrap();

    assert_eq!(selection.target_leaf, SessionLeafTarget::Entry(parent));
    assert_eq!(selection.editor_text.as_deref(), Some(request));
}
#[tokio::test]
async fn assistant_selection_targets_the_selected_response_without_editor_text() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let user = write_test_message_entry(
        &memory,
        "session-a",
        Message::user("Investigate this bug"),
        None,
    )
    .await
    .unwrap();
    let assistant = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("Here is the result"),
        Some(&user),
    )
    .await
    .unwrap();

    let selection = memory
        .resolve_session_selection("session-a", &assistant)
        .await
        .unwrap();

    assert_eq!(selection.target_leaf, SessionLeafTarget::Entry(assistant));
    assert_eq!(selection.editor_text, None);
}
#[tokio::test]
async fn tool_result_selection_targets_the_result_without_editor_text() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let user =
        write_test_message_entry(&memory, "session-a", Message::user("Run the checks"), None)
            .await
            .unwrap();
    let assistant = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("Running them now"),
        Some(&user),
    )
    .await
    .unwrap();
    let tool_result = write_test_message_entry(
        &memory,
        "session-a",
        Message::tool_result("call-1", "shell", "all tests passed", false),
        Some(&assistant),
    )
    .await
    .unwrap();

    let selection = memory
        .resolve_session_selection("session-a", &tool_result)
        .await
        .unwrap();

    assert_eq!(selection.target_leaf, SessionLeafTarget::Entry(tool_result));
    assert_eq!(selection.editor_text, None);
}
#[tokio::test]
async fn queued_prompt_command_selection_restores_the_command_text() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let user =
        write_test_message_entry(&memory, "session-a", Message::user("Initial request"), None)
            .await
            .unwrap();
    let assistant = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("Still working"),
        Some(&user),
    )
    .await
    .unwrap();
    let command = crate::SessionPromptCommand {
        command_id: "prompt-live".to_string(),
        status: crate::PromptCommandStatus::Queued,
        text: "Steer the active task".to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: Vec::new(),
        images: Vec::new(),
        prompt_intent: cersei_types::PromptIntent::RealtimeFollowUp,
        task_intent: cersei_types::TaskIntent::AutoRoute,
    };
    let command_entry = first_test_entry_id(
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Target(SessionLeafTarget::entry(&assistant)),
                &[SessionAppendItem::PromptCommand(command.clone())],
            )
            .await
            .unwrap(),
    )
    .unwrap();

    let selection = memory
        .resolve_session_selection("session-a", &command_entry)
        .await
        .unwrap();

    assert_eq!(selection.target_leaf, SessionLeafTarget::Entry(assistant));
    assert_eq!(
        selection.editor_text.as_deref(),
        Some(command.text.as_str())
    );
}
#[tokio::test]
async fn fork_writes_selected_path_and_exact_origin() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let root = write_test_message_entry(&memory, "source", Message::user("root"), None)
        .await
        .unwrap();
    let _old_leaf =
        write_test_message_entry(&memory, "source", Message::assistant("old"), Some(&root))
            .await
            .unwrap();
    let current = memory.load("source").await.unwrap();
    memory
        .checkpoint(
            "source",
            &current,
            &[SessionFileContextRecord {
                path: "/workspace/app/src/lib.rs".to_string(),
                content_fingerprint: "hash-a".to_string(),
                source: crate::SessionFileContextSource::FileMentioned,
                observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                requires_reread: false,
            }],
        )
        .await
        .unwrap();
    let context = memory
        .load_transcript("source")
        .await
        .unwrap()
        .default_leaf_id()
        .unwrap();
    let _new_leaf =
        write_test_message_entry(&memory, "source", Message::assistant("new"), Some(&root))
            .await
            .unwrap();

    memory
        .fork(
            "source",
            &context,
            "target",
            SessionLeafTarget::Entry(context.clone()),
        )
        .await
        .unwrap();

    let messages = memory.load("target").await.unwrap();
    let transcript = memory.load_transcript("target").await.unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].display_text(), "root");
    assert_eq!(messages[1].display_text(), "old");
    assert!(
        transcript
            .entries
            .iter()
            .any(|entry| entry.file_context().is_some())
    );
    assert_eq!(
        transcript.default_leaf_id().as_deref(),
        Some(context.as_str())
    );

    assert_eq!(
        transcript
            .header
            .as_ref()
            .and_then(|header| header.origin.as_ref()),
        Some(&SessionForkOrigin {
            session_id: "source".to_string(),
            entry_id: context,
        })
    );
}
#[tokio::test]
async fn fork_preserves_typed_tool_output_projection_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let root = write_test_message_entry(&memory, "source", Message::user("run command"), None)
        .await
        .unwrap();
    let assistant = write_test_message_entry(
        &memory,
        "source",
        Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
            id: "tool-1".to_string(),
            name: "shell".to_string(),
            arguments: json!({ "command": "printf lots" }),
            provider_data: serde_json::Value::Null,

            provider_metadata: cersei_types::ProviderMetadata::default(),
        }]),
        Some(&root),
    )
    .await
    .unwrap();
    let projection = json!({
        "display_fallback": "rich raw output",
        "display_availability": "persisted",
        "raw_artifact": {
            "path": "artifacts/tool-output/ab/hash.txt",
            "sha256": "hash",
            "bytes": 123_456
        },
        "reductions": [{
            "kind": "semantic_shell",
            "strategy": "cargo_test",
            "detail": "cargo test",
            "original_bytes": 123_456,
            "reduced_bytes": 128,
            "lossy": true
        }],
        "retention": {
            "shell": null,
            "source_reads": [],
            "file_changes": [],
            "retrieval": null,
            "failure": {
                "is_error": false,
                "retry_policy": "retryable",
                "critical_lines": []
            },
        }
    });
    let tool_result = write_test_message_entry(
        &memory,
        "source",
        Message::tool_result_with_details(
            "tool-1",
            "shell",
            cersei_types::ToolResultContent::Text("summary plus pointer".to_string()),
            false,
            json!({ "tool_output_projection": projection.clone() }),
        ),
        Some(&assistant),
    )
    .await
    .unwrap();

    memory
        .fork(
            "source",
            &tool_result,
            "target",
            SessionLeafTarget::Entry(tool_result.clone()),
        )
        .await
        .unwrap();

    let messages = memory.load("target").await.unwrap();
    let stored_projection = messages
        .iter()
        .filter_map(Message::as_tool_result)
        .find(|result| result.tool_call_id == "tool-1")
        .map(|result| result.details["tool_output_projection"].clone())
        .expect("typed tool output projection should be present");

    assert_eq!(stored_projection, projection);
}
#[tokio::test]
async fn fork_preserves_compaction_entry() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    write_test_message_entry(&memory, "source", Message::user("old request"), None)
        .await
        .unwrap();
    write_test_message_entry(&memory, "source", Message::assistant("old answer"), None)
        .await
        .unwrap();
    let kept = write_test_message_entry(&memory, "source", Message::user("kept request"), None)
        .await
        .unwrap();
    let revision = memory.session_revision("source").await.unwrap();

    let compaction = write_test_compaction_entry(
        &memory,
        "source",
        SessionCompaction {
            trigger: SessionCompactionTrigger::Automatic,
            source_revision: revision,
            source_boundary: kept.clone(),
            messages: vec![
                Message::user("summary of old request"),
                Message::user("kept request"),
            ],
        },
        None,
    )
    .await
    .unwrap();

    memory
        .fork(
            "source",
            &compaction,
            "target",
            SessionLeafTarget::Entry(compaction.clone()),
        )
        .await
        .unwrap();

    let messages = memory.load("target").await.unwrap();
    let transcript = memory.load_transcript("target").await.unwrap();
    let stored = tokio::fs::read_to_string(temp.path().join("target.jsonl"))
        .await
        .unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].display_text(), "summary of old request");
    assert_eq!(messages[1].display_text(), "kept request");
    assert_eq!(transcript.entries.len(), 4);
    assert_eq!(transcript.entries[3].id(), compaction);
    assert_eq!(stored.matches("\"type\":\"message\"").count(), 3);
    assert_eq!(stored.matches("\"type\":\"compaction\"").count(), 1);
    assert!(!stored.contains("retainedEntryId"));
}
#[tokio::test]
async fn fork_preserves_summary_with_external_source_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let root = write_test_message_entry(&memory, "source", Message::user("root"), None)
        .await
        .unwrap();
    let abandoned = write_test_message_entry(
        &memory,
        "source",
        Message::assistant("abandoned"),
        Some(&root),
    )
    .await
    .unwrap();
    let summary = write_test_branch_summary_entry(
        &memory,
        "source",
        SessionBranchSummary {
            summary: "[BRANCH_SUMMARY]\nabandoned branch context".to_string(),
            source_leaf_id: abandoned,
            target_leaf_id: Some(root.clone()),
            message_count: 1,
            custom_prompt: None,
        },
        SessionLeafTarget::Entry(root),
    )
    .await
    .unwrap();

    memory
        .fork(
            "source",
            &summary,
            "target",
            SessionLeafTarget::Entry(summary.clone()),
        )
        .await
        .unwrap();

    let messages = memory.load("target").await.unwrap();
    let transcript = memory.load_transcript("target").await.unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].display_text(), "root");
    assert_eq!(
        messages[1].display_text(),
        "[BRANCH_SUMMARY]\nabandoned branch context"
    );
    assert_eq!(
        transcript.entries.last().map(SessionEntry::id),
        Some(summary.as_str())
    );
}
#[tokio::test]
async fn fork_rejects_existing_target_session() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let source = write_test_message_entry(&memory, "source", Message::user("root"), None)
        .await
        .unwrap();

    write_test_message_entry(&memory, "target", Message::user("existing"), None)
        .await
        .unwrap();

    let error = memory
        .fork("source", &source, "target", SessionLeafTarget::Default)
        .await
        .expect_err("branch target collision should be rejected");

    assert!(error.to_string().contains("already exists"));
    let messages = memory.load("target").await.unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].display_text(), "existing");
}
#[tokio::test]
async fn fork_rejects_missing_source() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let error = memory
        .fork(
            "missing",
            "missing-entry",
            "target",
            SessionLeafTarget::Default,
        )
        .await
        .expect_err("missing source should be rejected");

    assert!(error.to_string().contains("does not exist"));
    assert!(!temp.path().join("target.jsonl").exists());
}
#[tokio::test]
async fn active_leaf_selection_persists_across_store_reload() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    let root = write_test_message_entry(&memory, "session-a", Message::user("root"), None)
        .await
        .unwrap();
    write_test_message_entry(&memory, "session-a", Message::assistant("new branch"), None)
        .await
        .unwrap();
    memory
        .set_active_leaf_target("session-a", SessionLeafTarget::Entry(root.clone()))
        .await
        .unwrap();

    let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    assert_eq!(
        reloaded.active_leaf_target("session-a").await.unwrap(),
        SessionLeafTarget::Entry(root)
    );
    let messages = reloaded.load("session-a").await.unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].display_text(), "root");
    let transcript = reloaded.load_transcript("session-a").await.unwrap();
    assert!(
        transcript
            .entries
            .iter()
            .any(|entry| entry.active_leaf_target().is_some())
    );
}
#[tokio::test]
async fn active_leaf_selection_advances_to_appended_descendant_on_reload() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");

    memory
        .checkpoint(
            "session-a",
            &[Message::user("plan"), Message::assistant("draft")],
            &[],
        )
        .await
        .unwrap();
    let selected_leaf = memory
        .load_transcript("session-a")
        .await
        .unwrap()
        .default_leaf_id()
        .unwrap();
    memory
        .set_active_leaf_target("session-a", SessionLeafTarget::Entry(selected_leaf))
        .await
        .unwrap();
    write_test_message_entry(&memory, "session-a", Message::user("continue"), None)
        .await
        .unwrap();
    let selection_id = write_test_selected_mode_entry(
        &memory,
        "session-a",
        SelectedMode::new(
            cersei_types::TurnMode::Plan,
            cersei_types::ModeSelectionOrigin::Requested,
        ),
    )
    .await
    .unwrap();

    let reloaded = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let messages = reloaded.load("session-a").await.unwrap();

    assert_eq!(
        reloaded.active_leaf_target("session-a").await.unwrap(),
        SessionLeafTarget::Entry(selection_id)
    );
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[2].display_text(), "continue");
    reloaded
        .checkpoint(
            "session-a",
            &[
                Message::user("plan"),
                Message::assistant("draft"),
                Message::user("continue"),
                Message::assistant("continued"),
            ],
            &[],
        )
        .await
        .expect("checkpoint should append to descendant selected after active leaf marker");
}

#[tokio::test]
async fn fork_finalize_failure_removes_target_and_preserves_source() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let source_entry = write_test_message_entry(
        &memory,
        "session-a",
        Message::user("source remains durable"),
        None,
    )
    .await
    .unwrap();
    let source_path = memory.session_path("session-a");
    let source_before = tokio::fs::read(&source_path).await.unwrap();
    let source_revision = memory.session_revision("session-a").await.unwrap();

    memory.inject_mutation_fault(TestMutationFault::Finalize);
    let error = memory
        .fork(
            "session-a",
            &source_entry,
            "session-b",
            SessionLeafTarget::Entry(source_entry.clone()),
        )
        .await
        .expect_err("injected fork finalization failure should roll back the target");

    assert_eq!(
        error.to_string(),
        format!("Configuration error: {INJECTED_FINALIZE_ERROR}")
    );
    assert_eq!(tokio::fs::read(source_path).await.unwrap(), source_before);
    assert_eq!(
        memory.session_revision("session-a").await.unwrap(),
        source_revision
    );
    assert!(!memory.session_path("session-b").exists());
    assert!(!memory.cached.lock().contains_key("session-b"));
}
