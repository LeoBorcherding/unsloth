use super::super::*;
use super::support::*;
use crate::{
    RunLifecycleStatus, SessionBranchSummary, SessionCompaction, SessionCompactionTrigger,
    SessionPromptCommand, SessionRunLifecycle,
};
use mimir_types::{
    ExecutionBudgetSource, ExecutionTerminalCause, PromptIntent, SelectedMode, TaskIntent,
};
use serde_json::json;

struct LifecycleSelectionFixture {
    command_text: String,
    user_id: String,
    assistant_id: String,
    tool_result_id: String,
    system_id: String,

    compaction_id: String,
    branch_summary_id: String,

    hidden_state_id: String,
    terminal_run_id: String,
}

#[expect(
    clippy::too_many_lines,
    reason = "one production-shaped fixture covers the complete selectable-entry matrix"
)]
async fn lifecycle_selection_fixture(memory: &JsonlSessionStore) -> LifecycleSelectionFixture {
    let command_text = "Investigate the lifecycle-shaped branch".to_string();
    let command = SessionPromptCommand {
        command_id: "prompt-selection".to_string(),
        status: PromptCommandStatus::Started,
        text: command_text.clone(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: Vec::new(),
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: PromptIntent::Fresh,
        task_intent: TaskIntent::AutoRoute,
        submission_key: None,
    };
    let started_run = SessionRunLifecycle {
        run_id: "run-selection".to_string(),
        status: RunLifecycleStatus::Started,
        prompt_command_id: command.command_id.clone(),
        budget_source: ExecutionBudgetSource::InteractiveUnbounded,
        budget_limit_ms: None,
        started_at: "2026-06-24T12:00:00.000Z".to_string(),
        deadline_at: None,
        finished_at: None,
        terminal_cause: None,
        consumed_ms: 0,
        model_calls: 0,
        tool_calls: 0,
        auxiliary_usage: mimir_types::Usage::default(),
    };
    let mut completed_run = started_run.clone();
    completed_run.status = RunLifecycleStatus::Completed;
    completed_run.finished_at = Some("2026-06-24T12:00:05.000Z".to_string());
    completed_run.terminal_cause = Some(ExecutionTerminalCause::Completed);
    completed_run.consumed_ms = 5_000;
    completed_run.model_calls = 1;
    completed_run.tool_calls = 1;
    let mut completed_command = command.clone();
    completed_command.status = PromptCommandStatus::Completed;

    let outcome = memory
        .append_entries(
            "session-a",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user(command_text.clone())),
                SessionAppendItem::PromptCommand(command),
                SessionAppendItem::RunLifecycle(started_run),
                SessionAppendItem::Message(Message::assistant("assistant result")),
                SessionAppendItem::Message(Message::tool_result(
                    "call-selection",
                    "shell",
                    "tool result",
                    false,
                )),
                SessionAppendItem::Message(Message::system("system boundary")),
                SessionAppendItem::RunLifecycle(completed_run),
                SessionAppendItem::PromptCommand(completed_command),
            ],
        )
        .await
        .expect("realistic lifecycle fixture should append");
    assert_eq!(outcome.entry_ids.len(), 8);

    let revision = memory
        .session_revision("session-a")
        .await
        .expect("fixture revision should load");
    let compaction_id = write_test_compaction_entry(
        memory,
        "session-a",
        SessionCompaction {
            trigger: SessionCompactionTrigger::Manual,
            source_revision: revision,
            source_boundary: outcome.entry_ids[5].clone(),
            usage: mimir_types::Usage::default(),
            messages: vec![Message::user("checkpoint context")],
        },
        None,
    )
    .await
    .expect("lifecycle-shaped compaction should append");
    let branch_summary_id = write_test_branch_summary_entry(
        memory,
        "session-a",
        SessionBranchSummary {
            summary: "abandoned branch facts".to_string(),
            source_leaf_id: outcome.entry_ids[6].clone(),
            target_leaf_id: Some(compaction_id.clone()),
            message_count: 2,
            custom_prompt: None,
            usage: mimir_types::Usage::default(),
        },
        SessionLeafTarget::Entry(compaction_id.clone()),
    )
    .await
    .expect("lifecycle-shaped branch summary should append");

    let hidden_state_id = write_test_selected_mode_entry(
        memory,
        "session-a",
        SelectedMode::new(
            mimir_types::TurnMode::Plan,
            mimir_types::ModeSelectionOrigin::Requested,
        ),
    )
    .await
    .expect("hidden branch state should append");

    LifecycleSelectionFixture {
        command_text,
        user_id: outcome.entry_ids[0].clone(),
        assistant_id: outcome.entry_ids[3].clone(),
        tool_result_id: outcome.entry_ids[4].clone(),
        system_id: outcome.entry_ids[5].clone(),

        compaction_id,
        branch_summary_id,

        hidden_state_id,
        terminal_run_id: outcome.entry_ids[6].clone(),
    }
}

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
        .move_active_leaf(
            "session-a",
            SessionLeafTarget::Entry("old-leaf".to_string()),
            None,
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
async fn selectable_non_user_entries_ignore_hidden_lifecycle_ancestors() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let fixture = lifecycle_selection_fixture(&memory).await;

    for selected_entry_id in [
        &fixture.assistant_id,
        &fixture.tool_result_id,
        &fixture.system_id,
        &fixture.compaction_id,
        &fixture.branch_summary_id,
    ] {
        let selection = memory
            .resolve_session_selection("session-a", selected_entry_id)
            .await
            .expect("selectable entry should resolve");

        assert_eq!(selection.selected_entry_id, selected_entry_id.as_str());
        assert_eq!(
            selection.target_leaf,
            SessionLeafTarget::Entry(selected_entry_id.clone()),
            "the exact highlighted non-user entry must remain the continuation leaf"
        );
        assert_eq!(selection.editor_text, None);
    }
}

#[tokio::test]
async fn tool_result_selection_keeps_a_complete_parallel_round() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path().canonicalize().unwrap(), "/workspace/app");

    write_test_message_entry(
        &memory,
        "complete-round",
        Message::user("inspect files"),
        None,
    )
    .await
    .unwrap();
    write_test_message_entry(
        &memory,
        "incomplete-round",
        Message::user("inspect files"),
        None,
    )
    .await
    .unwrap();
    let calls = Message::assistant_blocks(
        ["read-a", "read-b", "read-c"]
            .into_iter()
            .map(|id| mimir_types::ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: id.to_string(),
                name: "read_file".to_string(),
                arguments: json!({ "paths": [format!("{id}.rs")] }),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            })
            .collect(),
    );
    let complete = memory
        .append_entries(
            "complete-round",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(calls.clone()),
                SessionAppendItem::Message(Message::tool_result("read-a", "read_file", "a", false)),
                SessionAppendItem::Message(Message::tool_result("read-b", "read_file", "b", true)),
                SessionAppendItem::Message(Message::tool_result("read-c", "read_file", "c", false)),
            ],
        )
        .await
        .unwrap();

    for selected in &complete.entry_ids[1..] {
        let selection = memory
            .resolve_session_selection("complete-round", selected)
            .await
            .unwrap();
        assert_eq!(selection.selected_entry_id, *selected);
        assert_eq!(
            selection.target_leaf,
            SessionLeafTarget::Entry(complete.entry_ids[3].clone())
        );
    }

    let single = memory
        .append_entries(
            "single-round",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::assistant_blocks(vec![
                    calls.get_tool_call_blocks()[0].clone(),
                ])),
                SessionAppendItem::Message(Message::tool_result("read-a", "read_file", "a", false)),
            ],
        )
        .await
        .unwrap();
    let single_result = &single.entry_ids[1];
    let selection = memory
        .resolve_session_selection("single-round", single_result)
        .await
        .unwrap();
    assert_eq!(
        selection.target_leaf,
        SessionLeafTarget::Entry(single_result.clone())
    );

    let incomplete = memory
        .append_entries(
            "incomplete-round",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(calls),
                SessionAppendItem::Message(Message::tool_result("read-a", "read_file", "a", false)),
            ],
        )
        .await
        .unwrap();
    let selected = &incomplete.entry_ids[1];
    let selection = memory
        .resolve_session_selection("incomplete-round", selected)
        .await
        .unwrap();
    assert_eq!(
        selection.target_leaf,
        SessionLeafTarget::Entry(selected.clone())
    );
}

#[tokio::test]
async fn tool_result_selection_does_not_cross_ambiguous_result_branches() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path().canonicalize().unwrap(), "/workspace/app");
    let root = write_test_message_entry(
        &memory,
        "ambiguous-round",
        Message::user("inspect files"),
        None,
    )
    .await
    .unwrap();
    let calls = Message::assistant_blocks(
        ["read-a", "read-b"]
            .into_iter()
            .map(|id| mimir_types::ContentBlock::ToolCall {
                raw_arguments: None,
                invocation: None,
                id: id.to_string(),
                name: "read_file".to_string(),
                arguments: json!({}),
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            })
            .collect(),
    );
    let assistant = write_test_message_entry(&memory, "ambiguous-round", calls, Some(&root))
        .await
        .unwrap();
    let first = write_test_message_entry(
        &memory,
        "ambiguous-round",
        Message::tool_result("read-a", "read_file", "a", false),
        Some(&assistant),
    )
    .await
    .unwrap();
    let second = write_test_message_entry(
        &memory,
        "ambiguous-round",
        Message::tool_result("read-b", "read_file", "b", false),
        Some(&assistant),
    )
    .await
    .unwrap();

    for selected in [first, second] {
        let selection = memory
            .resolve_session_selection("ambiguous-round", &selected)
            .await
            .unwrap();
        assert_eq!(selection.selected_entry_id, selected);
        assert_eq!(selection.target_leaf, SessionLeafTarget::Entry(selected));
    }
}

#[tokio::test]
async fn stream_rewind_crosses_persisted_assistant_and_tool_entries_to_run_prompt() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let fixture = lifecycle_selection_fixture(&memory).await;

    for active_entry_id in [&fixture.assistant_id, &fixture.tool_result_id] {
        let selection = memory
            .resolve_stream_rewind_selection("session-a", active_entry_id)
            .await
            .expect("active run entry should resolve through its prompt command");

        assert_eq!(selection.target_leaf, SessionLeafTarget::Root);
        assert_eq!(
            selection.editor_text.as_deref(),
            Some(fixture.command_text.as_str())
        );
    }
}

#[tokio::test]
async fn hidden_terminal_lifecycle_selection_restores_its_prompt_command() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let fixture = lifecycle_selection_fixture(&memory).await;

    let selection = memory
        .resolve_session_selection("session-a", &fixture.terminal_run_id)
        .await
        .expect("hidden lifecycle entry should resolve through its prompt command");

    assert_eq!(selection.target_leaf, SessionLeafTarget::Root);
    assert_eq!(
        selection.editor_text.as_deref(),
        Some(fixture.command_text.as_str())
    );
}

#[tokio::test]
async fn hidden_non_lifecycle_state_does_not_inherit_prompt_rewind_semantics() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let fixture = lifecycle_selection_fixture(&memory).await;

    let selection = memory
        .resolve_session_selection("session-a", &fixture.hidden_state_id)
        .await
        .expect("hidden branch state should remain a valid exact target");

    assert_eq!(selection.selected_entry_id, fixture.hidden_state_id);
    assert_eq!(
        selection.target_leaf,
        SessionLeafTarget::Entry(selection.selected_entry_id.clone())
    );
    assert_eq!(selection.editor_text, None);
}

#[tokio::test]
async fn root_user_selection_restores_exact_text_over_empty_context() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let fixture = lifecycle_selection_fixture(&memory).await;

    let selection = memory
        .resolve_session_selection("session-a", &fixture.user_id)
        .await
        .expect("root user entry should resolve");

    assert_eq!(selection.target_leaf, SessionLeafTarget::Root);
    assert_eq!(
        selection.editor_text.as_deref(),
        Some(fixture.command_text.as_str())
    );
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
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: mimir_types::PromptIntent::RealtimeFollowUp,
        task_intent: mimir_types::TaskIntent::AutoRoute,
        submission_key: None,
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
async fn cancelled_prompt_user_selection_rewinds_before_the_command_marker() {
    let temp = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let assistant = write_test_message_entry(
        &memory,
        "session-a",
        Message::assistant("Earlier context"),
        None,
    )
    .await
    .unwrap();
    let text = "[Image #1] inspect this screenshot";
    let command = crate::SessionPromptCommand {
        command_id: "prompt-cancelled".to_string(),
        status: crate::PromptCommandStatus::Cancelled,
        text: text.to_string(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: Vec::new(),
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: mimir_types::PromptIntent::Fresh,
        task_intent: mimir_types::TaskIntent::AutoRoute,
        submission_key: None,
    };
    let command_entry = first_test_entry_id(
        memory
            .append_entries(
                "session-a",
                SessionAppendParent::Target(SessionLeafTarget::entry(&assistant)),
                &[SessionAppendItem::PromptCommand(command)],
            )
            .await
            .unwrap(),
    )
    .unwrap();
    let user = write_test_message_entry(
        &memory,
        "session-a",
        Message::user(text),
        Some(&command_entry),
    )
    .await
    .unwrap();

    let selection = memory
        .resolve_session_selection("session-a", &user)
        .await
        .unwrap();

    assert_eq!(selection.target_leaf, SessionLeafTarget::Entry(assistant));
    assert_eq!(selection.editor_text.as_deref(), Some(text));
}
#[tokio::test]
async fn queued_follow_up_user_selection_rewinds_before_the_queue_marker() {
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
        plugin_notices: Vec::new(),
        images: Vec::new(),
        prompt_intent: mimir_types::PromptIntent::RealtimeFollowUp,
        task_intent: mimir_types::TaskIntent::AutoRoute,
        submission_key: None,
    };
    let queued = first_test_entry_id(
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
    let echoed_user = write_test_message_entry(
        &memory,
        "session-a",
        Message::user(command.text.clone()),
        Some(&queued),
    )
    .await
    .unwrap();

    let selection = memory
        .resolve_session_selection("session-a", &echoed_user)
        .await
        .unwrap();

    assert_eq!(
        selection.target_leaf,
        SessionLeafTarget::Entry(assistant),
        "editing a queued follow-up must branch before its queue marker"
    );
    assert_eq!(
        selection.editor_text.as_deref(),
        Some(command.text.as_str())
    );
    let projection = memory
        .project_session("session-a", selection.target_leaf)
        .await
        .unwrap();
    assert!(
        projection.pending_prompt_commands.is_empty(),
        "the selected prompt must not remain queued and auto-run"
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
        Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "tool-1".to_string(),
            name: "shell".to_string(),
            arguments: json!({ "command": "printf lots" }),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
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
            mimir_types::ToolResultContent::Text("summary plus pointer".to_string()),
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
            usage: mimir_types::Usage::default(),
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
            usage: mimir_types::Usage::default(),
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
        .move_active_leaf("session-a", SessionLeafTarget::Entry(root.clone()), None)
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
        .move_active_leaf("session-a", SessionLeafTarget::Entry(selected_leaf), None)
        .await
        .unwrap();
    write_test_message_entry(&memory, "session-a", Message::user("continue"), None)
        .await
        .unwrap();
    let selection_id = write_test_selected_mode_entry(
        &memory,
        "session-a",
        SelectedMode::new(
            mimir_types::TurnMode::Plan,
            mimir_types::ModeSelectionOrigin::Requested,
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
