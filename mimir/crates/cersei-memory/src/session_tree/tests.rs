use super::*;
use crate::session_tree::validate::validate_canonical_transcript;
use cersei_types::{
    Message, ModeSelection, PlanArtifactRef, PromptCommandSubagentCompletion, PromptIntent, Role,
    SubagentRunStatus, TaskIntent,
};

fn message_entry(id: &str, parent_id: Option<&str>, message: Message) -> SessionEntry {
    SessionEntry::new_message(
        id.to_string(),
        parent_id.map(ToString::to_string),
        format!("2026-06-24T12:00:{id}.000Z"),
        message,
    )
}

fn transcript(entries: Vec<SessionEntry>) -> SessionTranscript {
    SessionTranscript {
        header: None,
        entries,
        path: None,
    }
}

fn plan_lifecycle_entry(
    id: &str,
    parent_id: Option<&str>,
    status: PlanLifecycleStatus,
) -> SessionEntry {
    SessionEntry::new_plan_lifecycle(
        id.to_string(),
        parent_id.map(ToString::to_string),
        format!("2026-06-24T12:00:{id}.000Z"),
        SessionPlanLifecycle {
            artifact: PlanArtifactRef::new("plan-1", ".mimir/plans/plan-1.md", "plan-1", "plan 1"),
            status,
            source_tool_id: Some("tool-1".to_string()),
        },
    )
}

fn prompt_command_entry(
    id: &str,
    parent_id: Option<&str>,
    command_id: &str,
    status: PromptCommandStatus,
) -> SessionEntry {
    SessionEntry::new_prompt_command(
        id.to_string(),
        parent_id.map(ToString::to_string),
        format!("2026-06-24T12:00:{id}.000Z"),
        SessionPromptCommand {
            command_id: command_id.to_string(),
            status,
            text: format!("prompt {command_id}"),
            references: Vec::new(),
            skills: Vec::new(),
            subagents: Vec::new(),
            subagent_completions: Vec::new(),
            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::AutoRoute,
        },
    )
}

#[test]
fn prompt_command_without_subagent_context_defaults_fields() {
    let command: SessionPromptCommand = serde_json::from_value(serde_json::json!({
        "commandId": "prompt-1",
        "status": "queued",
        "text": "inspect this",
        "references": [],
        "skills": [],
        "images": [],
        "promptIntent": "fresh",
        "taskIntent": { "type": "auto_route" }
    }))
    .expect("prompt command without subagents should deserialize");

    assert!(command.subagents.is_empty());
    assert!(command.subagent_completions.is_empty());
}

#[test]
fn prompt_command_round_trips_subagent_completion_context() {
    let value = serde_json::json!({
        "commandId": "prompt-1",
        "status": "completed",
        "text": "",
        "references": [],
        "skills": [],
        "subagents": [],
        "subagentCompletions": [{
            "agentId": "agent-42",
            "agent": "explore",
            "description": "Trace auth callers",
            "status": "completed",
            "changedFiles": ["src/auth.rs"],
            "omittedChangedFiles": 2,
            "resultPreview": "Found the call graph",
            "resultTruncated": true
        }],
        "images": [],
        "promptIntent": "continue",
        "taskIntent": { "type": "auto_route" }
    });

    let command: SessionPromptCommand =
        serde_json::from_value(value.clone()).expect("completion context should deserialize");

    assert!(command.text.is_empty());
    assert_eq!(command.subagent_completions.len(), 1);
    assert_eq!(command.subagent_completions[0].agent_id(), "agent-42");
    validate_prompt_command("entry-1", &command)
        .expect("typed completion should allow empty visible prompt text");
    let mut empty_without_context = command.clone();
    empty_without_context.subagent_completions.clear();
    assert!(validate_prompt_command("entry-2", &empty_without_context).is_err());
    assert_eq!(
        serde_json::to_value(command).expect("completion context should serialize"),
        value
    );
}

#[test]
fn started_subagent_completion_projects_one_typed_display_notice() {
    let completion = PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        SubagentRunStatus::Completed,
        "Found the call graph",
    );
    let command = |status| SessionPromptCommand {
        command_id: "prompt-completion".to_string(),
        status,
        text: String::new(),
        references: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        subagent_completions: vec![completion.clone()],
        images: Vec::new(),
        prompt_intent: PromptIntent::Continue,
        task_intent: TaskIntent::AutoRoute,
    };
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("Inspect auth")),
        SessionEntry::new_prompt_command(
            "02".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            command(PromptCommandStatus::Started),
        ),
        message_entry("03", Some("02"), Message::assistant("Applied the result")),
        SessionEntry::new_prompt_command(
            "04".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:00:04.000Z".to_string(),
            command(PromptCommandStatus::Completed),
        ),
    ]);

    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        1,
        &transcript,
        SessionLeafTarget::Default,
    )
    .expect("completion projection should succeed");
    let notices = projection
        .display_items
        .iter()
        .filter_map(|item| match item {
            SessionDisplayItem::SubagentCompletions(completions) => Some(completions),
            SessionDisplayItem::Message(_)
            | SessionDisplayItem::PlanLifecycle(_)
            | SessionDisplayItem::Compaction(_)
            | SessionDisplayItem::BranchSummary(_) => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].as_slice(), &[completion]);
    assert_eq!(projection.model_messages.len(), 2);
}

#[test]
fn plan_lifecycle_is_branch_state_not_model_projection() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        plan_lifecycle_entry("02", Some("01"), PlanLifecycleStatus::ReviewPending),
        message_entry("03", Some("02"), Message::assistant("answer")),
    ]);

    let target = SessionLeafTarget::Entry("03".to_string());

    let lifecycle = transcript
        .active_plan_lifecycle(&target)
        .expect("active plan lifecycle should reduce")
        .expect("review-pending plan should be active");
    assert_eq!(lifecycle.status, PlanLifecycleStatus::ReviewPending);
    assert_eq!(
        transcript
            .active_model_messages(&target)
            .expect("projection should succeed")
            .len(),
        2
    );
    assert_eq!(
        transcript
            .tree_rows(&target)
            .expect("tree rows should build")
            .len(),
        2
    );
}

#[test]
fn terminal_plan_lifecycle_clears_active_plan() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        plan_lifecycle_entry("02", Some("01"), PlanLifecycleStatus::ReviewPending),
        plan_lifecycle_entry("03", Some("02"), PlanLifecycleStatus::Abandoned),
    ]);

    assert!(
        transcript
            .active_plan_lifecycle(&SessionLeafTarget::Entry("03".to_string()))
            .expect("active plan lifecycle should reduce")
            .is_none()
    );
}

#[test]
fn latest_plan_lifecycle_preserves_terminal_status() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        plan_lifecycle_entry("02", Some("01"), PlanLifecycleStatus::ReviewPending),
        plan_lifecycle_entry("03", Some("02"), PlanLifecycleStatus::Abandoned),
    ]);

    let lifecycle = transcript
        .latest_plan_lifecycle(&SessionLeafTarget::Entry("03".to_string()))
        .expect("latest plan lifecycle should reduce")
        .expect("terminal lifecycle should still be visible to compaction");

    assert_eq!(lifecycle.status, PlanLifecycleStatus::Abandoned);
}

#[test]
fn pending_prompt_commands_uses_latest_command_status() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        prompt_command_entry("02", Some("01"), "prompt-a", PromptCommandStatus::Queued),
        prompt_command_entry("03", Some("02"), "prompt-a", PromptCommandStatus::Started),
        prompt_command_entry("04", Some("03"), "prompt-b", PromptCommandStatus::Queued),
    ]);

    let pending = transcript
        .pending_prompt_commands(&SessionLeafTarget::Entry("04".to_string()))
        .expect("pending prompt commands should reduce");

    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].command_id, "prompt-b");
}

#[test]
fn pending_prompt_commands_ignore_cancelled_commands() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        prompt_command_entry("02", Some("01"), "prompt-a", PromptCommandStatus::Queued),
        prompt_command_entry("03", Some("02"), "prompt-a", PromptCommandStatus::Cancelled),
    ]);

    let pending = transcript
        .pending_prompt_commands(&SessionLeafTarget::Entry("03".to_string()))
        .expect("pending prompt commands should reduce");

    assert!(pending.is_empty());
}

#[test]
fn tree_rows_include_child_counts_and_active_path() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        message_entry("02", Some("01"), Message::assistant("root answer")),
        message_entry("03", Some("02"), Message::user("active branch prompt")),
        message_entry("04", Some("01"), Message::user("side branch prompt")),
    ]);

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("03".to_string()))
        .unwrap();

    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].entry_id, "01");
    assert_eq!(rows[0].child_count, 2);
    assert!(rows[0].on_active_path);
    assert!(!rows[0].is_active_leaf);
    assert_eq!(rows[0].prompt_text.as_deref(), Some("root prompt"));

    assert_eq!(rows[1].entry_id, "02");
    assert_eq!(rows[1].kind, SessionTreeRowKind::Assistant);

    assert_eq!(rows[2].entry_id, "03");
    assert_eq!(rows[2].depth, 2);
    assert!(rows[2].is_active_leaf);
    assert_eq!(rows[2].prompt_text.as_deref(), Some("active branch prompt"));

    assert_eq!(rows[3].entry_id, "04");
    assert!(!rows[3].on_active_path);
}

#[test]
fn tree_rows_collapse_hidden_mode_selection_parent() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_mode_selection(
            "selection-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            ModeSelection::single(cersei_types::TurnMode::Plan),
        ),
        message_entry(
            "03",
            Some("selection-1"),
            Message::assistant("plan response"),
        ),
    ]);

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("03".to_string()))
        .unwrap();

    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].entry_id, "01");
    assert_eq!(rows[0].child_count, 1);
    assert_eq!(rows[1].entry_id, "03");
    assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
    assert_eq!(rows[1].depth, 1);
    assert!(rows[1].is_active_leaf);
}

#[test]
fn branch_summary_projects_as_user_message_without_compaction_entry() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("original prompt")),
        message_entry("02", Some("01"), Message::assistant("abandoned answer")),
        SessionEntry::new_branch_summary(
            "summary-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            SessionBranchSummary {
                summary: "summary of abandoned answer".to_string(),
                source_leaf_id: "02".to_string(),
                target_leaf_id: Some("01".to_string()),
                message_count: 1,
                custom_prompt: None,
            },
        ),
    ]);

    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("summary-1".to_string()))
        .unwrap();

    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
    assert!(matches!(
        projected[1],
        ProjectedSessionEntry::BranchSummary(_)
    ));
    let messages = transcript
        .active_model_messages(&SessionLeafTarget::Entry("summary-1".to_string()))
        .unwrap();
    assert_eq!(messages[1].role(), Role::User);
    assert_eq!(messages[1].display_text(), "summary of abandoned answer");
}

#[test]
fn mode_selection_is_branch_state_without_model_projection() {
    let selection = cersei_types::ModeSelection::single(cersei_types::TurnMode::Build(
        cersei_types::BuildSubmode::Code,
    ));
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_mode_selection(
            "selection-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            selection.clone(),
        ),
        message_entry("02", Some("selection-1"), Message::assistant("root answer")),
    ]);

    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
    assert!(matches!(projected[1], ProjectedSessionEntry::Message(_)));
    assert_eq!(
        transcript
            .active_mode_selection(&SessionLeafTarget::Entry("02".to_string()))
            .unwrap(),
        Some(selection)
    );

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.entry_id.as_str())
            .collect::<Vec<_>>(),
        vec!["01", "02"]
    );
    assert_eq!(rows[1].depth, 1);
    assert!(rows[1].is_active_leaf);
}

#[test]
fn file_context_is_branch_state_without_model_projection() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_file_context(
            "context-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            SessionFileContextRecord {
                path: "src/lib.rs".to_string(),
                content_fingerprint: "hash-a".to_string(),
                source: SessionFileContextSource::ReadTool,
                observed_at: "2026-06-24T12:01:00.000Z".to_string(),
                requires_reread: false,
            },
        ),
        message_entry("02", Some("context-1"), Message::assistant("root answer")),
    ]);

    let path = transcript
        .active_path_entries(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(path.len(), 3);
    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Message(_)));
    assert!(matches!(projected[1], ProjectedSessionEntry::Message(_)));

    let rows = transcript
        .tree_rows(&SessionLeafTarget::Entry("02".to_string()))
        .unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.entry_id.as_str())
            .collect::<Vec<_>>(),
        vec!["01", "02"]
    );
    assert_eq!(rows[1].parent_id.as_deref(), Some("01"));
    assert_eq!(rows[1].depth, 1);
}

#[test]
fn abandoned_branch_messages_start_after_common_ancestor() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        message_entry("02", Some("01"), Message::assistant("root answer")),
        message_entry("03", Some("02"), Message::user("branch prompt")),
        message_entry("04", Some("03"), Message::assistant("branch answer")),
        message_entry("05", Some("02"), Message::user("target branch")),
    ]);

    let messages = transcript
        .abandoned_branch_messages("04", &SessionLeafTarget::Entry("05".to_string()))
        .unwrap();

    assert_eq!(
        messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        vec!["branch prompt".to_string(), "branch answer".to_string()]
    );
}

#[test]
fn invalid_leaf_ids_fail_clearly() {
    let transcript = transcript(vec![message_entry("01", None, Message::user("root"))]);

    let error = transcript
        .active_path_entries(&SessionLeafTarget::Entry("missing".to_string()))
        .unwrap_err();

    assert!(error.to_string().contains("missing entry 'missing'"));
}

#[test]
fn branch_summary_can_start_compaction_suffix() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        message_entry("02", Some("01"), Message::assistant("abandoned answer")),
        SessionEntry::new_branch_summary(
            "summary-1".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:01:00.000Z".to_string(),
            SessionBranchSummary {
                summary: "summary of abandoned answer".to_string(),
                source_leaf_id: "02".to_string(),
                target_leaf_id: Some("01".to_string()),
                message_count: 1,
                custom_prompt: None,
            },
        ),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("summary-1".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                summary: "older context".to_string(),
                first_kept_entry_id: Some("summary-1".to_string()),
                tokens_before: 42,
                details: None,
            },
        ),
    ]);

    let projected = transcript
        .active_projected_entries(&SessionLeafTarget::Entry("compact-1".to_string()))
        .unwrap();

    assert_eq!(projected.len(), 2);
    assert!(matches!(projected[0], ProjectedSessionEntry::Compaction(_)));
    assert!(matches!(
        projected[1],
        ProjectedSessionEntry::BranchSummary(_)
    ));
}

#[test]
fn compaction_keeps_full_display_path_but_reduces_model_projection() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("old prompt")),
        message_entry("02", Some("01"), Message::assistant("old answer")),
        message_entry("03", Some("02"), Message::user("kept request")),
        SessionEntry::new_compaction(
            "compact-1".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                summary: "[CONTINUATION_CHECKPOINT]\nprivate model checkpoint".to_string(),
                first_kept_entry_id: Some("03".to_string()),
                tokens_before: 42,
                details: Some(SessionCompactionDetails {
                    origin: Some(SessionCompactionOrigin::OverflowGuard),
                    source_run_id: Some("run-7".to_string()),
                    output_retention: Some(SessionOutputRetentionCounts {
                        tool_results: 2,
                        ..SessionOutputRetentionCounts::default()
                    }),
                    ..SessionCompactionDetails::default()
                }),
            },
        ),
        message_entry("05", Some("compact-1"), Message::assistant("new answer")),
    ]);

    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        5,
        &transcript,
        SessionLeafTarget::Default,
    )
    .expect("projection should succeed");

    assert_eq!(
        projection
            .model_messages
            .iter()
            .map(Message::display_text)
            .collect::<Vec<_>>(),
        [
            "[CONTINUATION_CHECKPOINT]\nprivate model checkpoint",
            "kept request",
            "new answer",
        ]
    );
    assert!(
        projection
            .model_messages
            .iter()
            .all(|message| message.display_text() != "old prompt"
                && message.display_text() != "old answer")
    );
    let visible_messages = projection
        .display_items
        .iter()
        .filter_map(|item| match item {
            SessionDisplayItem::Message(message) => Some(message.display_text()),
            SessionDisplayItem::SubagentCompletions(_)
            | SessionDisplayItem::PlanLifecycle(_)
            | SessionDisplayItem::Compaction(_)
            | SessionDisplayItem::BranchSummary(_) => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        visible_messages,
        ["old prompt", "old answer", "kept request", "new answer"]
    );
    let notices = projection
        .display_items
        .iter()
        .filter_map(|item| match item {
            SessionDisplayItem::Compaction(notice) => Some(notice),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].checkpoint_id, "compact-1");
    assert_eq!(notices[0].origin, SessionCompactionOrigin::OverflowGuard);
    assert_eq!(notices[0].source_run_id.as_deref(), Some("run-7"));
    assert_eq!(notices[0].tokens_before, 42);
    assert_eq!(
        notices[0].retention.map(|counts| counts.tool_results),
        Some(2)
    );
}

#[test]
fn compaction_display_notice_is_isolated_to_its_branch() {
    let transcript = transcript(vec![
        message_entry("root", None, Message::user("root prompt")),
        message_entry(
            "branch-a",
            Some("root"),
            Message::assistant("branch A answer"),
        ),
        message_entry(
            "branch-b",
            Some("root"),
            Message::assistant("branch B answer"),
        ),
        SessionEntry::new_compaction(
            "compact-b".to_string(),
            Some("branch-b".to_string()),
            "2026-06-24T12:02:00.000Z".to_string(),
            SessionCompaction {
                summary: "branch B checkpoint".to_string(),
                first_kept_entry_id: Some("branch-b".to_string()),
                tokens_before: 100,
                details: None,
            },
        ),
    ]);

    let branch_a = SessionProjectionSnapshot::from_transcript(
        "session-a",
        4,
        &transcript,
        SessionLeafTarget::Entry("branch-a".to_string()),
    )
    .expect("branch A should project");
    assert!(
        branch_a
            .display_items
            .iter()
            .all(|item| !matches!(item, SessionDisplayItem::Compaction(_)))
    );
    assert_eq!(
        branch_a
            .display_items
            .iter()
            .filter_map(|item| match item {
                SessionDisplayItem::Message(message) => Some(message.display_text()),
                _ => None,
            })
            .collect::<Vec<_>>(),
        ["root prompt", "branch A answer"]
    );

    let branch_b = SessionProjectionSnapshot::from_transcript(
        "session-a",
        4,
        &transcript,
        SessionLeafTarget::Entry("compact-b".to_string()),
    )
    .expect("branch B should project");
    assert_eq!(
        branch_b
            .display_items
            .iter()
            .filter(|item| matches!(item, SessionDisplayItem::Compaction(_)))
            .count(),
        1
    );
    assert!(branch_b.display_items.iter().any(
        |item| matches!(item, SessionDisplayItem::Message(message) if message.display_text() == "branch B answer")
    ));
    assert!(branch_b.display_items.iter().all(
        |item| !matches!(item, SessionDisplayItem::Message(message) if message.display_text() == "branch A answer")
    ));
}

#[test]
fn compression_intent_reducers_do_not_change_projection_or_display() {
    let transcript = transcript(vec![
        message_entry("01", None, Message::user("root prompt")),
        SessionEntry::new_compression_intent(
            "02".to_string(),
            Some("01".to_string()),
            "2026-06-24T12:00:02.000Z".to_string(),
            SessionCompressionIntent::queued(
                "intent-a",
                SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
                SessionRevisionLeaf::entry("01"),
            ),
        ),
        SessionEntry::new_compression_intent(
            "03".to_string(),
            Some("02".to_string()),
            "2026-06-24T12:00:03.000Z".to_string(),
            SessionCompressionIntent::queued(
                "intent-a",
                SessionRevision::new(2, SessionRevisionLeaf::entry("02")),
                SessionRevisionLeaf::entry("02"),
            ),
        ),
        SessionEntry::new_compression_intent(
            "04".to_string(),
            Some("03".to_string()),
            "2026-06-24T12:00:04.000Z".to_string(),
            SessionCompressionIntent::applied("intent-a"),
        ),
        SessionEntry::new_compression_intent(
            "05".to_string(),
            Some("04".to_string()),
            "2026-06-24T12:00:05.000Z".to_string(),
            SessionCompressionIntent::queued(
                "intent-b",
                SessionRevision::new(4, SessionRevisionLeaf::entry("04")),
                SessionRevisionLeaf::entry("04"),
            ),
        ),
    ]);
    let target = SessionLeafTarget::Entry("05".to_string());
    let projection = SessionProjectionSnapshot::from_transcript(
        "session-a",
        5,
        &transcript,
        SessionLeafTarget::Default,
    )
    .unwrap();

    assert_eq!(
        transcript
            .latest_compression_intent(&target)
            .unwrap()
            .unwrap()
            .intent_id,
        "intent-b"
    );
    assert_eq!(
        transcript
            .pending_compression_intents(&target)
            .unwrap()
            .iter()
            .map(|intent| intent.intent_id.as_str())
            .collect::<Vec<_>>(),
        ["intent-b"]
    );
    assert_eq!(
        projection.revision().active_leaf,
        SessionRevisionLeaf::entry("05")
    );

    assert_eq!(projection.model_messages.len(), 1);
    assert_eq!(projection.display_items.len(), 1);
    assert_eq!(projection.pending_compression_intents.len(), 1);
    assert_eq!(
        projection.latest_compression_intent.unwrap().intent_id,
        "intent-b"
    );
    assert_eq!(transcript.tree_rows(&target).unwrap().len(), 1);
}

#[test]
fn strict_v6_round_trips_intent_and_extended_compaction_details() {
    let header = serde_json::json!({
        "type": "session",
        "version": TREE_SESSION_VERSION,
        "id": "session-a",
        "timestamp": "2026-06-24T12:00:00.000Z",
        "cwd": "/workspace/app",
        "origin": null
    });
    let message = serde_json::to_value(message_entry("01", None, Message::user("root"))).unwrap();
    let queued = serde_json::to_value(SessionEntry::new_compression_intent(
        "02".to_string(),
        Some("01".to_string()),
        "2026-06-24T12:00:02.000Z".to_string(),
        SessionCompressionIntent::queued(
            "intent-a",
            SessionRevision::new(1, SessionRevisionLeaf::entry("01")),
            SessionRevisionLeaf::entry("01"),
        ),
    ))
    .unwrap();
    let details = SessionCompactionDetails {
        origin: Some(SessionCompactionOrigin::ManualQueued),
        source_run_id: Some("run-7".to_string()),
        source_revision: Some(SessionRevision::new(2, SessionRevisionLeaf::entry("02"))),
        source_boundary: Some(SessionRevisionLeaf::entry("01")),
        policy_fingerprint: Some(SessionCompressionPolicyFingerprint {
            provider: "openai".to_string(),
            model: "gpt-5.6".to_string(),

            summary_provider: None,
            summary_model: None,
            policy: "sha256:policy".to_string(),
        }),
        output_retention: Some(SessionOutputRetentionCounts {
            tool_results: 3,
            shell_commands: 2,
            failed_commands: 1,
            source_reads: 4,
            changed_files: 2,
            raw_artifacts: 1,
        }),
        ..Default::default()
    };
    let compaction = serde_json::to_value(SessionEntry::new_compaction(
        "03".to_string(),
        Some("02".to_string()),
        "2026-06-24T12:00:03.000Z".to_string(),
        SessionCompaction {
            summary: "compressed history".to_string(),
            first_kept_entry_id: Some("01".to_string()),
            tokens_before: 1_000,
            details: Some(details.clone()),
        },
    ))
    .unwrap();
    let applied = serde_json::to_value(SessionEntry::new_compression_intent(
        "04".to_string(),
        Some("03".to_string()),
        "2026-06-24T12:00:04.000Z".to_string(),
        SessionCompressionIntent::applied("intent-a"),
    ))
    .unwrap();
    let content = [header, message, queued, compaction, applied]
        .into_iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("\n");

    let restored = parse_tree(&format!("{content}\n")).unwrap();
    let restored_details = restored.entries[2]
        .compaction()
        .and_then(|compaction| compaction.details)
        .unwrap();
    assert_eq!(restored_details, &details);
    assert_eq!(
        restored
            .latest_compression_intent(&SessionLeafTarget::Default)
            .unwrap()
            .unwrap()
            .status,
        CompressionIntentStatus::Applied
    );
    assert!(
        restored
            .pending_compression_intents(&SessionLeafTarget::Default)
            .unwrap()
            .is_empty()
    );

    let mut unknown = serde_json::to_value(&restored.entries[1]).unwrap();
    unknown["intent"]["unexpected"] = serde_json::json!(true);
    assert!(serde_json::from_value::<SessionEntry>(unknown).is_err());
}
#[test]
fn strict_v6_rejects_unknown_fields_in_revision_leaf_objects() {
    let details = SessionCompactionDetails {
        source_revision: Some(SessionRevision::new(2, SessionRevisionLeaf::entry("02"))),
        source_boundary: Some(SessionRevisionLeaf::entry("01")),
        ..Default::default()
    };
    let entry = SessionEntry::new_compaction(
        "03".to_string(),
        Some("02".to_string()),
        "2026-06-24T12:00:03.000Z".to_string(),
        SessionCompaction {
            summary: "compressed history".to_string(),
            first_kept_entry_id: Some("01".to_string()),
            tokens_before: 1_000,
            details: Some(details),
        },
    );

    let mut malformed_revision = serde_json::to_value(&entry).unwrap();
    malformed_revision["details"]["sourceRevision"]["activeLeaf"]["unexpected"] =
        serde_json::json!(true);
    assert!(serde_json::from_value::<SessionEntry>(malformed_revision).is_err());

    let mut malformed_boundary = serde_json::to_value(&entry).unwrap();
    malformed_boundary["details"]["sourceBoundary"]["unexpected"] = serde_json::json!(true);
    assert!(serde_json::from_value::<SessionEntry>(malformed_boundary).is_err());
}

#[test]
fn strict_v6_rejects_invalid_compression_intent_lifecycle() {
    let terminal_first = SessionEntry::new_compression_intent(
        "01".to_string(),
        None,
        "2026-06-24T12:00:01.000Z".to_string(),
        SessionCompressionIntent::failed("intent-a", "summary failed"),
    );
    let transcript = transcript(vec![terminal_first]);
    assert!(validate_canonical_transcript(&transcript).is_err());

    let invalid_failed = SessionCompressionIntent {
        intent_id: "intent-a".to_string(),
        status: CompressionIntentStatus::Failed,
        origin: None,
        source_run_id: None,

        source_revision: None,
        source_boundary: None,

        reason: None,
        error: None,
    };
    assert!(validate_compression_intent("01", &invalid_failed).is_err());

    let invalid_details = SessionCompactionDetails {
        policy_fingerprint: Some(SessionCompressionPolicyFingerprint {
            provider: String::new(),
            model: "model".to_string(),

            summary_provider: None,
            summary_model: None,
            policy: "policy".to_string(),
        }),
        ..Default::default()
    };
    assert!(validate_compaction_details("compact-1", &invalid_details).is_err());
}
