use super::*;
use cersei_types::{Message, ModeSelection, PlanArtifactRef, PromptIntent, Role, TaskIntent};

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

            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::AutoRoute,
        },
    )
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
    let selection = cersei_types::ModeSelection::code_task();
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
