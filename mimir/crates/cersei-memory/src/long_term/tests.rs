use super::*;

fn store() -> (tempfile::TempDir, MimirMemory) {
    let temp = tempfile::tempdir().expect("tempdir");
    let memory = MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
    (temp, memory)
}

#[test]
fn remember_and_search_current_memory() {
    let (temp, memory) = store();
    let project_dir = temp.path().join("repo");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project = ProjectIdentity::for_cwd(&project_dir);
    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.style",
            "Prefers concise final answers.",
            MemoryScope::Global,
            None,
            Some("session-a".to_string()),
        ))
        .unwrap();
    memory
        .write_memory(MemoryWriteRequest::user(
            "project.pattern.tests",
            "Run focused package tests before workspace tests.",
            MemoryScope::Project,
            Some(project.clone()),
            Some("session-a".to_string()),
        ))
        .unwrap();

    let hits = memory
        .search("focused package", 10, Some(&project), true)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].scope, MemoryScope::Project);
    assert!(hits[0].content.contains("Run focused package tests"));

    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.new",
            "This should affect future sessions only.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    let reused = memory.search("future sessions", 10, None, true).unwrap();
    assert_eq!(reused.len(), 1);
    assert!(reused[0].content.contains("future sessions only"));
}

#[test]
fn project_memory_requires_matching_project_identity() {
    let (temp, memory) = store();
    let alpha_root = temp.path().join("repo-a");
    let beta_root = temp.path().join("repo-b");
    std::fs::create_dir_all(alpha_root.join(".git")).unwrap();
    std::fs::create_dir_all(beta_root.join(".git")).unwrap();
    let alpha_identity = ProjectIdentity::for_cwd(&alpha_root);
    let beta_identity = ProjectIdentity::for_cwd(&beta_root);

    assert_ne!(alpha_identity.project_id, beta_identity.project_id);

    memory
        .write_memory(MemoryWriteRequest::user(
            "project.preference.alpha",
            "Project alpha uses pnpm.",
            MemoryScope::Project,
            Some(alpha_identity.clone()),
            None,
        ))
        .unwrap();
    memory
        .write_memory(MemoryWriteRequest::user(
            "project.preference.beta",
            "Project beta uses uv.",
            MemoryScope::Project,
            Some(beta_identity.clone()),
            None,
        ))
        .unwrap();

    assert!(memory.search("pnpm", 10, None, true).unwrap().is_empty());
    assert!(memory.search("pnpm", 10, None, true).unwrap().is_empty());

    let beta_hits = memory
        .search("beta", 10, Some(&beta_identity), true)
        .unwrap();
    assert_eq!(beta_hits.len(), 1);
    assert!(
        memory
            .search("pnpm", 10, Some(&beta_identity), true)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn scratchpad_open_items_participate_in_retrieval() {
    let (temp, memory) = store();
    let scratchpad = temp.path().join("memory").join("SCRATCHPAD.md");
    std::fs::write(
        scratchpad,
        "# Scratchpad\n\n- [ ] Investigate websocket retry backoff\n- [x] Closed item about old logs\n",
    )
    .unwrap();

    let hits = memory.search("websocket retry", 10, None, true).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].source_path.ends_with("SCRATCHPAD.md"));
    assert!(hits[0].content.contains("websocket retry"));

    let context = memory
        .context_for_prompt("What should I remember about websocket retry?", None, true)
        .unwrap()
        .expect("scratchpad should be relevant");
    assert!(context.contains("SCRATCHPAD.md"));
    assert!(!context.contains("Closed item"));
}

#[test]
fn tombstone_blocks_automatic_resurrection() {
    let (_temp, memory) = store();
    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.editor",
            "Use vim keybindings.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    assert_eq!(
        memory
            .forget(ForgetMemory {
                target: "user.preference.editor".to_string(),
                scope: Some(MemoryScope::Global),
                project: None,
                reason: Some("test".to_string()),
                authoring_session_id: None,
            })
            .unwrap(),
        1
    );
    let outcome = memory
        .write_memory(MemoryWriteRequest {
            key: "user.preference.editor".to_string(),
            value: "Use vim keybindings.".to_string(),
            scope: MemoryScope::Global,
            project: None,
            origin: MemoryOrigin::Summary,
            source_session_id: Some("session-b".to_string()),
        })
        .unwrap();
    assert!(matches!(outcome, MemoryWriteOutcome::Rejected { .. }));
}

#[test]
fn summary_cannot_overwrite_user_memory() {
    let (_temp, memory) = store();
    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.editor",
            "Use helix keybindings.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();

    let outcome = memory
        .write_memory(MemoryWriteRequest {
            key: "user.preference.editor".to_string(),
            value: "Use vim keybindings.".to_string(),
            scope: MemoryScope::Global,
            project: None,
            origin: MemoryOrigin::Summary,
            source_session_id: Some("session-b".to_string()),
        })
        .unwrap();

    assert!(matches!(outcome, MemoryWriteOutcome::Rejected { .. }));
    let hits = memory.search("helix", 10, None, true).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(memory.search("vim", 10, None, true).unwrap().is_empty());
}

#[test]
fn forget_by_project_memory_id_blocks_resurrection() {
    let (temp, memory) = store();
    let project_dir = temp.path().join("repo");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project = ProjectIdentity::for_cwd(&project_dir);
    let id = match memory
        .write_memory(MemoryWriteRequest::user(
            "project.preference.tests",
            "Use nextest for this repository.",
            MemoryScope::Project,
            Some(project.clone()),
            None,
        ))
        .unwrap()
    {
        MemoryWriteOutcome::Created { id } => id,
        outcome @ MemoryWriteOutcome::Rejected { .. } => {
            panic!("expected created memory, got {outcome:?}")
        }
    };

    assert_eq!(
        memory
            .forget(ForgetMemory {
                target: id,
                scope: None,
                project: None,
                reason: Some("test".to_string()),
                authoring_session_id: None,
            })
            .unwrap(),
        1
    );
    let outcome = memory
        .write_memory(MemoryWriteRequest {
            key: "project.preference.tests".to_string(),
            value: "Use nextest for this repository.".to_string(),
            scope: MemoryScope::Project,
            project: Some(project.clone()),
            origin: MemoryOrigin::Summary,
            source_session_id: Some("session-b".to_string()),
        })
        .unwrap();

    assert!(matches!(outcome, MemoryWriteOutcome::Rejected { .. }));
    assert!(
        memory
            .search("nextest", 10, Some(&project), true)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn untrusted_summary_is_skipped() {
    let (_temp, memory) = store();
    let job = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: false,
            active_leaf_id: Some("leaf".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],

            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    assert_eq!(job.status, "skipped_untrusted");
    assert_eq!(memory.stats().unwrap().pending_jobs, 0);
}

#[test]
fn pending_summary_coalesces_by_session() {
    let (_temp, memory) = store();
    let first = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-1".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],

            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    let second = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-2".to_string()),
            projected_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],

            user_message_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            min_new_user_messages: 1,
            request_id: "run-2".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    assert_eq!(first.job_id, second.job_id);
    assert!(second.coalesced);
    assert_eq!(memory.stats().unwrap().pending_jobs, 1);
}

#[test]
fn running_summary_queues_later_delta_separately() {
    let (_temp, memory) = store();
    let first = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-1".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    let claimed = memory
        .claim_summary_job(&first.job_id)
        .unwrap()
        .expect("job should claim");

    let queued_delta = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-2".to_string()),
            projected_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            min_new_user_messages: 1,
            request_id: "run-2".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    assert_ne!(queued_delta.job_id, first.job_id);
    assert_eq!(queued_delta.status, "pending");
    assert!(!queued_delta.coalesced);

    let repeat = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-3".to_string()),
            projected_entry_ids: vec![
                "entry-1".to_string(),
                "entry-2".to_string(),
                "entry-3".to_string(),
            ],
            user_message_entry_ids: vec![
                "entry-1".to_string(),
                "entry-2".to_string(),
                "entry-3".to_string(),
            ],
            min_new_user_messages: 1,
            request_id: "run-3".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    assert_eq!(repeat.job_id, queued_delta.job_id);
    assert!(repeat.coalesced);
    memory.complete_summary(&claimed, 0).unwrap();
    let queued = memory
        .claim_summary_job(&queued_delta.job_id)
        .unwrap()
        .expect("queued delta should claim");

    assert_eq!(queued.high_water_entry_ids, vec!["entry-2", "entry-3"]);
}

#[test]
fn running_summary_failure_preserves_queued_delta() {
    let (_temp, memory) = store();
    let first = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-1".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();
    memory
        .claim_summary_job(&first.job_id)
        .unwrap()
        .expect("job should claim");

    let queued_delta = memory
        .enqueue_summary(SummaryJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-2".to_string()),
            projected_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            min_new_user_messages: 1,
            request_id: "run-2".to_string(),
            source: SummarySource::SessionDrain,
        })
        .unwrap();

    memory
        .fail_summary(&first.job_id, "provider failed")
        .unwrap();
    let queued = memory
        .claim_summary_job(&queued_delta.job_id)
        .unwrap()
        .expect("queued delta should survive running failure");

    assert_eq!(queued.high_water_entry_ids, vec!["entry-2"]);
}

#[test]
fn summary_prompt_requests_markdown_sections() {
    let prompt = summary_system_prompt();

    assert!(prompt.contains("Markdown"));
    assert!(prompt.contains("### Decisions"));
    assert!(prompt.contains("### Project Patterns"));
    assert!(prompt.contains("### Notes"));
    assert!(prompt.contains("### Follow-ups"));
}
