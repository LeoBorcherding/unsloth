use super::*;

fn store() -> (tempfile::TempDir, MimirMemory) {
    let temp = tempfile::tempdir().expect("tempdir");
    let memory = MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
    (temp, memory)
}

#[test]
fn remember_search_and_snapshot_render_current_memory() {
    let (temp, memory) = store();
    let project_dir = temp.path().join("repo");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project = ProjectIdentity::for_cwd(&project_dir);
    memory
        .remember_fact(RememberFact::user(
            "user.preference.style",
            "Prefers concise final answers.",
            MemoryScope::Global,
            None,
            Some("session-a".to_string()),
        ))
        .unwrap();
    memory
        .remember_fact(RememberFact::user(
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

    let snapshot = memory
        .snapshot_for_session(SnapshotRequest {
            session_id: "session-a".to_string(),
            project: Some(project),
            project_trusted: true,
        })
        .unwrap();
    assert!(snapshot.rendered.contains("<memory>"));
    assert!(snapshot.rendered.contains("Prefers concise final answers."));
    assert!(snapshot.rendered.contains("Run focused package tests"));

    memory
        .remember_fact(RememberFact::user(
            "user.preference.new",
            "This should affect future sessions only.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    let reused = memory
        .snapshot_for_session(SnapshotRequest {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
        })
        .unwrap();
    assert_ne!(snapshot.rendered, reused.rendered);
    assert!(reused.rendered.contains("future sessions only"));
}

#[test]
fn untrusted_snapshot_does_not_expose_global_memory() {
    let (_temp, memory) = store();
    memory
        .remember_fact(RememberFact::user(
            "user.preference.style",
            "Prefers concise final answers.",
            MemoryScope::Global,
            None,
            Some("session-a".to_string()),
        ))
        .unwrap();

    let snapshot = memory
        .snapshot_for_session(SnapshotRequest {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: false,
        })
        .unwrap();

    assert!(snapshot.rendered.is_empty());
    assert!(snapshot.included_fact_ids.is_empty());
}

#[test]
fn tombstone_blocks_automatic_resurrection() {
    let (_temp, memory) = store();
    memory
        .remember_fact(RememberFact::user(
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
        .remember_fact(RememberFact {
            key: "user.preference.editor".to_string(),
            value: "Use vim keybindings.".to_string(),
            scope: MemoryScope::Global,
            project: None,
            origin: MemoryOrigin::Consolidation,
            confidence: 0.9,
            source_session_id: Some("session-b".to_string()),
        })
        .unwrap();
    assert!(matches!(outcome, MemoryWriteOutcome::Rejected { .. }));
}

#[test]
fn consolidation_cannot_overwrite_user_fact_at_equal_confidence() {
    let (_temp, memory) = store();
    memory
        .remember_fact(RememberFact::user(
            "user.preference.editor",
            "Use helix keybindings.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();

    let outcome = memory
        .remember_fact(RememberFact {
            key: "user.preference.editor".to_string(),
            value: "Use vim keybindings.".to_string(),
            scope: MemoryScope::Global,
            project: None,
            origin: MemoryOrigin::Consolidation,
            confidence: 1.0,
            source_session_id: Some("session-b".to_string()),
        })
        .unwrap();

    assert!(matches!(outcome, MemoryWriteOutcome::Rejected { .. }));
    let hits = memory.search("helix", 10, None, true).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(memory.search("vim", 10, None, true).unwrap().is_empty());
}

#[test]
fn forget_by_project_fact_id_blocks_resurrection() {
    let (temp, memory) = store();
    let project_dir = temp.path().join("repo");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project = ProjectIdentity::for_cwd(&project_dir);
    let id = match memory
        .remember_fact(RememberFact::user(
            "project.preference.tests",
            "Use nextest for this repository.",
            MemoryScope::Project,
            Some(project.clone()),
            None,
        ))
        .unwrap()
    {
        MemoryWriteOutcome::Created { id } => id,
        outcome => panic!("expected created fact, got {outcome:?}"),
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
        .remember_fact(RememberFact {
            key: "project.preference.tests".to_string(),
            value: "Use nextest for this repository.".to_string(),
            scope: MemoryScope::Project,
            project: Some(project.clone()),
            origin: MemoryOrigin::Consolidation,
            confidence: 1.0,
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
fn untrusted_consolidation_is_skipped() {
    let (_temp, memory) = store();
    let job = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: false,
            active_leaf_id: Some("leaf".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],

            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    assert_eq!(job.status, "skipped_untrusted");
    assert_eq!(memory.stats().unwrap().pending_jobs, 0);
}

#[test]
fn pending_consolidation_coalesces_by_session() {
    let (_temp, memory) = store();
    let first = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-1".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],

            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    let second = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-2".to_string()),
            projected_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],

            user_message_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            min_new_user_messages: 1,
            request_id: "run-2".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    assert_eq!(first.job_id, second.job_id);
    assert!(second.coalesced);
    assert_eq!(memory.stats().unwrap().pending_jobs, 1);
}

#[test]
fn running_consolidation_queues_later_delta_separately() {
    let (_temp, memory) = store();
    let first = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-1".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    let claimed = memory
        .claim_consolidation_job(&first.job_id)
        .unwrap()
        .expect("job should claim");

    let queued_delta = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-2".to_string()),
            projected_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            min_new_user_messages: 1,
            request_id: "run-2".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    assert_ne!(queued_delta.job_id, first.job_id);
    assert_eq!(queued_delta.status, "pending");
    assert!(!queued_delta.coalesced);

    let repeat = memory
        .enqueue_consolidation(ConsolidationJobInput {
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
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    assert_eq!(repeat.job_id, queued_delta.job_id);
    assert!(repeat.coalesced);
    memory.complete_consolidation(&claimed, 0).unwrap();
    let queued = memory
        .claim_consolidation_job(&queued_delta.job_id)
        .unwrap()
        .expect("queued delta should claim");

    assert_eq!(queued.high_water_entry_ids, vec!["entry-2", "entry-3"]);
}

#[test]
fn running_consolidation_failure_preserves_queued_delta() {
    let (_temp, memory) = store();
    let first = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-1".to_string()),
            projected_entry_ids: vec!["entry-1".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string()],
            min_new_user_messages: 1,
            request_id: "run-1".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();
    memory
        .claim_consolidation_job(&first.job_id)
        .unwrap()
        .expect("job should claim");

    let queued_delta = memory
        .enqueue_consolidation(ConsolidationJobInput {
            session_id: "session-a".to_string(),
            project: None,
            project_trusted: true,
            active_leaf_id: Some("leaf-2".to_string()),
            projected_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            user_message_entry_ids: vec!["entry-1".to_string(), "entry-2".to_string()],
            min_new_user_messages: 1,
            request_id: "run-2".to_string(),
            source: ConsolidationSource::SessionDrain,
        })
        .unwrap();

    memory
        .fail_consolidation(&first.job_id, "provider failed")
        .unwrap();
    let queued = memory
        .claim_consolidation_job(&queued_delta.job_id)
        .unwrap()
        .expect("queued delta should survive running failure");

    assert_eq!(queued.high_water_entry_ids, vec!["entry-2"]);
}

#[test]
fn extraction_parser_filters_bad_items_and_accepts_wrapped_json() {
    let parsed = parse_consolidation_extraction(
        r#"{"facts":[{"key":"tool.habit.tests","value":"Run cargo test -p cersei-memory","scope":"global","confidence":0.8}],"lessons":[]}"#,
    )
    .expect("strict extraction parses");
    assert_eq!(parsed.facts[0].key, "tool.habit.tests");

    let mixed = parse_consolidation_extraction(
        r#"Here:
```json
{"facts":[
  {"key":"bad key","value":"x","scope":"global","confidence":0.8},
  {"key":"tool.habit.focused_tests","value":"Run focused tests first.","scope":"global","confidence":0.9}
],"lessons":[{"rule":"","category":"bad","scope":"global"}]}
```
"#,
    )
    .expect("wrapped extraction parses");
    assert_eq!(mixed.facts.len(), 1);
    assert_eq!(mixed.facts[0].key, "tool.habit.focused_tests");
    assert!(mixed.lessons.is_empty());

    assert!(parse_consolidation_extraction("not json").is_err());
}
