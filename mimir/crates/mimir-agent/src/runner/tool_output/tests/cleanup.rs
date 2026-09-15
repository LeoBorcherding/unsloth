use super::*;

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn repeated_compaction_and_reopen_keep_referenced_raw_artifacts() {
    let root = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::temporary();
    let agent = lifecycle_agent(root.path(), memory.clone());
    let (inactive, inactive_artifact) = artifact_message(&agent, "inactive").await;
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(inactive.clone()),
                SessionAppendItem::Message(inactive),
            ],
        )
        .await
        .unwrap();
    memory
        .move_active_leaf("artifact-session", SessionLeafTarget::Root, None)
        .await
        .unwrap();

    let (hidden, hidden_artifact) = artifact_message(&agent, "hidden").await;
    let hidden_outcome = memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(hidden)],
        )
        .await
        .unwrap();
    let hidden_entry_id = hidden_outcome.entry_ids[0].clone();
    let hidden_revision = memory.session_revision("artifact-session").await.unwrap();
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Compaction(SessionCompaction {
                trigger: mimir_memory::SessionCompactionTrigger::Manual,
                source_revision: hidden_revision,
                source_boundary: hidden_entry_id,
                usage: mimir_types::Usage::default(),
                messages: vec![mimir_types::Message::user(format!(
                    "History processor:\n## RAW ARTIFACTS\n{:?}",
                    hidden_artifact.path
                ))],
            })],
        )
        .await
        .unwrap();
    let (active, active_artifact) = artifact_message(&agent, "active").await;

    let (_direct_tool, direct_artifact) = artifact_message(&agent, "direct-shell").await;
    let direct_shell = user_artifact_message(&direct_artifact);
    let active_outcome = memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(active),
                SessionAppendItem::Message(direct_shell),
            ],
        )
        .await
        .unwrap();
    let latest_entry_id = active_outcome
        .entry_ids
        .last()
        .expect("artifact message should append")
        .clone();
    let latest_revision = memory.session_revision("artifact-session").await.unwrap();
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Compaction(SessionCompaction {
                trigger: mimir_memory::SessionCompactionTrigger::Manual,
                source_revision: latest_revision,
                source_boundary: latest_entry_id,
                usage: mimir_types::Usage::default(),
                messages: vec![mimir_types::Message::user(format!(
                    "History processor:\n## RAW ARTIFACTS\n{:?}\n{:?}",
                    active_artifact.path, direct_artifact.path
                ))],
            })],
        )
        .await
        .unwrap();

    agent.runtime.tools.in_flight_artifacts.lock().clear();
    let orphan = write_content_addressed_artifact(root.path(), &"orphan\n".repeat(4_000))
        .await
        .unwrap()
        .artifact;
    let reopened = lifecycle_agent(root.path(), memory);
    let outcome = cleanup_artifacts(&reopened).await.unwrap();

    assert_eq!(outcome.deleted, 1);
    for artifact in [
        inactive_artifact,
        hidden_artifact,
        active_artifact,
        direct_artifact,
    ] {
        assert!(root.path().join(artifact.path).is_file());
    }
    assert!(!root.path().join(orphan.path).exists());
}

fn inactive_artifact_message(artifact: &RawOutputArtifact) -> mimir_types::Message {
    let projection = ToolOutputProjection {
        display: ToolDisplayProjection {
            text: String::new(),
            availability: ToolDisplayAvailability::CanonicalMessage,
        },
        model_text: String::new(),
        raw_artifact: Some(artifact.clone()),
        reductions: Vec::new(),
        retention: ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: ToolFailureFacts {
                is_error: false,
                retry_policy: "none".to_string(),
                critical_lines: Vec::new(),
            },
        },
    };
    let mut details = serde_json::Value::Null;
    projection.write_to_details(&mut details);
    mimir_types::Message::tool_result_with_details(
        "durable",
        "test",
        mimir_types::ToolResultContent::Text(String::new()),
        false,
        details,
    )
}

fn user_artifact_message(artifact: &RawOutputArtifact) -> mimir_types::Message {
    let tool_message = inactive_artifact_message(artifact);
    let details = tool_message
        .as_tool_result()
        .expect("helper creates a tool result")
        .details
        .clone();
    mimir_types::Message::user_with_details("bounded direct shell output", details)
}

#[cfg(unix)]
#[tokio::test]
async fn cleanup_ignores_malformed_external_and_symlink_paths() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let external = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(external.path(), "external").unwrap();
    let memory = JsonlSessionStore::temporary();
    let agent = lifecycle_agent(root.path(), memory.clone());
    let mut forged = inactive_artifact_message(&RawOutputArtifact {
        path: external.path().display().to_string(),
        sha256: "0".repeat(64),
        bytes: 8,
        publication_id: String::new(),
    });
    if let mimir_types::Message::ToolResult(result) = &mut forged {
        result.details[ToolOutputProjection::DETAILS_KEY]["raw_artifact"]["path"] =
            serde_json::json!("../../external");
    }
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(forged)],
        )
        .await
        .unwrap();
    let digest = "a".repeat(64);
    let prefix = root.path().join(ARTIFACT_ROOT).join("aa");
    std::fs::create_dir_all(&prefix).unwrap();
    let link = prefix.join(format!("{digest}.txt"));
    symlink(external.path(), &link).unwrap();

    let outcome = cleanup_artifacts(&agent).await.unwrap();

    assert_eq!(outcome.deleted, 0);
    assert_eq!(
        std::fs::read_to_string(external.path()).unwrap(),
        "external"
    );
    assert!(link.symlink_metadata().unwrap().file_type().is_symlink());
}

#[tokio::test]
async fn in_flight_publication_survives_cleanup_and_delete_removes_only_session_root() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("artifact-session");
    let sibling = parent.path().join("other-session");
    std::fs::create_dir_all(&sibling).unwrap();
    std::fs::write(sibling.join("keep"), "keep").unwrap();
    let memory = JsonlSessionStore::temporary();
    let agent = lifecycle_agent(&root, memory.clone());
    let (message, artifact) = artifact_message(&agent, "pending").await;

    let outcome = cleanup_artifacts(&agent).await.unwrap();
    assert_eq!(outcome.deleted, 0);
    assert!(root.join(&artifact.path).is_file());

    let concurrent_agent = std::sync::Arc::new(lifecycle_agent(&root, memory.clone()));
    let cleanup_agent = std::sync::Arc::clone(&concurrent_agent);
    let cleanup = tokio::spawn(async move { cleanup_artifacts(&cleanup_agent).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!cleanup.is_finished());

    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(message.clone())],
        )
        .await
        .unwrap();
    mark_artifacts_durable(&agent, std::slice::from_ref(&message)).await;
    let concurrent_outcome = cleanup.await.unwrap().unwrap();
    assert_eq!(concurrent_outcome.deleted, 0);
    assert!(root.join(&artifact.path).is_file());
    agent.delete_session().await.unwrap();
    assert!(!root.exists());
    assert_eq!(
        std::fs::read_to_string(sibling.join("keep")).unwrap(),
        "keep"
    );
    assert!(
        memory
            .session_entries("artifact-session")
            .await
            .unwrap()
            .is_empty()
    );
}
#[tokio::test]
async fn release_drops_publications_without_deleting_files_it_does_not_own() {
    let root = tempfile::tempdir().unwrap();
    let agent = lifecycle_agent(root.path(), JsonlSessionStore::temporary());
    let first_raw = "first externally owned output\n".repeat(2_000);
    let second_raw = "second externally owned output\n".repeat(2_000);
    let first_existing = write_content_addressed_artifact(root.path(), &first_raw)
        .await
        .unwrap()
        .artifact;
    let second_existing = write_content_addressed_artifact(root.path(), &second_raw)
        .await
        .unwrap()
        .artifact;
    let first = write_raw_output_artifact(&agent, &first_raw).await.unwrap();
    let second = write_raw_output_artifact(&agent, &second_raw)
        .await
        .unwrap();
    assert_eq!(agent.runtime.tools.in_flight_artifacts.lock().len(), 2);

    release_unpersisted_artifacts(
        &agent,
        &[
            inactive_artifact_message(&first),
            inactive_artifact_message(&second),
        ],
    )
    .await;

    assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
    let first_path = root.path().join(&first.path);
    let second_path = root.path().join(&second.path);
    assert_eq!(first.path, first_existing.path);
    assert_eq!(second.path, second_existing.path);
    assert_eq!(std::fs::read(&first_path).unwrap(), first_raw.as_bytes());
    assert_eq!(std::fs::read(&second_path).unwrap(), second_raw.as_bytes());

    let outcome = cleanup_artifacts(&agent).await.unwrap();
    assert_eq!(outcome.deleted, 2);
    assert!(!first_path.exists());
    assert!(!second_path.exists());
}

#[tokio::test]
async fn release_owned_publication_completes_and_removes_unpersisted_bytes() {
    let root = tempfile::tempdir().unwrap();
    let agent = std::sync::Arc::new(lifecycle_agent(root.path(), JsonlSessionStore::temporary()));
    let raw = "runtime-owned unpublished output\n".repeat(2_000);
    let artifact = write_raw_output_artifact(&agent, &raw).await.unwrap();
    let artifact_path = root.path().join(&artifact.path);
    let message = inactive_artifact_message(&artifact);
    let release_agent = std::sync::Arc::clone(&agent);
    let mut release = tokio::spawn(async move {
        release_unpersisted_artifacts(&release_agent, &[message]).await;
    });

    let completed_promptly =
        if let Ok(result) = tokio::time::timeout(Duration::from_secs(2), &mut release).await {
            result.unwrap();
            true
        } else {
            agent.runtime.tools.in_flight_artifacts.lock().clear();
            release.await.unwrap();
            false
        };

    assert!(
        completed_promptly,
        "artifact release must not wait on its own publication lock"
    );
    assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
    assert!(!artifact_path.exists());
}

#[tokio::test]
async fn runtime_recovery_reports_deletion_and_preserves_live_transcripts() {
    let deleted_root = tempfile::tempdir().unwrap();
    let deleted_path = deleted_root.path().join("artifact-session");
    let deleted_agent = lifecycle_agent(&deleted_path, JsonlSessionStore::temporary());
    std::fs::write(deleted_path.join(".delete-pending"), b"").unwrap();

    assert!(
        recover_pending_artifact_deletion(&deleted_agent)
            .await
            .unwrap()
    );
    assert!(!deleted_path.exists());

    let live_root = tempfile::tempdir().unwrap();
    let live_path = live_root.path().join("artifact-session");
    let live_memory = JsonlSessionStore::temporary();
    let live_agent = lifecycle_agent(&live_path, live_memory.clone());
    live_memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::user(
                "durable transcript",
            ))],
        )
        .await
        .unwrap();
    std::fs::write(live_path.join(".delete-pending"), b"").unwrap();

    assert!(
        !recover_pending_artifact_deletion(&live_agent)
            .await
            .unwrap()
    );
    assert!(live_path.exists());
    assert!(!live_path.join(".delete-pending").exists());
    assert!(
        !live_memory
            .session_entries("artifact-session")
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn jsonl_cleanup_and_session_delete_use_all_entries_and_exact_subtree() {
    let parent = tempfile::tempdir().unwrap();
    let sessions = parent.path().join("sessions");
    let root = parent.path().join("artifact-session");
    let memory = JsonlSessionStore::new(&sessions);
    let agent = Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(&root)
        .session_id("artifact-session")
        .memory(memory.clone())
        .build()
        .unwrap();
    let (message, artifact) = artifact_message(&agent, "jsonl").await;
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(message)],
        )
        .await
        .unwrap();
    agent.runtime.tools.in_flight_artifacts.lock().clear();
    let orphan = write_content_addressed_artifact(&root, &"jsonl orphan\n".repeat(3_000))
        .await
        .unwrap()
        .artifact;

    let outcome = agent.cleanup_tool_output_artifacts().await.unwrap();
    assert_eq!(outcome.deleted, 1);
    assert!(root.join(artifact.path).is_file());
    assert!(!root.join(orphan.path).exists());

    agent.delete_session().await.unwrap();
    assert!(!memory.session_path("artifact-session").exists());
    assert!(!root.exists());
    assert!(sessions.exists());
}

#[tokio::test]
async fn failed_artifact_delete_is_retried_after_authoritative_transcript_delete() {
    let parent = tempfile::tempdir().unwrap();
    let sessions = parent.path().join("sessions");
    let root = parent.path().join("artifact-session");
    let memory = JsonlSessionStore::new(&sessions);
    let agent = Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(&root)
        .session_id("artifact-session")
        .memory(memory.clone())
        .build()
        .unwrap();
    let (message, artifact) = artifact_message(&agent, "recover-delete").await;
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(message)],
        )
        .await
        .unwrap();
    agent.runtime.tools.in_flight_artifacts.lock().clear();
    agent
        .runtime
        .tools
        .artifact_fault_once
        .store(ARTIFACT_FAULT_REMOVE, std::sync::atomic::Ordering::SeqCst);

    assert!(agent.delete_session().await.is_err());
    assert!(!memory.session_path("artifact-session").exists());
    assert!(root.join(artifact.path).exists());
    assert!(root.join(".delete-pending").exists());

    agent.delete_session().await.unwrap();
    assert!(!root.exists());
}

#[test]
fn artifact_root_rejects_a_second_session_through_equivalent_spelling() {
    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("artifact-root");
    let first = Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(&root)
        .session_id("session-a")
        .build()
        .unwrap();

    let Err(error) = Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(parent.path().join("./artifact-root"))
        .session_id("session-b")
        .build()
    else {
        panic!("a second session must not share an artifact root");
    };

    assert!(error.to_string().contains("different session"));
    assert_eq!(
        std::fs::read(root.join(ARTIFACT_SESSION_MARKER)).unwrap(),
        b"session-a"
    );
    drop(first);
}

#[tokio::test]
async fn exclusive_cleanup_prunes_crash_left_canonical_temporary_files() {
    let root = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::temporary();
    let agent = lifecycle_agent(root.path(), memory);
    let digest = "b".repeat(64);
    let prefix = root.path().join(ARTIFACT_ROOT).join("bb");
    std::fs::create_dir_all(&prefix).unwrap();
    let temporary = prefix.join(format!(".{digest}.{}.tmp", uuid::Uuid::new_v4()));
    std::fs::write(&temporary, b"crash-left").unwrap();

    let outcome = cleanup_artifacts(&agent).await.unwrap();

    assert_eq!(outcome.deleted, 1);
    assert!(!temporary.exists());
}
#[tokio::test]
async fn cleanup_remove_failure_preserves_orphan_for_retry() {
    let root = tempfile::tempdir().unwrap();
    let memory = JsonlSessionStore::temporary();
    let agent = lifecycle_agent(root.path(), memory);
    let orphan = write_content_addressed_artifact(root.path(), &"orphan\n".repeat(4_000))
        .await
        .unwrap()
        .artifact;
    agent
        .runtime
        .tools
        .artifact_fault_once
        .store(ARTIFACT_FAULT_REMOVE, std::sync::atomic::Ordering::SeqCst);

    let error = cleanup_artifacts(&agent).await.unwrap_err();

    assert!(
        error
            .to_string()
            .contains("injected artifact filesystem failure")
    );
    assert!(root.path().join(orphan.path).is_file());
}

#[tokio::test]
async fn fresh_runtime_recovers_tombstone_after_transcript_delete() {
    let parent = tempfile::tempdir().unwrap();
    let sessions = parent.path().join("sessions");
    let artifact_sessions = sessions.join("artifacts").join("sessions");
    let root = artifact_sessions.join("artifact-session");
    let memory = JsonlSessionStore::new(&sessions);
    let agent = Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(&root)
        .session_id("artifact-session")
        .memory(memory.clone())
        .build()
        .unwrap();
    let (message, artifact) = artifact_message(&agent, "fresh-recovery").await;
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(message)],
        )
        .await
        .unwrap();
    agent.runtime.tools.in_flight_artifacts.lock().clear();
    agent
        .runtime
        .tools
        .artifact_fault_once
        .store(ARTIFACT_FAULT_REMOVE, std::sync::atomic::Ordering::SeqCst);
    assert!(agent.delete_session().await.is_err());
    assert!(root.join(&artifact.path).exists());
    drop(agent);

    let recovered = recover_pending_artifact_deletions(&artifact_sessions, &sessions).unwrap();

    assert_eq!(recovered, 1);
    assert!(!root.exists());
}

#[tokio::test]
async fn stale_tombstone_is_cleared_while_transcript_is_live() {
    let parent = tempfile::tempdir().unwrap();
    let sessions = parent.path().join("sessions");
    let artifact_sessions = sessions.join("artifacts").join("sessions");
    let root = artifact_sessions.join("artifact-session");
    let memory = JsonlSessionStore::new(&sessions);
    let agent = Agent::builder()
        .provider(noop_provider())
        .tool_output_artifact_dir(&root)
        .session_id("artifact-session")
        .memory(memory.clone())
        .build()
        .unwrap();
    memory
        .append_entries(
            "artifact-session",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::user(
                "live transcript",
            ))],
        )
        .await
        .unwrap();
    std::fs::write(root.join(".delete-pending"), b"").unwrap();
    drop(agent);

    let recovered = recover_pending_artifact_deletions(&artifact_sessions, &sessions).unwrap();

    assert_eq!(recovered, 0);
    assert!(root.exists());
    assert!(!root.join(".delete-pending").exists());
    assert!(memory.session_path("artifact-session").exists());
}
