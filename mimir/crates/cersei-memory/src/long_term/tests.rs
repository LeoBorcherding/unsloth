use super::*;

fn store() -> (tempfile::TempDir, MimirMemory) {
    let temp = tempfile::tempdir().expect("tempdir");
    let memory = MimirMemory::for_agent_dir(temp.path()).expect("memory opens");
    (temp, memory)
}

fn daily_file(agent_dir: &std::path::Path, date: &str) -> std::path::PathBuf {
    agent_dir
        .join("memory")
        .join("daily")
        .join(format!("{date}.md"))
}

fn days_ago(days: i64) -> String {
    (chrono::Utc::now().date_naive() - chrono::Duration::days(days)).to_string()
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

    let readback = memory.read_long_term(Some(&project), true).unwrap();
    assert!(readback.contains("Prefers concise final answers"));
    assert!(readback.contains("Run focused package tests"));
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
    assert!(
        memory
            .search("pnpm", 10, Some(&beta_identity), true)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        memory
            .search("beta", 10, Some(&beta_identity), true)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn daily_log_append_read_search_and_list() {
    let (temp, memory) = store();
    let project_dir = temp.path().join("repo");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project = ProjectIdentity::for_cwd(&project_dir);

    memory
        .append_daily_log(
            DailyLogRequest::user(
                "## Run summary\n- Fixed websocket retry backoff.",
                Some(project.clone()),
                Some("session-a".to_string()),
            ),
            true,
        )
        .unwrap();

    let today = chrono::Utc::now().date_naive().to_string();
    assert_eq!(memory.list_daily_logs().unwrap(), vec![today]);
    let log = memory
        .read_daily_log(None, Some(&project), true)
        .unwrap()
        .expect("daily log should exist");
    assert!(log.contains("websocket retry backoff"));

    let hits = memory
        .search("websocket retry", 10, Some(&project), true)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].source_path.contains("daily"));
}

#[test]
fn daily_log_retention_deletes_logs_older_than_three_days() {
    let (_temp, memory) = store();
    let expired = days_ago(DAILY_LOG_RETENTION_DAYS + 1);
    let cutoff = days_ago(DAILY_LOG_RETENTION_DAYS);
    let today = days_ago(0);
    let daily_dir = memory.path().join("memory").join("daily");
    let manual_file = daily_dir.join("manual.md");

    std::fs::write(
        daily_file(memory.path(), &expired),
        "expired-prune-marker should be deleted.",
    )
    .unwrap();
    std::fs::write(
        daily_file(memory.path(), &cutoff),
        "Cutoff daily context should be kept.",
    )
    .unwrap();
    std::fs::write(daily_file(memory.path(), &today), "Fresh daily context.").unwrap();
    std::fs::write(&manual_file, "Manual notes are not date-named daily logs.").unwrap();

    let dates = memory.list_daily_logs().unwrap();

    assert!(!dates.contains(&expired));
    assert!(dates.contains(&cutoff));
    assert!(dates.contains(&today));
    assert!(!daily_file(memory.path(), &expired).exists());
    assert!(daily_file(memory.path(), &cutoff).exists());
    assert!(manual_file.exists());
    assert!(
        memory
            .read_daily_log(Some(&expired), None, true)
            .unwrap()
            .is_none()
    );
    assert_eq!(memory.stats().unwrap().daily_blocks, 2);
    assert!(
        memory
            .search("expired-prune-marker", 10, None, true)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn opening_memory_prunes_expired_daily_logs() {
    let temp = tempfile::tempdir().expect("tempdir");
    let expired = days_ago(DAILY_LOG_RETENTION_DAYS + 1);
    let retained = days_ago(DAILY_LOG_RETENTION_DAYS);
    let daily_dir = temp.path().join("memory").join("daily");
    std::fs::create_dir_all(&daily_dir).unwrap();
    std::fs::write(daily_file(temp.path(), &expired), "Expired startup log.").unwrap();
    std::fs::write(daily_file(temp.path(), &retained), "Retained startup log.").unwrap();

    let memory = MimirMemory::for_agent_dir(temp.path()).expect("memory opens");

    assert!(!daily_file(memory.path(), &expired).exists());
    assert!(daily_file(memory.path(), &retained).exists());
    assert_eq!(memory.list_daily_logs().unwrap(), vec![retained]);
}

#[test]
fn untrusted_daily_log_write_is_skipped() {
    let (_temp, memory) = store();
    let writes = memory
        .append_daily_log(DailyLogRequest::user("Do not write", None, None), false)
        .unwrap();

    assert_eq!(writes, 0);
    assert_eq!(memory.stats().unwrap().daily_blocks, 0);
}

#[test]
fn stable_context_snapshot_is_bounded_and_project_scoped() {
    let (temp, memory) = store();
    let alpha_root = temp.path().join("repo-a");
    let beta_root = temp.path().join("repo-b");
    std::fs::create_dir_all(alpha_root.join(".git")).unwrap();
    std::fs::create_dir_all(beta_root.join(".git")).unwrap();
    let alpha = ProjectIdentity::for_cwd(&alpha_root);
    let beta = ProjectIdentity::for_cwd(&beta_root);

    memory
        .write_memory(MemoryWriteRequest::user(
            "project.preference.alpha",
            "Alpha uses cargo nextest.",
            MemoryScope::Project,
            Some(alpha.clone()),
            None,
        ))
        .unwrap();
    memory
        .write_memory(MemoryWriteRequest::user(
            "project.preference.beta",
            "Beta uses pnpm.",
            MemoryScope::Project,
            Some(beta),
            None,
        ))
        .unwrap();
    memory
        .append_daily_log(
            DailyLogRequest::lifecycle(
                "## Session close\n- Alpha fixed tests.",
                Some(alpha.clone()),
                None,
            ),
            true,
        )
        .unwrap();

    let snapshot = memory
        .stable_context_snapshot(Some(&alpha), true)
        .unwrap()
        .expect("snapshot should render");
    assert!(snapshot.contains("## Memory"));
    assert!(snapshot.contains("Daily log"));
    assert!(snapshot.contains("MEMORY.md"));
    assert!(snapshot.contains("Alpha uses cargo nextest"));
    assert!(snapshot.contains("Alpha fixed tests"));
    assert!(!snapshot.contains("Beta uses pnpm"));
    assert!(snapshot.len() <= 16_000);
}

#[test]
fn long_term_write_refreshes_stable_snapshot_but_daily_write_does_not() {
    let (_temp, memory) = store();
    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.editor",
            "Use helix.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    let first = memory
        .stable_context_snapshot(None, true)
        .unwrap()
        .expect("initial snapshot");
    assert!(first.contains("Use helix"));

    memory
        .append_daily_log(
            DailyLogRequest::user("Daily write after snapshot", None, None),
            true,
        )
        .unwrap();
    let unchanged = memory
        .stable_context_snapshot(None, true)
        .unwrap()
        .expect("cached snapshot");
    assert!(!unchanged.contains("Daily write after snapshot"));

    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.shell",
            "Use zsh.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    let refreshed = memory
        .stable_context_snapshot(None, true)
        .unwrap()
        .expect("refreshed snapshot");
    assert!(refreshed.contains("Use zsh"));
    assert!(refreshed.contains("Daily write after snapshot"));
}

#[test]
fn privacy_filter_allows_benign_sk_substrings_but_rejects_openai_style_keys() {
    let (_temp, memory) = store();

    let benign = memory
        .write_memory(MemoryWriteRequest::user(
            "project.tool.task_runner",
            "Use the task-runner helper for scheduled checks.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    assert!(matches!(benign, MemoryWriteOutcome::Created { .. }));

    let secret = memory
        .write_memory(MemoryWriteRequest::user(
            "user.secret.example",
            "sk-abcdefghijklmnopqrstuvwxyz123456",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    assert!(matches!(secret, MemoryWriteOutcome::Rejected { .. }));
}

#[test]
fn stats_count_long_term_and_daily_blocks_only() {
    let (_temp, memory) = store();
    memory
        .write_memory(MemoryWriteRequest::user(
            "user.preference.editor",
            "Use helix.",
            MemoryScope::Global,
            None,
            None,
        ))
        .unwrap();
    memory
        .append_daily_log(
            DailyLogRequest::lifecycle("Session finished", None, None),
            true,
        )
        .unwrap();

    let stats = memory.stats().unwrap();
    assert_eq!(stats.long_term_blocks, 1);
    assert_eq!(stats.daily_blocks, 1);
}
