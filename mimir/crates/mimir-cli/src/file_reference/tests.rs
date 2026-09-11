use std::{
    fs, thread,
    time::{Duration, Instant},
};

use tempfile::tempdir;

use super::*;
use mimir_tools::skills::SkillMeta;

fn skill(name: &str, description: &str) -> SkillMeta {
    SkillMeta {
        name: name.to_string(),
        description: description.to_string(),
        path: None,
        bundled: false,
    }
}

#[test]
fn picker_ignores_stale_snapshots() {
    let mut picker = MentionPicker::default();
    picker.open_or_update(ReferenceToken::new(0, 5, "src".to_string()));
    picker.update_snapshot(FileReferenceSnapshot {
        query: "old".to_string(),
        ..FileReferenceSnapshot::default()
    });

    assert_eq!(picker.snapshot().query, "src");
}

#[test]
fn picker_accepts_prefix_snapshots() {
    let mut picker = MentionPicker::default();
    picker.open_or_update(ReferenceToken::new(0, 4, "samp".to_string()));
    picker.update_snapshot(FileReferenceSnapshot {
        query: "sam".to_string(),
        matches: vec![FileReferenceMatch {
            score: 10,
            path: PathBuf::from("sample.txt"),
            kind: RunReferenceKind::File,
            root: PathBuf::from("."),
            indices: vec![0, 1, 2],
        }],
        total_match_count: 1,
        scanned_file_count: 1,
        walk_complete: false,
        directory: false,
    });

    assert_eq!(picker.snapshot().query, "sam");
    assert_eq!(
        picker
            .selected_match()
            .map(FileReferenceMatch::display_path),
        Some("sample.txt".to_string())
    );
}

#[test]
fn picker_keeps_previous_matches_while_next_query_loads() {
    let mut picker = MentionPicker::default();
    picker.open_or_update(ReferenceToken::new(0, 4, "sam".to_string()));
    picker.update_snapshot(FileReferenceSnapshot {
        query: "sam".to_string(),
        matches: vec![FileReferenceMatch {
            score: 10,
            path: PathBuf::from("sample.txt"),
            kind: RunReferenceKind::File,
            root: PathBuf::from("."),
            indices: vec![0, 1, 2],
        }],
        total_match_count: 1,
        scanned_file_count: 1,
        walk_complete: false,
        directory: false,
    });

    picker.open_or_update(ReferenceToken::new(0, 5, "samp".to_string()));

    assert_eq!(
        picker
            .selected_match()
            .map(FileReferenceMatch::display_path),
        Some("sample.txt".to_string())
    );
}

#[test]
fn picker_keeps_root_snapshot_separate_from_fuzzy_results() {
    let mut picker = MentionPicker::default();
    picker.open_or_update(ReferenceToken::new(0, 1, String::new()));
    picker.update_snapshot(FileReferenceSnapshot {
        query: String::new(),
        matches: vec![FileReferenceMatch {
            score: 10,
            path: PathBuf::from("docs"),
            kind: RunReferenceKind::Directory,
            root: PathBuf::from("."),
            indices: vec![0, 1, 2],
        }],
        total_match_count: 1,
        scanned_file_count: 1,
        walk_complete: true,
        directory: false,
    });

    assert!(picker.snapshot().matches.is_empty());
}

#[test]
fn picker_groups_skills_before_files_in_all_mode() {
    let mut picker = MentionPicker::default();
    picker.open_or_update_with_catalog(
        ReferenceToken::new(0, 1, String::new()),
        vec![skill("deploy", "Deploy application")],
        Vec::new(),
    );
    picker.update_snapshot(FileReferenceSnapshot {
        query: String::new(),
        matches: vec![FileReferenceMatch {
            score: 10,
            path: PathBuf::from("sample.txt"),
            kind: RunReferenceKind::File,
            root: PathBuf::from("."),
            indices: vec![0, 1, 2],
        }],
        total_match_count: 1,
        scanned_file_count: 1,
        walk_complete: true,
        directory: true,
    });

    let rows = picker.mention_rows();

    assert!(matches!(rows[0].selection, MentionSelection::Skill(_)));
    assert!(matches!(rows[1].selection, MentionSelection::File(_)));
    picker.cycle_mode_next();
    assert_eq!(picker.mode(), MentionSearchMode::Filesystem);
    assert!(
        picker
            .mention_rows()
            .iter()
            .all(|row| matches!(row.selection, MentionSelection::File(_)))
    );
    picker.cycle_mode_next();
    assert_eq!(picker.mode(), MentionSearchMode::Skills);
    assert!(
        picker
            .mention_rows()
            .iter()
            .all(|row| matches!(row.selection, MentionSelection::Skill(_)))
    );
}

#[test]
fn picker_fuzzy_matches_skill_names() {
    let mut picker = MentionPicker::default();
    picker.open_or_update_with_catalog(
        ReferenceToken::new(0, 4, "dpy".to_string()),
        vec![
            skill("deploy", "Deploy application"),
            skill("review", "Review code"),
        ],
        Vec::new(),
    );

    let rows = picker.mention_rows();

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].display_name, "deploy");
}

#[test]
fn picker_ranks_stronger_skill_name_matches_first() {
    let mut picker = MentionPicker::default();
    picker.open_or_update_with_catalog(
        ReferenceToken::new(0, 4, "dpy".to_string()),
        vec![
            skill("review", "Deploy production safely"),
            skill("deploy", "Deploy application"),
        ],
        Vec::new(),
    );

    let rows = picker.mention_rows();

    assert_eq!(rows[0].display_name, "deploy");
    assert_eq!(rows[1].display_name, "review");
}

#[test]
fn picker_includes_subagents_and_filters_to_subagent_mode() {
    let mut picker = MentionPicker::default();
    picker.open_or_update_with_catalog(
        ReferenceToken::new(0, 4, "xpl".to_string()),
        vec![skill("explain", "Explain code")],
        vec![
            SubagentMention::new("general-purpose", "Handle general implementation work"),
            SubagentMention::new("explore", "Search and analyze the codebase"),
        ],
    );

    let rows = picker.mention_rows();
    assert!(rows.iter().any(|row| {
        matches!(&row.selection, MentionSelection::Subagent(subagent) if subagent.name == "explore")
    }));

    picker.cycle_mode_previous();
    assert_eq!(picker.mode(), MentionSearchMode::Subagents);
    assert!(
        picker
            .mention_rows()
            .iter()
            .all(|row| matches!(row.selection, MentionSelection::Subagent(_)))
    );
}

#[test]
fn directory_query_lists_root_entries() {
    let temp = tempdir().expect("temp dir");
    fs::create_dir(temp.path().join("docs")).expect("create docs");
    fs::create_dir(temp.path().join(".git")).expect("create git");
    fs::write(temp.path().join(".gitignore"), "target\n").expect("write gitignore");
    fs::write(temp.path().join("c.sh"), "echo ok").expect("write script");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("");
    let snapshot = wait_for_snapshot(&session, |candidate| candidate.directory);

    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "docs")
    );
    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "c.sh")
    );
    assert!(
        !snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == ".git")
    );
    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == ".gitignore")
    );
}

#[test]
fn slash_query_lists_directory_entries() {
    let temp = tempdir().expect("temp dir");
    fs::create_dir_all(temp.path().join("docs/content")).expect("create docs");
    fs::write(temp.path().join("docs/content/readme.md"), "hello").expect("write readme");
    fs::write(temp.path().join("docs/guide.md"), "hello").expect("write guide");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("docs/");
    let snapshot = wait_for_snapshot(&session, |candidate| candidate.directory);

    assert_eq!(snapshot.query, "docs/");
    assert!(snapshot.directory);
    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "docs/content")
    );
    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "docs/guide.md")
    );
    assert!(
        !snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "docs/content/readme.md")
    );
}

#[test]
fn slash_query_filters_directory_entries_by_prefix() {
    let temp = tempdir().expect("temp dir");
    fs::create_dir_all(temp.path().join("docs/content")).expect("create docs");
    fs::write(temp.path().join("docs/guide.md"), "hello").expect("write guide");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("docs/gui");
    let snapshot = wait_for_snapshot(&session, |candidate| candidate.directory);

    assert_eq!(snapshot.query, "docs/gui");
    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "docs/guide.md")
    );
    assert!(
        !snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "docs/content")
    );
}

#[test]
fn nucleo_session_finds_files_with_indices() {
    let temp = tempdir().expect("temp dir");
    fs::write(temp.path().join("sample.txt"), "hello").expect("write sample");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("samp");
    let snapshot = wait_for_snapshot(&session, |candidate| {
        candidate
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "sample.txt")
    });
    let file_match = snapshot
        .matches
        .iter()
        .find(|file_match| file_match.display_path() == "sample.txt")
        .expect("sample");
    assert_eq!(file_match.kind, RunReferenceKind::File);
    assert!(!file_match.indices.is_empty());
}

#[test]
fn nucleo_session_empty_query_returns_initial_files() {
    let temp = tempdir().expect("temp dir");
    fs::write(temp.path().join("alpha.txt"), "alpha").expect("write alpha");
    fs::write(temp.path().join("beta.txt"), "beta").expect("write beta");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("");
    let snapshot = wait_for_snapshot(&session, |candidate| {
        candidate
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "alpha.txt")
    });

    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "beta.txt")
    );
}

#[test]
fn nucleo_session_includes_hidden_paths() {
    let temp = tempdir().expect("temp dir");
    fs::write(temp.path().join(".hidden-sample"), "hello").expect("write hidden sample");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("hidden");
    let snapshot = wait_for_snapshot(&session, |candidate| {
        candidate
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == ".hidden-sample")
    });

    assert!(
        snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == ".hidden-sample")
    );
}

#[test]
fn nucleo_session_skips_hidden_directories() {
    let temp = tempdir().expect("temp dir");
    fs::create_dir(temp.path().join(".cache")).expect("create hidden dir");
    fs::write(temp.path().join(".cache/hidden-sample"), "hello").expect("write hidden sample");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("hidden");
    let snapshot = wait_for_snapshot(&session, |candidate| candidate.walk_complete);

    assert!(
        !snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == ".cache/hidden-sample")
    );
}

#[test]
fn nucleo_session_respects_repo_gitignore() {
    let temp = tempdir().expect("temp dir");
    fs::create_dir(temp.path().join(".git")).expect("create git dir");
    fs::write(temp.path().join(".gitignore"), "ignored.txt\n").expect("write gitignore");
    fs::write(temp.path().join("ignored.txt"), "hidden by gitignore").expect("write ignored");
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(|| {}),
    );

    session.update_query("ignored");
    let snapshot = wait_for_snapshot(&session, |candidate| candidate.walk_complete);

    assert!(
        !snapshot
            .matches
            .iter()
            .any(|file_match| file_match.display_path() == "ignored.txt")
    );
}

#[test]
fn search_snapshot_notifies_the_ui_without_polling() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let temp = tempdir().expect("temp dir");
    fs::create_dir(temp.path().join("docs")).expect("create docs");
    let notifications = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&notifications);
    let session = FileReferenceSearchSession::new(
        checked_search_root(temp.path()).expect("root"),
        Arc::new(move || {
            observed.fetch_add(1, Ordering::Relaxed);
        }),
    );

    session.update_query("docs/");

    assert!(notifications.load(Ordering::Relaxed) > 0);
    assert!(session.drain_latest().is_some());
}
#[test]
fn completion_refresh_preserves_the_same_selected_candidate() {
    let candidate = |label: &str| mimir_plugin::CompletionCandidate {
        label: label.into(),
        description: None,
        replacement: label.into(),
        range: 0..1,
        cursor: label.len(),
    };
    let mut picker = MentionPicker::default();
    picker.open_completions(vec![candidate("#1"), candidate("#2"), candidate("#3")]);
    picker.select_next();
    assert_eq!(picker.selected_index(), 1);

    picker.open_completions(vec![candidate("#0"), candidate("#2"), candidate("#3")]);

    assert_eq!(picker.selected_index(), 1);
    assert_eq!(picker.selected_mention().unwrap().display_name, "#2");
}

fn wait_for_snapshot(
    session: &FileReferenceSearchSession,
    predicate: impl Fn(&FileReferenceSnapshot) -> bool,
) -> FileReferenceSnapshot {
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if let Some(candidate) = session.drain_latest()
            && predicate(&candidate)
        {
            return candidate;
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out waiting for file reference snapshot");
}
