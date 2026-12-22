use std::{
    fs, thread,
    time::{Duration, Instant},
};

use tempfile::tempdir;

use super::*;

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
