use std::{
    fs, io,
    sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    },
};

use serde_json::json;

use super::DocumentSnapshot;
use crate::config::ConfigStore;

#[test]
fn absent_document_is_read_only_until_committed_and_returns_new_revision() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("nested/settings.json");
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    assert_eq!(snapshot.path(), path);
    assert_eq!(snapshot.value(), &json!({}));
    assert!(!path.parent().unwrap().exists());

    let saved = snapshot
        .update(|root| {
            root.insert("plugins".into(), json!({"example": {"enabled": false}}));
            Ok(())
        })
        .unwrap();
    assert_eq!(
        saved.value(),
        DocumentSnapshot::read(&path).unwrap().value()
    );
    assert_eq!(snapshot.value(), &json!({}));
    assert!(fs::read(&path).unwrap().ends_with(b"\n"));
    saved.update(|_| Ok(())).unwrap();
    assert_eq!(
        snapshot.update(|_| Ok(())).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

#[test]
fn edits_preserve_unknown_fields_and_do_not_log_secrets() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let unknown = json!({"secret": "do-not-log", "future": [null, {"nested": true}]});
    fs::write(
        &path,
        serde_json::to_vec(&json!({"unknown": unknown})).unwrap(),
    )
    .unwrap();
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    assert!(!format!("{snapshot:?}").contains("do-not-log"));
    let saved = snapshot
        .update(|root| {
            root.insert("theme".into(), json!("new"));
            Ok(())
        })
        .unwrap();
    assert_eq!(saved.value()["unknown"], unknown);
    assert_eq!(saved.value()["theme"], "new");
}

#[test]
fn exact_bytes_and_absence_are_part_of_revision() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let absent = DocumentSnapshot::read(&path).unwrap();
    fs::write(&path, b"{}").unwrap();
    assert_eq!(
        absent
            .update(|_| panic!("stale edit ran"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    fs::write(&path, b"{ }\n").unwrap();
    assert_eq!(
        snapshot
            .update(|_| panic!("stale edit ran"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    assert_eq!(fs::read(&path).unwrap(), b"{ }\n");
    fs::remove_file(&path).unwrap();
    assert_eq!(
        snapshot
            .update(|_| panic!("stale edit ran"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    assert!(!path.exists());
}

#[test]
fn malformed_and_non_object_documents_are_never_replaced() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    for bytes in ["{broken", "[]", "null", "42", ""] {
        fs::write(&path, bytes).unwrap();
        assert_eq!(
            DocumentSnapshot::read(&path).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            snapshot
                .update(|_| panic!("invalid edit ran"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), bytes);
    }
}

#[test]
fn failed_edit_leaves_bytes_unchanged_and_releases_lock() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    fs::write(&path, b"{\"keep\":1}").unwrap();
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    let error = snapshot
        .update(|root| {
            root.clear();
            Err(io::Error::other("invalid category edit"))
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "invalid category edit");
    assert_eq!(fs::read(&path).unwrap(), b"{\"keep\":1}");
    snapshot.update(|_| Ok(())).unwrap();
}

#[test]
fn external_edit_during_validation_is_not_overwritten_and_temp_is_cleaned() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    let error = snapshot
        .update(|root| {
            root.insert("ours".into(), json!(true));
            fs::write(&path, b"{\"external\":true}")
        })
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(fs::read(&path).unwrap(), b"{\"external\":true}");
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 2);
}

#[test]
fn concurrent_writers_serialize_and_only_one_stale_snapshot_can_commit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    let barrier = Arc::new(Barrier::new(3));
    let edits = Arc::new(AtomicUsize::new(0));
    let threads = (0..2)
        .map(|index| {
            let snapshot = snapshot.clone();
            let barrier = barrier.clone();
            let edits = edits.clone();
            std::thread::spawn(move || {
                barrier.wait();
                snapshot.update(|root| {
                    edits.fetch_add(1, Ordering::SeqCst);
                    root.insert("winner".into(), json!(index));
                    Ok(())
                })
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();
    let results = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
    assert_eq!(
        results
            .iter()
            .find_map(|result| result.as_ref().err())
            .unwrap()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    assert_eq!(edits.load(Ordering::SeqCst), 1);
    assert!(directory.path().join("settings.json.lock").is_file());
}

#[test]
fn settings_mutators_share_document_revisions_and_preserve_other_categories() {
    let directory = tempfile::tempdir().unwrap();
    let store = ConfigStore::from_agent_dir(directory.path());
    fs::write(store.settings_path(), b"{\"hooks\":{\"unknown\":true}}").unwrap();
    let snapshot = DocumentSnapshot::read(&store.settings_path()).unwrap();
    store.save_global_theme("new").unwrap();
    assert_eq!(
        snapshot.update(|_| Ok(())).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    let snapshot = DocumentSnapshot::read(&store.settings_path()).unwrap();
    assert!(store.toggle_hidden_model("provider", "model").unwrap());
    assert_eq!(
        snapshot.update(|_| Ok(())).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    let snapshot = DocumentSnapshot::read(&store.settings_path()).unwrap();
    assert_eq!(snapshot.value()["hooks"], json!({"unknown":true}));
    assert_eq!(snapshot.value()["ui"]["theme"], "new");
}

#[cfg(unix)]
#[test]
fn creates_private_files_and_atomically_replaces_preserving_existing_mode() {
    use std::{io::Read, os::unix::fs::PermissionsExt};
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let saved = DocumentSnapshot::read(&path)
        .unwrap()
        .update(|_| Ok(()))
        .unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        fs::metadata(directory.path().join("settings.json.lock"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    let mut old_file = fs::File::open(&path).unwrap();
    saved
        .update(|root| {
            root.insert("new".into(), json!(true));
            Ok(())
        })
        .unwrap();
    let mut old_bytes = String::new();
    old_file.read_to_string(&mut old_bytes).unwrap();
    assert_eq!(
        old_bytes, "{}\n",
        "existing readers retain the old complete document"
    );
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o640
    );
    assert_eq!(
        DocumentSnapshot::read(&path).unwrap().value(),
        &json!({"new":true})
    );
}

#[cfg(unix)]
#[test]
fn rejects_document_directory_and_lock_symlinks_without_touching_targets() {
    use std::os::unix::fs::symlink;
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("target.json");
    let path = directory.path().join("settings.json");
    let snapshot = DocumentSnapshot::read(&path).unwrap();
    fs::write(&target, b"{}").unwrap();
    symlink(&target, &path).unwrap();
    assert_eq!(
        DocumentSnapshot::read(&path).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        snapshot.update(|_| Ok(())).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    fs::remove_file(&path).unwrap();
    symlink(&target, directory.path().join("settings.json.lock")).unwrap();
    assert_eq!(
        snapshot.update(|_| Ok(())).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(!path.exists());
    assert_eq!(fs::read(&target).unwrap(), b"{}");

    let linked_directory = directory.path().join("linked");
    symlink(directory.path(), &linked_directory).unwrap();
    assert_eq!(
        DocumentSnapshot::read(&linked_directory.join("new.json"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    let dangling = directory.path().join("dangling.json");
    symlink(directory.path().join("absent.json"), &dangling).unwrap();
    assert_eq!(
        DocumentSnapshot::read(&dangling).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(!directory.path().join("absent.json").exists());
}
