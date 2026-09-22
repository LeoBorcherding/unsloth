//! Observable durable state and retention behavior, including external writers.
use std::{
    fs::{self, File, FileTimes, OpenOptions},
    io::Write,
};

use super::*;

const PLUGIN: &str = "com.example.snapshot";
fn service(root: &Path) -> PluginStateService {
    PluginStateService::new(root.into(), "project")
        .with_namespace_limit(PluginStateLimit::try_from(32).unwrap())
}
fn path(state: &PluginStateService) -> PathBuf {
    state
        .durable_namespace_path(PLUGIN, StateScope::Global)
        .join("state.json")
}
fn put(state: &PluginStateService, expected: Option<u64>, value: u8) -> Result<u64, StateError> {
    state.put(
        PLUGIN,
        StateScope::Global,
        b"key".to_vec(),
        expected,
        vec![value],
    )
}
fn value(state: &PluginStateService) -> StateEntry {
    state
        .get(PLUGIN, StateScope::Global, b"key")
        .unwrap()
        .unwrap()
}
fn revised_bytes(state: &PluginStateService, revision: u64, value: u8) -> Vec<u8> {
    let mut document: serde_json::Value =
        serde_json::from_slice(&fs::read(path(state)).unwrap()).unwrap();
    document["revision"] = revision.into();
    document["entries"][0]["revision"] = revision.into();
    document["entries"][0]["value"][0] = value.into();
    serde_json::to_vec(&document).unwrap()
}

#[test]
fn repeated_gets_and_paginated_reads_decode_a_retained_namespace_once() {
    let temp = tempfile::tempdir().unwrap();
    let writer = service(temp.path());
    writer
        .batch(
            PLUGIN,
            StateScope::Global,
            (0..1500)
                .map(|index| StateMutation::Put {
                    key: format!("cold/{index:04}").into_bytes(),
                    expected_revision: None,
                    value: vec![7; 1024],
                })
                .collect(),
        )
        .unwrap();
    let reader = service(temp.path());
    for _ in 0..20 {
        assert_eq!(
            reader
                .get(PLUGIN, StateScope::Global, b"cold/1000")
                .unwrap()
                .unwrap()
                .value
                .len(),
            1024
        );
    }
    let mut cursor = reader
        .cursor(PLUGIN, StateScope::Global, b"cold/".to_vec())
        .unwrap();
    let mut count = 0;
    loop {
        let page = cursor.next(17).unwrap();
        if page.is_empty() {
            break;
        }
        count += page.len();
    }
    assert_eq!(count, 1500);
    assert_eq!(reader.durable.decode_count(), 1);
}

#[test]
fn separate_service_commit_and_purge_invalidate_cached_values_cursors_and_cas() {
    let temp = tempfile::tempdir().unwrap();
    let writer = service(temp.path());
    put(&writer, None, 1).unwrap();
    let reader = service(temp.path());
    assert_eq!(value(&reader).value, [1]);
    let mut cursor = reader.cursor(PLUGIN, StateScope::Global, vec![]).unwrap();
    put(&writer, Some(1), 2).unwrap();
    assert_eq!(value(&reader).value, [2]);
    assert_eq!(reader.durable.decode_count(), 2);
    assert_eq!(cursor.next(1), Err(StateError::StaleCursor { current: 2 }));
    assert!(matches!(
        put(&reader, Some(1), 3),
        Err(StateError::RevisionConflict { .. })
    ));
    writer.purge(PLUGIN, StateScope::Global).unwrap();
    assert!(
        reader
            .get(PLUGIN, StateScope::Global, b"key")
            .unwrap()
            .is_none()
    );
    assert_eq!(reader.durable.decode_count(), 3);
}

#[test]
fn failed_mutation_preserves_both_disk_and_the_valid_read_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let state = service(temp.path());
    put(&state, None, 1).unwrap();
    let before = fs::read(path(&state)).unwrap();
    assert!(
        state
            .batch(
                PLUGIN,
                StateScope::Global,
                vec![
                    StateMutation::Put {
                        key: b"new".to_vec(),
                        expected_revision: None,
                        value: vec![2]
                    },
                    StateMutation::Delete {
                        key: b"key".to_vec(),
                        expected_revision: 99
                    },
                ]
            )
            .is_err()
    );
    assert_eq!(fs::read(path(&state)).unwrap(), before);
    assert_eq!(value(&state).value, [1]);
    assert!(
        state
            .get(PLUGIN, StateScope::Global, b"new")
            .unwrap()
            .is_none()
    );
    assert_eq!(state.durable.decode_count(), 0);
}

#[test]
fn replacement_with_identical_length_and_mtime_cannot_reuse_retained_identity() {
    let temp = tempfile::tempdir().unwrap();
    let state = service(temp.path());
    put(&state, None, 1).unwrap();
    let original = File::open(path(&state)).unwrap();
    let metadata = original.metadata().unwrap();
    let bytes = revised_bytes(&state, 2, 2);
    assert_eq!(bytes.len() as u64, metadata.len());
    let mut replacement = tempfile::NamedTempFile::new_in(path(&state).parent().unwrap()).unwrap();
    replacement.write_all(&bytes).unwrap();
    replacement
        .as_file()
        .set_times(FileTimes::new().set_modified(metadata.modified().unwrap()))
        .unwrap();
    replacement.persist(path(&state)).unwrap();
    assert_eq!(
        fs::metadata(path(&state)).unwrap().modified().unwrap(),
        metadata.modified().unwrap()
    );
    assert_eq!(value(&state).value, [2]);
    assert_eq!(state.durable.decode_count(), 1);
}

#[test]
fn in_place_edit_with_restored_mtime_is_detected_by_change_time() {
    let temp = tempfile::tempdir().unwrap();
    let state = service(temp.path());
    put(&state, None, 1).unwrap();
    let identity = same_file::Handle::from_path(path(&state)).unwrap();
    let modified = fs::metadata(path(&state)).unwrap().modified().unwrap();
    let bytes = revised_bytes(&state, 2, 2);
    let mut file = OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(path(&state))
        .unwrap();
    file.write_all(&bytes).unwrap();
    file.set_times(FileTimes::new().set_modified(modified))
        .unwrap();
    drop(file);
    assert_eq!(
        same_file::Handle::from_path(path(&state)).unwrap(),
        identity
    );
    assert_eq!(
        fs::metadata(path(&state)).unwrap().modified().unwrap(),
        modified
    );
    assert_eq!(value(&state).revision, 2);
    assert_eq!(state.durable.decode_count(), 1);
}

#[test]
fn deletion_and_invalid_external_state_never_serve_a_previous_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let state = service(temp.path());
    put(&state, None, 1).unwrap();
    let original = fs::read(path(&state)).unwrap();
    fs::remove_file(path(&state)).unwrap();
    assert!(
        state
            .get(PLUGIN, StateScope::Global, b"key")
            .unwrap()
            .is_none()
    );
    assert_eq!(state.durable.retained().0, 0);
    fs::write(path(&state), &original).unwrap();
    assert_eq!(value(&state).value, [1]);
    fs::write(path(&state), b"invalid").unwrap();
    assert!(state.get(PLUGIN, StateScope::Global, b"key").is_err());
    assert_eq!(state.durable.retained().0, 0);
    fs::write(path(&state), original).unwrap();
    assert_eq!(value(&state).value, [1]);
}

#[test]
fn retained_namespace_count_and_allocation_are_bounded() {
    let temp = tempfile::tempdir().unwrap();
    let state = service(temp.path());
    for index in 0..9 {
        state
            .put(
                &format!("com.example.p{index}"),
                StateScope::Global,
                b"key".to_vec(),
                None,
                vec![1],
            )
            .unwrap();
    }
    assert_eq!(state.durable.retained().0, 8);
    state
        .get("com.example.p0", StateScope::Global, b"key")
        .unwrap();
    assert_eq!(state.durable.decode_count(), 1); // Oldest snapshot was evicted.

    let bounded = service(temp.path());
    for index in 0..2 {
        // Native callers may supply spare Vec capacity; retention must account
        // for it even though the small value satisfies the write quota.
        let mut value = Vec::with_capacity(40 * 1024 * 1024);
        value.push(1);
        bounded
            .put(
                &format!("com.example.large{index}"),
                StateScope::Global,
                b"key".to_vec(),
                None,
                value,
            )
            .unwrap();
    }
    assert_eq!(bounded.durable.retained().0, 1);
    assert!(bounded.durable.retained().1 <= 64 * 1024 * 1024);
    bounded
        .put(
            "com.example.oversized",
            StateScope::Global,
            b"key".to_vec(),
            None,
            Vec::with_capacity(65 * 1024 * 1024),
        )
        .unwrap();
    assert_eq!(bounded.durable.retained().0, 1); // Oversized snapshot is not retained.
}

#[test]
fn cross_process_commit_invalidates_the_retained_snapshot() {
    const CHILD_ROOT: &str = "MIMIR_STATE_SNAPSHOT_TEST_ROOT";
    if let Some(root) = std::env::var_os(CHILD_ROOT) {
        let child = service(Path::new(&root));
        assert_eq!(put(&child, Some(1), 2), Ok(2));
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let state = service(temp.path());
    put(&state, None, 1).unwrap();
    let mut cursor = state.cursor(PLUGIN, StateScope::Global, vec![]).unwrap();
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "state::durable_tests::cross_process_commit_invalidates_the_retained_snapshot",
            "--exact",
        ])
        .env(CHILD_ROOT, temp.path())
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    assert_eq!(value(&state).value, [2]);
    assert_eq!(state.durable.decode_count(), 1);
    assert_eq!(cursor.next(1), Err(StateError::StaleCursor { current: 2 }));
    assert!(matches!(
        put(&state, Some(1), 3),
        Err(StateError::RevisionConflict { .. })
    ));
}
