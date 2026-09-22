use super::*;

const ID: &str = "dev.example.selected";

fn package(path: &Path, id: &str, version: &str) {
    fs::create_dir_all(path).unwrap();
    fs::write(
        path.join(MANIFEST_FILE_NAME),
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = {version:?}\nartifact = \"plugin.wasm\"\n"
        ),
    )
    .unwrap();
    fs::write(
        path.join("plugin.wasm"),
        include_bytes!("../tool_catalog_guest.wasm"),
    )
    .unwrap();
}

fn assert_version(path: &Path, version: &str) {
    assert_eq!(
        validated_package(path).unwrap().version.to_string(),
        version
    );
}

#[test]
fn confirmed_remove_accepts_unchanged_package_and_ignores_unrelated_changes() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    let unrelated = catalog.join(ID);
    package(&selected, ID, "1.0.0");
    package(&unrelated, "dev.example.other", "1.0.0");
    let runtime = PluginRuntime::new(None).unwrap();
    let confirmation = runtime.prepare_remove(ID, &catalog).unwrap();
    let cloned = confirmation.clone();
    assert!(
        selected.exists(),
        "preparation must not mutate package bytes"
    );
    fs::write(unrelated.join("new-file"), b"unrelated").unwrap();

    runtime.remove_confirmed(&cloned).unwrap();

    assert!(!selected.exists());
    assert_eq!(fs::read(unrelated.join("new-file")).unwrap(), b"unrelated");
    assert!(runtime.remove_confirmed(&confirmation).is_err());
}

#[test]
fn confirmed_remove_rejects_changed_manifest_artifact_and_tree_contents() {
    let runtime = PluginRuntime::new(None).unwrap();
    for change in [
        "manifest",
        "artifact",
        "resource",
        "receipt",
        "new-file",
        "new-directory",
        "removed-file",
        "renamed-file",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let selected = catalog.join("manual");
        package(&selected, ID, "1.0.0");
        fs::create_dir(selected.join("resources")).unwrap();
        fs::write(selected.join("resources/text"), b"before").unwrap();
        fs::write(selected.join(INSTALL_RECEIPT_FILE_NAME), b"receipt").unwrap();
        let confirmation = runtime.prepare_remove(ID, &catalog).unwrap();
        match change {
            "manifest" => package(&selected, ID, "2.0.0"),
            "artifact" => {
                let mut bytes = fs::read(selected.join("plugin.wasm")).unwrap();
                bytes[0] ^= 1;
                fs::write(selected.join("plugin.wasm"), bytes).unwrap();
            }
            "resource" => fs::write(selected.join("resources/text"), b"after!").unwrap(),
            "receipt" => fs::write(selected.join(INSTALL_RECEIPT_FILE_NAME), b"changed").unwrap(),
            "new-file" => fs::write(selected.join("new"), b"new").unwrap(),
            "new-directory" => fs::create_dir(selected.join("empty")).unwrap(),
            "removed-file" => fs::remove_file(selected.join("resources/text")).unwrap(),
            "renamed-file" => fs::rename(
                selected.join("resources/text"),
                selected.join("resources/renamed"),
            )
            .unwrap(),
            _ => unreachable!(),
        }
        let manifest = fs::read(selected.join(MANIFEST_FILE_NAME)).unwrap();
        let artifact = fs::read(selected.join("plugin.wasm")).unwrap();

        let error = runtime.remove_confirmed(&confirmation).unwrap_err();

        assert!(error.contains("changed"), "{change}: {error}");
        assert_eq!(
            fs::read(selected.join(MANIFEST_FILE_NAME)).unwrap(),
            manifest
        );
        assert_eq!(fs::read(selected.join("plugin.wasm")).unwrap(), artifact);
        // Fresh confirmation permits removal of the currently displayed revision.
        let fresh = runtime.prepare_remove(ID, &catalog).unwrap();
        runtime.remove_confirmed(&fresh).unwrap();
        assert!(!selected.exists());
    }
}

#[test]
fn confirmed_remove_rejects_relocated_manifest_identity() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    let relocated = catalog.join("relocated");
    package(&selected, ID, "1.0.0");
    let runtime = PluginRuntime::new(None).unwrap();
    let confirmation = runtime.prepare_remove(ID, &catalog).unwrap();
    fs::rename(&selected, &relocated).unwrap();
    package(&selected, "dev.example.other", "3.0.0");

    assert!(
        runtime
            .remove_confirmed(&confirmation)
            .unwrap_err()
            .contains("changed")
    );

    assert_version(&relocated, "1.0.0");
    assert_version(&selected, "3.0.0");
}

#[test]
fn confirmed_remove_rechecks_identity_ambiguity() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    let duplicate = catalog.join("duplicate");
    package(&selected, ID, "1.0.0");
    let runtime = PluginRuntime::new(None).unwrap();
    let confirmation = runtime.prepare_remove(ID, &catalog).unwrap();
    package(&duplicate, ID, "1.0.0");
    for invalid_artifact in [false, true] {
        if invalid_artifact {
            fs::remove_file(duplicate.join("plugin.wasm")).unwrap();
        }
        assert!(
            runtime
                .remove_confirmed(&confirmation)
                .unwrap_err()
                .contains("duplicate")
        );
        assert!(
            runtime
                .prepare_remove(ID, &catalog)
                .unwrap_err()
                .contains("duplicate")
        );
        assert_version(&selected, "1.0.0");
        assert!(duplicate.join(MANIFEST_FILE_NAME).exists());
    }
}

#[cfg(unix)]
#[test]
fn confirmed_remove_rejects_symlinks_added_after_preparation() {
    use std::os::unix::fs::symlink;

    let runtime = PluginRuntime::new(None).unwrap();
    for link in [
        "extra", "artifact", "manifest", "nested", "package", "catalog",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let selected = catalog.join("manual");
        let outside = temp.path().join("outside");
        package(&selected, ID, "1.0.0");
        package(&outside, ID, "1.0.0");
        let confirmation = runtime.prepare_remove(ID, &catalog).unwrap();
        match link {
            "extra" => symlink(outside.join("plugin.wasm"), selected.join("extra")).unwrap(),
            "artifact" | "manifest" => {
                let name = if link == "artifact" {
                    "plugin.wasm"
                } else {
                    MANIFEST_FILE_NAME
                };
                fs::remove_file(selected.join(name)).unwrap();
                symlink(outside.join(name), selected.join(name)).unwrap();
            }
            "nested" => symlink(&outside, selected.join("resources")).unwrap(),
            "package" => {
                fs::rename(&selected, catalog.join("moved")).unwrap();
                symlink(&outside, &selected).unwrap();
            }
            "catalog" => {
                let moved = temp.path().join("moved-catalog");
                fs::rename(&catalog, &moved).unwrap();
                symlink(&moved, &catalog).unwrap();
            }
            _ => unreachable!(),
        }

        assert!(runtime.remove_confirmed(&confirmation).is_err(), "{link}");
        if link != "package" {
            assert!(runtime.prepare_remove(ID, &catalog).is_err(), "{link}");
        }
        assert!(selected.join(MANIFEST_FILE_NAME).exists());
        assert_version(&outside, "1.0.0");
    }
}

#[test]
fn remove_resolves_manifest_identity_not_directory_basename() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manually-placed");
    let unrelated = catalog.join(ID);
    package(&selected, ID, "1.0.0");
    package(&unrelated, "dev.example.unrelated", "3.0.0");
    fs::write(unrelated.join("private"), b"unrelated bytes").unwrap();

    PluginRuntime::new(None)
        .unwrap()
        .remove_package(ID, &catalog)
        .unwrap();

    assert!(!selected.exists());
    assert_version(&unrelated, "3.0.0");
    assert_eq!(
        fs::read(unrelated.join("private")).unwrap(),
        b"unrelated bytes"
    );
}

#[test]
fn update_preserves_manual_path_and_unrelated_basename_collision() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manually-placed");
    let unrelated = catalog.join(ID);
    let source = temp.path().join("source");
    package(&selected, ID, "1.0.0");
    package(&unrelated, "dev.example.unrelated", "3.0.0");
    package(&source, ID, "2.0.0");
    fs::write(unrelated.join("private"), b"unrelated bytes").unwrap();

    let updated = PluginRuntime::new(None)
        .unwrap()
        .install_or_update(&source, &catalog)
        .unwrap();

    assert_eq!(updated.package_path, fs::canonicalize(&selected).unwrap());
    assert_version(&selected, "2.0.0");
    assert_version(&unrelated, "3.0.0");
    assert_eq!(
        fs::read(unrelated.join("private")).unwrap(),
        b"unrelated bytes"
    );
    let scan = CatalogScan::scan(&catalog);
    assert_eq!(scan.packages.len(), 2);
    assert!(scan.diagnostics.is_empty());
}

#[test]
fn mutations_reject_duplicate_identities_including_invalid_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let first = catalog.join(ID);
    let duplicate = catalog.join("manual-duplicate");
    let source = temp.path().join("source");
    package(&first, ID, "1.0.0");
    package(&duplicate, ID, "1.1.0");
    package(&source, ID, "2.0.0");
    let runtime = PluginRuntime::new(None).unwrap();
    let first_manifest = fs::read(first.join(MANIFEST_FILE_NAME)).unwrap();
    let duplicate_manifest = fs::read(duplicate.join(MANIFEST_FILE_NAME)).unwrap();

    for invalid_artifact in [false, true] {
        if invalid_artifact {
            fs::remove_file(duplicate.join("plugin.wasm")).unwrap();
        }
        assert!(
            runtime
                .remove_package(ID, &catalog)
                .unwrap_err()
                .contains("duplicate")
        );
        assert!(
            runtime
                .install_or_update(&source, &catalog)
                .unwrap_err()
                .contains("duplicate")
        );
        assert_eq!(
            fs::read(first.join(MANIFEST_FILE_NAME)).unwrap(),
            first_manifest
        );
        assert_eq!(
            fs::read(duplicate.join(MANIFEST_FILE_NAME)).unwrap(),
            duplicate_manifest
        );
    }
}

#[test]
fn mutations_never_claim_an_unrelated_destination() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let occupied = catalog.join(ID);
    let source = temp.path().join("source");
    package(&source, ID, "2.0.0");
    let runtime = PluginRuntime::new(None).unwrap();

    // Both a different package and an unrecognized directory are unrelated bytes.
    package(&occupied, "dev.example.unrelated", "3.0.0");
    fs::write(occupied.join("private"), b"unrelated bytes").unwrap();
    for malformed in [false, true] {
        if malformed {
            fs::write(occupied.join(MANIFEST_FILE_NAME), b"malformed manifest").unwrap();
        }
        let manifest = fs::read(occupied.join(MANIFEST_FILE_NAME)).unwrap();
        assert!(runtime.remove_package(ID, &catalog).is_err());
        assert!(runtime.install_or_update(&source, &catalog).is_err());
        assert_eq!(
            fs::read(occupied.join(MANIFEST_FILE_NAME)).unwrap(),
            manifest
        );
        assert_eq!(
            fs::read(occupied.join("private")).unwrap(),
            b"unrelated bytes"
        );
    }
}

#[test]
fn failed_update_preserves_manually_placed_package_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manually-placed");
    let source = temp.path().join("source");
    package(&selected, ID, "1.0.0");
    package(&source, ID, "2.0.0");
    fs::write(selected.join("private"), b"keep me").unwrap();
    fs::write(source.join("plugin.wasm"), b"invalid component").unwrap();
    let original = fs::read(selected.join("plugin.wasm")).unwrap();

    assert!(
        PluginRuntime::new(None)
            .unwrap()
            .install_or_update(&source, &catalog)
            .is_err()
    );

    assert_version(&selected, "1.0.0");
    assert_eq!(fs::read(selected.join("plugin.wasm")).unwrap(), original);
    assert_eq!(fs::read(selected.join("private")).unwrap(), b"keep me");
    assert!(!catalog.join(ID).exists());
}

#[cfg(unix)]
#[test]
fn mutations_reject_symlinked_catalog_package_and_manifest() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let outside = temp.path().join("outside");
    let source = temp.path().join("source");
    package(&outside.join(ID), ID, "1.0.0");
    package(&source, ID, "2.0.0");
    let runtime = PluginRuntime::new(None).unwrap();

    let root_link = temp.path().join("root-link");
    symlink(&outside, &root_link).unwrap();
    let catalog = temp.path().join("catalog");
    fs::create_dir(&catalog).unwrap();
    symlink(outside.join(ID), catalog.join(ID)).unwrap();
    let manifest_catalog = temp.path().join("manifest-catalog");
    fs::create_dir_all(manifest_catalog.join(ID)).unwrap();
    symlink(
        outside.join(ID).join(MANIFEST_FILE_NAME),
        manifest_catalog.join(ID).join(MANIFEST_FILE_NAME),
    )
    .unwrap();

    for root in [&root_link, &catalog, &manifest_catalog] {
        assert!(runtime.remove_package(ID, root).is_err());
        assert!(runtime.install_or_update(&source, root).is_err());
        assert_version(&outside.join(ID), "1.0.0");
    }
    assert!(
        fs::symlink_metadata(catalog.join(ID))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(
        fs::symlink_metadata(manifest_catalog.join(ID).join(MANIFEST_FILE_NAME))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[cfg(unix)]
#[test]
fn staging_failure_preserves_manual_package_and_cleans_transaction() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("catalog");
    let selected = catalog.join("manual");
    let source = temp.path().join("source");
    package(&selected, ID, "1.0.0");
    package(&source, ID, "2.0.0");
    fs::write(selected.join("private"), b"keep me").unwrap();
    symlink(selected.join("private"), source.join("extra-link")).unwrap();

    let error = PluginRuntime::new(None)
        .unwrap()
        .install_or_update(&source, &catalog)
        .unwrap_err();

    assert!(error.contains("ordinary file or directory"));
    assert_version(&selected, "1.0.0");
    assert_eq!(fs::read(selected.join("private")).unwrap(), b"keep me");
    assert!(!catalog.join(ID).exists());
    assert!(fs::read_dir(temp.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".mimir-plugin-install-")
    }));
}
