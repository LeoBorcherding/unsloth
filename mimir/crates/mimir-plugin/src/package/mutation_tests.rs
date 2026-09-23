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
        mimir_test_support::guest("tool_catalog"),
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

#[test]
fn manifest_metadata_is_optional_and_descriptive() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("described");
    package(&path, ID, "1.0.0");
    assert_eq!(
        validated_package(&path).unwrap().metadata,
        PackageMetadata::default()
    );

    let mut manifest = fs::read_to_string(path.join(MANIFEST_FILE_NAME)).unwrap();
    manifest.push_str(
        "name = \"Selected\"\ndescription = \"Does things.\"\nauthors = [\"Ada\"]\n\
         homepage = \"https://example.com\"\nlicense = \"MIT\"\nkeywords = [\"demo\"]\n",
    );
    fs::write(path.join(MANIFEST_FILE_NAME), &manifest).unwrap();
    let metadata = validated_package(&path).unwrap().metadata;
    assert_eq!(metadata.name.as_deref(), Some("Selected"));
    assert_eq!(metadata.authors, ["Ada"]);
    assert_eq!(metadata.keywords, ["demo"]);

    fs::write(
        path.join(MANIFEST_FILE_NAME),
        manifest + "lifetme = \"runtime\"\n",
    )
    .unwrap();
    assert!(
        validated_package(&path).is_err(),
        "a misspelled key is rejected"
    );
}

#[test]
fn manifest_services_are_named_once() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("services");
    package(&path, ID, "1.0.0");
    let manifest = fs::read_to_string(path.join(MANIFEST_FILE_NAME)).unwrap();
    let with = |services: &str| {
        fs::write(
            path.join(MANIFEST_FILE_NAME),
            format!("{manifest}\n[services]\n{services}\n"),
        )
        .unwrap();
        validated_package(&path).map(|package| package.services)
    };
    let services = with("provides = [\"a\"]\nrequires = [\"b\"]\noptional = [\"c\"]").unwrap();
    assert_eq!(
        (services.provides, services.requires, services.optional),
        (vec!["a".into()], vec!["b".into()], vec!["c".into()])
    );
    assert!(with("provides = [\"a\"]\nrequires = [\"a\"]").is_err());
    assert!(with("requires = [\"has space\"]").is_err());
}
