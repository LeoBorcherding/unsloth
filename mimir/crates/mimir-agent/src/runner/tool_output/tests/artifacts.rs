use super::*;

#[tokio::test]
async fn concurrent_identical_projections_reuse_one_complete_artifact() {
    let temp = tempfile::tempdir().unwrap();
    let agent = test_agent(temp.path());
    let raw = (0..20_000)
        .map(|index| format!("record {index}: {}", "payload ".repeat(32)))
        .collect::<Vec<_>>()
        .join("\n");
    let result = ToolResult::success(raw.clone());
    let input = serde_json::json!({"url": "https://example.com"});
    let projections = futures::future::join_all((0..16).map(|_| {
        project_tool_output(
            &agent,
            mimir_tools::tool_names::WEB_FETCH,
            &input,
            &result,
            Duration::ZERO,
        )
    }))
    .await;

    let artifacts = projections
        .iter()
        .map(|projection| {
            projection
                .raw_artifact
                .as_ref()
                .expect("artifact fallback is forbidden")
        })
        .collect::<Vec<_>>();
    assert!(artifacts.windows(2).all(|pair| {
        pair[0].path == pair[1].path
            && pair[0].sha256 == pair[1].sha256
            && pair[0].bytes == pair[1].bytes
    }));
    assert_eq!(
        artifacts
            .iter()
            .map(|artifact| &artifact.publication_id)
            .collect::<HashSet<_>>()
            .len(),
        artifacts.len()
    );
    let artifact_path = temp.path().join(&artifacts[0].path);
    assert_eq!(std::fs::read_to_string(&artifact_path).unwrap(), raw);
    assert_eq!(
        std::fs::read_dir(artifact_path.parent().unwrap())
            .unwrap()
            .count(),
        1
    );
}

#[cfg(unix)]
#[tokio::test]
async fn hard_link_source_failure_does_not_publish_an_existing_artifact() {
    let root = tempfile::tempdir().unwrap();
    let raw = "large exact artifact bytes\n".repeat(200_000);
    let existing = write_content_addressed_artifact(root.path(), &raw)
        .await
        .unwrap()
        .artifact;
    let artifact_path = root.path().join(&existing.path);
    let artifact_parent = artifact_path.parent().unwrap().to_path_buf();
    let (removed_tx, removed_rx) = std::sync::mpsc::sync_channel(1);
    let remover = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            for entry in std::fs::read_dir(&artifact_parent).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.')
                    && name.ends_with(".tmp")
                    && std::fs::remove_file(entry.path()).is_ok()
                {
                    removed_tx.send(()).unwrap();
                    return;
                }
            }
            std::thread::yield_now();
        }
        panic!("temporary artifact was not observed");
    });

    let error = write_content_addressed_artifact(root.path(), &raw)
        .await
        .expect_err("a missing hard-link source must not count as an existing destination");

    removed_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    remover.join().unwrap();
    assert_eq!(error.kind(), ErrorKind::NotFound);
    assert_eq!(std::fs::read(artifact_path).unwrap(), raw.as_bytes());
}
#[tokio::test]
async fn publication_lock_and_open_failures_fall_back_without_tracking_artifacts() {
    for fault in [
        ARTIFACT_FAULT_PUBLICATION_LOCK,
        ARTIFACT_FAULT_PUBLICATION_OPEN,
    ] {
        let root = tempfile::tempdir().unwrap();
        let agent = test_agent(root.path());
        agent
            .runtime
            .tools
            .artifact_fault_once
            .store(fault, std::sync::atomic::Ordering::SeqCst);

        let artifact = write_raw_output_artifact(&agent, &"large output\n".repeat(2_000)).await;

        assert!(artifact.is_none());
        assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
    }
}

#[test]
fn forged_artifact_paths_are_rejected_before_restoration_or_hydration() {
    let root = tempfile::tempdir().unwrap();
    let raw = "attacker-controlled but internally consistent content";
    let sha256 = sha256_hex(raw.as_bytes());
    let prefix = &sha256[..2];
    let canonical = format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.txt");
    let forged_paths = [
        format!("forged/tool-output/{prefix}/{sha256}.txt"),
        format!("{ARTIFACT_ROOT}/00/{sha256}.txt"),
        format!("{ARTIFACT_ROOT}/{prefix}/{}.txt", "0".repeat(64)),
        format!("{ARTIFACT_ROOT}/{prefix}/{sha256}.bin"),
    ];

    for path in std::iter::once(canonical.clone()).chain(forged_paths.iter().cloned()) {
        let full_path = root.path().join(&path);
        std::fs::create_dir_all(full_path.parent().unwrap()).unwrap();
        std::fs::write(&full_path, raw).unwrap();
    }

    let canonical_artifact = RawOutputArtifact {
        path: canonical,
        sha256: sha256.clone(),
        bytes: usize_to_u64(raw.len()),
        publication_id: String::new(),
    };
    assert_eq!(
        read_verified_artifact(root.path(), &canonical_artifact).as_deref(),
        Some(raw)
    );

    for path in forged_paths {
        let artifact = RawOutputArtifact {
            path,
            sha256: sha256.clone(),
            bytes: usize_to_u64(raw.len()),
            publication_id: String::new(),
        };
        assert!(read_verified_artifact(root.path(), &artifact).is_none());
        assert!(runtime_artifact_hint(root.path(), &artifact).is_none());
    }

    let uppercase_sha = sha256.to_ascii_uppercase();
    let uppercase_artifact = RawOutputArtifact {
        path: format!(
            "{ARTIFACT_ROOT}/{}/{uppercase_sha}.txt",
            &uppercase_sha[..2]
        ),
        sha256: uppercase_sha,
        bytes: usize_to_u64(raw.len()),
        publication_id: String::new(),
    };
    let uppercase_path = root.path().join(&uppercase_artifact.path);
    std::fs::create_dir_all(uppercase_path.parent().unwrap()).unwrap();
    std::fs::write(uppercase_path, raw).unwrap();
    assert!(read_verified_artifact(root.path(), &uppercase_artifact).is_none());
    assert!(runtime_artifact_hint(root.path(), &uppercase_artifact).is_none());
}

async fn assert_extension_swap_rejected(
    case: &str,
    raw: String,
    expected_extension: &str,
    forged_extension: &str,
) {
    let root = tempfile::tempdir().unwrap();
    let mut projection = project_tool_output(
        &test_agent(root.path()),
        mimir_tools::tool_names::WEB_FETCH,
        &serde_json::json!({"url": "https://example.com"}),
        &ToolResult::success(raw),
        Duration::ZERO,
    )
    .await;
    let original_artifact = projection.raw_artifact.clone().unwrap();
    assert_eq!(
        Path::new(&original_artifact.path)
            .extension()
            .and_then(std::ffi::OsStr::to_str),
        Some(expected_extension),
        "case: {case} must publish bytes with their detected extension"
    );

    let mut forged_artifact = original_artifact.clone();
    forged_artifact.path = Path::new(&forged_artifact.path)
        .with_extension(forged_extension)
        .to_string_lossy()
        .into_owned();
    let original_path = root.path().join(&original_artifact.path);
    let forged_path = root.path().join(&forged_artifact.path);
    std::fs::rename(original_path, &forged_path).unwrap();
    projection.model_text = projection.model_text.replace(
        &artifact_hint(&original_artifact),
        &artifact_hint(&forged_artifact),
    );
    projection.raw_artifact = Some(forged_artifact);

    let restored = projection.restored_display_text(Some(root.path()));
    assert_eq!(
        restored.source,
        RestoredToolDisplaySource::ModelProjection,
        "case: {case} must reject forged artifact restoration"
    );
    assert_eq!(restored.text, projection.model_text, "case: {case}");

    let mut details = serde_json::Value::Null;
    projection.write_to_details(&mut details);
    let mut messages = vec![mimir_types::Message::tool_result_with_details(
        "tool-extension-swap",
        mimir_tools::tool_names::WEB_FETCH,
        mimir_types::ToolResultContent::Text(projection.model_text.clone()),
        false,
        details,
    )];
    hydrate_artifact_recovery_paths(&mut messages, Some(root.path()));
    let hydrated = messages[0].as_tool_result().unwrap().display_content_text();
    assert_eq!(hydrated, projection.model_text, "case: {case}");
    assert!(
        !hydrated.contains(&forged_path.display().to_string()),
        "case: {case} must not expose a forged artifact path"
    );
}

#[tokio::test]
async fn artifact_extension_content_mismatch_cases_are_rejected() {
    let json_records = (0..2_000)
        .map(|index| format!("record-{index}-{}", "payload".repeat(16)))
        .collect::<Vec<_>>();
    let cases = [
        (
            "txt_extension_is_rejected_for_json_artifact_bytes",
            serde_json::to_string(&serde_json::json!({"records": json_records})).unwrap(),
            "json",
            "txt",
        ),
        (
            "json_extension_is_rejected_for_text_artifact_bytes",
            (0..2_000)
                .map(|index| format!("record {index}: {}", "plain text ".repeat(16)))
                .collect::<Vec<_>>()
                .join("\n"),
            "txt",
            "json",
        ),
    ];

    for (name, raw, expected_extension, forged_extension) in cases {
        assert_extension_swap_rejected(name, raw, expected_extension, forged_extension).await;
    }
}

#[cfg(unix)]
#[tokio::test]
async fn artifact_prefix_and_file_symlinks_are_rejected_for_reads_and_writes() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let raw = "exact artifact content";
    let sha256 = sha256_hex(raw.as_bytes());
    let prefix = sha256[..2].to_string();
    let filename = format!("{sha256}.txt");
    let relative = format!("{ARTIFACT_ROOT}/{prefix}/{filename}");
    let artifact = RawOutputArtifact {
        path: relative,
        sha256,
        bytes: usize_to_u64(raw.len()),
        publication_id: String::new(),
    };
    let tool_output_root = root.path().join(ARTIFACT_ROOT);
    std::fs::create_dir_all(&tool_output_root).unwrap();

    let prefix_path = tool_output_root.join(&prefix);
    symlink(external.path(), &prefix_path).unwrap();
    let write_error = write_content_addressed_artifact(root.path(), raw)
        .await
        .unwrap_err();
    assert_eq!(write_error.kind(), ErrorKind::InvalidData);

    let escaped_file = external.path().join(&filename);
    std::fs::write(&escaped_file, raw).unwrap();
    assert!(read_verified_artifact(root.path(), &artifact).is_none());
    assert!(runtime_artifact_hint(root.path(), &artifact).is_none());

    std::fs::remove_file(&prefix_path).unwrap();
    std::fs::create_dir(&prefix_path).unwrap();
    let artifact_path = prefix_path.join(&filename);
    symlink(&escaped_file, &artifact_path).unwrap();
    assert!(read_verified_artifact(root.path(), &artifact).is_none());
    assert!(runtime_artifact_hint(root.path(), &artifact).is_none());

    let write_error = write_content_addressed_artifact(root.path(), raw)
        .await
        .unwrap_err();
    assert_eq!(write_error.kind(), ErrorKind::InvalidData);
    assert_eq!(std::fs::read_to_string(escaped_file).unwrap(), raw);
}

#[cfg(unix)]
#[tokio::test]
async fn configured_root_and_ancestor_symlinks_never_touch_external_targets() {
    use std::os::unix::fs::symlink;

    let parent = tempfile::tempdir().unwrap();
    let external = tempfile::tempdir().unwrap();
    let marker = external.path().join("keep");
    std::fs::write(&marker, "external").unwrap();

    let root_link = parent.path().join("root-link");
    symlink(external.path(), &root_link).unwrap();
    assert!(
        Agent::builder()
            .provider(noop_provider())
            .tool_output_artifact_dir(&root_link)
            .session_id("artifact-session")
            .memory(JsonlSessionStore::temporary())
            .build()
            .is_err()
    );

    let safe = parent.path().join("safe");
    std::fs::create_dir(&safe).unwrap();
    let intermediate = safe.join("intermediate");
    symlink(external.path(), &intermediate).unwrap();
    let nested_root = intermediate.join("session");
    assert!(
        Agent::builder()
            .provider(noop_provider())
            .tool_output_artifact_dir(&nested_root)
            .session_id("artifact-session")
            .memory(JsonlSessionStore::temporary())
            .build()
            .is_err()
    );
    assert!(!external.path().join("session").exists());
    let internal_root = parent.path().join("internal-root");
    std::fs::create_dir(&internal_root).unwrap();
    symlink(external.path(), internal_root.join("artifacts")).unwrap();
    let internal_agent = lifecycle_agent(&internal_root, JsonlSessionStore::temporary());
    assert!(cleanup_artifacts(&internal_agent).await.is_err());
    internal_agent.delete_session().await.unwrap();
    assert!(!internal_root.exists());

    assert_eq!(std::fs::read_to_string(marker).unwrap(), "external");
}
