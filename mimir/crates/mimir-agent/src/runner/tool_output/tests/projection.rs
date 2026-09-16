use super::*;

#[tokio::test]
async fn short_ansi_and_exact_limit_are_verbatim_but_overflow_is_bounded() {
    let temp = tempfile::tempdir().unwrap();
    let agent = test_agent(temp.path());
    for raw in [
        "\x1b[31mfatal: exact diagnostic\x1b[0m".to_string(),
        "x".repeat(MAX_MODEL_TEXT_CHARS),
        "界".repeat(MAX_MODEL_TEXT_CHARS),
    ] {
        let projection = project_tool_output(
            &agent,
            "generic",
            &serde_json::json!({}),
            &ToolResult::success(raw.clone()),
            Duration::ZERO,
        )
        .await;
        assert_eq!(projection.model_text, raw);
        assert!(projection.reductions.is_empty());
        assert!(projection.raw_artifact.is_none());
    }

    let raw = "界".repeat(MAX_MODEL_TEXT_CHARS + 1);
    let projection = project_tool_output(
        &agent,
        "generic",
        &serde_json::json!({}),
        &ToolResult::success(raw.clone()),
        Duration::ZERO,
    )
    .await;
    assert_ne!(projection.model_text, raw);

    assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
    assert!(projection.model_text.contains("chars omitted"));
    assert!(projection.raw_artifact.is_some());
    assert_eq!(projection.reductions.len(), 1);
}

#[tokio::test]
async fn oversized_generic_output_without_artifact_root_is_bounded_and_explicit() {
    let raw = format!("{}tail-界", "row 界🙂 payload ".repeat(4_000));
    let projection = project_tool_output(
        &test_agent_without_artifacts(),
        "unrecognized_output",
        &serde_json::json!({}),
        &ToolResult::success(raw.clone()),
        Duration::ZERO,
    )
    .await;

    assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
    assert!(
        projection
            .model_text
            .contains("Exact raw recovery is unavailable")
    );
    assert!(projection.model_text.contains('界'));
    assert_ne!(projection.model_text, raw);
    assert!(
        !projection
            .model_text
            .contains("Full raw tool output artifact:")
    );
    assert!(!projection.model_text.contains(ARTIFACT_ROOT));
    assert!(projection.raw_artifact.is_none());
    assert_eq!(
        projection.display.availability,
        ToolDisplayAvailability::CanonicalMessage
    );
    assert_eq!(projection.display.text, projection.model_text);
    assert!(
        projection
            .reductions
            .iter()
            .any(|reduction| reduction.kind == OutputReductionKind::GenericExcerpt)
    );
}

#[tokio::test]
async fn oversized_policy_and_contract_failures_are_bounded_with_recovery() {
    for retry_policy in [
        ToolRetryPolicy::ContractRejected,
        ToolRetryPolicy::PolicyDenied,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let diagnostic = format!(
            "{} diagnostic: retry with corrected input",
            retry_policy.as_str()
        );
        let raw = format!(
            "{diagnostic}\n{}",
            "oversized failure payload\n".repeat(2_000)
        );
        let result = ToolResult::error(raw.clone()).with_retry_policy(retry_policy);
        let projection = project_tool_output(
            &test_agent(temp.path()),
            "rejected_tool",
            &serde_json::json!({}),
            &result,
            Duration::ZERO,
        )
        .await;

        assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
        assert_ne!(projection.model_text, raw);
        assert!(projection.model_text.contains(&diagnostic));
        assert_eq!(
            projection.retention.failure.retry_policy,
            retry_policy.as_str()
        );
        assert!(
            projection
                .retention
                .failure
                .critical_lines
                .iter()
                .any(|line| line == &diagnostic)
        );
        let artifact = projection.raw_artifact.as_ref().unwrap();
        assert_eq!(
            std::fs::read_to_string(temp.path().join(&artifact.path)).unwrap(),
            raw
        );
    }

    let diagnostic = "contract_rejected diagnostic: preserve this retry guidance";
    let raw = format!("{diagnostic}\n{}", "unrecoverable payload\n".repeat(2_000));
    let result =
        ToolResult::error(raw.clone()).with_retry_policy(ToolRetryPolicy::ContractRejected);
    let projection = project_tool_output(
        &test_agent_without_artifacts(),
        "rejected_tool",
        &serde_json::json!({}),
        &result,
        Duration::ZERO,
    )
    .await;

    assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
    assert!(projection.model_text.contains(diagnostic));
    assert!(
        projection
            .model_text
            .contains("Exact raw recovery is unavailable")
    );
    assert!(projection.raw_artifact.is_none());
}

#[tokio::test]
async fn oversized_shell_output_with_artifact_write_failure_is_bounded_and_retained() {
    let artifact_root = tempfile::tempdir().unwrap();
    let agent = test_agent(artifact_root.path());
    std::fs::write(artifact_root.path().join("artifacts"), b"not a directory").unwrap();
    let raw = format!(
        "{}error: compilation failed at 界🙂\ntest result: FAILED. 0 passed; 1 failed\n",
        "   Compiling 界🙂 demo v0.1.0\n".repeat(4_000)
    );
    let result = shell_result(raw.clone(), 101);
    let projection = project_tool_output(
        &agent,
        mimir_tools::tool_names::SHELL,
        &serde_json::json!({"command": "cargo test -p demo"}),
        &result,
        Duration::from_millis(999),
    )
    .await;

    assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
    assert!(
        projection
            .model_text
            .contains("Exact raw recovery is unavailable")
    );
    assert!(projection.model_text.contains('界'));
    assert!(
        !projection
            .model_text
            .contains("Full raw tool output artifact:")
    );
    assert!(!projection.model_text.contains(ARTIFACT_ROOT));
    assert!(projection.raw_artifact.is_none());
    assert_eq!(
        projection.display.availability,
        ToolDisplayAvailability::CanonicalMessage
    );
    assert_eq!(projection.display.text, projection.model_text);
    assert!(projection.retention.failure.is_error);
    assert!(
        projection
            .retention
            .failure
            .critical_lines
            .iter()
            .any(|line| line.contains("compilation failed"))
    );
    assert_eq!(
        projection.retention.shell.as_ref().unwrap().exit_code,
        Some(101)
    );
    assert!(
        projection
            .reductions
            .iter()
            .any(|reduction| reduction.kind == OutputReductionKind::GenericExcerpt)
    );
}

#[tokio::test]
async fn oversized_projection_persists_bounded_fallback_and_one_artifact() {
    let temp = tempfile::tempdir().unwrap();
    let raw = (0..800)
        .map(|index| format!("web row {index}: {}", "detail ".repeat(80)))
        .collect::<Vec<_>>()
        .join("\n");
    let agent = test_agent(temp.path());
    let result = ToolResult::success(raw.clone());
    let projection = project_tool_output(
        &agent,
        mimir_tools::tool_names::WEB_FETCH,
        &serde_json::json!({"url": "https://example.com"}),
        &result,
        Duration::from_secs(1),
    )
    .await;

    assert_eq!(projection.display.text, raw);
    assert_eq!(
        projection
            .reductions
            .iter()
            .filter(|reduction| reduction.kind == OutputReductionKind::GenericExcerpt)
            .count(),
        1
    );
    let artifact = projection.raw_artifact.as_ref().unwrap();
    assert!(projection.model_text.contains(&artifact.path));
    assert_eq!(projection.model_text.matches(&artifact.path).count(), 2);
    assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
    let artifact_path = temp.path().join(&artifact.path);
    assert!(artifact_path.exists());
    assert_eq!(
        std::fs::read_dir(artifact_path.parent().unwrap())
            .unwrap()
            .count(),
        1
    );

    let mut details = serde_json::Value::Null;
    projection.write_to_details(&mut details);
    let persisted =
        ToolOutputProjection::from_details(&details, projection.model_text.clone()).unwrap();
    assert_eq!(
        persisted.display.availability,
        ToolDisplayAvailability::RawArtifactPreferred
    );
    assert_eq!(persisted.display.text, projection.model_text);

    assert_eq!(persisted.raw_artifact, projection.raw_artifact);
    assert_eq!(persisted.retention, projection.retention);
    assert!(
        details[ToolOutputProjection::DETAILS_KEY]
            .get("model_text")
            .is_none()
    );
    assert!(
        details[ToolOutputProjection::DETAILS_KEY]
            .get("display_fallback")
            .is_none()
    );
    let serialized_details = serde_json::to_string(&details).unwrap();
    assert!(serialized_details.len() < 50_000);
    assert!(!serialized_details.contains("web row 500:"));
    assert!(!serialized_details.contains(&temp.path().display().to_string()));

    let session_message = mimir_types::Message::tool_result_with_details(
        "tool-1",
        mimir_tools::tool_names::WEB_FETCH,
        mimir_types::ToolResultContent::Text(projection.model_text.clone()),
        false,
        details,
    );
    let session_line = serde_json::to_string(&session_message).unwrap();
    assert!(session_line.len() < 75_000);
    assert!(!session_line.contains("web row 500:"));
    assert!(!session_line.contains(&temp.path().display().to_string()));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one scenario verifies artifact relocation across persistence and display"
)]
async fn moved_artifact_root_rehydrates_current_model_path_and_verified_display() {
    let old_root = tempfile::tempdir().unwrap();
    let new_root = tempfile::tempdir().unwrap();
    let raw = (0..2_000)
        .map(|index| format!("record {index}: {}", "payload ".repeat(32)))
        .collect::<Vec<_>>()
        .join("\n");
    let projection = project_tool_output(
        &test_agent(old_root.path()),
        mimir_tools::tool_names::WEB_FETCH,
        &serde_json::json!({"url": "https://example.com"}),
        &ToolResult::success(raw.clone()),
        Duration::ZERO,
    )
    .await;
    let artifact = projection.raw_artifact.as_ref().unwrap();
    let old_path = old_root.path().join(&artifact.path);
    let new_path = new_root.path().join(&artifact.path);
    std::fs::create_dir_all(new_path.parent().unwrap()).unwrap();
    std::fs::copy(&old_path, &new_path).unwrap();

    let mut details = serde_json::Value::Null;
    projection.write_to_details(&mut details);
    let persisted_json = serde_json::to_string(&details).unwrap();
    assert!(!persisted_json.contains(&old_root.path().display().to_string()));
    assert!(!persisted_json.contains(&new_root.path().display().to_string()));

    let persisted =
        ToolOutputProjection::from_details(&details, projection.model_text.clone()).unwrap();
    let restored = persisted.restored_display_text(Some(new_root.path()));
    assert_eq!(restored.text, raw);
    assert_eq!(restored.source, RestoredToolDisplaySource::RawArtifact);
    assert_eq!(restored.artifact_path.as_deref(), Some(new_path.as_path()));

    let mut messages = vec![mimir_types::Message::tool_result_with_details(
        "tool-1",
        mimir_tools::tool_names::WEB_FETCH,
        mimir_types::ToolResultContent::Text(persisted.model_text.clone()),
        false,
        details.clone(),
    )];
    hydrate_artifact_recovery_paths(&mut messages, Some(new_root.path()));
    let runtime_text = messages[0].as_tool_result().unwrap().display_content_text();
    assert!(runtime_text.contains(&new_path.display().to_string()));
    assert!(!runtime_text.contains(&old_root.path().display().to_string()));

    assert!(runtime_text.chars().count() <= MAX_MODEL_TEXT_CHARS);

    std::fs::write(&new_path, "x".repeat(raw.len())).unwrap();
    let hash_mismatch = persisted.restored_display_text(Some(new_root.path()));
    assert_eq!(hash_mismatch.text, persisted.model_text);
    assert_eq!(
        hash_mismatch.source,
        RestoredToolDisplaySource::ModelProjection
    );
    assert!(hash_mismatch.artifact_path.is_none());

    let mut hash_corrupted_messages = vec![mimir_types::Message::tool_result_with_details(
        "tool-hash-corrupted",
        mimir_tools::tool_names::WEB_FETCH,
        mimir_types::ToolResultContent::Text(persisted.model_text.clone()),
        false,
        details.clone(),
    )];
    hydrate_artifact_recovery_paths(&mut hash_corrupted_messages, Some(new_root.path()));
    let hash_corrupted_model_text = hash_corrupted_messages[0]
        .as_tool_result()
        .unwrap()
        .display_content_text();
    assert_eq!(hash_corrupted_model_text, persisted.model_text);
    assert!(!hash_corrupted_model_text.contains(&new_path.display().to_string()));

    std::fs::write(&new_path, "short").unwrap();
    let byte_mismatch = persisted.restored_display_text(Some(new_root.path()));
    assert_eq!(byte_mismatch.text, persisted.model_text);
    assert_eq!(
        byte_mismatch.source,
        RestoredToolDisplaySource::ModelProjection
    );
    assert!(byte_mismatch.artifact_path.is_none());
    let mut size_corrupted_messages = vec![mimir_types::Message::tool_result_with_details(
        "tool-size-corrupted",
        mimir_tools::tool_names::WEB_FETCH,
        mimir_types::ToolResultContent::Text(persisted.model_text.clone()),
        false,
        details,
    )];
    hydrate_artifact_recovery_paths(&mut size_corrupted_messages, Some(new_root.path()));
    let size_corrupted_model_text = size_corrupted_messages[0]
        .as_tool_result()
        .unwrap()
        .display_content_text();
    assert_eq!(size_corrupted_model_text, persisted.model_text);
    assert!(!size_corrupted_model_text.contains(&new_path.display().to_string()));

    let mut traversal = persisted;
    traversal.raw_artifact.as_mut().unwrap().path = "../escape.txt".to_string();
    assert_eq!(
        traversal
            .restored_display_text(Some(new_root.path()))
            .source,
        RestoredToolDisplaySource::ModelProjection
    );
    let mut traversal_messages = vec![mimir_types::Message::tool_result_with_details(
        "tool-2",
        mimir_tools::tool_names::WEB_FETCH,
        mimir_types::ToolResultContent::Text(traversal.model_text.clone()),
        false,
        {
            let mut details = serde_json::Value::Null;
            traversal.write_to_details(&mut details);
            details
        },
    )];
    hydrate_artifact_recovery_paths(&mut traversal_messages, Some(new_root.path()));
    assert!(
        !traversal_messages[0]
            .as_tool_result()
            .unwrap()
            .display_content_text()
            .contains("escape.txt")
    );

    let mut absolute = traversal;
    absolute.raw_artifact.as_mut().unwrap().path = new_path.display().to_string();
    assert_eq!(
        absolute.restored_display_text(Some(new_root.path())).source,
        RestoredToolDisplaySource::ModelProjection
    );
}

#[tokio::test]
async fn large_anchored_read_jsonl_has_one_canonical_copy_and_restores_exactly() {
    let temp = tempfile::tempdir().unwrap();
    let raw = (0..3_000)
        .map(|line| format!("Anchor{line}§let value_{line} = {line};"))
        .collect::<Vec<_>>()
        .join("\n");
    let profile = ToolOutputProfile::FileRead(FileReadProfile {
        files: vec![FileReadEntry {
            path: "src/lib.rs".to_string(),
            include_anchors: true,
            file_hash: "hash".to_string(),
            start_line: Some(1),
            end_line: Some(3_000),
            total_lines: 3_000,
            lines_returned: 3_000,
            requested_start_line: Some(1),
            requested_end_line: Some(3_000),
            content_fingerprint: "fingerprint".to_string(),
        }],
        content_fingerprint: "result".to_string(),
    });
    let result = ToolResult::success(raw.clone()).with_output_profile(profile);
    let agent = test_agent(temp.path());
    let projection = project_tool_output(
        &agent,
        mimir_tools::tool_names::READ_FILE,
        &serde_json::json!({"paths": ["src/lib.rs"], "include_anchors": true}),
        &result,
        Duration::ZERO,
    )
    .await;

    assert_eq!(projection.display.text, raw);
    assert_eq!(projection.model_text, raw);
    assert!(projection.reductions.is_empty());
    assert!(projection.raw_artifact.is_some());
    assert!(projection.retention.source_reads[0].include_anchors);

    let mut details = result.details();
    projection.write_to_details(&mut details);
    let persisted_details = &details[ToolOutputProjection::DETAILS_KEY];
    assert!(persisted_details.get("display_fallback").is_none());
    assert!(persisted_details.get("model_text").is_none());
    assert_eq!(
        persisted_details["display_availability"],
        "raw_artifact_preferred"
    );
    assert!(persisted_details["raw_artifact"].is_object());

    let jsonl = serde_json::to_string(&mimir_types::Message::tool_result_with_details(
        "read-1",
        mimir_tools::tool_names::READ_FILE,
        mimir_types::ToolResultContent::Text(raw.clone()),
        false,
        details,
    ))
    .unwrap();
    let serialized_message: serde_json::Value = serde_json::from_str(&jsonl).unwrap();
    assert_eq!(exact_string_copies(&serialized_message, &raw), 1);

    let restored_message: mimir_types::Message = serde_json::from_str(&jsonl).unwrap();
    let restored_result = restored_message.as_tool_result().unwrap();
    let persisted = ToolOutputProjection::from_details(
        &restored_result.details,
        restored_result.display_content_text(),
    )
    .unwrap();
    let restored = persisted.restored_display_text(Some(temp.path()));
    assert_eq!(restored.text, raw);
    assert_eq!(restored.source, RestoredToolDisplaySource::RawArtifact);
    assert!(persisted.raw_artifact.is_some());

    let mut request_messages = vec![
        restored_message,
        mimir_types::Message::tool_result("shell-1", "shell", "unrelated result", false),
    ];
    let compaction = project_largest_file_read_for_pressure(
        &mut request_messages,
        agent.runtime.tools.artifact_filesystem.as_ref(),
        30_000,
    )
    .expect("verified artifact should allow request-only projection")
    .expect("large read should be reduced");
    assert_eq!(compaction.tool_call_id.as_deref(), Some("read-1"));
    let projected = request_messages[0]
        .as_tool_result()
        .unwrap()
        .display_content_text();
    assert_ne!(projected, raw);
    assert!(
        projected.contains("VERIFIED ARTIFACT RECOVERY")
            || projected.contains("Full raw tool output artifact")
    );
    assert!(projected.contains("chars omitted"));
    assert_eq!(request_messages[1].display_text(), "unrelated result");
}

#[tokio::test]
async fn retrieval_web_and_unknown_outputs_use_typed_lossy_provenance() {
    let temp = tempfile::tempdir().unwrap();
    let agent = test_agent(temp.path());
    let long = "result line\n".repeat(3_000);
    let retrieval = ToolResult::success(long.clone()).with_output_profile(
        ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: "needle".to_string(),
            total: Some(3_000),
            shown: Some(3_000),
            anchors: Vec::new(),
        }),
    );
    let retrieval_projection = project_tool_output(
        &agent,
        mimir_tools::tool_names::GREP,
        &serde_json::json!({"pattern": "needle"}),
        &retrieval,
        Duration::ZERO,
    )
    .await;
    assert_eq!(
        retrieval_projection.reductions[0].kind,
        OutputReductionKind::GenericExcerpt
    );
    assert_eq!(
        retrieval_projection
            .retention
            .retrieval
            .as_ref()
            .unwrap()
            .total,
        Some(3_000)
    );

    let web = ToolResult::success(long.clone());
    let web_projection = project_tool_output(
        &agent,
        mimir_tools::tool_names::WEB_FETCH,
        &serde_json::json!({"url": "https://example.com"}),
        &web,
        Duration::ZERO,
    )
    .await;
    assert_eq!(
        web_projection.reductions[0].kind,
        OutputReductionKind::GenericExcerpt
    );

    let unknown = ToolResult::success(long);
    let unknown_projection = project_tool_output(
        &agent,
        "unrecognized_output",
        &serde_json::json!({}),
        &unknown,
        Duration::ZERO,
    )
    .await;
    assert_eq!(
        unknown_projection.reductions[0].kind,
        OutputReductionKind::GenericExcerpt
    );
    assert!(unknown_projection.raw_artifact.is_some());
}

fn without_anchor_labels(content: &str) -> String {
    content
        .lines()
        .map(|line| {
            line.split_once('§')
                .filter(|(word, _)| mimir_tools::line_anchors::is_anchor_word(word))
                .map_or(line, |(_, text)| text)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
async fn oversized_excerpt_projection_is_anchor_word_independent() {
    // Elision budgets and cuts must be measured on anchor-stripped canonical
    // text: fresh random anchor words change raw line lengths between record
    // and replay, and raw char-offset cuts otherwise land on different lines.
    let canonical_lines: Vec<String> = (0..800)
        .map(|line| format!("web row {line}: {}", "detail ".repeat(12)))
        .collect();
    let render = |words: &[&str]| -> String {
        canonical_lines
            .iter()
            .zip(words.iter().cycle())
            .map(|(line, word)| format!("{word}§{line}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let raw_one = render(&["Oak", "Iron"]);
    let raw_two = render(&["Thundercloud", "Butterflied"]);
    assert_ne!(without_anchor_labels(&raw_one), raw_one);
    assert_eq!(
        without_anchor_labels(&raw_one),
        without_anchor_labels(&raw_two)
    );

    let agent = test_agent_without_artifacts();
    let one = project_tool_output(
        &agent,
        "unrecognized_output",
        &serde_json::json!({}),
        &ToolResult::success(raw_one),
        Duration::ZERO,
    )
    .await;
    let two = project_tool_output(
        &agent,
        "unrecognized_output",
        &serde_json::json!({}),
        &ToolResult::success(raw_two),
        Duration::ZERO,
    )
    .await;

    assert!(one.model_text.contains("Oak§web row 0:"));
    assert!(two.model_text.contains("Thundercloud§web row 0:"));
    assert_eq!(
        without_anchor_labels(&one.model_text),
        without_anchor_labels(&two.model_text)
    );
    assert!(one.model_text.contains("rows omitted"));
    assert_eq!(one.reductions[0].kind, OutputReductionKind::GenericExcerpt);
}

#[tokio::test]
async fn oversized_excerpt_preserves_complete_anchor_rows() {
    let rows = (0..900)
        .map(|index| format!("Beacon§line {index}: {}", "界 detail ".repeat(12)))
        .collect::<Vec<_>>();
    let raw = format!("--- src/sample.rs ---\n{}", rows.join("\n"));
    let projection = project_tool_output(
        &test_agent_without_artifacts(),
        mimir_tools::tool_names::GREP,
        &serde_json::json!({}),
        &ToolResult::success(raw),
        Duration::ZERO,
    )
    .await;
    assert!(projection.model_text.contains(&rows[0]));
    assert!(projection.model_text.chars().count() <= MAX_MODEL_TEXT_CHARS);
    let visible = projection
        .model_text
        .lines()
        .filter(|line| mimir_tools::line_anchors::parse_raw_anchor(line).is_ok())
        .collect::<Vec<_>>();
    assert!(!visible.is_empty());
    assert!(
        visible
            .iter()
            .all(|line| rows.iter().any(|row| row == line))
    );
    assert!(projection.model_text.contains("omitted"));
}
