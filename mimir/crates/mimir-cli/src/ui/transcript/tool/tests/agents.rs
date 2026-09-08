use super::support::*;

#[test]
fn completed_intermediate_answer_renders_full_markdown_without_json() {
    let answer = "Yes—the plan chooses the **policy** explicitly.\n\n### Why\n- It keeps the public API stable.";
    let tool = tool_with_input_presentation(
        mimir_tools::tool_names::INTERMEDIATE_ANSWER,
        RuntimeToolPresentation::new(ToolDisplayKind::Answer, "Answered"),
        json!({"full_answer": answer}),
        Some(answer),
    );

    let lines = tool_lines(&tool, 100, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");

    assert!(rendered.starts_with("◆︎ Answered\n  └ Yes—the plan"));
    assert!(rendered.contains("Why"));
    assert!(rendered.contains("• It keeps the public API stable"));
    assert!(!rendered.contains("### Why"));
    assert!(!rendered.contains("**policy**"));
    assert!(!rendered.contains("full_answer"));
    assert!(!rendered.contains("{\""));
}

#[test]
fn full_output_gets_clipped_footer_at_guardrail() {
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(FULL_MAX_CHARS + 1)),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(
        rendered
            .iter()
            .any(|line| line.contains("output clipped for terminal"))
    );
}

#[test]
fn clipped_full_output_shows_verified_raw_artifact_path() {
    let artifact_path = "/tmp/mimir/raw-output.txt";
    let mut tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "",
        Some(&"x".repeat(FULL_MAX_CHARS + 1)),
    );
    tool.restored_artifact_path = Some(artifact_path.into());

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered.iter().any(|line| line.contains("full raw output")));
    assert!(rendered.iter().any(|line| line.contains(artifact_path)));
}

#[test]
fn subagent_full_retrieval_renders_model_projection_without_another_cap() {
    let delivered = "Exact delivered response line.\n".repeat(2_100);
    let mut tool = tool_with_input_presentation(
        "get_subagent_result",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent, "Get agent result"),
        json!({"agent_id":"run", "wait": true}),
        Some("Longer raw response that was not delivered"),
    );
    tool.output_projection = Some(mimir_agent::ToolOutputProjection {
        display: mimir_agent::ToolDisplayProjection {
            text: "Longer raw response that was not delivered".into(),
            availability: mimir_agent::ToolDisplayAvailability::Persisted,
        },
        model_text: delivered.clone(),
        raw_artifact: None,
        reductions: Vec::new(),
        retention: mimir_agent::ToolRetentionFacts {
            shell: None,
            source_reads: Vec::new(),
            file_changes: Vec::new(),
            retrieval: None,
            failure: mimir_agent::ToolFailureFacts {
                is_error: false,
                retry_policy: String::new(),
                critical_lines: Vec::new(),
            },
        },
    });
    let full = tool_lines(&tool, 120, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        full.matches("Exact delivered response line.").count(),
        2_100
    );
    assert!(!full.contains("Longer raw response"));
    assert!(!full.contains("clipped"));
}

#[test]
fn omitted_background_matches_explicit_true_and_false_stays_foreground() {
    for (selection, expected) in [(None, true), (Some(true), true), (Some(false), false)] {
        let mut input = json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "description": "Inspect contracts"
        });
        if let Some(selection) = selection {
            input["run_in_background"] = json!(selection);
        }
        let tool = tool_with_input_presentation(
            "agent",
            RuntimeToolPresentation::new(ToolDisplayKind::Agent, "Inspect contracts"),
            input,
            Some("Started"),
        );
        assert!(
            matches!(tool.input.subagent, Some(crate::state::SubagentToolInput::Launch { background, .. }) if background == expected)
        );
        let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
            .lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(rendered.contains("Inspect contracts"));
        assert!(
            !rendered.contains("Delegated"),
            "the owner title is not inferred from background mode"
        );
    }
}

#[test]
fn queued_guidance_is_visible_before_worker_starts() {
    let mut run = SubagentRunPresentation::new(
        "worker",
        "explore",
        "Inspect contracts",
        SubagentRunStatus::Queued,
    );
    run.background = true;
    let mut tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent, "Run agent").with_subagent(run),
        json!({"operation": {"kind": "launch", "agent": "explore"}}),
        None,
    );
    tool.subagent_steered = true;
    let rendered = tool_lines(&tool, 120, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("Guidance queued before start"));
}
