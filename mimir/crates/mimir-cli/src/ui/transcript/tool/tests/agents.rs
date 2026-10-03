use super::support::*;

#[test]
fn completed_answer_tool_renders_full_markdown_without_json() {
    let answer = "Yes—the plan chooses the **policy** explicitly.\n\n### Why\n- It keeps the public API stable.";
    let tool = tool_with_input_presentation(
        "answer",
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

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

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

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert!(rendered.iter().any(|line| line.contains("full raw output")));
    assert!(rendered.iter().any(|line| line.contains(artifact_path)));
}

#[test]
fn subagent_full_retrieval_renders_model_projection_without_another_cap() {
    let delivered = "Exact delivered response line.\n".repeat(2_100);
    let mut tool = tool_with_input_presentation(
        "get_subagent_result",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent, "Get agent result"),
        json!({"agent_id":"run"}),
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
    let full = rendered(&tool, 120, ToolOutputMode::Full);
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
        let rendered = rendered(&tool, 100, ToolOutputMode::Preview);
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
    let rendered = rendered(&tool, 120, ToolOutputMode::Full);
    assert!(rendered.contains("Guidance queued before start"));
}

fn plugin_worker(status: SubagentRunStatus, tool_status: ToolStatus, output: &str) -> ToolCall {
    let mut run = SubagentRunPresentation::new("worker-1", "review-bot", "Fix the parser", status);
    run.model = Some("Opus 5.5 · high".into());
    let mut tool = ToolCall::running(
        "tool-1",
        "review_bot",
        &json!({"prompt": "Fix it", "description": "Fix the parser"}),
        RuntimeToolPresentation::new(ToolDisplayKind::Agent, "Review Bot")
            .with_preview(mimir_tools::ToolPreviewPolicy::Compact)
            .with_subagent(run),
    );
    if tool_status == ToolStatus::Running {
        tool.set_live_output(output);
    } else {
        tool.status = tool_status;
        tool.set_complete_output(output);
    }
    tool
}

#[test]
fn plugin_worker_rows_render_like_native_subagents() {
    let running = plugin_worker(
        SubagentRunStatus::Running,
        ToolStatus::Running,
        "Reading src/parser.rs\nEditing src/parser.rs\n",
    );
    assert!(running.input.subagent.is_none());
    let preview = rendered_rows(&running, 100, ToolOutputMode::Preview);
    assert_eq!(preview, ["⠋ Review Bot running: Fix the parser"]);
    let full = rendered(&running, 100, ToolOutputMode::Full);
    assert!(full.contains("├ Model: Opus 5.5 · high"), "{full}");
    assert!(full.contains("└ Activity: Editing src/parser.rs"), "{full}");

    let finished = plugin_worker(
        SubagentRunStatus::Completed,
        ToolStatus::Done,
        "Fixed the parser and ran its tests.",
    );
    let preview = rendered(&finished, 100, ToolOutputMode::Preview);
    assert_eq!(preview, "✓ Review Bot finished: Fix the parser");
    assert!(!preview.contains("Subagent") && !preview.contains("delegated"));
    let full = rendered(&finished, 100, ToolOutputMode::Full);
    assert!(
        full.contains("└ Result: Fixed the parser and ran its tests."),
        "{full}"
    );

    let failed = plugin_worker(
        SubagentRunStatus::Failed,
        ToolStatus::Error,
        "Review Bot exited: unrecognized model",
    );
    let preview = rendered(&failed, 100, ToolOutputMode::Preview);
    assert!(
        preview.starts_with("✗ Review Bot failed: Fix the parser"),
        "{preview}"
    );
    assert!(
        preview.contains("└ Review Bot exited: unrecognized model"),
        "{preview}"
    );
}

#[test]
fn plugin_tools_with_brief_like_inputs_stay_generic() {
    let tool = tool_with_input_presentation(
        "create_task",
        RuntimeToolPresentation::new(ToolDisplayKind::Generic, "Create task"),
        json!({"description": "Bug fix", "brief": {"objective": "Fix"}, "message": "hi", "agent_id": "x"}),
        Some("created"),
    );
    assert!(tool.input.subagent.is_none());
    let preview = rendered(&tool, 100, ToolOutputMode::Preview);
    assert!(preview.contains("Create task"), "{preview}");
    assert!(
        !preview.contains("Subagent") && !preview.contains("delegated"),
        "{preview}"
    );
}
