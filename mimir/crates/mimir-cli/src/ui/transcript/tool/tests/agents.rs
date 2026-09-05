use super::support::*;

#[test]
fn running_agent_renders_semantic_inline_progress() {
    let mut tool = ToolCall::running(
        "agent-call",
        "agent",
        &json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Inspect auth"},
            "description": "Find auth files"
        }),
        RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_labels(
            ToolDisplayLabels::new()
                .success("Agent completed")
                .error("Agent failed"),
        ),
    );
    tool.set_live_output("↻3≤30 · 2 tool uses · 12.4k token (8%) · 4.1s\n⎿ searching…");

    let rendered = tool_lines(&tool, 90, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].contains("Explore"));
    assert!(rendered[0].contains("Find auth files"));
    assert!(rendered.iter().any(|line| line.contains("↻3≤30")));
    assert!(rendered.iter().any(|line| line.contains("searching…")));
}
#[test]
fn completed_intermediate_answer_renders_full_markdown_without_json() {
    let answer = "Yes—the plan chooses the **policy** explicitly.\n\n### Why\n- It keeps the public API stable.";
    let tool = tool_with_input_presentation(
        mimir_tools::tool_names::INTERMEDIATE_ANSWER,
        RuntimeToolPresentation::new(ToolDisplayKind::Answer)
            .with_labels(ToolDisplayLabels::new().success("Answered")),
        json!({"full_answer": answer}),
        Some(answer),
    );

    let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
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
fn running_agent_renders_compact_activity_when_widget_has_details() {
    let mut tool = ToolCall::running(
        "agent-call",
        "agent",
        &json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Inspect auth"},
            "description": "Find auth files"
        }),
        RuntimeToolPresentation::new(ToolDisplayKind::Agent),
    );
    tool.set_live_output("searching…");

    let rendered = tool_lines(&tool, 40, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].contains("Explore"));
    assert!(rendered[0].contains("Find auth files"));
    assert!(rendered.iter().any(|line| line.contains("searching…")));
    assert!(!rendered.iter().any(|line| line.contains('↻')));
    assert!(!rendered.iter().any(|line| line.contains("tool use")));
}

#[test]
fn background_agent_launch_uses_description_and_hides_control_acknowledgement() {
    let tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Agent started")
                    .error("Agent failed to start"),
            )
            .with_preview(ToolPreviewPolicy::Compact),
        json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "brief": {"objective": "Map the runtime contract surface"},
            "description": "Map runtime contracts",
            "run_in_background": true
        }),
        Some(
            "Background subagent is running with ID agent-2026-opaque. You will be notified when it finishes.",
        ),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, ["◆︎ Explore started: Map runtime contracts"]);
    assert!(
        !rendered
            .iter()
            .any(|line| line.contains("agent-2026-opaque"))
    );
}

#[test]
fn typed_agent_launch_uses_definition_name_without_exposing_run_id() {
    let mut run = SubagentRunPresentation::new(
        "agent-2026-opaque",
        "explore",
        "Map runtime contracts",
        SubagentRunStatus::Running,
    );
    run.background = true;
    run.timeout_ms = Some(30_000);
    run.remaining_ms = Some(12_000);
    run.phase = "validate".to_string();
    let tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_preview(ToolPreviewPolicy::Compact)
            .with_subagent(run),
        json!({
            "agent": "explore",
            "brief": {"objective": "Map the runtime contract surface"},
            "description": "Map runtime contracts",
            "run_in_background": true
        }),
        Some("Background subagent is running with ID agent-2026-opaque."),
    );

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "∗ Explore running in background · Map runtime contracts",
            "  ├ working…",
            "  └ 0 turns · 0 tools · 0 tokens",
        ]
    );
    let expanded = tool_lines(&tool, 100, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(
        expanded,
        [
            "∗ Explore running in background · Map runtime contracts",
            "  ├ working…",
            "  ├ 0 turns · 0 tools · 0 tokens",
            "  └ validate · 12s left",
        ]
    );
    assert!(!expanded.join("\n").contains("chatgpt/gpt-5.5"));
    assert!(!expanded.join("\n").contains("agent-2026-opaque"));
}

#[test]
fn typed_inline_agent_uses_inline_spinner_and_previews_terminal_output() {
    let mut running = SubagentRunPresentation::new(
        "agent-2026-opaque",
        "explore",
        "Map runtime contracts",
        SubagentRunStatus::Running,
    );
    running.elapsed_ms = 200;
    let input = json!({
        "agent": "explore",
        "brief": {"objective": "Map the runtime contract surface"},
        "description": "Map runtime contracts",
        "run_in_background": false
    });
    let mut running_tool = ToolCall::running(
        "agent-call",
        "agent",
        &input,
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_preview(ToolPreviewPolicy::Compact)
            .with_subagent(running),
    );
    running_tool.set_live_output("0 turns · 0 tools · 0 tokens\n⎿ working…");

    assert!(
        running_tool.set_subagent_animation_owner(crate::state::SubagentAnimationOwner::Inline)
    );
    let mut rendered_running = tool_lines(&running_tool, 100, ToolOutputMode::Preview);
    crate::ui::transcript::replace_inline_subagent_placeholders(&mut rendered_running, '⠋');
    let running_lines = rendered_running.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(
        running_lines,
        [
            "⠋ Waiting for Explore · Map runtime contracts",
            "  ├ working…",
            "  └ 0 turns · 0 tools · 0 tokens",
        ]
    );
    let mut completed = SubagentRunPresentation::new(
        "agent-2026-opaque",
        "explore",
        "Map runtime contracts",
        SubagentRunStatus::Completed,
    );
    completed.tool_uses = 61;
    completed.tokens = 1_400_000;
    let completed_tool = tool_with_input_presentation(
        "agent",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_preview(ToolPreviewPolicy::Compact)
            .with_subagent(completed),
        input,
        Some("first finding\nsecond finding\nthird finding\nfourth finding"),
    );
    let completed_lines = tool_lines(&completed_tool, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        completed_lines,
        [
            "✓ Explore completed · Map runtime contracts",
            "  ├ first finding…",
            "  └ 0 turns · 61 tools · 1.4m tokens",
        ]
    );
    assert_eq!(
        completed_lines
            .iter()
            .filter(|line| line.contains("token"))
            .count(),
        1
    );
    let expanded = tool_lines(&completed_tool, 100, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(
        expanded,
        [
            "✓ Explore completed · Map runtime contracts",
            "  ├ 0 turns · 61 tools · 1.4m tokens",
            "  └ first finding",
            "    second finding",
            "    third finding",
            "    fourth finding",
        ]
    );
    assert!(!expanded.join("\n").contains("see the full output"));
}
#[test]
fn terminal_inline_presentations_suppress_spinner_before_tool_finish() {
    for (status, marker, label) in [
        (SubagentRunStatus::Completed, '✓', "completed"),
        (SubagentRunStatus::Failed, '✗', "failed"),
        (SubagentRunStatus::Deadline, '◷', "timed out"),
        (SubagentRunStatus::Stopped, '■', "stopped"),
        (SubagentRunStatus::Interrupted, '■', "interrupted"),
    ] {
        let run = SubagentRunPresentation::new(
            "agent-2026-opaque",
            "explore",
            "Map runtime contracts",
            status,
        );
        let tool = ToolCall::running(
            "agent-call",
            "agent",
            &json!({
                "agent": "explore",
                "brief": {"objective": "Map the runtime contract surface"},
                "description": "Map runtime contracts",
                "run_in_background": false
            }),
            RuntimeToolPresentation::new(ToolDisplayKind::Agent)
                .with_preview(ToolPreviewPolicy::Compact)
                .with_subagent(run),
        );

        let lines = tool_lines(&tool, 100, ToolOutputMode::Preview);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered[0],
            format!("{marker} Explore {label} · Map runtime contracts")
        );
        let expected_style = if status == SubagentRunStatus::Completed {
            theme::tool_name_style()
        } else {
            theme::error_style()
        };
        assert_eq!(lines[0].spans[0].style.fg, expected_style.fg);
        assert!(!rendered[0].starts_with('⠋'));
        assert!(!rendered[0].starts_with('⠙'));
    }
}

#[test]
fn subagent_retrieval_renders_waiting_at_the_call_position() {
    let presentation = RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_labels(
        ToolDisplayLabels::new()
            .success("Agent result")
            .error("Agent result failed"),
    );
    let waiting = ToolCall::running(
        "wait-call",
        "get_subagent_result",
        &json!({"agent_id": "agent-2026-opaque", "wait": true}),
        presentation.clone(),
    );
    let checking = ToolCall::running(
        "check-call",
        "get_subagent_result",
        &json!({"agent_id": "agent-2026-opaque", "wait": false}),
        presentation,
    );

    assert!(
        tool_lines(&waiting, 80, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n")
            .contains("Waiting for agent")
    );
    assert_eq!(tool_lines(&checking, 80, ToolOutputMode::Preview).len(), 1);
}

#[test]
fn subagent_retrieval_expands_at_the_call_position() {
    let tool = tool_with_input_presentation(
        "get_subagent_result",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Agent result")
                    .error("Agent result failed"),
            )
            .with_summary("Map runtime contracts"),
        json!({"agent_id": "agent-2026-opaque", "wait": true}),
        Some("Mapped the runtime contracts in crates/mimir-agent/src/contract.rs."),
    );

    assert_eq!(tool_lines(&tool, 100, ToolOutputMode::Preview).len(), 1);
    assert!(
        tool_lines(&tool, 100, ToolOutputMode::Full)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n")
            .contains("Mapped the runtime contracts")
    );
}

#[test]
fn nonterminal_agent_check_is_compact_but_errors_remain_visible() {
    let mut running = tool_with_input_presentation(
        "get_subagent_result",
        RuntimeToolPresentation::new(ToolDisplayKind::Agent)
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Checking agent result")
                    .error("Agent result failed"),
            )
            .with_summary("Map runtime contracts")
            .with_preview(ToolPreviewPolicy::Compact),
        json!({"agent_id": "agent-2026-opaque"}),
        Some("Subagent agent-2026-opaque is running: reading (turn 4, 7 tool uses)."),
    );
    let running_rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    running.status = ToolStatus::Error;
    running.presentation = RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_labels(
        ToolDisplayLabels::new()
            .success("Agent result")
            .error("Agent result failed"),
    );
    running.set_complete_output("Unknown subagent ID");
    let error_rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(running_rendered.len(), 1);
    assert_eq!(error_rendered[0], "◆︎ Agent result failed");
    assert!(
        error_rendered
            .iter()
            .any(|line| line.contains("Unknown subagent ID"))
    );
}

#[test]
fn agent_guidance_uses_semantic_headings_and_hides_success_acknowledgement() {
    let presentation = RuntimeToolPresentation::new(ToolDisplayKind::Agent)
        .with_labels(
            ToolDisplayLabels::new()
                .success("Sent agent guidance")
                .error("Agent guidance failed"),
        )
        .with_preview(ToolPreviewPolicy::Compact);
    let input = json!({
        "agent_id": "agent-2026-opaque",
        "message": "Keep the public API unchanged and run the integration test."
    });
    let running = ToolCall::running(
        "message-call",
        "send_subagent_message",
        &input,
        presentation.clone(),
    );
    let done = tool_with_input_presentation(
        "send_subagent_message",
        presentation.clone(),
        input.clone(),
        Some("Guidance queued for subagent agent-2026-opaque."),
    );
    let mut error = tool_with_input_presentation(
        "send_subagent_message",
        presentation,
        input,
        Some("The subagent is no longer running."),
    );
    error.status = ToolStatus::Error;

    let running = tool_lines(&running, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let done = tool_lines(&done, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    let error = tool_lines(&error, 100, ToolOutputMode::Preview)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(running.is_empty());
    assert!(done.is_empty());
    assert_eq!(error[0], "◆︎ Agent guidance failed");
    assert!(error.iter().any(|line| line.contains("no longer running")));
    assert!(
        running
            .iter()
            .chain(done.iter())
            .chain(error.iter().take(1))
            .all(|line| !line.contains("agent-2026-opaque")
                && !line.contains("public API unchanged"))
    );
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
        RuntimeToolPresentation::new(ToolDisplayKind::Agent),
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
            RuntimeToolPresentation::new(ToolDisplayKind::Agent),
            input,
            Some("Started"),
        );
        assert!(
            matches!(tool.input.subagent, Some(crate::state::SubagentToolInput::Launch { background, .. }) if background == expected)
        );
        let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(rendered.contains("Explore started"), expected);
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
        RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_subagent(run),
        json!({"operation": {"kind": "launch", "agent": "explore"}}),
        None,
    );
    tool.subagent_task_notice = Some(crate::state::SubagentTaskNotice::Steered);
    let rendered = tool_lines(&tool, 120, ToolOutputMode::Full)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("guidance queued before start"));
}

#[test]
fn interrupted_workers_are_counted_separately_from_stopped_workers() {
    let tools = [SubagentRunStatus::Interrupted, SubagentRunStatus::Stopped].map(|status| {
        let run = SubagentRunPresentation::new(status.as_str(), "explore", "Inspect", status);
        tool_with_input_presentation(
            "agent",
            RuntimeToolPresentation::new(ToolDisplayKind::Agent).with_subagent(run),
            json!({"operation": {"kind": "launch", "agent": "explore"}}),
            None,
        )
    });
    let lines = crate::ui::transcript::tool::grouped_subagent_lines(
        &tools.iter().collect::<Vec<_>>(),
        120,
        ToolOutputMode::Preview,
    );
    assert_eq!(
        line_text(&lines[0]),
        "■ 2 agents finished · 1 stopped · 1 interrupted"
    );
}
