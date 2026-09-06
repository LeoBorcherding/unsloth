use super::support::*;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one rendering fixture verifies typed answers, styling, wrapping, and lossless text"
)]
fn answered_user_request_is_compact_styled_and_lossless() {
    let input = json!({
        "questions": [
            {
                "id": "exposure",
                "prompt": "How should MCP tools be exposed?",
                "options": [
                    {"label": "Direct", "description": "Expose them directly."},
                    {"label": "Adapter", "description": "Use an adapter."}
                ]
            },
            {
                "id": "definitions",
                "prompt": "Where should Mimir read definitions?"
            },
            {
                "id": "transports",
                "prompt": "Which transports should v1 support?",
                "options": [
                    {"label": "Stdio + HTTP (Recommended)", "description": "Support both."},
                    {"label": "Stdio", "description": "Support stdio only."}
                ]
            }
        ]
    });
    let mut tool = tool_with_input_presentation(
        "ask_user",
        RuntimeToolPresentation::new(ToolDisplayKind::UserRequest),
        input,
        Some("User replied"),
    );
    tool.ask_user_response = Some(AskUserResponse {
        answers: vec![
            AskUserAnswer {
                question_id: "exposure".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("  Whatever, commas,\nexactly as written  ".to_string()),
                none_of_above: true,
            },
            AskUserAnswer {
                question_id: "definitions".to_string(),
                selected_options: Vec::new(),
                freeform_text: Some("From the project.".to_string()),
                none_of_above: false,
            },
            AskUserAnswer {
                question_id: "transports".to_string(),
                selected_options: vec!["Stdio + HTTP (Recommended)".to_string()],
                freeform_text: None,
                none_of_above: false,
            },
        ],
    });

    let lines = tool_lines(&tool, 120, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(
        rendered,
        [
            "• Questions 3/3 answered",
            "  • How should MCP tools be exposed?",
            "    answer: None of the above",
            "    note:   Whatever, commas,",
            "          exactly as written  ",
            "",
            "  • Where should Mimir read definitions?",
            "    answer: From the project.",
            "",
            "  • Which transports should v1 support?",
            "    answer: Stdio + HTTP (Recommended)",
        ]
    );
    assert_eq!(span_fg(&lines[0], " 3/3 answered"), theme::muted_style().fg);
    assert!(
        lines[0]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "Questions")
            .is_some_and(|span| span
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::BOLD))
    );
    assert_eq!(
        span_fg(&lines[3], "  Whatever, commas,"),
        Some(theme::accent_color())
    );
    assert_eq!(
        span_fg(&lines[4], "exactly as written  "),
        Some(theme::accent_color())
    );

    let narrow = tool_lines(&tool, 34, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(
        narrow
            .iter()
            .any(|line| line == "            (Recommended)")
    );
    assert!(
        narrow
            .iter()
            .any(|line| line == "          exactly as written  ")
    );
}

#[test]
fn image_view_uses_semantic_exploration_summary() {
    let presentation = RuntimeToolPresentation::new(ToolDisplayKind::ImageView)
        .with_labels(ToolDisplayLabels::new().success("Viewed image"));
    let tool = tool_with_input_presentation(
        "view_image",
        presentation,
        json!({ "path": "/repo/artifacts/screenshots/image.webp" }),
        Some("Attached image for model viewing."),
    );

    let rendered = grouped_exploration_lines(&[&tool], 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, ["◆︎ Explored", "  └ View image.webp"]);
    assert!(!rendered.iter().any(|line| line.contains("Read image.webp")));
}

#[test]
fn image_view_presentation_drives_active_and_success_labels() {
    let presentation = mimir_tools::view_image::ViewImageTool
        .presentation(&json!({ "path": "/repo/artifacts/screenshots/image.webp" }));
    assert_eq!(presentation.summary.as_deref(), Some("image.webp"));

    let running = ToolCall::running(
        "image-1",
        "view_image",
        &json!({ "path": "/repo/artifacts/screenshots/image.webp" }),
        presentation.clone(),
    );
    let running_lines = tool_lines(&running, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(running_lines, ["◆︎ Viewing Image image.webp"]);

    let completed = tool_with_input_presentation(
        "view_image",
        presentation,
        json!({ "path": "/repo/artifacts/screenshots/image.webp" }),
        Some("Attached image for model viewing."),
    );
    let completed_lines = tool_lines(&completed, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(completed_lines, ["◆︎ Viewed Image image.webp"]);
    assert!(
        !completed_lines
            .iter()
            .any(|line| line.contains("Attached image"))
    );
}

#[test]
fn mcp_call_heading_styles_server_and_tool_as_invocation_names() {
    let input = json!({
        "action": "call_tool",
        "server": "ue-mcp",
        "tool": "blueprint",
        "arguments": { "asset": "Hero" }
    });
    let presentation =
        crate::mcp::McpTool::new(crate::mcp::McpRuntime::empty()).presentation(&input);
    let completed =
        tool_with_input_presentation("mcp", presentation.clone(), input.clone(), Some("compiled"));
    let completed_lines = tool_lines(&completed, 80, ToolOutputMode::Preview).lines;

    assert_eq!(
        line_text(&completed_lines[0]),
        "◆︎ Called ue-mcp.blueprint({\"asset\":\"Hero\"})"
    );
    assert_eq!(
        span_fg(&completed_lines[0], "ue-mcp"),
        theme::tool_name_style().fg
    );
    assert_eq!(
        span_fg(&completed_lines[0], "blueprint"),
        theme::tool_name_style().fg
    );
    assert_eq!(
        span_fg(&completed_lines[0], r#"{"asset":"Hero"}"#),
        theme::muted_style().fg
    );
    assert_eq!(
        span_fg(&completed_lines[1], "compiled"),
        theme::muted_style().fg
    );

    let running = ToolCall::running("mcp-2", "mcp", &input, presentation);
    let running_lines = tool_lines(&running, 80, ToolOutputMode::Preview).lines;
    assert!(line_text(&running_lines[0]).starts_with("◆︎ Calling ue-mcp.blueprint("));
}

#[test]
fn interrupted_tool_never_renders_as_success() {
    let mut interrupted = ToolCall::running(
        "shell-1",
        "shell",
        &json!({ "command": "echo ok" }),
        RuntimeToolPresentation::new(ToolDisplayKind::Shell),
    );
    interrupted.status = ToolStatus::Interrupted;
    interrupted.set_complete_output("Tool interrupted before completion.");
    let interrupted_lines = tool_lines(&interrupted, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(interrupted_lines[0].starts_with("◆︎ Ran"));
    assert!(!interrupted_lines[0].contains("success"));
}
