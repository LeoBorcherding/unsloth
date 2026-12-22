use super::support::*;

#[test]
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
        RuntimeToolPresentation::new(ToolDisplayKind::UserRequest, "Ask user"),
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

    let narrow = rendered_rows(&tool, 34, ToolOutputMode::Preview);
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
