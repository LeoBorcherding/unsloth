use super::support::*;

#[test]
fn native_envelope_projection_preserves_program_text_and_owner_overrides() {
    let output = "Process completed, exit code 0\nProcess completed\ncompleted · exit 0\n(No new terminal output)\n### Result";
    let mut tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "printf diagnostics",
        Some(output),
    );
    for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
        let rendered = tool_lines(&tool, 100, mode);
        let text = rendered
            .lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("  └ Process completed\n"), "{text}");
        for expected in [
            "completed · exit 0",
            "(No new terminal output)",
            "### Result",
        ] {
            assert!(text.contains(expected), "{text}");
        }
        assert_eq!(tool.output().as_deref(), Some(output));
    }
    tool.presentation.title = "Owner terminal".into();
    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview);
    assert!(line_text(&rendered.lines[0]).contains("Owner terminal"));
    assert_eq!(
        line_text(&rendered.lines[1]),
        "  └ Process completed, exit code 0"
    );
    tool.presentation = mimir_tools::shell::ShellTool.presentation(&json!({}));
    tool.shell_execution = None;
    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(
        line_text(&rendered.lines[0]),
        "◆︎ Running printf diagnostics"
    );
    assert_eq!(
        line_text(&rendered.lines[1]),
        "  └ Process completed, exit code 0"
    );
}

#[test]
fn failed_exploration_shell_stays_explored_with_its_exit() {
    let failed = |command: &str, code| {
        let mut tool = tool_with_kind("shell", ToolDisplayKind::Shell, command, Some("oops"));
        tool.status = ToolStatus::Error;
        let shell = tool.shell_execution.as_mut().expect("native shell facts");
        shell.status = Some(mimir_tools::RetainedTerminalStatus::Failed);
        shell.exit_code = Some(code);
        tool
    };
    let listed = tool_with_kind("shell", ToolDisplayKind::Shell, "ls src", Some("main.rs"));
    let search = failed("rg TODO src", 2);
    let lines = grouped_exploration_lines(&[&listed, &search], 80, ToolOutputMode::Preview).lines;
    assert_eq!(
        lines.iter().map(line_text).collect::<Vec<_>>(),
        [
            "◆︎ Explored · 1 failed",
            "  └ List src",
            "    Search TODO in src (exit 2)",
        ]
    );
    assert_eq!(span_fg(&lines[0], "1 failed"), theme::error_style().fg);
    assert_eq!(span_fg(&lines[2], " (exit 2)"), theme::error_style().fg);

    let rendered = rendered_rows(&failed("ls missing", 2), 80, ToolOutputMode::Preview);
    assert_eq!(
        rendered,
        ["◆︎ Explored · 1 failed", "  └ List missing (exit 2)"]
    );
}

#[test]
fn interrupted_terminal_actions_are_not_reported_as_failures() {
    for (action, expected) in [("inspect", "◆︎ Interrupted"), ("terminate", "◆︎ Interrupted")]
    {
        let mut tool = tool_with_input_kind(
            mimir_tools::tool_names::SHELL,
            ToolDisplayKind::Shell,
            serde_json::json!({ "action": action, "session_id": 4242 }),
            None,
        );
        tool.status = ToolStatus::Interrupted;

        let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

        assert_eq!(rendered, [expected]);
        assert!(!rendered[0].contains("failed"));
    }
}
