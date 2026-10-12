use super::support::*;

#[test]
fn shell_retention_loss_is_not_an_exact_row_count() {
    let mut tool = ToolCall::running(
        "live",
        "shell",
        &json!({"command":"echo stream"}),
        mimir_tools::shell::ShellTool.presentation(&json!({})),
    );
    tool.set_live_output("x".repeat(96 * 1024));
    let preview = rendered(&tool, 80, ToolOutputMode::Preview);
    assert!(
        preview.contains("output clipped (Ctrl+T to expand)"),
        "{preview}"
    );
    assert!(!preview.contains("output lines"));
    let full = rendered(&tool, 80, ToolOutputMode::Full);
    assert!(full.contains("output clipped for terminal"));
}

#[test]
fn indented_output_and_clipping_notices_fit_narrow_terminals() {
    for output in [
        format!("{}{}", " ".repeat(32 * 1024), "x".repeat(32 * 1024)),
        "row\n".repeat(2001),
    ] {
        let tool = tool_with_kind(
            "shell",
            ToolDisplayKind::Shell,
            "printf output",
            Some(&output),
        );
        for width in [5, 10, 20, 30, 80] {
            for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
                let segment = tool_lines(&tool, width, mode);
                assert!(
                    segment
                        .lines
                        .iter()
                        .all(|line| line.width() <= usize::from(width))
                );
                if mode == ToolOutputMode::Preview {
                    assert!(segment.lines.len() <= 9);
                    if width >= 20 {
                        assert!(
                            segment
                                .lines
                                .iter()
                                .any(|line| line_text(line).contains("Ctrl+T")),
                            "width {width}: {:?}",
                            segment.lines.iter().map(line_text).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn shell_rows_fit_terminal_cells_in_both_views() {
    for command in ["printf '你好世界 👩‍💻 e\u{301}'\n\nprintf done", "x", ""] {
        for width in [0, 1, 2, 3, 4, 5, 6, 8, 12, 24, 40, 80, 120, 200] {
            let tool = tool_with_kind(
                "shell",
                ToolDisplayKind::Shell,
                command,
                Some("你好世界 👩‍💻 e\u{301}\n\nfinal\n"),
            );
            for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
                let rendered = tool_lines(&tool, width, mode);
                for line in rendered.lines.iter() {
                    assert!(
                        line.width() <= usize::from(width),
                        "width {width}: {}",
                        line_text(line)
                    );
                }
            }
        }
    }
}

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
fn shell_preserves_blank_rows_and_counts_wrapped_output() {
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "printf blank",
        Some("one\n\n"),
    );
    assert_eq!(
        rendered_rows(&tool, 80, ToolOutputMode::Preview),
        ["◆︎ Ran printf blank", "  └ one", "    "]
    );
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "printf rows",
        Some(&"x".repeat(960)),
    );
    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(rendered.lines.len(), 6);
    assert_eq!(
        line_text(&rendered.lines[3]),
        "    … +6 output lines (Ctrl+T to expand)"
    );
}

#[test]
fn retained_user_commands_use_command_headings_not_numeric_titles() {
    let commands = [
        "cargo test --locked --workspace --no-fail-fast > target/extension-verification/resume-workspace.log 2>&1; result=$?; grep -A24 '^failures:' target/extension-verification/resume-workspace.log; tail -10 target/extension-verification/resume-workspace.log; exit $result",
        "python3 -m unittest discover -s tools/quality -p test_verify_sdk.py -v > target/extension-verification/resume-sdk-unit.log 2>&1 && CARGO_NET_OFFLINE=true python3 tools/quality/verify_sdk.py > target/extension-verification/resume-sdk.log 2>&1; result=$?; tail -6 target/extension-verification/resume-sdk-unit.log; tail -18 target/extension-verification/resume-sdk.log; exit $result",
    ];
    for (command, session) in commands.into_iter().zip([21033, 42996]) {
        let mut tool = tool_with_input_kind(
            "shell",
            ToolDisplayKind::Shell,
            json!({"action": "inspect", "session_id": session, "command": "untrusted argument"}),
            Some(
                "error: 3 targets failed:\n-p mimir-agent --lib\n-p mimir-cli --bin mimir\n-p mimir-tools --lib",
            ),
        );
        tool.status = ToolStatus::Error;
        tool.shell_execution = mimir_tools::ShellExecutionMetadata::from_metadata(&json!({
            "command": command, "status": "failed", "exitCode": 101, "sessionId": session,
            "launchId": uuid::Uuid::new_v4(), "outputEmpty": false,
        }));
        for width in [80, 120, 200] {
            let rendered = tool_lines(&tool, width, ToolOutputMode::Preview);
            let text = rendered
                .lines
                .iter()
                .map(line_text)
                .collect::<Vec<_>>()
                .join("\n");
            assert!(text.starts_with("◆︎ Ran "), "{text}");
            assert!(line_text(&rendered.lines[1]).starts_with("  │ "), "{text}");
            assert!(text.contains("exit 101"), "{text}");
            assert!(text.contains("error: 3 targets failed:"), "{text}");
            assert!(!text.contains(&session.to_string()), "{text}");
            assert!(!text.contains("untrusted argument"), "{text}");
            assert_eq!(
                text.matches("Ctrl+T to expand").count(),
                usize::from(text.contains("command lines"))
            );
        }
        let full = rendered(&tool, 120, ToolOutputMode::Full);
        assert!(full.contains("✗ (101)"), "{full}");
        assert!(!full.contains("exit 101"), "{full}");
    }
}

#[test]
fn native_shell_completion_has_connected_heading_and_no_success_footer() {
    let command = "printf one\nprintf two\nprintf three";
    let mut tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        command,
        Some("Process completed, exit code 0\nfirst\nsecond"),
    );
    tool.shell_execution = mimir_tools::ShellExecutionMetadata::from_metadata(&json!({
        "command": command,
        "launchId": uuid::Uuid::new_v4(),
        "status": "completed",
        "exitCode": 0,
        "outputEmpty": false,
        "waitOutcome": "process_exited",
    }));
    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview);
    assert_eq!(
        rendered.lines.iter().map(line_text).collect::<Vec<_>>(),
        [
            "◆︎ Ran printf one",
            "  │ printf two",
            "  │ printf three",
            "  └ first",
            "    second",
        ],
    );
    assert_eq!(
        tool.output().as_deref(),
        Some("Process completed, exit code 0\nfirst\nsecond"),
    );
}

#[test]
fn generic_and_mcp_live_context_remains_owner_authored() {
    for kind in [ToolDisplayKind::Generic, ToolDisplayKind::Mcp] {
        let input = json!({"path": "private-path", "query": "private-query"});
        let mut tool = ToolCall::running(
            "owner",
            "external",
            &input,
            mimir_tools::ToolPresentation::new(kind, "Owner operation"),
        );
        for summary in [None, Some("Approved context")] {
            tool.presentation.summary = summary.map(str::to_string);
            let text = rendered(&tool, 80, ToolOutputMode::Preview);
            assert!(!text.contains("private-"), "{kind:?}: {text}");
            assert_eq!(
                text.contains("Approved context"),
                summary.is_some(),
                "{text}"
            );
        }
    }
}

#[test]
fn native_live_labels_keep_known_context() {
    for (native, input, context, live) in [
        (
            &mimir_tools::file_read::ReadFileTool as &dyn Tool,
            json!({"paths": ["src/你好.rs"]}),
            "src/你好.rs",
            "Reading files",
        ),
        (
            &mimir_tools::grep_tool::GrepTool,
            json!({"pattern": "needle", "path": "src"}),
            "needle",
            "Searching file contents",
        ),
        (
            &mimir_tools::web_fetch::WebFetchTool,
            json!({"url": "https://example.com"}),
            "https://example.com",
            "Reading web document",
        ),
    ] {
        let tool = ToolCall::running("live", native.name(), &input, native.presentation(&input));
        let text = rendered(&tool, 80, ToolOutputMode::Preview);
        assert!(text.contains(live), "{text}");
        assert!(text.contains(context), "{text}");
    }
}

#[test]
fn inline_split_keeps_the_running_head_titled_running() {
    let input = json!({"command": "cargo test"});
    let mut head = ToolCall::running(
        "live",
        "shell",
        &input,
        mimir_tools::shell::ShellTool.presentation(&input),
    );
    head.set_live_output("first\n");
    let continuation = head.take_inline_continuation().expect("live output splits");
    for part in [&head, &continuation] {
        let text = rendered(part, 80, ToolOutputMode::Preview);
        assert!(text.starts_with("◆︎ Running cargo test"), "{text}");
    }
}

#[test]
fn running_background_polls_have_no_row() {
    for action in ["inspect", "terminate"] {
        let input = json!({"action": action, "session_id": 4242, "command": "cargo test"});
        let tool = ToolCall::running(
            action,
            "shell",
            &input,
            mimir_tools::shell::ShellTool.presentation(&input),
        );
        let parts = [crate::state::TurnPart::Tool(tool)];
        for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
            for details in [false, true] {
                assert!(part_rows(&parts, 80, mode, details).is_empty(), "{action}");
            }
        }
    }
}

#[test]
fn capability_blocked_shell_uses_error_label_instead_of_ran() {
    let mut tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "printf denied",
        Some("Not approved"),
    );
    tool.status = ToolStatus::Error;
    tool.presentation.title = "Blocked".into();
    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    assert_eq!(line_text(&lines[0]), "◆︎ Blocked: printf denied");
}

#[test]
fn plain_shell_output_does_not_use_diff_kind_for_plus_text() {
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "printf",
        Some("+ not a diff"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;

    assert_eq!(lines[1].spans[1].content, "+ not a diff");
    assert_eq!(lines[1].spans[1].style, theme::shell_output_style());
}

#[test]
fn shell_exploration_done_shows_activity_without_body() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "ls crates",
        Some("mimir\nmimir-cli"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, vec!["◆︎ Explored", "  └ List crates"]);
    assert_eq!(lines[0].spans[1].style.fg, theme::body_style().fg);
    assert_eq!(lines[1].spans[1].style.fg, theme::tool_name_style().fg);
    assert_eq!(
        lines[1].spans[3].style.fg,
        theme::tool_activity_detail_style().fg
    );

    let grouped = grouped_exploration_lines(&[&tool], 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(grouped, vec!["◆︎ Explored", "  └ List crates"]);
}

#[test]
fn shell_exploration_summaries_cover_commands_and_states() {
    for (command, output, status, expected) in [
        (
            "find /home/alice/code/mimir -maxdepth 2 -type d | head -50",
            Some("/home/alice/code/mimir\n/home/alice/code/mimir/crates"),
            ToolStatus::Done,
            vec!["◆︎ Explored", "  └ List mimir"],
        ),
        (
            "rg ToolInput crates/mimir-cli/src",
            None,
            ToolStatus::Running,
            vec![
                "◆︎ Exploring",
                "  └ Search ToolInput in crates/mimir-cli/src",
            ],
        ),
        (
            "rg missing src",
            Some(""),
            ToolStatus::Error,
            vec!["◆︎ Explored", "  └ Search missing in src (no matches)"],
        ),
    ] {
        let mut tool = tool_with_kind(
            mimir_tools::tool_names::SHELL,
            ToolDisplayKind::Shell,
            command,
            output,
        );
        tool.status = status;
        if status == ToolStatus::Error {
            let shell = tool.shell_execution.as_mut().unwrap();
            shell.status = Some(mimir_tools::RetainedTerminalStatus::Failed);
            shell.exit_code = Some(1);
        }
        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        assert_eq!(rendered, expected, "command: {command}");
        if status == ToolStatus::Error {
            // No matches is a neutral outcome, while the raw exit remains in details.
            assert_eq!(span_fg(&lines[1], " (no matches)"), theme::muted_style().fg);
            let full = super::support::rendered(&tool, 80, ToolOutputMode::Full);
            assert!(full.contains("✗ (1)"), "{full}");
            assert_eq!(span_fg(&lines[1], "Search"), theme::tool_name_style().fg);
        }
    }
}

#[test]
fn search_exit_one_does_not_hide_diagnostics_or_compound_failures() {
    for (command, output, exit) in [
        ("rg absent src", "permission denied", 1),
        ("rg absent src", "invalid regex", 2),
        ("rg -q found src; rg -q absent src", "", 1),
        ("cat missing.rs", "file not found", 1),
    ] {
        let mut tool = tool_with_kind("shell", ToolDisplayKind::Shell, command, Some(output));
        tool.status = ToolStatus::Error;
        let shell = tool.shell_execution.as_mut().unwrap();
        shell.status = Some(mimir_tools::RetainedTerminalStatus::Failed);
        shell.exit_code = Some(exit);
        let text = rendered(&tool, 100, ToolOutputMode::Preview);
        assert!(text.contains("failed"), "{command}: {text}");
        assert!(text.contains(&format!("exit {exit}")), "{command}: {text}");
        assert!(!text.contains("no matches"), "{command}: {text}");
    }
}

#[test]
fn shell_exploration_full_mode_adds_detail() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "cat Cargo.toml",
        Some("[workspace]\nmembers = []"),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Full);

    assert_eq!(rendered[0], "◆︎ Ran cat Cargo.toml");
    assert!(rendered.iter().any(|line| line == "    ✓"), "{rendered:?}");
    assert!(rendered.iter().any(|line| line == "  └ [workspace]"));
    assert!(rendered.iter().any(|line| line == "    members = []"));
}

#[test]
fn non_exploring_shell_preserves_command_output_and_styles() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "cargo test",
        Some("stdout line\nstderr line"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Ran cargo test");
    assert_eq!(rendered[1], "  └ stdout line");
    assert_eq!(rendered[2], "    stderr line");
    for (index, text) in [(1, "stdout line"), (2, "stderr line")] {
        assert_eq!(span_fg(&lines[index], text), theme::shell_output_style().fg);
    }
}

#[test]
fn non_exploring_shell_wraps_long_command_under_header() {
    let command = "if [ -f .firecrawl/agents-md-guidelines.json ]; then rm .firecrawl/agents-md-guidelines.json; fi";
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        command,
        Some("-- final status --\nM AGENTS.md"),
    );

    let rendered = rendered_rows(&tool, 54, ToolOutputMode::Preview);

    assert_eq!(
        rendered,
        [
            "◆︎ Ran if [ -f .firecrawl/agents-md-guidelines.json ];",
            "  │ then rm .firecrawl/agents-md-guidelines.json; fi",
            "  └ -- final status --",
            "    M AGENTS.md",
        ]
    );
    assert!(
        rendered
            .iter()
            .all(|line| Line::from(line.as_str()).width() <= 54)
    );
}

#[test]
fn non_exploring_shell_caps_multiline_command_only_in_preview() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "printf one\nprintf two\nprintf three\nprintf four\nprintf five",
        Some("done"),
    );

    let preview = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    assert_eq!(preview[0], "◆︎ Ran printf one");
    assert_eq!(preview[1], "  │ printf two");
    assert_eq!(preview[2], "  │ printf three");
    assert_eq!(preview[3], "  │ … +2 command lines (Ctrl+T to expand)");
    assert!(preview.iter().any(|line| line == "  └ done"));
    assert!(!preview.iter().any(|line| line.contains("printf four")));
    let omission = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
    assert_eq!(
        span_fg(&omission[3], "… +2 command lines (Ctrl+T to expand)"),
        theme::shell_output_style().fg,
        "command omission marker matches the dimmed command body"
    );

    let full = rendered_rows(&tool, 80, ToolOutputMode::Full);
    assert_eq!(full[0], "◆︎ Ran printf one");
    assert!(full.iter().any(|line| line == "  │ printf four"));
    assert!(full.iter().any(|line| line == "  │ printf five"));
    assert!(full.iter().any(|line| line == "  └ done"));
    assert!(!full.iter().any(|line| line.contains("command lines")));
}

#[test]
fn terminal_action_collapses_multiline_command_summary() {
    let mut tool = tool_with_input_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        serde_json::json!({ "action": "terminate", "session_id": 4242 }),
        Some("[11] tests/sh/test_linux_deps_gate.sh ... "),
    );
    tool.shell_execution = Some(mimir_tools::ShellExecutionMetadata {
        command: "set -uo pipefail\nmkdir -p /tmp/unsloth-shell-suite\nfailed=0".to_string(),
        exit_code: None,
        timed_out: false,
        requested_timeout_seconds: Some(600),
        cwd: None,
        new_cwd: None,
        duration_ms: Some(1_000),
        session_id: Some(4242),
        launch_id: None,
        output_empty: None,
        status: Some(mimir_tools::RetainedTerminalStatus::Terminated),
        wait_outcome: Some(mimir_tools::ShellWaitOutcome::ProcessExited),
        requested_yield_time_ms: None,
        effective_yield_time_ms: None,
    });

    let rendered = rendered_rows(&tool, 126, ToolOutputMode::Preview);

    assert_eq!(
        rendered,
        [
            "◆︎ Ran set -uo pipefail",
            "  │ mkdir -p /tmp/unsloth-shell-suite",
            "  │ failed=0",
            "  └ [11] tests/sh/test_linux_deps_gate.sh ... ",
            "    Terminated",
        ]
    );
    assert_eq!(
        rendered_rows(&tool, 126, ToolOutputMode::Full)
            .last()
            .unwrap(),
        "    ✗ Terminated • 1.0s"
    );
}

#[test]
fn non_exploring_shell_caps_width_wrapped_command_at_three_rows() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "one two three four five six seven eight nine ten eleven twelve",
        Some("done"),
    );

    let rendered = rendered_rows(&tool, 20, ToolOutputMode::Preview);

    assert_eq!(rendered[0], "◆︎ Ran one two three");
    assert_eq!(rendered[1], "  │ four five six");
    assert_eq!(rendered[2], "  │ seven eight nine");
    assert!(rendered[3].starts_with("  │ … +2"));
    assert!(!rendered.join("\n").contains("ten eleven twelve"));
}

#[test]
fn non_exploring_shell_does_not_add_command_ellipsis_at_three_rows() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "printf one\nprintf two\nprintf three",
        Some("done"),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert_eq!(
        rendered[..3],
        ["◆︎ Ran printf one", "  │ printf two", "  │ printf three"]
    );
    assert!(!rendered.iter().any(|line| line.contains("… +")));
}

#[test]
fn non_exploring_shell_highlights_multiline_command() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "if [ -f Cargo.toml ]; then\nprintf two",
        Some("done"),
    );

    let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;

    assert_eq!(tool_lines(&tool, 80, ToolOutputMode::Preview).lines, lines);
    let second_command = lines
        .iter()
        .find(|line| line_text(line).contains("printf two"))
        .expect("multiline command should render continuation line");

    assert_eq!(
        span_fg(&lines[0], "if"),
        highlighted_span_fg("if [ -f Cargo.toml ]; then", "bash", "if")
    );
    assert_eq!(
        span_fg(second_command, "printf"),
        highlighted_span_fg("printf two", "bash", "printf")
    );
}

#[test]
fn generic_unified_diff_text_stays_plain_without_file_change_kind() {
    let tool = tool_with_kind(
        "Synthetic",
        ToolDisplayKind::Generic,
        "diff-shaped text",
        Some("--- old\n+++ new\n@@ -1 +1 @@\n-old\n+new"),
    );

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert!(rendered.iter().any(|line| line == "    -old"));
    assert!(!rendered.iter().any(|line| line.contains("old - old")));
    assert!(!rendered.iter().any(|line| line.contains("new + new")));
}

#[test]
fn shell_preview_caps_lines_while_full_output_does_not() {
    let output = (0..30)
        .map(|index| format!("line-{index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let tool = tool_with_kind(
        "shell",
        ToolDisplayKind::Shell,
        "cargo build",
        Some(&output),
    );

    let preview = rendered_rows(&tool, 80, ToolOutputMode::Preview);
    assert!(preview.iter().any(|line| line == "  └ line-0"));
    assert!(preview.iter().any(|line| line == "    line-1"));
    assert!(
        preview
            .iter()
            .any(|line| line == "    … +26 output lines (Ctrl+T to expand)")
    );
    assert!(preview.iter().any(|line| line == "    line-29"));
    assert!(!preview.iter().any(|line| line == "    line-15"));
    assert_eq!(
        preview
            .iter()
            .filter(|line| line.contains("Ctrl+T to expand"))
            .count(),
        1
    );

    let full = rendered_rows(&tool, 80, ToolOutputMode::Full);
    assert!(full.iter().any(|line| line == "    line-15"));
    assert!(full.iter().any(|line| line == "    line-29"));
    assert!(
        !full
            .iter()
            .any(|line| line.contains("output clipped for terminal"))
    );
}

#[test]
fn retained_terminal_command_uses_the_three_row_heading_cap() {
    let command = "distrobox enter mimir-unsloth-appimage-fedora44 -- bash -lc 'set -euo pipefail; cd /home/alice/code/work/unsloth.complete-appimage; cat /etc/os-release | grep PRETTY; if rpm -q webkit2gtk4.1 gtk3 libappindicator-gtk3 2>/dev/null; then echo host-web-runtime-present >&2; exit 1; fi; rm -rf /tmp/unsloth-fedora44-home /tmp/unsloth-fedora44.log; mkdir -p /tmp/unsloth-fedora44-home; timeout 20s xvfb-run -a ./Unsloth-complete-test.AppImage'";
    let mut tool = tool_with_input_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        serde_json::json!({
            "action": "inspect",
            "session_id": 4242,
            "command": command
        }),
        Some("(Background terminal still running; no new output)"),
    );
    tool.shell_execution = mimir_tools::ShellExecutionMetadata::from_metadata(&json!({
        "command": command, "status": "running", "sessionId": 4242,
    }));

    let rendered = rendered_rows(&tool, 80, ToolOutputMode::Preview);

    assert!(rendered[0].starts_with("◆︎ Ran distrobox"), "{rendered:?}");
    assert!(rendered[3].starts_with("  │ … +"), "{rendered:?}");
    assert!(
        rendered[3].ends_with("command lines (Ctrl+T to expand)"),
        "{rendered:?}"
    );
    assert_eq!(
        rendered
            .iter()
            .take_while(|line| !line.starts_with("  └"))
            .count(),
        4
    );
    assert!(rendered.iter().any(|line| line.contains("still running")));
}

#[test]
fn finished_rows_keep_their_title_and_report_the_outcome_below() {
    let mut tool = tool_with_input_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        serde_json::json!({ "action": "inspect", "session_id": 4242 }),
        Some("(Background terminal still running; no new output)"),
    );
    tool.shell_execution = Some(mimir_tools::ShellExecutionMetadata {
        command: "rg TODO".to_string(),
        exit_code: None,
        timed_out: false,
        requested_timeout_seconds: Some(600),
        cwd: None,
        new_cwd: None,
        duration_ms: Some(300_001),
        session_id: Some(4242),
        launch_id: None,
        output_empty: None,
        status: Some(mimir_tools::RetainedTerminalStatus::Running),
        wait_outcome: Some(mimir_tools::ShellWaitOutcome::WaitExpired),
        requested_yield_time_ms: Some(600_000),
        effective_yield_time_ms: Some(300_000),
    });
    let rendered = rendered_rows(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(rendered[0], "◆︎ Ran rg TODO");
    assert!(rendered.iter().any(|line| line.contains("still running")));
    let lines = tool_lines(&tool, 100, ToolOutputMode::Preview).lines;
    assert_eq!(lines[0].spans[0].style.fg, Some(theme::success_color()));

    let shell = tool.shell_execution.as_mut().unwrap();
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Terminated);
    shell.timed_out = true;
    shell.duration_ms = Some(600_000);
    shell.wait_outcome = Some(mimir_tools::ShellWaitOutcome::ProcessExited);
    let rendered = rendered_rows(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(rendered[0], "◆︎ Ran rg TODO");
    assert_eq!(rendered.last().unwrap(), "    Timed out (10m 00s)");
    let lines = tool_lines(&tool, 100, ToolOutputMode::Preview).lines;
    assert_eq!(lines[0].spans[0].style.fg, theme::error_style().fg);
    assert_eq!(
        rendered_rows(&tool, 100, ToolOutputMode::Full)
            .last()
            .unwrap(),
        "    ✗ Timed out (10m 00s) • 10m 00s"
    );

    tool.status = ToolStatus::Error;
    let shell = tool.shell_execution.as_mut().unwrap();
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Failed);
    shell.timed_out = false;
    shell.exit_code = Some(2);
    shell.duration_ms = Some(1_234);
    let rendered = rendered_rows(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(rendered[0], "◆︎ Ran rg TODO");
    assert_eq!(rendered.last().unwrap(), "    exit 2");
    assert_eq!(
        rendered_rows(&tool, 100, ToolOutputMode::Full)
            .last()
            .unwrap(),
        "    ✗ (2) • 1.2s"
    );

    tool.status = ToolStatus::Done;
    let shell = tool.shell_execution.as_mut().unwrap();
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Running);
    shell.exit_code = None;
    shell.wait_outcome = Some(mimir_tools::ShellWaitOutcome::Cancelled);
    let rendered = rendered_rows(&tool, 100, ToolOutputMode::Preview);
    assert_eq!(rendered[0], "◆︎ Ran rg TODO");
    assert_eq!(
        rendered.last().unwrap(),
        "    Inspection cancelled; running"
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
