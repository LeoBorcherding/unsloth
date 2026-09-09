use super::support::*;

#[test]
fn generic_and_mcp_live_context_remains_owner_authored() {
    for kind in [ToolDisplayKind::Generic, ToolDisplayKind::Mcp] {
        for input in [
            json!({"path": "private-path"}),
            json!({"query": "private-query"}),
        ] {
            for summary in [None, Some("Approved context")] {
                let mut presentation = mimir_tools::ToolPresentation::new(kind, "Owner operation");
                if let Some(summary) = summary {
                    presentation = presentation.with_summary(summary);
                }
                let mut tool = ToolCall::preparing("owner", "external", presentation.clone());
                tool.update_partial_arguments(&input.to_string());
                for status in [ToolStatus::Preparing, ToolStatus::Running] {
                    if status == ToolStatus::Running {
                        tool.start(crate::state::ToolStartedUpdate::from_arguments(
                            "owner",
                            "external",
                            &input,
                            presentation.clone(),
                        ));
                    }
                    let text = tool_lines(&tool, 80, ToolOutputMode::Preview)
                        .lines
                        .iter()
                        .map(line_text)
                        .collect::<Vec<_>>()
                        .join("\n");
                    assert!(!text.contains("private-"), "{kind:?} {status:?}: {text}");
                    assert_eq!(
                        text.contains("Approved context"),
                        summary.is_some(),
                        "{text}"
                    );
                    assert!(text.contains("Owner operation"), "{text}");
                }
            }
        }
    }
}

#[test]
fn native_live_labels_keep_context_and_final_titles() {
    for (native, input, context, live) in [
        (
            &mimir_tools::submit::SubmitTool as &dyn Tool,
            json!({"name": "ui-fix"}),
            "ui-fix",
            "Submitting plan",
        ),
        (
            &mimir_tools::file_read::ReadFileTool,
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
            "Fetching URL",
        ),
    ] {
        let mut tool = ToolCall::preparing(
            "live",
            native.name(),
            native.presentation(&serde_json::Value::Null),
        );
        let json = input.to_string();
        assert!(!tool.update_partial_arguments(&json[..json.len() - 1]));
        assert!(tool.update_partial_arguments(&json));
        for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
            let lines = tool_lines(&tool, 80, mode).lines;
            let text = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
            assert!(text.contains("Preparing"), "{text}");
            assert!(text.contains(context), "{text}");
        }
        tool.start(crate::state::ToolStartedUpdate::from_arguments(
            "live",
            native.name(),
            &input,
            native.presentation(&input),
        ));
        let text = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains(live), "{text}");
        assert!(text.contains(context), "{text}");
        tool.status = ToolStatus::Done;
        tool.presentation.title = "Owner-authored completion".into();
        // Successful submit rows are intentionally hidden in favor of PlanReady;
        // inspect the shared heading policy to verify its final semantics too.
        let text = super::super::presentation::tool_transcript_view(
            &tool,
            tool.presentation.display_kind,
            ToolOutputMode::Preview,
        )
        .heading
        .title;
        assert!(text.contains("Owner-authored completion"), "{text}");
        assert!(!text.contains(live), "{text}");
    }
}

#[test]
fn live_inspect_unicode_multiline_command_wraps_without_duplication() {
    let input = json!({"action": "inspect", "session_id": 4242});
    let mut tool = ToolCall::running(
        "inspect",
        "shell",
        &input,
        mimir_tools::shell::ShellTool.presentation(&input),
    );
    tool.input.command = Some("printf '你好'\nprintf done".into());
    for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
        for width in [24, 80] {
            let lines = tool_lines(&tool, width, mode).lines;
            assert!(lines.iter().all(|line| line.width() <= usize::from(width)));
            let text = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");
            assert_eq!(text.matches("你好").count(), 1, "{text}");
            assert_eq!(text.matches("done").count(), 1, "{text}");
            assert!(!text.contains("4242"), "{text}");
        }
    }
}

#[test]
fn live_inspect_session_only_has_honest_context() {
    let input = json!({"action": "inspect", "session_id": 4242});
    let mut tool = ToolCall::preparing(
        "inspect",
        "shell",
        mimir_tools::shell::ShellTool.presentation(&serde_json::Value::Null),
    );
    let rendered = |tool: &ToolCall| {
        tool_lines(tool, 80, ToolOutputMode::Preview)
            .lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(rendered(&tool).contains("Preparing"));
    tool.start(crate::state::ToolStartedUpdate::from_arguments(
        "inspect",
        "shell",
        &input,
        mimir_tools::shell::ShellTool.presentation(&input),
    ));
    let text = rendered(&tool);
    assert!(text.contains("Inspecting command"), "{text}");
    assert!(text.contains("session 4242"), "{text}");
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
    assert_eq!(line_text(&lines[0]), "◆︎ Blocked printf denied");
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

    assert_eq!(lines[1].spans[1].style.fg, theme::muted_style().fg);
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

    assert_eq!(
        rendered,
        vec!["◆︎ Run command: ls crates", "  └ List crates"]
    );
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
            vec![
                "◆︎ Run command: find /home/alice/code/mimir -maxdepth 2 -type d | head -50",
                "  └ List mimir",
            ],
        ),
        (
            "rg ToolInput crates/mimir-cli/src",
            None,
            ToolStatus::Running,
            vec![
                "◆︎ Running command: rg ToolInput crates/mimir-cli/src",
                "  └ Search ToolInput in crates/mimir-cli/src",
            ],
        ),
        (
            "rg missing src",
            Some("command failed"),
            ToolStatus::Error,
            vec!["◆︎ Run command: rg missing src", "  └ Search missing in src"],
        ),
    ] {
        let mut tool = tool_with_kind(
            mimir_tools::tool_names::SHELL,
            ToolDisplayKind::Shell,
            command,
            output,
        );
        tool.status = status;
        let lines = tool_lines(&tool, 80, ToolOutputMode::Preview).lines;
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        assert_eq!(rendered, expected, "command: {command}");
        if status == ToolStatus::Error {
            assert_eq!(span_fg(&lines[1], "Search"), theme::error_style().fg);
            assert!(!rendered.iter().any(|line| line.contains("command failed")));
        }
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Run command: cat Cargo.toml");
    assert_eq!(rendered[1], "  └ Read Cargo.toml");
    assert!(
        rendered
            .iter()
            .any(|line| line == "  └ Ran: cat Cargo.toml")
    );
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

    assert_eq!(rendered[0], "◆︎ Run command: cargo test");
    assert_eq!(rendered[1], "  └ stdout line");
    assert_eq!(rendered[2], "    stderr line");
    for (index, text) in [(1, "stdout line"), (2, "stderr line")] {
        assert_eq!(span_fg(&lines[index], text), theme::shell_output_style().fg);
    }
}

#[test]
fn successful_plan_resubmission_is_hidden_in_favor_of_plan_ready() {
    let mut tool = tool_with_input_presentation(
        mimir_tools::tool_names::SUBMIT,
        RuntimeToolPresentation::new(ToolDisplayKind::Plan, "Submitted plan"),
        json!({}),
        None,
    );
    tool.input.plan_name = Some("apodex-research-backend".to_string());

    for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
        assert!(tool_lines(&tool, 80, mode).lines.is_empty());
    }
}

#[test]
fn failed_plan_resubmission_remains_visible() {
    let mut tool = tool_with_input_presentation(
        mimir_tools::tool_names::SUBMIT,
        RuntimeToolPresentation::new(ToolDisplayKind::Plan, "Plan submit failed"),
        json!({}),
        Some("Invalid plan"),
    );
    tool.status = ToolStatus::Error;

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Plan submit failed");
    assert!(rendered.iter().any(|line| line == "  └ Invalid plan"));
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

    let rendered = tool_lines(&tool, 54, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].starts_with("◆︎ Run command: if [ -f"));
    assert!(rendered[0].contains(".firecrawl"));
    assert_eq!(
        rendered[..3],
        [
            "◆︎ Run command: if [ -f .firecrawl/agents-md-",
            "  guidelines.json ]; then rm .firecrawl/agents-md-",
            "  guidelines.json; fi",
        ]
    );
    assert!(rendered.iter().any(|line| line == "  └ -- final status --"));
    assert!(rendered.iter().any(|line| line == "    M AGENTS.md"));
}

#[test]
fn non_exploring_shell_preserves_multiline_command() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "printf one\nprintf two",
        Some("done"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Run command: printf one");
    assert!(rendered.iter().any(|line| line == "  printf two"));
    assert!(rendered.iter().any(|line| line == "  └ done"));
}

#[test]
fn non_exploring_shell_caps_multiline_command_only_in_preview() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "printf one\nprintf two\nprintf three\nprintf four\nprintf five",
        Some("done"),
    );

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(preview[0], "◆︎ Run command: printf one");
    assert_eq!(preview[1], "  printf two");
    assert_eq!(preview[2], "  printf three");
    assert_eq!(preview[3], "  … +2 lines");
    assert!(preview.iter().any(|line| line == "  └ done"));
    assert!(!preview.iter().any(|line| line.contains("printf four")));

    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(full[0], "◆︎ Run command: printf one");
    assert!(full.iter().any(|line| line == "  printf four"));
    assert!(full.iter().any(|line| line == "  printf five"));
    assert!(full.iter().any(|line| line == "  └ done"));
    assert!(!full.iter().any(|line| line.contains("… +2 lines")));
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
        status: Some(mimir_tools::RetainedTerminalStatus::Terminated),
        wait_outcome: Some(mimir_tools::ShellWaitOutcome::ProcessExited),
        requested_yield_time_ms: None,
        effective_yield_time_ms: None,
    });

    let rendered = tool_lines(&tool, 126, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "◆︎ Stop command · set -uo pipefail",
            "  mkdir -p /tmp/unsloth-shell-suite",
            "  failed=0",
            "  └ [11] tests/sh/test_linux_deps_gate.sh ... ",
        ]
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

    let rendered = tool_lines(&tool, 20, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Run command: one");
    assert_eq!(rendered[1], "  two three four");
    assert_eq!(rendered[2], "  five six seven");
    assert_eq!(rendered[3], "  … +2 lines");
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

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        rendered[..3],
        [
            "◆︎ Run command: printf one",
            "  printf two",
            "  printf three"
        ]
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
fn powershell_style_command_uses_same_three_row_cap() {
    let tool = tool_with_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        "Get-ChildItem crates\nWhere-Object Name -like 'mimir-*'\nSelect-Object -First 5\nFormat-Table Name\nOut-String",
        Some("listing"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered[0], "◆︎ Run command: Get-ChildItem crates");
    assert_eq!(rendered[1], "  Where-Object Name -like 'mimir-*'");
    assert_eq!(rendered[2], "  Select-Object -First 5");
    assert_eq!(rendered[3], "  … +2 lines");
    assert_eq!(rendered[4], "  └ listing");
}

#[test]
fn generic_unified_diff_text_stays_plain_without_file_change_kind() {
    let tool = tool_with_kind(
        "Synthetic",
        ToolDisplayKind::Generic,
        "diff-shaped text",
        Some("--- old\n+++ new\n@@ -1 +1 @@\n-old\n+new"),
    );

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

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

    let preview = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(preview.iter().any(|line| line == "  └ line-0"));
    assert!(preview.iter().any(|line| line == "    line-1"));
    assert!(
        preview
            .iter()
            .any(|line| line == "    ... +26 lines (ctrl + t to view transcript)")
    );
    assert!(preview.iter().any(|line| line == "    line-29"));
    assert!(!preview.iter().any(|line| line == "    line-15"));
    assert!(
        !preview
            .iter()
            .any(|line| line.contains("ctrl+t to see the full output"))
    );

    let full = tool_lines(&tool, 80, ToolOutputMode::Full)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert!(full.iter().any(|line| line == "    line-15"));
    assert!(full.iter().any(|line| line == "    line-29"));
    assert!(
        !full
            .iter()
            .any(|line| line.contains("output clipped for terminal"))
    );
}

#[test]
fn terminal_actions_name_the_operation_instead_of_claiming_a_command_ran() {
    for (action, expected) in [
        ("inspect", "◆︎ Inspect command · session 4242"),
        ("terminate", "◆︎ Stop command · session 4242"),
    ] {
        let tool = tool_with_input_kind(
            mimir_tools::tool_names::SHELL,
            ToolDisplayKind::Shell,
            serde_json::json!({ "action": action, "session_id": 4242 }),
            None,
        );
        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered, [expected]);
        assert!(!rendered[0].contains("Ran command"));
    }
}
#[test]
fn active_terminal_wait_shows_command_not_session_id() {
    let mut tool = tool_with_input_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        serde_json::json!({
            "action": "inspect",
            "session_id": 4242,
            "command": "cargo test --workspace"
        }),
        None,
    );
    tool.status = ToolStatus::Running;

    let rendered = tool_lines(&tool, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(rendered, ["◆︎ Inspecting command · cargo test --workspace"]);
    assert!(!rendered[0].contains("4242"));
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
    tool.status = ToolStatus::Running;

    let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert!(rendered[0].starts_with("◆︎ Inspecting command · distrobox"));
    assert!(rendered[3].starts_with("  … +"), "{rendered:?}");
    assert!(rendered[3].ends_with(" lines"), "{rendered:?}");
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
fn terminal_metadata_does_not_rewrite_owner_title() {
    let mut running = tool_with_input_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        serde_json::json!({ "action": "inspect", "session_id": 4242 }),
        Some("(Background terminal still running; no new output)"),
    );
    running.shell_execution = Some(mimir_tools::ShellExecutionMetadata {
        command: "rg TODO".to_string(),
        exit_code: None,
        timed_out: false,
        requested_timeout_seconds: Some(600),
        cwd: None,
        new_cwd: None,
        duration_ms: Some(300_001),
        session_id: Some(4242),
        status: Some(mimir_tools::RetainedTerminalStatus::Running),
        wait_outcome: Some(mimir_tools::ShellWaitOutcome::WaitExpired),
        requested_yield_time_ms: Some(600_000),
        effective_yield_time_ms: Some(300_000),
    });
    let rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(rendered[0], "◆︎ Inspect command · rg TODO");
    assert!(rendered.iter().any(|line| line.contains("still running")));

    let shell = running
        .shell_execution
        .as_mut()
        .expect("shell execution metadata");
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Terminated);
    shell.timed_out = true;
    shell.duration_ms = Some(600_000);
    shell.wait_outcome = Some(mimir_tools::ShellWaitOutcome::ProcessExited);
    let rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(rendered[0], "◆︎ Inspect command · rg TODO");

    running.status = ToolStatus::Error;
    let shell = running
        .shell_execution
        .as_mut()
        .expect("shell execution metadata");
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Failed);
    shell.timed_out = false;
    shell.duration_ms = Some(1_500);
    let rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(rendered[0], "◆︎ Inspect command · rg TODO");

    running.status = ToolStatus::Done;
    let shell = running
        .shell_execution
        .as_mut()
        .expect("shell execution metadata");
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Running);
    shell.wait_outcome = Some(mimir_tools::ShellWaitOutcome::Cancelled);
    let rendered = tool_lines(&running, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(rendered[0], "◆︎ Inspect command · rg TODO");

    let mut failed_run = tool_with_input_kind(
        mimir_tools::tool_names::SHELL,
        ToolDisplayKind::Shell,
        serde_json::json!({ "action": "run", "command": "rg TODO" }),
        Some("no matches"),
    );
    failed_run.status = ToolStatus::Error;
    failed_run.shell_execution = running.shell_execution.clone();
    let shell = failed_run
        .shell_execution
        .as_mut()
        .expect("shell execution metadata");
    shell.status = Some(mimir_tools::RetainedTerminalStatus::Failed);
    shell.duration_ms = Some(1_500);
    let rendered = tool_lines(&failed_run, 100, ToolOutputMode::Preview)
        .lines
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();
    assert_eq!(rendered[0], "◆︎ Run command: rg TODO");
    assert!(!rendered[0].contains("Exploration failed"));
}

#[test]
fn interrupted_terminal_actions_are_not_reported_as_failures() {
    for (action, expected) in [
        ("inspect", "◆︎ Inspect command · session 4242"),
        ("terminate", "◆︎ Stop command · session 4242"),
    ] {
        let mut tool = tool_with_input_kind(
            mimir_tools::tool_names::SHELL,
            ToolDisplayKind::Shell,
            serde_json::json!({ "action": action, "session_id": 4242 }),
            None,
        );
        tool.status = ToolStatus::Interrupted;

        let rendered = tool_lines(&tool, 80, ToolOutputMode::Preview)
            .lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered, [expected]);
        assert!(!rendered[0].contains("failed"));
    }
}
