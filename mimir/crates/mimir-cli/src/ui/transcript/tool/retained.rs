//! Adjacent native-call correlation only. Shell rendering has one owner in render/shell.rs.
use mimir_tools::ShellExecutionMetadata;

use crate::state::{ToolCall, TurnPart};

use super::shell;

fn facts(tool: &ToolCall) -> Option<&ShellExecutionMetadata> {
    if !shell::is_native(tool) || !tool.status.is_finished() {
        return None;
    }
    let execution = tool.shell_execution.as_ref()?;
    execution.launch_id?;
    execution.status?;
    execution.output_empty?;
    Some(execution)
}

pub(in crate::ui::transcript) fn group_at(
    parts: &[TurnPart],
    start: usize,
) -> Option<(Vec<&ToolCall>, usize)> {
    let TurnPart::Tool(first) = parts.get(start)? else {
        return None;
    };
    let launch = facts(first)?.launch_id;
    let mut tools = vec![first];
    // A repeated run, unrelated tool, or text is a chronological boundary.
    for part in &parts[start + 1..] {
        let TurnPart::Tool(tool) = part else { break };
        if shell::action(tool) == "run"
            || facts(tool).is_none_or(|execution| execution.launch_id != launch)
        {
            break;
        }
        tools.push(tool);
    }
    let end = start + tools.len();
    (tools.len() > 1).then_some((tools, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_tools::{ShellWaitOutcome, Tool};
    use serde_json::json;

    use super::super::{RenderedSegment, ToolOutputMode, render, tool_lines};
    use crate::state::ToolStatus;

    fn call(action: &str, launch: uuid::Uuid, status: &str, output: &str) -> ToolCall {
        let input = json!({"action": action, "command": "cargo test", "session_id": 4242});
        let mut tool = ToolCall::running(
            action,
            "shell",
            &input,
            mimir_tools::shell::ShellTool.presentation(&input),
        );
        tool.status = if matches!(status, "failed" | "terminated") {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };
        let exit = match status {
            "failed" => Some(7),
            "completed" => Some(0),
            _ => None,
        };
        tool.shell_execution = ShellExecutionMetadata::from_metadata(&json!({
            "command": "cargo test", "sessionId": 4242, "launchId": launch,
            "status": status, "outputEmpty": output.is_empty(), "waitOutcome": "wait_expired",
            "exitCode": exit,
        }));
        let exit = exit.map_or_else(String::new, |code| format!(", exit code {code}"));
        tool.set_complete_output(format!(
            "Process {status} with session ID 4242{exit}\n{}",
            if output.is_empty() {
                "(No new terminal output)"
            } else {
                output
            }
        ));
        tool
    }

    fn text(segment: &RenderedSegment) -> String {
        segment
            .lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn empty_polls_fold_but_output_and_full_call_diagnostics_remain() {
        let launch = uuid::Uuid::new_v4();
        let run = call("run", launch, "running", "first output\n");
        let empty = call("inspect", launch, "running", "");
        assert!(
            tool_lines(&empty, 80, ToolOutputMode::Preview)
                .lines
                .is_empty()
        );
        let mut parts = vec![TurnPart::Tool(run)];
        parts.extend((0..50).map(|_| TurnPart::Tool(empty.clone())));
        parts.push(TurnPart::Tool(call(
            "inspect",
            launch,
            "completed",
            "final output",
        )));
        let original = parts.clone();
        let (tools, end) = group_at(&parts, 0).unwrap();
        assert_eq!(end, parts.len());
        let segment = render::shell_lines(&tools, 80, ToolOutputMode::Preview);
        for output in ["first output", "final output"] {
            let span = segment
                .lines
                .iter()
                .flat_map(|line| &line.spans)
                .find(|span| span.content == output)
                .expect("drained output remains visible");
            assert_eq!(span.style, crate::ui::theme::shell_output_style());
        }
        let rendered = text(&segment);
        assert_eq!(rendered.matches("Ran cargo test").count(), 1);
        assert_eq!(rendered.matches("first output").count(), 1);
        assert_eq!(rendered.matches("final output").count(), 1);
        assert!(!rendered.contains("exit 0"));
        assert!(!rendered.contains("No new"));
        assert_eq!(
            parts, original,
            "presentation must not rewrite canonical records"
        );
        let full = super::super::super::turn::render_parts(
            &parts,
            80,
            ToolOutputMode::Full,
            super::super::super::cell::ThinkingState::Complete,
        )
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        assert_eq!(full.matches("Ran cargo test").count(), 1, "{full}");
        assert_eq!(full.matches('✓').count(), 1, "{full}");
        assert!(!full.contains("Inspect command 4242"));
    }

    #[test]
    fn grouping_stops_at_interleaving_and_ambiguous_launches() {
        let launch = uuid::Uuid::new_v4();
        let run = call("run", launch, "running", "first");
        let poll = call("inspect", launch, "running", "later");
        let other = call("run", uuid::Uuid::new_v4(), "running", "other");
        let parts = vec![
            TurnPart::Tool(run.clone()),
            TurnPart::Tool(poll.clone()),
            TurnPart::Tool(other),
            TurnPart::Tool(poll.clone()),
        ];
        assert_eq!(group_at(&parts, 0).unwrap().1, 2);
        assert!(group_at(&parts, 2).is_none());
        let mut ambiguous = poll.clone();
        ambiguous.shell_execution.as_mut().unwrap().launch_id = None;
        assert!(group_at(&[TurnPart::Tool(run.clone()), TurnPart::Tool(ambiguous)], 0).is_none());
        let mut plugin = run;
        plugin.presentation.title = "Plugin-owned command title".into();
        assert!(group_at(&[TurnPart::Tool(plugin), TurnPart::Tool(poll)], 0).is_none());
    }

    #[test]
    fn failures_timeouts_cancellation_and_unknown_sessions_remain_visible() {
        let launch = uuid::Uuid::new_v4();
        for (status, expected) in [
            ("failed", "Failed (exit 7)"),
            ("terminated", "Terminated"),
            ("completed", "(no output)"),
        ] {
            let tool = call("inspect", launch, status, "");
            assert!(text(&tool_lines(&tool, 80, ToolOutputMode::Preview)).contains(expected));
        }
        let mut timeout = call("terminate", launch, "terminated", "");
        timeout.shell_execution.as_mut().unwrap().timed_out = true;
        assert!(text(&tool_lines(&timeout, 80, ToolOutputMode::Preview)).contains("Timed out"));
        let mut cancelled = call("inspect", launch, "running", "");
        cancelled.shell_execution.as_mut().unwrap().wait_outcome =
            Some(ShellWaitOutcome::Cancelled);
        assert!(
            text(&tool_lines(&cancelled, 80, ToolOutputMode::Preview))
                .contains("Inspection cancelled")
        );
        cancelled.shell_execution = None;
        cancelled.status = ToolStatus::Error;
        cancelled.set_complete_output("Unknown retained session: 4242");
        assert!(
            text(&tool_lines(&cancelled, 80, ToolOutputMode::Preview))
                .contains("Unknown retained session")
        );
    }

    #[test]
    fn final_drain_replaces_streamed_copy_and_preview_is_bounded_after_wrapping() {
        let mut tool = call(
            "inspect",
            uuid::Uuid::new_v4(),
            "completed",
            "streamed once\nfinal output",
        );
        let complete = tool.output().unwrap().into_owned();
        tool.set_live_output("streamed once");
        tool.set_complete_output(complete);
        assert_eq!(
            text(&tool_lines(&tool, 80, ToolOutputMode::Preview))
                .matches("streamed once")
                .count(),
            1
        );
        let tool = call(
            "inspect",
            uuid::Uuid::new_v4(),
            "completed",
            &("x".repeat(1000) + &"\nline".repeat(1000)),
        );
        let segment = tool_lines(&tool, 80, ToolOutputMode::Preview);
        let marker = segment
            .lines
            .iter()
            .flat_map(|line| &line.spans)
            .find(|span| span.content.contains("output lines"))
            .expect("wrapped rows are omitted");
        assert_eq!(marker.style, crate::ui::theme::shell_output_style());
        assert!(text(&segment).len() < 1500);
    }

    #[test]
    fn finished_rows_are_frozen_and_running_polls_have_no_row() {
        let launch = uuid::Uuid::new_v4();
        let run = call("run", launch, "running", "first\n");
        let alone = text(&tool_lines(&run, 80, ToolOutputMode::Preview));
        assert!(alone.contains("Ran cargo test"), "{alone}");
        assert!(!alone.contains("Running"), "{alone}");

        let mut poll = call("inspect", launch, "running", "");
        poll.status = ToolStatus::Running;
        poll.shell_execution = None;
        let render = |parts: &[TurnPart], mode| {
            super::super::super::turn::render_parts(
                parts,
                80,
                mode,
                super::super::super::cell::ThinkingState::Complete,
            )
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
        };
        for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
            let parts = [TurnPart::Tool(run.clone()), TurnPart::Tool(poll.clone())];
            let rendered = render(&parts, mode);
            assert!(!rendered.contains("Waiting"), "{rendered}");
            assert_eq!(rendered, render(&parts[..1], mode));
        }

        let parts = [
            TurnPart::Tool(run),
            TurnPart::Tool(call("inspect", launch, "failed", "boom\n")),
        ];
        let rendered = render(&parts, ToolOutputMode::Preview);
        assert_eq!(rendered.matches("Ran cargo test").count(), 1, "{rendered}");
        assert!(rendered.contains("boom"), "{rendered}");
        assert_eq!(rendered.matches("Failed (exit 7)").count(), 1, "{rendered}");
        let full = render(&parts, ToolOutputMode::Full);
        assert!(full.contains("✗ (7)"), "{full}");
        assert!(!full.contains("Failed (exit 7)"), "{full}");
    }

    #[test]
    fn both_views_normalize_controls_across_adjacent_drains() {
        let launch = uuid::Uuid::new_v4();
        let parts = vec![
            TurnPart::Tool(call("run", launch, "running", "\x1b]0;hidden\n")),
            TurnPart::Tool(call("inspect", launch, "completed", "tail\x07visible\n")),
        ];
        for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
            let rendered = super::super::super::turn::render_parts(
                &parts,
                80,
                mode,
                super::super::super::cell::ThinkingState::Complete,
            )
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
            assert!(rendered.contains("visible"), "{rendered}");
            assert!(!rendered.contains("hidden"), "{rendered}");
            assert!(!rendered.contains("tail"), "{rendered}");
            if mode == ToolOutputMode::Full {
                assert_eq!(rendered.matches('✓').count(), 1, "{rendered}");
            }
        }
    }

    #[test]
    fn exploration_group_does_not_swallow_following_retained_chain() {
        let mut first = call("run", uuid::Uuid::new_v4(), "completed", "unrelated\n");
        let launch = uuid::Uuid::new_v4();
        let mut second = call("run", launch, "running", "second launch\n");
        for tool in [&mut first, &mut second] {
            tool.input.command = Some("ls src".into());
            tool.shell_execution.as_mut().unwrap().command = "ls src".into();
            tool.transcript_group_id = Some("exploration".into());
        }
        let mut last = call("inspect", launch, "completed", "final drain\n");
        last.shell_execution.as_mut().unwrap().command = "ls src".into();
        let parts = vec![
            TurnPart::Tool(first),
            TurnPart::Tool(second),
            TurnPart::Tool(last),
        ];
        let rendered = super::super::super::turn::render_parts(
            &parts,
            80,
            ToolOutputMode::Preview,
            super::super::super::cell::ThinkingState::Complete,
        )
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        assert!(rendered.contains("Explored"), "{rendered}");
        assert_eq!(rendered.matches("second launch").count(), 1, "{rendered}");
        assert_eq!(rendered.matches("final drain").count(), 1, "{rendered}");
    }

    #[test]
    fn live_delta_and_final_frames_keep_shell_cells_muted() {
        let mut tool = call("run", uuid::Uuid::new_v4(), "completed", "alpha\nbeta");
        let metadata = tool.shell_execution.take();
        let final_output = tool.output().unwrap().into_owned();
        tool.status = ToolStatus::Running;
        for output in ["alpha\x1b[", "alpha\x1b[0m\nbeta"] {
            tool.set_live_output(output);
            assert_muted_frame(&tool, "alpha");
        }
        tool.status = ToolStatus::Done;
        tool.shell_execution = metadata;
        tool.set_complete_output(final_output);
        assert_muted_frame(&tool, "alpha");
        assert_muted_frame(&tool, "beta");
    }

    fn assert_muted_frame(tool: &ToolCall, needle: &str) {
        for mode in [ToolOutputMode::Preview, ToolOutputMode::Full] {
            let segment = tool_lines(tool, 80, mode);
            let row = segment
                .lines
                .iter()
                .position(|line| line.to_string().contains(needle))
                .unwrap();
            let area =
                ratatui::layout::Rect::new(0, 0, 80, u16::try_from(segment.lines.len()).unwrap());
            let mut buffer = ratatui::buffer::Buffer::empty(area);
            ratatui::widgets::Widget::render(
                ratatui::widgets::Paragraph::new(segment.lines.to_vec()),
                area,
                &mut buffer,
            );
            let expected = crate::ui::theme::shell_output_style();
            for column in 4..4 + needle.len() {
                let cell = &buffer[(u16::try_from(column).unwrap(), u16::try_from(row).unwrap())];
                assert_eq!(cell.fg, expected.fg.unwrap());
                assert!(cell.modifier.contains(expected.add_modifier));
            }
        }
    }
}
