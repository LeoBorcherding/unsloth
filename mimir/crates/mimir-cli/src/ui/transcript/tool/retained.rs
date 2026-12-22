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

    use super::super::{RenderedSegment, ToolOutputMode, tool_lines};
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
    fn failures_timeouts_cancellation_and_unknown_sessions_remain_visible() {
        let launch = uuid::Uuid::new_v4();
        for (status, expected) in [
            ("failed", "exit 7"),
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
}
