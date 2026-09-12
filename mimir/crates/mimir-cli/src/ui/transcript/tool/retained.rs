//! Compact native retained-terminal presentation. Canonical calls and output are
//! untouched; full transcript rendering deliberately bypasses this projection.
use mimir_tools::{
    RetainedTerminalStatus, ShellExecutionMetadata, ShellWaitOutcome, ToolDisplayKind,
};

use crate::state::{ToolCall, ToolStatus, TurnPart};

use super::{RenderedSegment, ToolOutputMode, render};

fn facts(tool: &ToolCall) -> Option<&ShellExecutionMetadata> {
    if tool.name != mimir_tools::tool_names::SHELL
        || tool.presentation.display_kind != ToolDisplayKind::Shell
        || !tool.status.is_finished()
    {
        return None;
    }
    // Owner-authored/plugin titles are not native shell chrome.
    let expected = match tool.input.shell_action.as_deref().unwrap_or("run") {
        "run" => "Run command".to_string(),
        "inspect" => format!("Inspect command {}", tool.input.session_id?),
        "terminate" => format!("Stop command {}", tool.input.session_id?),
        _ => return None,
    };
    if tool.presentation.title != expected {
        return None;
    }
    let shell = tool.shell_execution.as_ref()?;
    shell.launch_id?;
    shell.status?;
    shell.output_empty?;
    Some(shell)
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
    // Never move output across unrelated text, thoughts or another launch.
    for part in &parts[start + 1..] {
        let TurnPart::Tool(tool) = part else {
            break;
        };
        if tool.input.shell_action.as_deref().unwrap_or("run") == "run"
            || facts(tool).is_none_or(|shell| shell.launch_id != launch)
        {
            break;
        }
        tools.push(tool);
    }
    let end = start + tools.len();
    Some((tools, end))
}

pub(in crate::ui::transcript) fn preview(
    tools: &[&ToolCall],
    width: u16,
) -> Option<RenderedSegment> {
    let first = *tools.first()?;
    let last = *tools.last()?;
    let shell = facts(last)?;
    let first_shell = facts(first)?;
    let status = if shell.status == Some(RetainedTerminalStatus::Running) {
        last.live_shell_status.or(shell.status)?
    } else {
        shell.status?
    };
    let cancelled = tools.iter().any(|tool| {
        tool.shell_execution
            .as_ref()
            .is_some_and(|shell| shell.wait_outcome == Some(ShellWaitOutcome::Cancelled))
    });
    let empty = tools
        .iter()
        .all(|tool| facts(tool).is_some_and(|shell| shell.output_empty == Some(true)));
    if empty
        && !cancelled
        && shell.status == Some(RetainedTerminalStatus::Running)
        && tools
            .iter()
            .all(|tool| tool.input.shell_action.as_deref() == Some("inspect"))
    {
        return Some(RenderedSegment::default());
    }
    let visual_status = match status {
        RetainedTerminalStatus::Failed | RetainedTerminalStatus::Terminated => ToolStatus::Error,
        _ => ToolStatus::Done,
    };
    let title = if first.input.shell_action.as_deref().unwrap_or("run") == "run" {
        "Run command".to_string()
    } else {
        format!(
            "Command {}",
            first_shell.session_id.or(first.input.session_id)?
        )
    };
    let mut lines = render::shell_command_title_lines(
        visual_status,
        &title,
        &first_shell.command,
        width,
        ": ",
        ToolOutputMode::Preview,
    );
    let mut tail = std::collections::VecDeque::new();
    let mut omitted = 0;
    for tool in tools {
        let shell = facts(tool)?;
        if shell.output_empty == Some(true) {
            continue;
        }
        let raw = tool.output().unwrap_or_default();
        // Native completed output has exactly one server-owned status line.
        // Streamed output is replaced by the final drain on that same ToolCall,
        // so it must not be concatenated with a second streamed copy here.
        let expected = format!("Process {}", shell.status?.as_str());
        let body = raw
            .split_once('\n')
            .filter(|(header, _)| header.starts_with(&expected))
            .map_or(raw.as_ref(), |(_, body)| body);
        let body = crate::ui::terminal_text(body);
        for line in body.lines() {
            if tail.len() == 4 {
                tail.pop_front();
                omitted += 1;
            }
            let normalized = super::super::formatting::normalize_tool_output_line(line);
            let bounded: String = normalized.chars().take(240).collect();
            tail.push_back(bounded);
        }
    }
    if omitted > 0 {
        lines.extend(shell_lead_line(
            &format!("… {omitted} earlier output lines"),
            width,
        ));
    }
    for line in tail {
        lines.extend(shell_lead_line(&line, width));
    }
    lines.push(render::styled_tool_footer_line(
        &outcome_text(cancelled, shell, status, last.live_shell_status),
        crate::ui::theme::shell_output_style(),
    ));
    Some(lines.into())
}

/// Human outcome for the retained block, plus the exact exit code only when it
/// belongs to the generation that produced the reported status.
fn outcome_text(
    cancelled: bool,
    shell: &ShellExecutionMetadata,
    status: RetainedTerminalStatus,
    live_status: Option<RetainedTerminalStatus>,
) -> String {
    let outcome = if cancelled {
        format!("inspection cancelled · {}", status.as_str())
    } else if shell.timed_out {
        "timed out".to_string()
    } else if status == RetainedTerminalStatus::Running && live_status.is_none() {
        "last observed running".to_string()
    } else {
        status.as_str().to_string()
    };
    let exit = if shell.status == Some(status) {
        shell
            .exit_code
            .map(|code| format!(" · exit {code}"))
            .unwrap_or_default()
    } else {
        String::new()
    };
    format!("{outcome}{exit}")
}
/// Renders one retained-shell line with the dimmed shell-output role shared by
/// the block body, so omission markers and tail lines match the output above.
fn shell_lead_line(text: &str, width: u16) -> Vec<ratatui::text::Line<'static>> {
    render::styled_tool_lead_line(
        &ratatui::text::Line::from(ratatui::text::Span::styled(
            text.to_string(),
            crate::ui::theme::shell_output_style(),
        )),
        width,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_tools::Tool;
    use serde_json::json;

    fn call(action: &str, launch: uuid::Uuid, status: &str, output: &str) -> ToolCall {
        let input = json!({"action": action, "command": "cargo test", "session_id": 4242});
        let mut tool = ToolCall::running(
            action,
            "shell",
            &input,
            mimir_tools::shell::ShellTool.presentation(&input),
        );
        tool.status = if status == "failed" || status == "terminated" {
            ToolStatus::Error
        } else {
            ToolStatus::Done
        };
        tool.shell_execution = ShellExecutionMetadata::from_metadata(&json!({
            "command": "cargo test", "sessionId": 4242, "launchId": launch,
            "status": status, "outputEmpty": output.is_empty(), "waitOutcome": "wait_expired",
            "exitCode": if status == "failed" { Some(7) } else if status == "completed" { Some(0) } else { None },
        }));
        tool.set_complete_output(format!(
            "Process {status} with session ID 4242\n{}",
            if output.is_empty() {
                "(No new terminal output)"
            } else {
                output
            }
        ));
        tool
    }

    fn text(segment: RenderedSegment) -> String {
        segment
            .lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn empty_polls_fold_but_output_and_final_outcome_remain() {
        let launch = uuid::Uuid::new_v4();
        let run = call("run", launch, "running", "first output");
        let empty = call("inspect", launch, "running", "");
        assert!(preview(&[&empty], 80).unwrap().lines.is_empty());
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
        let segment = preview(&tools, 80).unwrap();
        for output in ["first output", "final output"] {
            let span = segment
                .lines
                .iter()
                .flat_map(|line| &line.spans)
                .find(|span| span.content == output)
                .expect("retained output should be visible");
            assert_eq!(span.style, crate::ui::theme::shell_output_style());
        }
        let footer = segment
            .lines
            .iter()
            .flat_map(|line| &line.spans)
            .find(|span| span.content == "completed · exit 0")
            .expect("retained outcome footer should be visible");
        assert_eq!(footer.style, crate::ui::theme::shell_output_style());
        let rendered = text(segment);
        assert_eq!(rendered.matches("Run command").count(), 1);
        assert_eq!(rendered.matches("first output").count(), 1);
        assert_eq!(rendered.matches("final output").count(), 1);
        assert!(!rendered.contains("No new"));
        assert_eq!(
            parts, original,
            "presentation must not rewrite canonical records"
        );
        let raw = super::super::super::turn::render_parts(
            &parts,
            80,
            ToolOutputMode::Full,
            super::super::super::cell::ThinkingState::Complete,
        );
        assert_eq!(
            raw.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                .matches("Inspect command")
                .count(),
            51
        );
    }

    #[test]
    fn grouping_stops_at_interleaving_and_ambiguous_launches() {
        let launch = uuid::Uuid::new_v4();
        let run = call("run", launch, "running", "first");
        let other = call("run", uuid::Uuid::new_v4(), "running", "other");
        let poll = call("inspect", launch, "running", "later");
        let parts = vec![
            TurnPart::Tool(run.clone()),
            TurnPart::Tool(other),
            TurnPart::Tool(poll.clone()),
        ];
        assert_eq!(group_at(&parts, 0).unwrap().1, 1);
        assert_eq!(group_at(&parts, 1).unwrap().1, 2);
        let mut ambiguous = poll;
        ambiguous.shell_execution.as_mut().unwrap().launch_id = None;
        assert!(preview(&[&ambiguous], 80).is_none());
        let mut plugin = run;
        plugin.presentation.title = "Plugin-owned command title".into();
        assert!(preview(&[&plugin], 80).is_none());
    }

    #[test]
    fn failures_timeouts_cancellation_and_unknown_sessions_remain_visible() {
        let launch = uuid::Uuid::new_v4();
        for status in ["failed", "terminated", "completed"] {
            let tool = call("inspect", launch, status, "");
            assert!(text(preview(&[&tool], 80).unwrap()).contains(status));
        }
        let mut timeout = call("terminate", launch, "terminated", "");
        timeout.shell_execution.as_mut().unwrap().timed_out = true;
        assert!(text(preview(&[&timeout], 80).unwrap()).contains("timed out"));
        let mut cancelled = call("inspect", launch, "running", "");
        cancelled.shell_execution.as_mut().unwrap().wait_outcome =
            Some(ShellWaitOutcome::Cancelled);
        assert!(text(preview(&[&cancelled], 80).unwrap()).contains("inspection cancelled"));
        cancelled.shell_execution = None;
        cancelled.status = ToolStatus::Error;
        cancelled.set_complete_output("Unknown retained session: 4242");
        assert!(
            text(super::super::tool_lines(
                &cancelled,
                80,
                ToolOutputMode::Preview
            ))
            .contains("Unknown retained session")
        );
    }

    #[test]
    fn raw_drain_replaces_streamed_copy_and_preview_is_bounded() {
        let mut tool = call("inspect", uuid::Uuid::new_v4(), "completed", "");
        tool.set_live_output("streamed once");
        tool.set_complete_output("Process completed\nstreamed once\nfinal output");
        tool.shell_execution.as_mut().unwrap().output_empty = Some(false);
        let rendered = text(preview(&[&tool], 80).unwrap());
        assert_eq!(rendered.matches("streamed once").count(), 1);
        tool.set_complete_output(format!(
            "Process completed\n{}",
            "x".repeat(1000) + &"\nline".repeat(1000)
        ));
        let segment = preview(&[&tool], 80).unwrap();
        let marker = segment
            .lines
            .iter()
            .flat_map(|line| &line.spans)
            .find(|span| span.content.contains("earlier output lines"))
            .expect("omission marker should be visible");
        assert_eq!(marker.style, crate::ui::theme::shell_output_style());
        let rendered = text(segment);
        assert!(rendered.len() < 1500);
        assert!(rendered.contains("earlier output lines"));
    }

    #[test]
    fn restored_running_is_not_live_and_empty_history_stays_hidden_after_exit() {
        let launch = uuid::Uuid::new_v4();
        let run = call("run", launch, "running", "");
        assert!(text(preview(&[&run], 80).unwrap()).contains("last observed running"));
        let mut poll = call("inspect", launch, "running", "");
        poll.live_shell_status = Some(RetainedTerminalStatus::Completed);
        assert!(preview(&[&poll], 80).unwrap().lines.is_empty());
    }

    #[test]
    fn rendered_frame_dims_output_and_outcome_footer_equally() {
        let tool = call("run", uuid::Uuid::new_v4(), "completed", "final output");
        let segment = preview(&[&tool], 80).unwrap();
        let height = u16::try_from(segment.lines.len()).unwrap();
        let area = ratatui::layout::Rect::new(0, 0, 80, height);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        ratatui::widgets::Widget::render(
            &ratatui::widgets::Paragraph::new(segment.lines.to_vec()),
            area,
            &mut buffer,
        );
        let row_of = |text: &str| {
            u16::try_from(
                segment
                    .lines
                    .iter()
                    .position(|line| line.to_string().contains(text))
                    .expect("line should be present"),
            )
            .unwrap()
        };
        // Tool lead lines indent by "  "; the outcome footer by "  \u{2514} ".
        let output_fg = buffer[(2, row_of("final output"))].fg;
        let footer_fg = buffer[(4, row_of("completed \u{b7} exit 0"))].fg;
        let shell_fg = crate::ui::theme::shell_output_style().fg.unwrap();
        assert_eq!(output_fg, shell_fg, "retained output is dimmed");
        assert_eq!(footer_fg, shell_fg, "outcome footer is dimmed too");
        assert_ne!(footer_fg, crate::ui::theme::muted_style().fg.unwrap());
    }
}
