//! Native shell display facts. These are projections of calls, never process state.
use std::fmt::Write as _;

use mimir_tools::{RetainedTerminalStatus, ShellWaitOutcome, Tool, ToolDisplayKind};

use crate::state::{ToolCall, ToolStatus};

pub(super) fn is_native(tool: &ToolCall) -> bool {
    if tool.name != mimir_tools::tool_names::SHELL
        || tool.presentation.display_kind != ToolDisplayKind::Shell
    {
        return false;
    }
    let expected = mimir_tools::shell::ShellTool.presentation(&serde_json::json!({
        "action": tool.input.shell_action,
    }));
    tool.presentation == expected
}

pub(super) fn action(tool: &ToolCall) -> &str {
    tool.input.shell_action.as_deref().unwrap_or("run")
}

pub(super) fn command(tool: &ToolCall) -> Option<&str> {
    let command = if action(tool) == "run" {
        tool.input.command.as_deref().or_else(|| {
            tool.shell_execution
                .as_ref()
                .map(|shell| shell.command.as_str())
        })
    } else {
        tool.shell_execution
            .as_ref()
            .map(|shell| shell.command.as_str())
    };
    command.filter(|value| !value.trim().is_empty())
}

pub(super) fn process_status(tool: &ToolCall) -> Option<RetainedTerminalStatus> {
    let recorded = tool.shell_execution.as_ref()?.status;
    if recorded == Some(RetainedTerminalStatus::Running) {
        tool.live_shell_status.or(recorded)
    } else {
        recorded
    }
}

pub(super) fn has_problem(tool: &ToolCall) -> bool {
    tool.status.is_error()
        || matches!(
            process_status(tool),
            Some(RetainedTerminalStatus::Failed | RetainedTerminalStatus::Terminated)
        )
        || tool.shell_execution.as_ref().is_some_and(|shell| {
            shell.timed_out
                || shell.wait_outcome == Some(ShellWaitOutcome::Cancelled)
                || (process_status(tool) == shell.status
                    && shell.exit_code.is_some_and(|code| code != 0))
        })
}

pub(super) fn can_explore(tool: &ToolCall) -> bool {
    is_native(tool)
        && action(tool) == "run"
        && !has_problem(tool)
        && (tool.status == ToolStatus::Running
            || process_status(tool) == Some(RetainedTerminalStatus::Completed))
}

pub(super) fn heading(tool: &ToolCall) -> (&str, ToolStatus) {
    if !is_native(tool) {
        let title = if tool.status == ToolStatus::Running {
            tool.presentation
                .running_title
                .as_deref()
                .unwrap_or(&tool.presentation.title)
        } else {
            &tool.presentation.title
        };
        return (title, tool.status);
    }
    if tool.status == ToolStatus::Running {
        let title = match action(tool) {
            "inspect" => "Waiting for background terminal",
            "terminate" => "Stopping background terminal",
            _ => "Running",
        };
        return (title, ToolStatus::Running);
    }
    let status = if has_problem(tool) {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    let title = match process_status(tool) {
        Some(RetainedTerminalStatus::Running) if tool.live_shell_status.is_some() => "Running",
        Some(RetainedTerminalStatus::Running) => "Last observed running",
        Some(RetainedTerminalStatus::Completed | RetainedTerminalStatus::Failed) => "Ran",
        Some(RetainedTerminalStatus::Terminated) => {
            if tool
                .shell_execution
                .as_ref()
                .is_some_and(|shell| shell.timed_out)
            {
                "Timed out"
            } else {
                "Terminated"
            }
        }
        None if tool.status == ToolStatus::Interrupted => "Interrupted",
        None if tool.status == ToolStatus::Error => match action(tool) {
            "inspect" => "Inspection failed",
            "terminate" => "Could not stop background terminal",
            _ => "Command failed",
        },
        None => match action(tool) {
            "inspect" => "Inspection returned",
            "terminate" => "Stop request returned",
            _ => "Command returned",
        },
    };
    (title, status)
}

/// Remove only an exactly identified native envelope, never similarly worded output.
pub(super) fn output(tool: &ToolCall) -> String {
    let raw = tool.output().unwrap_or_default();
    if is_native(tool)
        && tool.status.is_finished()
        && let Some(shell) = &tool.shell_execution
        && let (Some(status), Some(empty)) = (shell.status, shell.output_empty)
    {
        let mut expected = format!("Process {}", status.as_str());
        if let Some(id) = shell.session_id {
            let _ = write!(expected, " with session ID {id}");
        }
        if let Some(code) = shell.exit_code {
            let _ = write!(expected, ", exit code {code}");
        }
        if let Some((header, body)) = raw.split_once('\n')
            && header == expected
        {
            return if empty {
                String::new()
            } else {
                body.to_string()
            };
        }
    }
    raw.into_owned()
}

pub(super) fn is_empty_poll(tool: &ToolCall) -> bool {
    is_native(tool)
        && action(tool) == "inspect"
        && tool.status == ToolStatus::Done
        && !has_problem(tool)
        && process_status(tool) == Some(RetainedTerminalStatus::Running)
        && tool
            .shell_execution
            .as_ref()
            .is_some_and(|shell| shell.output_empty == Some(true))
}

pub(super) fn exception(tool: &ToolCall) -> Option<String> {
    let Some(shell) = &tool.shell_execution else {
        return tool.status.is_error().then(|| {
            if tool.status == ToolStatus::Interrupted {
                "Interrupted".to_string()
            } else {
                "Tool failed".to_string()
            }
        });
    };
    if shell.wait_outcome == Some(ShellWaitOutcome::Cancelled) {
        let state = match process_status(tool) {
            Some(RetainedTerminalStatus::Running) if tool.live_shell_status.is_some() => {
                "process still running"
            }
            Some(RetainedTerminalStatus::Running) => "last observed running",
            Some(status) => status.as_str(),
            None => "process state unavailable",
        };
        return Some(format!("Inspection cancelled; {state}"));
    }
    if shell.timed_out {
        return Some(shell.requested_timeout_seconds.map_or_else(
            || "Timed out".to_string(),
            |seconds| format!("Timed out (timeout {seconds}s)"),
        ));
    }
    let status = process_status(tool);
    let matching_exit = (status == shell.status)
        .then_some(shell.exit_code)
        .flatten();
    match status {
        Some(RetainedTerminalStatus::Terminated) => Some("Terminated".to_string()),
        Some(RetainedTerminalStatus::Failed) => Some(matching_exit.map_or_else(
            || "Failed (exit unavailable)".to_string(),
            |code| format!("Failed (exit {code})"),
        )),
        _ if matching_exit.is_some_and(|code| code != 0) => Some(format!(
            "Failed (exit {})",
            matching_exit.unwrap_or_default()
        )),
        _ if tool.status == ToolStatus::Interrupted => Some("Interrupted".to_string()),
        _ if tool.status == ToolStatus::Error => Some("Tool failed".to_string()),
        _ => None,
    }
}
