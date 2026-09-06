use super::{ToolHeading, lifecycle_title};
use crate::state::{SubagentToolInput, ToolCall, ToolStatus};

pub(super) fn agent_heading(tool: &ToolCall) -> ToolHeading {
    let pending = matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running);
    let title = match tool.input.subagent.as_ref() {
        Some(SubagentToolInput::Launch {
            background: true, ..
        }) => {
            if tool.status.is_error() {
                "Delegation failed"
            } else if pending {
                "Delegating"
            } else {
                "Delegated"
            }
        }
        Some(SubagentToolInput::Launch { .. } | SubagentToolInput::Result { wait: true, .. }) => {
            if tool.status.is_error() {
                "Wait ended"
            } else if pending {
                "Waiting"
            } else {
                "Result"
            }
        }
        Some(SubagentToolInput::Result { .. }) => {
            if tool.status.is_error() {
                "Check failed"
            } else if pending {
                "Checking"
            } else {
                "Result"
            }
        }
        Some(SubagentToolInput::Message { .. }) => {
            if tool.status.is_error() {
                "Guidance failed"
            } else if pending {
                "Sending guidance"
            } else {
                "Guidance sent"
            }
        }
        None => return ToolHeading::plain(lifecycle_title(tool, "Agent")),
    };
    let description = tool
        .presentation
        .subagent
        .as_ref()
        .map(|run| run.description.clone())
        .or_else(|| match tool.input.subagent.as_ref() {
            Some(SubagentToolInput::Launch { description, .. }) => description.clone(),
            _ => tool.presentation.summary.clone(),
        })
        .filter(|description| !description.trim().is_empty())
        .map(|description| description.split_whitespace().collect::<Vec<_>>().join(" "));
    ToolHeading::plain(title).with_dot_summary(description)
}
