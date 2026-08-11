//! Preserves Mimir's command-aware shell transcript UX.
//!
//! This parser intentionally owns rich list, read, search, pipeline, file-change, and status
//! summaries. Unsupported or ambiguous commands fall back to the full shell renderer rather than
//! being flattened into generic tool metadata.

use cersei_tools::ToolDisplayKind;

use crate::state::ToolCall;

use super::activity::ToolActivity;

mod classifier;
use classifier::{activity_from_command, looks_non_posix_shell_command};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ShellActivity {
    activities: Vec<ToolActivity>,
}

impl ShellActivity {
    pub(super) fn activities(&self) -> &[ToolActivity] {
        &self.activities
    }
}

pub(super) fn shell_activity(tool: &ToolCall, kind: ToolDisplayKind) -> Option<ShellActivity> {
    if kind != ToolDisplayKind::Shell
        || !is_shell_tool_name(&tool.name)
        || tool.input.shell_action.as_deref().unwrap_or("run") != "run"
    {
        return None;
    }
    let command = tool.input.command.as_deref()?;
    if looks_non_posix_shell_command(command) {
        return None;
    }
    activity_from_command(command)
}

pub(super) fn is_shell_tool_name(name: &str) -> bool {
    name == cersei_tools::tool_names::SHELL
}
