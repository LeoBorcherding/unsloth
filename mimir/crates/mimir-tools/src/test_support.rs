use crate::{Extensions, ToolContext, ToolRuntimeState};
use std::path::PathBuf;

pub(crate) fn tool_context(working_dir: impl Into<PathBuf>) -> ToolContext {
    tool_context_with_session(working_dir, "test")
}

pub(crate) fn tool_context_with_session(
    working_dir: impl Into<PathBuf>,
    session_id: impl Into<String>,
) -> ToolContext {
    ToolContext {
        working_dir: working_dir.into(),
        session_id: session_id.into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,

        session_mode: mimir_types::SessionMode::Build,
        invocation_deadline: None,
        tool_runtime: ToolRuntimeState::new(),
        extensions: Extensions::default(),
    }
}
