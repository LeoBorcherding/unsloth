use std::path::PathBuf;
use std::sync::Arc;

use crate::permissions::{AllowAll, PermissionGrantStore};
use crate::{CostTracker, Extensions, ToolContext, ToolRuntimeState, tasks::TaskStore};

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
        permission_scope_id: "test-scope".to_string(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        permissions: Arc::new(AllowAll),
        permission_grants: PermissionGrantStore::new(),
        task_store: TaskStore::new(),
        tool_runtime: ToolRuntimeState::new(),
        cost_tracker: Arc::new(CostTracker::new()),
        mcp_manager: None,
        extensions: Extensions::default(),
    }
}
