//! Test-only `ToolContext` factories.
//!
//! The agent runtime already exposes a `test_support` module inside
//! `cersei-tools`, but that helper is `pub(crate)`. This module re-implements
//! an equivalent factory so external crates (notably `mimir-cli` and the
//! future mimir SDK tests) can build a context without poking into
//! `cersei-tools` internals.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cersei_tools::permissions::{AllowAll, PermissionGrantStore};
use cersei_tools::tasks::TaskStore;
use cersei_tools::{CostTracker, Extensions, ToolContext, ToolRuntimeState};

/// Build a `ToolContext` rooted at `working_dir` with a default
/// `session_id` of `"test"`.
#[must_use]
pub fn tool_context(working_dir: impl AsRef<Path>) -> ToolContext {
    tool_context_with_session(working_dir, "test")
}

/// Build a `ToolContext` rooted at `working_dir` for the given
/// `session_id`.
#[must_use]
pub fn tool_context_with_session(
    working_dir: impl AsRef<Path>,
    session_id: impl Into<String>,
) -> ToolContext {
    ToolContext {
        working_dir: working_dir.as_ref().to_path_buf(),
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

/// Build a `ToolContext` whose working directory is a freshly created
/// temporary directory. The directory is deleted when the returned
/// `TempDir` is dropped.
///
/// # Panics
///
/// Panics if the temporary directory cannot be created.
#[must_use]
pub fn tool_context_temp() -> (ToolContext, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("failed to create tempdir");
    let ctx = tool_context(dir.path());
    (ctx, dir)
}

/// Helper for tests that want to keep a stable working directory and
/// discard the tempdir handle immediately.
#[must_use]
pub fn tool_context_kept(working_dir: PathBuf) -> ToolContext {
    tool_context(working_dir)
}
