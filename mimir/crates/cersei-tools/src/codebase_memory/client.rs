use crate::tool_primitives::git;
use crate::{ToolContext, ToolResult};
use serde_json::Value;
use std::path::{Path, PathBuf};

use super::format;
use super::project::project_name_for_path;

pub(super) struct CodebaseMemoryClient<'a> {
    ctx: &'a ToolContext,
    root: PathBuf,
    project: String,
}

impl<'a> CodebaseMemoryClient<'a> {
    pub(super) async fn for_context(ctx: &'a ToolContext) -> Result<Self, String> {
        if ctx.mcp_manager.is_none() {
            return Err(
                "Codebase Mode is enabled, but the codebase sidecar is not connected".into(),
            );
        }

        let root = git::repo_root(&ctx.working_dir)
            .await
            .unwrap_or_else(|| ctx.working_dir.clone());
        Ok(Self {
            ctx,
            root: root.clone(),
            project: project_name_for_path(&root),
        })
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    pub(super) fn project(&self) -> &str {
        &self.project
    }

    pub(super) async fn call(&self, public_tool: &str, mcp_tool: &str, args: Value) -> ToolResult {
        let Some(manager) = &self.ctx.mcp_manager else {
            return ToolResult::error(
                "Codebase Mode is enabled, but the codebase sidecar is not connected",
            );
        };

        match manager.call_tool(mcp_tool, Some(args.clone())).await {
            Ok(output) => format::tool_result_from_output(
                public_tool,
                mcp_tool,
                &self.project,
                &args,
                &output,
            ),
            Err(error) => ToolResult::error(format::codebase_tool_error(mcp_tool, &error)),
        }
    }
}
