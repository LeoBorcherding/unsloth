//! File write tool.

use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolPreviewPolicy, ToolResult, tool_primitives::fs as pfs,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

pub struct FileWriteTool;

#[async_trait]
impl Tool for FileWriteTool {
    fn name(&self) -> &str {
        crate::tool_names::WRITE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind())
            .with_labels(
                ToolDisplayLabels::new()
                    .running("Writing file")
                    .success("Wrote file")
                    .error("File write failed"),
            )
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn description(&self) -> &'static str {
        "Write content to a file, creating it if it doesn't exist."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Write
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn permission_targets(
        &self,
        input: &Value,
        ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        input.get("file_path").and_then(Value::as_str).map_or_else(
            || {
                vec![crate::permissions::PermissionTarget::category(
                    ToolCategory::FileSystem,
                )]
            },
            |path| {
                vec![crate::permissions::PermissionTarget::path_in_workdir(
                    path,
                    crate::permissions::PathAccess::Write,
                    &ctx.working_dir,
                )]
            },
        )
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                "content": { "type": "string", "description": "Content to write" }
            },
            "required": ["file_path", "content"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            file_path: String,
            content: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let path = crate::permissions::resolve_path(&input.file_path, &ctx.working_dir);
        match pfs::write_file(&path, &input.content).await {
            Ok(()) => {
                ToolResult::success(format!("File created successfully at: {}", path.display()))
            }
            Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to write file",
                &e,
                "file_path",
                &input.file_path,
                &path,
                &ctx.working_dir,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_prefers_workspace_relative_paths() {
        let schema = FileWriteTool.input_schema();
        let description = schema["properties"]["file_path"]["description"]
            .as_str()
            .expect("file_path description should be a string");

        assert!(description.contains("Workspace-relative file path preferred"));
        assert!(description.contains("Absolute paths are also accepted"));
        assert!(description.contains("copy that exact path"));
    }
}
