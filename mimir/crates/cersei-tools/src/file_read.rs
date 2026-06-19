//! File read tool.

use crate::tool_primitives::fs as pfs;
use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayLabels, ToolOutputProfile,
    ToolPresentation, ToolResult,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

pub struct FileReadTool;

#[async_trait]
impl Tool for FileReadTool {
    fn name(&self) -> &str {
        crate::tool_names::READ
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileOpen
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Opening file")
                .success("Opened file")
                .error("File read failed"),
        )
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Read a file from the filesystem. Prefer workspace-relative file_path values; absolute paths are also accepted."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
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
                    crate::permissions::PathAccess::Read,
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
                "offset": { "type": "integer", "description": "Line number to start reading from" },
                "limit": { "type": "integer", "description": "Number of lines to read" }
            },
            "required": ["file_path"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Read a text file by exact path.",
            "Use read_file when you already have a concrete path. Prefer workspace-relative file_path values and use offset/limit for large files. In Graph Mode, use graph tools for discovery first, then read exact returned paths when source context is needed.",
            &[r#"{"file_path":"crates/mimir-cli/src/app/mod.rs","offset":0,"limit":160}"#],
            "If the path is missing, copy an exact path from search or graph results and retry. If output is too large, request a narrower offset and limit.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            file_path: String,
            offset: Option<usize>,
            limit: Option<usize>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let path = crate::permissions::resolve_path(&input.file_path, &ctx.working_dir);
        if !path.exists() {
            return ToolResult::error(crate::path_guidance::missing_path_error(
                "File",
                "file_path",
                &input.file_path,
                &path,
                &ctx.working_dir,
            ));
        }

        let offset = input.offset.unwrap_or(0);
        let limit = input.limit.unwrap_or(2000);

        match pfs::read_file(&path, offset, limit).await {
            Ok(fc) => {
                let start_line = (fc.lines_returned > 0)
                    .then(|| u64::try_from(fc.offset.saturating_add(1)).unwrap_or(u64::MAX));
                let end_line = (fc.lines_returned > 0).then(|| {
                    u64::try_from(fc.offset.saturating_add(fc.lines_returned)).unwrap_or(u64::MAX)
                });
                ToolResult::success(fc.content).with_output_profile(ToolOutputProfile::FileRead {
                    path: fc.path,
                    start_line,
                    end_line,
                    total_lines: Some(u64::try_from(fc.total_lines).unwrap_or(u64::MAX)),
                    lines_returned: Some(u64::try_from(fc.lines_returned).unwrap_or(u64::MAX)),
                    requested_offset: Some(u64::try_from(offset).unwrap_or(u64::MAX)),
                    requested_limit: Some(u64::try_from(limit).unwrap_or(u64::MAX)),
                })
            }
            Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to read file",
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
        let schema = FileReadTool.input_schema();
        let description = schema["properties"]["file_path"]["description"]
            .as_str()
            .expect("file_path description should be a string");

        assert!(description.contains("Workspace-relative file path preferred"));
        assert!(description.contains("Absolute paths are also accepted"));
        assert!(description.contains("copy that exact path"));
    }

    #[tokio::test]
    async fn missing_file_error_guides_exact_path_retry() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = FileReadTool
            .execute(
                serde_json::json!({ "file_path": "crates/cerei/src/lib.rs" }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("Requested file_path: crates/cerei/src/lib.rs")
        );
        assert!(result.content.contains("Working directory:"));
        assert!(result.content.contains("copy the exact returned path"));
    }

    #[tokio::test]
    async fn unreadable_existing_path_reports_guided_io_error() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir(temp.path().join("src")).expect("fixture directory should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = FileReadTool
            .execute(serde_json::json!({ "file_path": "src" }), &ctx)
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Failed to read file"));
        assert!(result.content.contains("Requested file_path: src"));
        assert!(result.content.contains("Resolved path:"));
        assert!(result.content.contains("Working directory:"));
    }

    #[tokio::test]
    async fn read_output_profile_includes_visible_range_metadata() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("big-file.ts"),
            (1..=10)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileReadTool
            .execute(
                serde_json::json!({
                    "file_path": "big-file.ts",
                    "offset": 2,
                    "limit": 3
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(3),
                end_line: Some(5),
                total_lines: Some(10),
                lines_returned: Some(3),
                requested_offset: Some(2),
                requested_limit: Some(3),
                ..
            }
        ));
    }
}
