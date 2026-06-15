//! File edit tool: performs exact string replacements.

use super::*;
use crate::tool_primitives::fs as pfs;
use serde::Deserialize;

pub struct FileEditTool;

#[async_trait]
impl Tool for FileEditTool {
    fn name(&self) -> &str {
        crate::tool_names::EDIT
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Editing file")
                .success("Edited file")
                .error("File edit failed"),
        )
    }

    fn description(&self) -> &str {
        "Perform exact string replacements in files."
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
                "old_string": { "type": "string", "description": "The text to replace" },
                "new_string": { "type": "string", "description": "The replacement text" },
                "replace_all": { "type": "boolean", "description": "Replace all occurrences", "default": false }
            },
            "required": ["file_path", "old_string", "new_string"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            file_path: String,
            old_string: String,
            new_string: String,
            #[serde(default)]
            replace_all: bool,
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

        // Capture content before edit for diff
        let before_content = match tokio::fs::read_to_string(&path).await {
            Ok(content) => content,
            Err(e) => {
                return ToolResult::error(crate::path_guidance::path_io_error(
                    "Failed to read file before edit",
                    &e,
                    "file_path",
                    &input.file_path,
                    &path,
                    &ctx.working_dir,
                ));
            }
        };

        match pfs::edit_file(
            &path,
            &input.old_string,
            &input.new_string,
            input.replace_all,
        )
        .await
        {
            Ok(result) => {
                // Generate a compact inline diff
                let after_content = match tokio::fs::read_to_string(&path).await {
                    Ok(content) => content,
                    Err(e) => {
                        return ToolResult::error(crate::path_guidance::path_io_error(
                            "Failed to read file after edit",
                            &e,
                            "file_path",
                            &input.file_path,
                            &path,
                            &ctx.working_dir,
                        ));
                    }
                };
                let diff =
                    crate::tool_primitives::diff::unified_diff(&before_content, &after_content, 2);

                // Include diff in result (truncated for large changes)
                let diff_preview = if diff.lines().count() > 30 {
                    let truncated: String = diff.lines().take(25).collect::<Vec<_>>().join("\n");
                    format!(
                        "{}\n... ({} more lines)",
                        truncated,
                        diff.lines().count() - 25
                    )
                } else {
                    diff
                };

                ToolResult::success(format!(
                    "The file {} has been updated. {} replacement(s) made.\n{}",
                    input.file_path, result.replacements_made, diff_preview
                ))
            }
            Err(pfs::EditError::NotFound) => ToolResult::error(format!(
                "old_string not found in {}\nResolved path: {}\nHint: Re-read the exact file and copy a larger unique old_string from the current contents.",
                input.file_path,
                path.display()
            )),
            Err(pfs::EditError::AmbiguousMatch { count }) => ToolResult::error(format!(
                "old_string is not unique ({count} occurrences). Use replace_all or provide more context."
            )),
            Err(pfs::EditError::Io(e)) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to edit file",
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

    #[tokio::test]
    async fn missing_file_error_guides_exact_path_retry() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = FileEditTool
            .execute(
                serde_json::json!({
                    "file_path": "crates/cerei/src/lib.rs",
                    "old_string": "old",
                    "new_string": "new"
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("Requested file_path: crates/cerei/src/lib.rs")
        );
        assert!(result.content.contains("Resolved path:"));
        assert!(result.content.contains("copy the exact returned path"));
    }
}
