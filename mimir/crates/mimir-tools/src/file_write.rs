//! Complete-file write tool.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileContextSource, PermissionLevel, Tool,
    ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation,
    ToolPreviewPolicy, ToolResult, ToolRetryPolicy, tool_primitives::fs as pfs,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug)]
pub struct WriteFileTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        crate::tool_names::WRITE_FILE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind())
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Wrote file")
                    .error("File write failed"),
            )
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Write
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                "content": { "type": "string", "description": "Complete file content, written exactly, including empty content and newline conventions." }
            },
            "required": ["path", "content"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Write complete content to a new or existing regular text file, creating missing parent directories. Inspect existing content before deliberate full replacement; use edit_file for partial anchored changes.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            path: String,
            content: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let path = pfs::resolve_path(&input.path, &ctx.working_dir);
        let before = match tokio::fs::metadata(&path).await {
            Ok(metadata) if !metadata.is_file() => {
                return ToolResult::error("write_file requires a regular text file; target is a directory or other non-regular file.")
                    .with_retry_policy(ToolRetryPolicy::ContractRejected)
                    .with_presentation(self.presentation(&Value::Null));
            }
            Ok(_) => match tokio::fs::read_to_string(&path).await {
                Ok(content) => Some(content),
                Err(error) => {
                    return ToolResult::error(format!(
                        "Failed to read existing file {}: {error}",
                        path.display()
                    ));
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return ToolResult::error(format!("Failed to inspect {}: {error}", path.display()));
            }
        };
        let content = input.content;
        let status = if before.is_some() {
            FileChangeStatus::Updated
        } else {
            FileChangeStatus::Created
        };
        let action = if before.is_some() {
            "Updated"
        } else {
            "Created"
        };
        let _mimir_write = ctx.tool_runtime.begin_mimir_file_write(&path);
        match pfs::write_file(&path, &content).await {
            Ok(()) => {
                ctx.tool_runtime.record_file_context(
                    &path,
                    &content,
                    FileContextSource::MimirEdited,
                );
                ToolResult::success(format!("{action} file: {}", path.display()))
                    .with_presentation(self.presentation(&Value::Null))
                    .with_output_profile(ToolOutputProfile::FileChange(FileChangeProfile::single(
                        FileChangeFile::from_text_diff(
                            &input.path,
                            status,
                            before.as_deref().unwrap_or(""),
                            &content,
                            None,
                            FILE_CHANGE_CONTEXT_LINES,
                        ),
                    )))
            }
            Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to write file",
                &e,
                "path",
                &input.path,
                &path,
                &ctx.working_dir,
            ))
            .with_presentation(self.presentation(&Value::Null)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn write_creates_missing_parents() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("nested/sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = WriteFileTool
            .execute(
                serde_json::json!({
                    "path": "nested/sample.txt",
                    "content": "created\n"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            tokio::fs::read_to_string(&path)
                .await
                .expect("file should be readable"),
            "created\n"
        );
        let records = ctx.tool_runtime.drain_file_context_records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, FileContextSource::MimirEdited);
        assert!(!records[0].requires_reread);
        assert_eq!(records[0].path, path);
        let ToolOutputProfile::FileChange(profile) = &result.output_profile else {
            panic!("write_file should return a file change profile");
        };
        let file = profile
            .files
            .first()
            .expect("profile should include changed file");
        assert_eq!(file.path, "nested/sample.txt");
        assert_eq!(file.status, FileChangeStatus::Created);
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 0);

        let complete = file
            .complete
            .as_ref()
            .expect("bounded write should retain complete contents");
        assert_eq!(complete.old_text, None);
        assert_eq!(complete.new_text, "created\n");
    }

    #[tokio::test]
    async fn write_preserves_exact_content_and_reports_replacements() {
        let temp = tempfile::tempdir().unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        for (index, content) in ["Apple§first\r\n\tliteral  \r\n", "", "no newline"]
            .iter()
            .enumerate()
        {
            let result = WriteFileTool
                .execute(
                    serde_json::json!({"path":"sample.txt", "content":content}),
                    &ctx,
                )
                .await;
            assert!(!result.is_error, "{}", result.content);
            assert_eq!(
                std::fs::read_to_string(temp.path().join("sample.txt")).unwrap(),
                *content
            );
            let ToolOutputProfile::FileChange(profile) = result.output_profile else {
                panic!("missing diff")
            };
            assert_eq!(
                profile.files[0].status,
                if index == 0 {
                    FileChangeStatus::Created
                } else {
                    FileChangeStatus::Updated
                }
            );
            assert!(
                result
                    .content
                    .starts_with(if index == 0 { "Created" } else { "Updated" })
            );
        }
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&temp.path().join("sample.txt"))
        );
        let result = WriteFileTool
            .execute(serde_json::json!({"path":"empty.txt", "content":""}), &ctx)
            .await;
        assert!(!result.is_error);
        assert_eq!(std::fs::read(temp.path().join("empty.txt")).unwrap(), b"");
    }

    #[tokio::test]
    async fn write_rejects_directories() {
        let temp = tempfile::tempdir().unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = WriteFileTool
            .execute(serde_json::json!({"path":".", "content":"text"}), &ctx)
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("directory"));
        assert!(matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }
}
