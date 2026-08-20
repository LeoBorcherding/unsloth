//! Create-file tool.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileContextSource, PermissionLevel, Tool,
    ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation,
    ToolPreviewPolicy, ToolResult, ToolRetryPolicy, line_anchors, tool_primitives::fs as pfs,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug)]
pub struct CreateFileTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;

#[async_trait]
impl Tool for CreateFileTool {
    fn name(&self) -> &str {
        crate::tool_names::CREATE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind())
            .with_labels(
                ToolDisplayLabels::new()
                    .success("Created file")
                    .error("File create failed"),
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
                "content": { "type": "string", "description": "Complete content for the new file. Anchor prefixes are stripped defensively; otherwise content is written exactly." }
            },
            "required": ["path", "content"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Create a new regular file and missing parent directories from complete content. Existing paths require edit_file, and anchor prefixes in content are stripped.",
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
        if path.exists() {
            let target = if path.is_dir() { "directory" } else { "file" };
            return ToolResult::error(format!(
                "create creates new regular files only; target {target} already exists.\nRequested path: {}\nResolved path: {}\nWorking directory: {}\nHint: Use edit_file for existing files.",
                input.path,
                path.display(),
                ctx.working_dir.display()
            ))
            .with_retry_policy(ToolRetryPolicy::ContractRejected)
            .with_presentation(self.presentation(&Value::Null));
        }

        let content = line_anchors::strip_anchor_prefixes(&input.content);
        let _mimir_write = ctx.tool_runtime.begin_mimir_file_write(&path);
        match pfs::create_file(&path, &content).await {
            Ok(()) => {
                ctx.tool_runtime.record_file_context(&path,
                    &content,
                    FileContextSource::MimirEdited,
                );
                ToolResult::success(format!("File created successfully at: {}", path.display()))
                    .with_presentation(self.presentation(&Value::Null))
                    .with_output_profile(ToolOutputProfile::FileChange(FileChangeProfile::single(
                        FileChangeFile::from_text_diff(
                            &input.path,
                            FileChangeStatus::Created,
                            "",
                            &content,
                            None,
                            FILE_CHANGE_CONTEXT_LINES,
                        ),
                    )))
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => ToolResult::error(format!(
                "create creates new regular files only; target already exists.\nRequested path: {}\nResolved path: {}\nWorking directory: {}\nHint: Use edit_file for existing files.",
                input.path,
                path.display(),
                ctx.working_dir.display()
            ))
            .with_retry_policy(ToolRetryPolicy::ContractRejected)
            .with_presentation(self.presentation(&Value::Null)),
            Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to create file",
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
    #[test]
    fn create_file_schema_and_contract_matrix() {
        let cases = [
            "schema_prefers_workspace_relative_paths",
            "create_contract_rejects_existing_files",
        ];

        for label in cases {
            match label {
                "schema_prefers_workspace_relative_paths" => assert_eq!(
                    CreateFileTool.input_schema()["properties"]["path"]["description"],
                    crate::path_guidance::FILE_PATH_DESCRIPTION,
                    "{label}"
                ),
                "create_contract_rejects_existing_files" => {
                    let contract = CreateFileTool.contract();
                    assert_eq!(
                        contract.summary,
                        "Create a new regular file and missing parent directories from complete content. Existing paths require edit_file, and anchor prefixes in content are stripped.",
                        "{label}: summary"
                    );
                    assert_eq!(contract.usage, "", "{label}: usage");
                    assert_eq!(contract.examples, Vec::<String>::new(), "{label}: examples");
                    assert_eq!(contract.recovery, "", "{label}: recovery");
                }
                _ => unreachable!(),
            }
        }
    }

    #[tokio::test]
    async fn create_creates_missing_parents() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("nested/sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = CreateFileTool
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
            panic!("create should return a file change profile");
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
            .expect("bounded create should retain complete contents");
        assert_eq!(complete.old_text, None);
        assert_eq!(complete.new_text, "created\n");
    }

    #[tokio::test]
    async fn create_rejects_existing_file() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        tokio::fs::write(&path, "old\n")
            .await
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = CreateFileTool
            .execute(
                serde_json::json!({
                    "path": "sample.txt",
                    "content": "new\n"
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("already exists"));
        assert!(result.content.contains("edit_file"));
        assert!(matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
        assert_eq!(
            tokio::fs::read_to_string(&path)
                .await
                .expect("file should be readable"),
            "old\n"
        );
    }

    #[tokio::test]
    async fn create_rejects_directories() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir(temp.path().join("src")).expect("fixture directory should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = CreateFileTool
            .execute(
                serde_json::json!({
                    "path": "src",
                    "content": "not a file"
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("target directory already exists"));
        assert!(matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }

    #[tokio::test]
    async fn create_strips_accidental_anchor_prefixes() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = CreateFileTool
            .execute(
                serde_json::json!({
                    "path": "sample.txt",
                    "content": "Apple§first\n    Apple§literal\n"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            tokio::fs::read_to_string(&path)
                .await
                .expect("file should be readable"),
            "first\n    Apple§literal\n"
        );
    }

    #[tokio::test]
    async fn create_does_not_create_runtime_anchor_state() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = CreateFileTool
            .execute(
                serde_json::json!({
                    "path": "sample.txt",
                    "content": "fresh\n"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(
            !ctx.tool_runtime.has_line_anchor_state(&path),
            "create should not mint model-visible anchors"
        );
    }
}
