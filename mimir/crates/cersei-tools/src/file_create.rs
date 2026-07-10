//! Create-file tool.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileContextSource, PermissionLevel, Tool,
    ToolCategory, ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile,
    ToolPresentation, ToolPreviewPolicy, ToolResult, ToolRetryPolicy, line_anchors,
    tool_primitives::fs as pfs,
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

    fn description(&self) -> &'static str {
        "Create a new file with complete content; fails if the target already exists."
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
        input.get("path").and_then(Value::as_str).map_or_else(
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
            "additionalProperties": false,
            "properties": {
                "path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                "content": { "type": "string", "description": "Complete content for the new file. Anchor prefixes are stripped defensively; otherwise content is written exactly." }
            },
            "required": ["path", "content"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Create a new regular file.",
            "Capability: creates a new regular file from complete final content. It creates missing parent directories and rejects existing files or directories. For existing files, edit_file handles anchored updates; create does not overwrite or rewrite existing paths. Anchor prefixes are stripped defensively from content, but anchors are not an addressing mechanism for create; provide raw final content.",
            &[r##"{"path":"docs/notes.md","content":"# Notes\n\nImplementation details.\n"}"##],
            "If the target already exists, use edit_file instead. If the target is a directory, choose a file path. If path validation fails, retry with a workspace-relative path.",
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

        let path = crate::permissions::resolve_path(&input.path, &ctx.working_dir);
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
        let _mimir_write = ctx
            .tool_runtime
            .begin_mimir_file_write(&ctx.session_id, &path);
        match pfs::create_file(&path, &content).await {
            Ok(()) => {
                ctx.tool_runtime.record_file_context(
                    &ctx.session_id,
                    &path,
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
    fn schema_prefers_workspace_relative_paths() {
        let schema = CreateFileTool.input_schema();
        let description = schema["properties"]["path"]["description"]
            .as_str()
            .expect("path description should be a string");

        assert!(description.contains("Workspace-relative file path preferred"));
        assert!(description.contains("Absolute paths are also accepted"));
        assert!(description.contains("copy that exact path"));
    }

    #[test]
    fn create_contract_rejects_existing_files() {
        let contract = CreateFileTool.contract();

        assert!(contract.summary.contains("Create a new"));
        assert!(contract.usage.contains("rejects existing files"));
        assert!(contract.usage.contains("For existing files"));
        assert!(contract.usage.contains("edit_file"));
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
        let records = ctx.tool_runtime.drain_file_context_records(&ctx.session_id);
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
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path),
            "create should not mint model-visible anchors"
        );
    }
}
