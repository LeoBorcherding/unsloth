//! Full-file write tool.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, FileContextSource, PermissionLevel,
    PermissionPreview, Tool, ToolCategory, ToolContext, ToolDisplayKind, ToolDisplayLabels,
    ToolOutputProfile, ToolPresentation, ToolPreviewPolicy, ToolResult, ToolRetryPolicy,
    line_anchors, tool_primitives::fs as pfs,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

pub struct FileWriteTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;
// Permission prompts should show enough proposed content to identify the write
// while staying bounded in the live message area.
const PROPOSED_PREVIEW_MAX_LINES: usize = 80;
const PROPOSED_PREVIEW_MAX_CHARS: usize = 4_000;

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
        "Write the complete final content for a file, creating it when missing or overwriting it when present."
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

    fn permission_preview(&self, input: &Value, ctx: &ToolContext) -> Option<PermissionPreview> {
        let requested_path = input.get("path")?.as_str()?;
        let content = line_anchors::strip_anchor_prefixes(input.get("content")?.as_str()?);
        let path = crate::permissions::resolve_path(requested_path, &ctx.working_dir);

        let (status, before) = match std::fs::read_to_string(&path) {
            Ok(before) => (FileChangeStatus::Updated, before),
            Err(_) if path.exists() => {
                return proposed_content_preview(
                    requested_path,
                    FileChangeStatus::Updated,
                    &content,
                );
            }
            Err(_) => (FileChangeStatus::Created, String::new()),
        };

        Some(PermissionPreview::FileChange(FileChangeProfile::single(
            FileChangeFile::from_text_diff(
                requested_path,
                status,
                &before,
                &content,
                None,
                FILE_CHANGE_CONTEXT_LINES,
            ),
        )))
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                "content": { "type": "string", "description": "Complete final content for the file. Anchor prefixes are stripped defensively; otherwise content is written exactly." }
            },
            "required": ["path", "content"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Create files or deliberately replace complete files.",
            "Use write_to_file for new files, generated files, or deliberate full-file replacement when you have complete final content. It creates missing parent directories, creates the file when missing, and can overwrite an existing regular file when a full replacement is intentional. For existing source edits, prefer edit_file with visible anchors or replace_symbol. Do not use anchors for addressing with write_to_file; provide raw final content.",
            &[r##"{"path":"docs/notes.md","content":"# Notes\n\nImplementation details.\n"}"##],
            "If the target is a directory, choose a file path. If path validation fails, retry with a workspace-relative path. Use edit_file later only with visible anchors that match the current relevant lines, from an anchored read or updated edit_file context.",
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
        if path.is_dir() {
            return ToolResult::error(format!(
                "write_to_file writes regular files only; directory paths are not valid.\nRequested path: {}\nResolved path: {}\nWorking directory: {}",
                input.path,
                path.display(),
                ctx.working_dir.display()
            ))
            .with_retry_policy(ToolRetryPolicy::ContractRejected)
            .with_presentation(self.presentation());
        }
        let existed = path.exists();
        let content = line_anchors::strip_anchor_prefixes(&input.content);
        let before = if existed {
            tokio::fs::read_to_string(&path).await.ok()
        } else {
            Some(String::new())
        };
        let _mimir_write = ctx
            .tool_runtime
            .begin_mimir_file_write(&ctx.session_id, &path);
        match pfs::write_file(&path, &content).await {
            Ok(()) => {
                ctx.tool_runtime.record_file_context(
                    &ctx.session_id,
                    &path,
                    &content,
                    FileContextSource::MimirEdited,
                );
                let action = if existed { "overwritten" } else { "created" };
                let result = ToolResult::success(format!(
                    "File {action} successfully at: {}",
                    path.display()
                ))
                .with_presentation(self.presentation());
                if let Some(before) = before {
                    result.with_output_profile(ToolOutputProfile::FileChange(
                        FileChangeProfile::single(FileChangeFile::from_text_diff(
                            &input.path,
                            if existed {
                                FileChangeStatus::Updated
                            } else {
                                FileChangeStatus::Created
                            },
                            &before,
                            &content,
                            None,
                            FILE_CHANGE_CONTEXT_LINES,
                        )),
                    ))
                } else {
                    result
                }
            }
            Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to write file",
                &e,
                "path",
                &input.path,
                &path,
                &ctx.working_dir,
            ))
            .with_presentation(self.presentation()),
        }
    }
}

fn proposed_content_preview(
    path: &str,
    status: FileChangeStatus,
    content: &str,
) -> Option<PermissionPreview> {
    let compact = compact_preview_text(content);
    (!compact.is_empty()).then(|| {
        PermissionPreview::FileChange(FileChangeProfile::single(FileChangeFile::from_text_diff(
            path,
            status,
            "",
            &compact,
            None,
            FILE_CHANGE_CONTEXT_LINES,
        )))
    })
}

fn compact_preview_text(content: &str) -> String {
    let mut compact = String::new();
    let mut chars = 0usize;
    for (line_index, line) in content.lines().enumerate() {
        if line_index >= PROPOSED_PREVIEW_MAX_LINES || chars >= PROPOSED_PREVIEW_MAX_CHARS {
            break;
        }
        if line_index > 0 {
            compact.push('\n');
            chars = chars.saturating_add(1);
        }
        for ch in line.chars() {
            if chars >= PROPOSED_PREVIEW_MAX_CHARS {
                break;
            }
            compact.push(ch);
            chars = chars.saturating_add(1);
        }
    }
    compact
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_prefers_workspace_relative_paths() {
        let schema = FileWriteTool.input_schema();
        let description = schema["properties"]["path"]["description"]
            .as_str()
            .expect("path description should be a string");

        assert!(description.contains("Workspace-relative file path preferred"));
        assert!(description.contains("Absolute paths are also accepted"));
        assert!(description.contains("copy that exact path"));
    }

    #[test]
    fn write_contract_prefers_edit_tools_for_existing_source() {
        let contract = FileWriteTool.contract();

        assert!(contract.summary.contains("deliberately replace"));
        assert!(contract.usage.contains("new files, generated files"));
        assert!(contract.usage.contains("For existing source edits"));
        assert!(contract.usage.contains("prefer edit_file"));
    }

    #[test]
    fn write_permission_preview_uses_updated_file_diff() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "old\nsame\n").expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let preview = FileWriteTool
            .permission_preview(
                &serde_json::json!({
                    "path": "sample.txt",
                    "content": "new\nsame\n"
                }),
                &ctx,
            )
            .expect("write preview should be generated");

        let crate::PermissionPreview::FileChange(profile) = preview;
        let file = profile
            .files
            .first()
            .expect("preview should include changed file");
        assert_eq!(file.path, "sample.txt");
        assert_eq!(file.status, FileChangeStatus::Updated);
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 1);
    }

    #[test]
    fn write_permission_preview_uses_created_file_diff() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let preview = FileWriteTool
            .permission_preview(
                &serde_json::json!({
                    "path": "nested/sample.txt",
                    "content": "new\nfile\n"
                }),
                &ctx,
            )
            .expect("write preview should be generated");

        let crate::PermissionPreview::FileChange(profile) = preview;
        let file = profile
            .files
            .first()
            .expect("preview should include changed file");
        assert_eq!(file.path, "nested/sample.txt");
        assert_eq!(file.status, FileChangeStatus::Created);
        assert_eq!(file.additions, 2);
        assert_eq!(file.deletions, 0);
    }

    #[tokio::test]
    async fn write_to_file_creates_missing_parents() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("nested/sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileWriteTool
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
            panic!("file write should return a file change profile");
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
    async fn write_to_file_overwrites_existing_file() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        tokio::fs::write(&path, "old\n")
            .await
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileWriteTool
            .execute(
                serde_json::json!({
                    "path": "sample.txt",
                    "content": "new\n"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            tokio::fs::read_to_string(&path)
                .await
                .expect("file should be readable"),
            "new\n"
        );
        assert!(result.content.contains("overwritten"));
        let ToolOutputProfile::FileChange(profile) = &result.output_profile else {
            panic!("file overwrite should return a file change profile");
        };
        let file = profile
            .files
            .first()
            .expect("profile should include changed file");
        assert_eq!(file.path, "sample.txt");
        assert_eq!(file.status, FileChangeStatus::Updated);
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 1);
    }

    #[tokio::test]
    async fn write_to_file_rejects_directories() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir(temp.path().join("src")).expect("fixture directory should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileWriteTool
            .execute(
                serde_json::json!({
                    "path": "src",
                    "content": "not a file"
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("directory paths are not valid"));
        assert!(matches!(
            result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }

    #[tokio::test]
    async fn write_to_file_strips_accidental_anchor_prefixes() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileWriteTool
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
    async fn write_to_file_does_not_create_runtime_anchor_state() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileWriteTool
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
            "write_to_file should not mint model-visible anchors"
        );
    }
}
