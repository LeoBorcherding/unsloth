//! File write tool.

use crate::{
    FileChangeFile, FileChangeProfile, FileChangeStatus, PermissionLevel, PermissionPreview, Tool,
    ToolCategory, ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolPresentation,
    ToolPreviewPolicy, ToolResult, tool_primitives::fs as pfs,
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
        "Create a new file with exact content. Fails if the file already exists; use edit_file or replace_symbol for existing files."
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

    fn permission_preview(&self, input: &Value, ctx: &ToolContext) -> Option<PermissionPreview> {
        let file_path = input.get("file_path")?.as_str()?;
        let content = input.get("content")?.as_str()?;
        let path = crate::permissions::resolve_path(file_path, &ctx.working_dir);

        let (status, before) = match std::fs::read_to_string(&path) {
            Ok(before) => (FileChangeStatus::Updated, before),
            Err(_) if path.exists() => {
                return proposed_content_preview(file_path, FileChangeStatus::Updated, content);
            }
            Err(_) => (FileChangeStatus::Created, String::new()),
        };

        Some(PermissionPreview::FileChange(FileChangeProfile::single(
            FileChangeFile::from_text_diff(
                file_path,
                status,
                &before,
                content,
                None,
                FILE_CHANGE_CONTEXT_LINES,
            ),
        )))
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "file_path": { "type": "string", "description": crate::path_guidance::FILE_PATH_DESCRIPTION },
                "content": { "type": "string", "description": "Complete content for the new file" }
            },
            "required": ["file_path", "content"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Create a new file with complete content.",
            "Use create_file only when the target file does not exist and you can provide the full final content. Do not use it to overwrite existing files; use edit_file for anchored edits or replace_symbol for whole-symbol replacements instead.",
            &[
                r##"{"file_path":"docs/notes.md","content":"# Notes\n\nImplementation details.\n"}"##,
            ],
            "If the file already exists, switch to edit_file for anchored edits or replace_symbol for whole-symbol replacements. If path validation fails, retry with a workspace-relative path.",
        )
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
        if path.exists() {
            return ToolResult::error(format!(
                "create_file refuses to overwrite existing files: {}\nUse edit_file or replace_symbol for existing files.",
                path.display()
            ));
        }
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
        let description = schema["properties"]["file_path"]["description"]
            .as_str()
            .expect("file_path description should be a string");

        assert!(description.contains("Workspace-relative file path preferred"));
        assert!(description.contains("Absolute paths are also accepted"));
        assert!(description.contains("copy that exact path"));
    }

    #[test]
    fn write_permission_preview_uses_current_file_diff() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "old\nsame\n").expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let preview = FileWriteTool
            .permission_preview(
                &serde_json::json!({
                    "file_path": "sample.txt",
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
}
