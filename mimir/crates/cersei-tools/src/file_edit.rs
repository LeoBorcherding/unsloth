//! File edit tool: performs exact string replacements.

use super::*;
use crate::tool_primitives::fs as pfs;
use serde::Deserialize;

pub struct FileEditTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;
// Permission prompts should show enough proposed content to recognize the edit
// without letting a large replacement dominate the live transcript.
const PROPOSED_PREVIEW_MAX_LINES: usize = 80;
const PROPOSED_PREVIEW_MAX_CHARS: usize = 4_000;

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
                .running("Editing files")
                .success("Edited files")
                .error("Editing failed"),
        )
    }

    fn description(&self) -> &str {
        "Perform exact search-and-replace edits in existing files. Use create_file for new files and apply_patch for multi-hunk changes."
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
        let input = edit_preview_input(input)?;
        let path = crate::permissions::resolve_path(input.file_path, &ctx.working_dir);
        let Ok(before) = std::fs::read_to_string(&path) else {
            return proposed_content_preview(input.file_path, input.new_string);
        };
        let replacements = before.matches(input.old_string).count();
        if replacements == 0 || (replacements > 1 && !input.replace_all) {
            return proposed_content_preview(input.file_path, input.new_string);
        }

        let after = if input.replace_all {
            before.replace(input.old_string, input.new_string)
        } else {
            before.replacen(input.old_string, input.new_string, 1)
        };
        let replacements =
            u64::try_from(if input.replace_all { replacements } else { 1 }).unwrap_or(u64::MAX);

        Some(PermissionPreview::FileChange(FileChangeProfile::single(
            FileChangeFile::from_text_diff(
                input.file_path,
                FileChangeStatus::Updated,
                &before,
                &after,
                Some(replacements),
                FILE_CHANGE_CONTEXT_LINES,
            ),
        )))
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

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Replace exact text in an existing file.",
            "Use search_replace for focused edits when you know the exact old_string. old_string must be non-empty and match the file exactly. Set replace_all only when every occurrence should change.",
            &[
                r#"{"file_path":"src/lib.rs","old_string":"old_name","new_string":"new_name","replace_all":true}"#,
            ],
            "If no match is found, read the relevant lines and retry with exact whitespace. For broad or multi-hunk edits, use apply_patch.",
        )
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
        if input.old_string.is_empty() {
            return ToolResult::error("search_replace requires a non-empty old_string");
        }
        if input.old_string == input.new_string {
            return ToolResult::error(
                "search_replace requires old_string and new_string to be different",
            );
        }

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
                let replacements = u64::try_from(result.replacements_made).unwrap_or(u64::MAX);
                let file = FileChangeFile::from_text_diff(
                    input.file_path.clone(),
                    FileChangeStatus::Updated,
                    &before_content,
                    &after_content,
                    Some(replacements),
                    FILE_CHANGE_CONTEXT_LINES,
                );
                let content = format!(
                    "Edited {}: {} replacement(s), +{} -{}.",
                    input.file_path, replacements, file.additions, file.deletions
                );

                ToolResult::success(content).with_output_profile(ToolOutputProfile::FileChange(
                    FileChangeProfile::single(file),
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

#[derive(Debug, Clone, Copy)]
struct EditPreviewInput<'a> {
    file_path: &'a str,
    old_string: &'a str,
    new_string: &'a str,
    replace_all: bool,
}

fn edit_preview_input(input: &Value) -> Option<EditPreviewInput<'_>> {
    Some(EditPreviewInput {
        file_path: input.get("file_path")?.as_str()?,
        old_string: input.get("old_string")?.as_str()?,
        new_string: input.get("new_string")?.as_str()?,
        replace_all: input
            .get("replace_all")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn proposed_content_preview(path: &str, content: &str) -> Option<PermissionPreview> {
    let compact = compact_preview_text(content);
    (!compact.is_empty()).then(|| {
        PermissionPreview::FileChange(FileChangeProfile::single(FileChangeFile::from_text_diff(
            path.to_string(),
            FileChangeStatus::Updated,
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

    #[tokio::test]
    async fn edit_success_emits_file_change_profile() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        tokio::fs::write(&path, "old\nsame\n")
            .await
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = FileEditTool
            .execute(
                serde_json::json!({
                    "file_path": "sample.txt",
                    "old_string": "old",
                    "new_string": "new"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Edited sample.txt"));
        let ToolOutputProfile::FileChange(profile) = result.output_profile else {
            panic!("edit should emit file-change profile");
        };
        let file = profile
            .files
            .first()
            .expect("changed file should be present");
        assert_eq!(file.path, "sample.txt");
        assert_eq!(file.status, FileChangeStatus::Updated);
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 1);
        assert_eq!(file.replacements, Some(1));
        assert!(
            file.hunks
                .iter()
                .flat_map(|hunk| &hunk.lines)
                .any(|line| line.kind == FileChangeLineKind::Added && line.content.contains("new"))
        );
    }

    #[test]
    fn edit_permission_preview_uses_current_file_diff() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "old\nsame\n").expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let preview = FileEditTool
            .permission_preview(
                &serde_json::json!({
                    "file_path": "sample.txt",
                    "old_string": "old",
                    "new_string": "new"
                }),
                &ctx,
            )
            .expect("edit preview should be generated");

        let PermissionPreview::FileChange(profile) = preview;
        let file = profile
            .files
            .first()
            .expect("preview should include changed file");
        assert_eq!(file.path, "sample.txt");
        assert_eq!(file.status, FileChangeStatus::Updated);
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 1);
        assert_eq!(file.replacements, Some(1));
        assert!(
            file.hunks
                .iter()
                .flat_map(|hunk| &hunk.lines)
                .any(|line| line.kind == FileChangeLineKind::Added && line.content.contains("new"))
        );
    }
}
