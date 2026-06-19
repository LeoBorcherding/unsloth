//! `apply_patch` tool: apply unified diff patches to files.

use super::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct ApplyPatchTool;

const FILE_CHANGE_CONTEXT_LINES: usize = 3;

#[async_trait]
impl Tool for ApplyPatchTool {
    fn name(&self) -> &str {
        crate::tool_names::APPLY_PATCH
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileChange
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Applying patch")
                .success("Applied patch")
                .error("Patch failed"),
        )
    }

    fn description(&self) -> &str {
        "Apply a unified diff patch to one or more files. The patch should be in standard \
         unified diff format (as produced by `diff -u` or `git diff`). Supports creating \
         new files and deleting files."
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
        let Some(patch) = input.get("patch").and_then(Value::as_str) else {
            return vec![crate::permissions::PermissionTarget::category(
                ToolCategory::FileSystem,
            )];
        };

        let mut targets = patch_target_paths(patch, &ctx.working_dir)
            .into_iter()
            .map(|path| {
                crate::permissions::PermissionTarget::path_in_workdir(
                    path.display().to_string(),
                    crate::permissions::PathAccess::Write,
                    &ctx.working_dir,
                )
            })
            .collect::<Vec<_>>();
        if targets.is_empty() {
            targets.push(crate::permissions::PermissionTarget::category(
                ToolCategory::FileSystem,
            ));
        }
        targets
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "Unified diff patch content"
                }
            },
            "required": ["patch"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Apply a unified diff to one or more files.",
            "Use apply_patch for multi-hunk edits, file additions, and deletions when a unified diff is clearer than exact search_replace calls. Keep patches scoped and based on current file contents.",
            &[r#"{"patch":"--- a/src/lib.rs\n+++ b/src/lib.rs\n@@\n-old\n+new\n"}"#],
            "If patch application fails, reread the affected file and regenerate the diff against the current content. Use search_replace for a single exact replacement.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            patch: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let targets = patch_target_paths(&input.patch, &ctx.working_dir);
        let before = match capture_patch_before(&targets) {
            Ok(before) => before,
            Err(e) => return ToolResult::error(format!("Failed to apply patch: {e}")),
        };

        match apply_unified_patch(&input.patch, &ctx.working_dir) {
            Ok(files) => {
                let profile =
                    match file_change_profile_from_paths(&files, &before, &ctx.working_dir) {
                        Ok(profile) => profile,
                        Err(e) => {
                            return ToolResult::error(format!("Failed to summarize patch: {e}"));
                        }
                    };
                ToolResult::success(patch_success_content(&profile))
                    .with_output_profile(ToolOutputProfile::FileChange(profile))
            }
            Err(e) => ToolResult::error(format!("Failed to apply patch: {e}")),
        }
    }
}

fn patch_target_paths(patch: &str, working_dir: &std::path::Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();

    let mut lines = patch.lines();
    while let Some(line) = lines.next() {
        let Some(old_path) = line.strip_prefix("--- ") else {
            continue;
        };

        let Some(new_line) = lines.next() else {
            break;
        };
        if !new_line.starts_with("+++ ") {
            continue;
        }

        let new_path = new_line.strip_prefix("+++ ").unwrap_or_default();
        if let Some(path) = patch_header_path(new_path).or_else(|| patch_header_path(old_path)) {
            paths.push(resolve_patch_path(path, working_dir));
        }
    }

    paths.sort();
    paths.dedup();
    paths
}

fn patch_header_path(header: &str) -> Option<&str> {
    let target = header.split_whitespace().next().unwrap_or_default();
    if target == "/dev/null" || target.is_empty() {
        return None;
    }

    Some(
        target
            .strip_prefix("a/")
            .or_else(|| target.strip_prefix("b/"))
            .unwrap_or(target),
    )
}

fn resolve_patch_path(path: &str, working_dir: &std::path::Path) -> PathBuf {
    let path = PathBuf::from(path);
    if path.is_absolute() {
        path
    } else {
        working_dir.join(path)
    }
}

fn capture_patch_before(
    paths: &[PathBuf],
) -> std::result::Result<HashMap<PathBuf, Option<String>>, String> {
    let mut before = HashMap::new();
    for path in paths {
        let content = if path.exists() {
            Some(
                std::fs::read_to_string(path)
                    .map_err(|e| format!("Cannot read {} before patch: {e}", path.display()))?,
            )
        } else {
            None
        };
        before.insert(path.clone(), content);
    }
    Ok(before)
}

fn file_change_profile_from_paths(
    paths: &[PathBuf],
    before: &HashMap<PathBuf, Option<String>>,
    working_dir: &Path,
) -> std::result::Result<FileChangeProfile, String> {
    let mut files = Vec::new();
    for path in paths {
        let old = before.get(path).and_then(|content| content.as_deref());
        let new = if path.exists() {
            Some(
                std::fs::read_to_string(path)
                    .map_err(|e| format!("Cannot read {} after patch: {e}", path.display()))?,
            )
        } else {
            None
        };
        let status = match (old, new.as_deref()) {
            (None, Some(_)) => FileChangeStatus::Created,
            (Some(_), None) => FileChangeStatus::Deleted,
            (Some(_), Some(_)) => FileChangeStatus::Updated,
            (None, None) => continue,
        };
        files.push(FileChangeFile::from_text_diff(
            display_patch_path(path, working_dir),
            status,
            old.unwrap_or_default(),
            new.as_deref().unwrap_or_default(),
            None,
            FILE_CHANGE_CONTEXT_LINES,
        ));
    }

    Ok(FileChangeProfile { files })
}

fn display_patch_path(path: &Path, working_dir: &Path) -> String {
    path.strip_prefix(working_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn patch_success_content(profile: &FileChangeProfile) -> String {
    if profile.files.is_empty() {
        return "Patch applied (no files changed).".to_string();
    }

    let additions: u64 = profile.files.iter().map(|file| file.additions).sum();
    let deletions: u64 = profile.files.iter().map(|file| file.deletions).sum();
    let paths = profile
        .files
        .iter()
        .map(|file| file.path.as_str())
        .take(5)
        .collect::<Vec<_>>()
        .join(", ");
    let suffix = if profile.files.len() > 5 { ", ..." } else { "" };
    format!(
        "Patch applied to {} file(s): {}{} (+{} -{}).",
        profile.files.len(),
        paths,
        suffix,
        additions,
        deletions
    )
}

/// Apply a unified diff patch. Returns list of modified files.
fn apply_unified_patch(
    patch: &str,
    working_dir: &std::path::Path,
) -> std::result::Result<Vec<PathBuf>, String> {
    let mut modified = Vec::new();
    let mut current_file: Option<PatchFile> = None;
    let mut original_lines: Vec<String> = Vec::new();
    let mut hunks: Vec<Hunk> = Vec::new();

    // Parse patch into files and hunks
    let lines: Vec<&str> = patch.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];

        if line.starts_with("--- ") {
            // Flush previous file
            if let Some(ref file) = current_file {
                apply_hunks(file, &original_lines, &hunks)?;
                modified.push(file.path.clone());
            }

            // Parse file paths
            let old_header = line.strip_prefix("--- ").unwrap_or(line);
            i += 1;
            if i >= lines.len() || !lines[i].starts_with("+++ ") {
                return Err("Expected +++ line after ---".into());
            }

            let new_header = lines[i].strip_prefix("+++ ").unwrap_or(lines[i]);
            let delete_file = patch_header_path(new_header).is_none();
            let target = patch_header_path(new_header)
                .or_else(|| patch_header_path(old_header))
                .ok_or_else(|| "Patch file header does not contain a file path".to_string())?;

            let file_path = resolve_patch_path(target, working_dir);
            original_lines = if file_path.exists() {
                std::fs::read_to_string(&file_path)
                    .map_err(|e| format!("Cannot read {}: {e}", file_path.display()))?
                    .lines()
                    .map(String::from)
                    .collect()
            } else {
                Vec::new() // New file
            };

            current_file = Some(PatchFile {
                path: file_path,
                delete_file,
            });
            hunks.clear();
            i += 1;
            continue;
        }

        if line.starts_with("@@ ")
            && let Some(hunk) = parse_hunk_header(line)
        {
            let mut hunk_lines = Vec::new();
            i += 1;
            while i < lines.len()
                && !lines[i].starts_with("@@ ")
                && !lines[i].starts_with("--- ")
                && !lines[i].starts_with("diff ")
            {
                hunk_lines.push(lines[i].to_string());
                i += 1;
            }
            hunks.push(Hunk {
                old_start: hunk.0,
                lines: hunk_lines,
            });
            continue;
        }

        i += 1;
    }

    // Flush last file
    if let Some(ref file) = current_file {
        apply_hunks(file, &original_lines, &hunks)?;
        modified.push(file.path.clone());
    }

    Ok(modified)
}

struct PatchFile {
    path: PathBuf,
    delete_file: bool,
}

struct Hunk {
    old_start: usize,
    lines: Vec<String>,
}

fn parse_hunk_header(line: &str) -> Option<(usize, usize, usize, usize)> {
    // @@ -old_start,old_count +new_start,new_count @@
    let line = line.strip_prefix("@@ -")?;
    let (old, rest) = line.split_once(' ')?;
    let rest = rest.strip_prefix('+')?;
    let (new, _) = rest
        .split_once(' ')
        .unwrap_or((rest.trim_end_matches(" @@"), ""));
    let new = new.trim_end_matches(" @@");

    let parse_range = |s: &str| -> (usize, usize) {
        if let Some((start, count)) = s.split_once(',') {
            (start.parse().unwrap_or(1), count.parse().unwrap_or(0))
        } else {
            (s.parse().unwrap_or(1), 1)
        }
    };

    let (os, oc) = parse_range(old);
    let (ns, nc) = parse_range(new);
    Some((os, oc, ns, nc))
}

fn apply_hunks(
    file: &PatchFile,
    original: &[String],
    hunks: &[Hunk],
) -> std::result::Result<(), String> {
    let mut result = original.to_vec();
    let mut offset: isize = 0;

    for hunk in hunks {
        let start = ((hunk.old_start as isize - 1) + offset).max(0) as usize;
        let mut new_lines = Vec::new();
        let mut old_removed = 0usize;

        for line in &hunk.lines {
            if let Some(content) = line.strip_prefix('+') {
                new_lines.push(content.to_string());
            } else if line.strip_prefix('-').is_some() {
                old_removed += 1;
            } else if let Some(content) = line.strip_prefix(' ') {
                new_lines.push(content.to_string());
                old_removed += 1; // context line replaces itself
            } else {
                // No prefix = context line
                new_lines.push(line.clone());
                old_removed += 1;
            }
        }

        // Replace old lines with new lines
        let end = (start + old_removed).min(result.len());
        result.splice(start..end, new_lines.iter().cloned());
        offset += new_lines.len() as isize - old_removed as isize;
    }

    // Write result
    if file.delete_file {
        if file.path.exists() {
            std::fs::remove_file(&file.path)
                .map_err(|e| format!("Cannot delete {}: {e}", file.path.display()))?;
        }
        return Ok(());
    }

    if let Some(parent) = file.path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create directory: {e}"))?;
    }
    std::fs::write(&file.path, result.join("\n") + "\n")
        .map_err(|e| format!("Cannot write {}: {e}", file.path.display()))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delete_patch_targets_old_path() {
        let working_dir = std::path::Path::new("/repo");
        let paths = patch_target_paths(
            "\
--- a/src/old.rs
+++ /dev/null
@@ -1 +0,0 @@
-old
",
            working_dir,
        );

        assert_eq!(paths, vec![working_dir.join("src/old.rs")]);
    }

    #[tokio::test]
    async fn apply_patch_success_emits_file_change_profile() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("README.md");
        std::fs::write(&path, "old\n").expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ApplyPatchTool
            .execute(
                serde_json::json!({
                    "patch": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n"
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Patch applied to 1 file(s)"));
        let ToolOutputProfile::FileChange(profile) = result.output_profile else {
            panic!("apply patch should emit file-change profile");
        };
        let file = profile
            .files
            .first()
            .expect("changed file should be present");
        assert_eq!(file.path, "README.md");
        assert_eq!(file.status, FileChangeStatus::Updated);
        assert_eq!(file.additions, 1);
        assert_eq!(file.deletions, 1);
        assert!(
            file.hunks
                .iter()
                .flat_map(|hunk| &hunk.lines)
                .any(|line| line.kind == FileChangeLineKind::Added && line.content.contains("new"))
        );
    }
}
