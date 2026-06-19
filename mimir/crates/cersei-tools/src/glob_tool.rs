//! `search_paths_by_glob` tool: find files by pattern.

use crate::tool_primitives::search as psearch;
use crate::{
    PermissionLevel, RetrievalAnchor, RetrievalKind, RetrievalProfile, Tool, ToolCategory,
    ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation,
    ToolResult, ToolUseScope,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write as _;

pub struct GlobTool;

#[async_trait]
impl Tool for GlobTool {
    fn name(&self) -> &'static str {
        crate::tool_names::GLOB
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FilePathSearch
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Matching files for")
                .success("Matched files for")
                .no_matches("No files matched")
                .error("File match failed"),
        )
    }

    fn description(&self) -> &'static str {
        "Find files matching a glob pattern. Searches from the workspace by default; copy returned paths exactly for later file tools."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::DefaultModeOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern (e.g. **/*.rs)" },
                "path": { "type": "string", "description": crate::path_guidance::DIRECTORY_PATH_DESCRIPTION },
                "limit": { "type": "integer", "description": "Max results to return (default 200)" }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Find files by glob pattern.",
            "Use search_paths_by_glob in default mode when you need candidate paths by filename, extension, or directory pattern. Copy returned paths exactly into read_file or edit tools.",
            &[r#"{"pattern":"**/*.rs","path":"crates/mimir-cli/src","limit":100}"#],
            "If there are no matches, broaden the pattern or search from the workspace root. If there are too many matches, add a narrower path or more specific glob.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            pattern: String,
            path: Option<String>,
            limit: Option<usize>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let max_results = input.limit.unwrap_or(200);

        let base_dir = input.path.as_ref().map_or_else(
            || ctx.working_dir.clone(),
            |path| crate::permissions::resolve_path(path, &ctx.working_dir),
        );
        if !base_dir.exists() {
            let requested = input.path.as_deref().unwrap_or(".");
            return ToolResult::error(crate::path_guidance::missing_path_error(
                "Search directory",
                "path",
                requested,
                &base_dir,
                &ctx.working_dir,
            ));
        }

        match psearch::glob(&input.pattern, &base_dir).await {
            Ok(mut paths) => {
                paths.sort();
                if paths.is_empty() {
                    ToolResult::success("No files matched.")
                    .with_model_guidance(format!(
                        "Matched files for pattern `{}` in `{}`. Adjust the glob or search from the workspace root, then copy any returned path exactly.",
                        input.pattern,
                        base_dir.display()
                    ))
                    .with_presentation(
                        ToolPresentation::no_matches(ToolDisplayKind::FilePathSearch)
                            .with_summary(input.pattern)
                            .with_primary_anchor(base_dir.display().to_string()),
                    )
                } else {
                    let total = paths.len();
                    let truncated = total > max_results;
                    let output: Vec<String> = paths
                        .iter()
                        .take(max_results)
                        .map(|p| p.display().to_string())
                        .collect();
                    let mut result = output.join("\n");
                    if truncated {
                        write!(
                            result,
                            "\n\n[Showing {max_results} of {total} matches. Use a more specific pattern to narrow results.]"
                        )
                        .expect("writing to String should not fail");
                    }
                    ToolResult::success(result)
                        .with_output_profile(glob_output_profile(
                            &input.pattern,
                            &base_dir,
                            &ctx.working_dir,
                            &paths,
                            output.len(),
                        ))
                        .with_presentation(
                            ToolPresentation::new(ToolDisplayKind::FilePathSearch)
                                .with_summary(input.pattern)
                                .with_primary_anchor(base_dir.display().to_string()),
                        )
                }
            }
            Err(e) => ToolResult::error(format!(
                "search_paths_by_glob failed: {e}\nPattern: {}\nSearch directory: {}\nHint: Check the glob syntax and use a workspace-relative search path when possible.",
                input.pattern,
                base_dir.display()
            )),
        }
    }
}

fn glob_output_profile(
    pattern: &str,
    base_dir: &std::path::Path,
    working_dir: &std::path::Path,
    paths: &[std::path::PathBuf],
    shown: usize,
) -> ToolOutputProfile {
    let anchors = paths
        .iter()
        .take(shown)
        .map(|path| {
            let path = display_path_hint(path, working_dir);
            RetrievalAnchor {
                label: Some(path.clone()),
                read_path: Some(path),
                start_line: None,
                end_line: None,
                open_handle: None,
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Search,
        subject: format!(
            "pattern=\"{pattern}\"; path=\"{}\"",
            display_path_hint(base_dir, working_dir)
        ),
        total: Some(paths.len() as u64),
        shown: Some(shown as u64),
        anchors,
    })
}

fn display_path_hint(path: &std::path::Path, working_dir: &std::path::Path) -> String {
    path.strip_prefix(working_dir)
        .unwrap_or(path)
        .display()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolResultState;

    #[tokio::test]
    async fn relative_search_path_resolves_from_working_dir() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        std::fs::write(src.join("lib.rs"), "fn main() {}\n").expect("fixture should be written");

        let result = GlobTool
            .execute(
                serde_json::json!({ "pattern": "*.rs", "path": "src" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("src/lib.rs"));
    }

    #[tokio::test]
    async fn missing_search_path_reports_cwd_and_requested_path() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let result = GlobTool
            .execute(
                serde_json::json!({ "pattern": "*.rs", "path": "crates/cerei" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Requested path: crates/cerei"));
        assert!(result.content.contains("Working directory:"));
        assert!(result.content.contains("copy the exact returned path"));
    }

    #[tokio::test]
    async fn no_matches_sets_presentation_state() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let result = GlobTool
            .execute(
                serde_json::json!({ "pattern": "*.rs" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert_eq!(result.content, "No files matched.");
        assert!(
            result.details()["model_guidance"]
                .as_str()
                .is_some_and(|guidance| guidance.contains("*.rs"))
        );
        assert_eq!(
            result
                .presentation
                .as_ref()
                .map(|presentation| presentation.result_state),
            Some(ToolResultState::NoMatches)
        );
        assert_eq!(
            result.details()["presentation"]["result_state"].as_str(),
            Some("no_matches")
        );
    }

    #[tokio::test]
    async fn matches_emit_retrieval_profile() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir(temp.path().join("docs")).expect("docs dir should be created");
        std::fs::write(temp.path().join("docs/a.md"), "# A\n").expect("fixture should be written");
        std::fs::write(temp.path().join("docs/b.md"), "# B\n").expect("fixture should be written");

        let result = GlobTool
            .execute(
                serde_json::json!({ "pattern": "**/*.md" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert_eq!(
            result.details()["output_profile"]["kind"].as_str(),
            Some("search")
        );
        assert_eq!(result.details()["output_profile"]["total"], 2);
        assert_eq!(result.details()["output_profile"]["shown"], 2);
        assert!(
            result.details()["output_profile"]["anchors"]
                .as_array()
                .is_some_and(|anchors| anchors.len() == 2)
        );
    }
}
