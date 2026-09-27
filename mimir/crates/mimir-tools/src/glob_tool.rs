//! `search_paths_by_glob` tool: find files by pattern.

use crate::tool_primitives::search as psearch;
use crate::{
    PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolContext, ToolDisplayKind,
    ToolOutputProfile, ToolPresentation, ToolPresentationOverride, ToolResult, ToolResultState,
    ToolUseScope,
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

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(
            ToolDisplayKind::FilePathSearch,
            "Find files",
            input,
            "path",
        )
        .with_running_title("Finding files")
        .with_summary(
            input
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern for paths or file names, for example **/*.rs, src/**/Test*, or *.md." },
                "path": { "type": "string", "description": crate::path_guidance::DIRECTORY_PATH_DESCRIPTION },
                "limit": { "type": "integer", "description": "Max results to return after skip (default 200)." },
                "skip": { "type": "integer", "description": "Number of sorted matches to skip for pagination (default 0)." },
                "case_sensitive": { "type": "boolean", "description": "Whether glob matching is case-sensitive (default false).", "default": false }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Find sorted file paths by glob pattern. Scope large searches and paginate broad result sets.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            pattern: String,
            path: Option<String>,
            limit: Option<usize>,
            skip: Option<usize>,
            case_sensitive: Option<bool>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let limit = input.limit.unwrap_or(200);
        let skip = input.skip.unwrap_or_default();
        let case_sensitive = input.case_sensitive.unwrap_or(false);

        let requested_path = input.path.as_deref().unwrap_or(".");
        let base_dir = input.path.as_ref().map_or_else(
            || ctx.working_dir.clone(),
            |path| crate::tool_primitives::fs::resolve_path(path, &ctx.working_dir),
        );
        match tokio::fs::metadata(&base_dir).await {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return ToolResult::error(format!(
                    "search_paths_by_glob requires a directory in path, not a file. Use its parent directory as path and its name as pattern.\nRequested path: {requested_path}\nResolved path: {}",
                    base_dir.display()
                ));
            }
            Err(error) => {
                return ToolResult::error(crate::path_guidance::path_io_error(
                    "Failed to inspect search directory",
                    &error,
                    "path",
                    requested_path,
                    &base_dir,
                    &ctx.working_dir,
                ));
            }
        }

        let opts = psearch::GlobOptions { case_sensitive };
        match psearch::glob_with_options(&input.pattern, &base_dir, opts).await {
            Ok(paths) => {
                if paths.is_empty() {
                    ToolResult::success("No files matched.")
                    .with_model_guidance(format!(
                        "Matched files for pattern `{}` in `{}`. Adjust the glob, case_sensitive, or search from the workspace root, then copy any returned path exactly.",
                        input.pattern,
                        base_dir.display()
                    ))
                    .with_presentation(
                        ToolPresentationOverride {
                            result_state: Some(ToolResultState::NoMatches),
                            summary: Some(input.pattern),
                            ..ToolPresentationOverride::default()
                        },
                    )
                } else {
                    let total = paths.len();
                    let shown_paths = paths
                        .iter()
                        .skip(skip)
                        .take(limit)
                        .cloned()
                        .collect::<Vec<_>>();
                    let output = glob_output(
                        &input.pattern,
                        requested_path,
                        case_sensitive,
                        skip,
                        total,
                        &shown_paths,
                        &ctx.working_dir,
                    );
                    ToolResult::success(output)
                        .with_output_profile(glob_output_profile(
                            &input.pattern,
                            &base_dir,
                            &ctx.working_dir,
                            total,
                            &shown_paths,
                        ))
                        .with_presentation(
                            ToolPresentationOverride::default().with_summary(input.pattern),
                        )
                }
            }
            Err(e) => ToolResult::error(format!(
                "search_paths_by_glob failed: {e}\nPattern: {}\nSearch directory: {}\nHint: Check glob syntax, case_sensitive, and use a workspace-relative search path when possible.",
                input.pattern,
                base_dir.display()
            )),
        }
    }
}

fn glob_output(
    pattern: &str,
    requested_path: &str,
    case_sensitive: bool,
    skip: usize,
    total: usize,
    shown_paths: &[std::path::PathBuf],
    working_dir: &std::path::Path,
) -> String {
    let shown = shown_paths.len();
    let remaining = total.saturating_sub(skip.saturating_add(shown));
    let mut output = String::new();
    writeln!(output, "Search Results").expect("writing to String should not fail");
    writeln!(output, "Pattern: {pattern}").expect("writing to String should not fail");
    writeln!(output, "Path: {requested_path}").expect("writing to String should not fail");
    writeln!(output, "Case-sensitive: {case_sensitive}")
        .expect("writing to String should not fail");
    if skip > 0 {
        writeln!(output, "Results {shown}/{total} (skipped: {skip})")
            .expect("writing to String should not fail");
    } else {
        writeln!(output, "Results {shown}/{total}").expect("writing to String should not fail");
    }
    output.push('\n');

    if shown_paths.is_empty() {
        writeln!(
            output,
            "No files shown. Reduce skip or increase limit to view matches."
        )
        .expect("writing to String should not fail");
    } else {
        for path in shown_paths {
            writeln!(output, "{}", display_path_hint(path, working_dir))
                .expect("writing to String should not fail");
        }
    }

    if remaining > 0 {
        writeln!(
            output,
            "\nHidden by limit: {remaining}. Use a narrower pattern or increase skip."
        )
        .expect("writing to String should not fail");
    }

    output.trim_end().to_string()
}

fn glob_output_profile(
    pattern: &str,
    base_dir: &std::path::Path,
    working_dir: &std::path::Path,
    total: usize,
    shown_paths: &[std::path::PathBuf],
) -> ToolOutputProfile {
    let anchors = shown_paths
        .iter()
        .map(|path| {
            let path = display_path_hint(path, working_dir);
            RetrievalAnchor {
                label: Some(path.clone()),
                read_path: Some(path),
                start_line: None,
                end_line: None,
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: format!(
            "pattern=\"{pattern}\"; path=\"{}\"",
            display_path_hint(base_dir, working_dir)
        ),
        total: Some(total as u64),
        shown: Some(shown_paths.len() as u64),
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
    async fn path_regression_requires_directory_and_guides_wildcards() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("lib.rs"), "contents").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = GlobTool
            .execute(serde_json::json!({"pattern":"*", "path":"lib.rs"}), &ctx)
            .await;
        assert!(result.is_error, "{}", result.content);
        assert!(result.content.contains("requires a directory"));
        let result = GlobTool
            .execute(serde_json::json!({"pattern":"*", "path":"*.rs"}), &ctx)
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("literal"));
        assert!(result.content.contains("pattern"));
    }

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
        let input = serde_json::json!({ "pattern": "*.rs", "path": "." });
        let start = GlobTool.presentation(&input);
        let result = GlobTool
            .execute(
                input,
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
                .and_then(|presentation| presentation.result_state),
            Some(ToolResultState::NoMatches)
        );
        let resolved = result.presentation.as_ref().unwrap().resolve(start.clone());
        assert_eq!(resolved.result_state, ToolResultState::NoMatches);
        assert_eq!(resolved.display_kind, ToolDisplayKind::FilePathSearch);
        assert_eq!(resolved.title, start.title);
        assert_eq!(resolved.summary.as_deref(), Some("*.rs"));
        assert_eq!(resolved.locations, start.locations);
        assert_eq!(resolved.locations.len(), 1);
        assert_eq!(resolved.locations[0].path, ".");
        assert_eq!(resolved.locations[0].line, None);
        assert!(
            result.details()["model_guidance"]
                .as_str()
                .unwrap()
                .contains(&temp.path().display().to_string())
        );
        assert!(result.details().get("presentation").is_none());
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
        assert_eq!(result.details()["output_profile"]["total"], 2);
        assert_eq!(result.details()["output_profile"]["shown"], 2);
        assert!(
            result.details()["output_profile"]["anchors"]
                .as_array()
                .is_some_and(|anchors| anchors.len() == 2)
        );
    }

    #[tokio::test]
    async fn limit_skip_and_case_sensitivity_shape_results() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("Alpha.RS"), "").expect("fixture should be written");
        std::fs::write(temp.path().join("beta.rs"), "").expect("fixture should be written");
        std::fs::write(temp.path().join("gamma.rs"), "").expect("fixture should be written");

        let result = GlobTool
            .execute(
                serde_json::json!({
                    "pattern": "*.rs",
                    "limit": 1,
                    "skip": 1
                }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Results 1/3 (skipped: 1)"));
        assert!(result.content.contains("beta.rs"));
        assert!(!result.content.contains("Alpha.RS\n"));
        assert!(result.content.contains("Hidden by limit: 1"));
        assert_eq!(result.details()["output_profile"]["total"], 3);
        assert_eq!(result.details()["output_profile"]["shown"], 1);
    }
}
