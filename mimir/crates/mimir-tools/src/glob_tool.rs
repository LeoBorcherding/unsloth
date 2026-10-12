//! `search_paths_by_glob` tool: find files by pattern.

use crate::tool_primitives::search as psearch;
use crate::{
    PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolContext, ToolDisplayKind,
    ToolOutputProfile, ToolPresentation, ToolPresentationOverride, ToolResult, ToolResultState,
    path_guidance::workspace_display,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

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

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": { "type": "string", "description": "Glob matched against file paths relative to path or the workspace, or file names, for example **/*.rs, src/**/Test*, **/{README,AGENTS}.md, or *.md. Use {a,b} for alternatives, not regex a|b; | is literal." },
                "path": { "type": "string", "description": crate::path_guidance::DIRECTORY_PATH_DESCRIPTION },
                "include_ignored": { "type": "boolean", "description": "Include files excluded by .gitignore, .ignore, and git excludes; .git is still skipped (default false).", "default": false },
                "limit": { "type": "integer", "minimum": 1, "description": "Max paths to show (default 200)." },
                "case_sensitive": { "type": "boolean", "description": "Whether glob matching is case-sensitive (default false).", "default": false }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Find sorted file paths by glob. Respects ignore files unless include_ignored is true, includes hidden files, and always skips .git.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            pattern: String,
            path: Option<String>,
            #[serde(default)]
            include_ignored: bool,
            limit: Option<usize>,
            case_sensitive: Option<bool>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let limit = input.limit.unwrap_or(200).max(1);
        let case_sensitive = input.case_sensitive.unwrap_or(false);
        let requested_path = input.path.as_deref().unwrap_or(".");
        let base_dir = crate::tool_primitives::fs::resolve_path(requested_path, &ctx.working_dir);
        match tokio::fs::metadata(&base_dir).await {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return ToolResult::error(format!(
                    "search_paths_by_glob requires a directory in path, not a file. Use its parent directory as path and its name as pattern.\nRequested path: {requested_path}\nResolved path: {}",
                    base_dir.display()
                ));
            }
            Err(error) => {
                return ToolResult::error(
                    crate::path_guidance::path_io_error(
                        "Failed to inspect search directory",
                        &error,
                        "path",
                        requested_path,
                        &base_dir,
                        ctx,
                    )
                    .await,
                );
            }
        }

        let found = match psearch::glob(
            &input.pattern,
            case_sensitive,
            input.include_ignored,
            &base_dir,
            &ctx.working_dir,
            &ctx.cancel_token,
        )
        .await
        {
            Ok(found) => found,
            Err(error) => {
                return ToolResult::error(format!(
                    "search_paths_by_glob failed: {error}\nPattern: {}\nSearch directory: {requested_path}\nHint: Check the glob syntax; wildcards belong in pattern and path must be a directory.",
                    input.pattern
                ));
            }
        };
        if found.paths.is_empty() {
            let mut output = format!(
                "No files matched `{}` in {requested_path}. The pattern is matched against file paths relative to path or the workspace, and against file names.{}",
                input.pattern,
                no_match_hint(&input.pattern, requested_path)
            );
            if found.unreadable > 0 {
                let _ = write!(output, " {} paths could not be read.", found.unreadable);
            }
            return ToolResult::success(output).with_presentation(ToolPresentationOverride {
                result_state: Some(ToolResultState::NoMatches),
                summary: Some(input.pattern),
                ..ToolPresentationOverride::default()
            });
        }
        let total = found.paths.len();
        let shown = &found.paths[..total.min(limit)];
        let mut output = format!(
            "Search Results\nPattern: {}\nPath: {requested_path}\nCase-sensitive: {case_sensitive}\nResults {}/{}{total}\n\n",
            input.pattern,
            shown.len(),
            if found.capped { "at least " } else { "" },
        );
        for path in shown {
            let _ = writeln!(output, "{}", workspace_display(path, &ctx.working_dir));
        }
        if let Some(hidden) = hidden_summary(&found.paths[shown.len()..], &ctx.working_dir) {
            let _ = write!(output, "\n{hidden}");
        }
        ToolResult::success(output.trim_end().to_string())
            .with_output_profile(glob_output_profile(
                &input.pattern,
                &base_dir,
                &ctx.working_dir,
                total,
                shown,
            ))
            .with_presentation(ToolPresentationOverride::default().with_summary(input.pattern))
    }
}

/// Suggests the next pattern for a search that matched nothing.
fn no_match_hint(pattern: &str, requested_path: &str) -> String {
    let pattern = pattern.trim_end_matches('/');
    let last = pattern.rsplit('/').next().unwrap_or(pattern);
    let mut hints = Vec::new();
    if pattern.contains('|') {
        hints.push(
            "`|` is literal in globs, not regex alternation; use `{a,b}` for alternatives."
                .to_string(),
        );
    }
    if !last.contains(['*', '?', '[', '{', '.']) {
        hints.push(format!(
            "Patterns match files, not directories; `{pattern}/**` lists the files under a directory."
        ));
    }
    if !pattern.starts_with("**/") && !pattern.starts_with('/') {
        hints.push(format!("`**/{pattern}` matches at any depth."));
    }
    if requested_path != "." {
        hints.push("Searching from the workspace root may find it.".to_string());
    }
    if hints.is_empty() {
        String::new()
    } else {
        format!(" {}", hints.join(" "))
    }
}

/// Summarizes paths past the limit by directory so the next pattern can narrow.
fn hidden_summary(hidden: &[PathBuf], working_dir: &Path) -> Option<String> {
    const MAX_DIRECTORIES: usize = 8;
    if hidden.is_empty() {
        return None;
    }
    let mut per_directory = BTreeMap::<String, usize>::new();
    for path in hidden {
        let directory = path
            .parent()
            .map_or_else(String::new, |parent| workspace_display(parent, working_dir));
        *per_directory.entry(directory).or_default() += 1;
    }
    let mut directories = per_directory.into_iter().collect::<Vec<_>>();
    directories.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let listed = directories
        .iter()
        .take(MAX_DIRECTORIES)
        .map(|(directory, count)| {
            format!(
                "{} ({count})",
                if directory.is_empty() { "." } else { directory }
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Hidden: {} more paths in {}. Narrow pattern or path, or raise limit.",
        hidden.len(),
        listed
    ))
}

fn glob_output_profile(
    pattern: &str,
    base_dir: &Path,
    working_dir: &Path,
    total: usize,
    shown_paths: &[PathBuf],
) -> ToolOutputProfile {
    let anchors = shown_paths
        .iter()
        .map(|path| {
            let path = workspace_display(path, working_dir);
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
            workspace_display(base_dir, working_dir)
        ),
        total: Some(total as u64),
        shown: Some(shown_paths.len() as u64),
        anchors,
    })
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
    async fn include_ignored_is_explicit_and_preserves_git_exclusion() {
        let schema = GlobTool.input_schema();
        assert_eq!(schema["properties"]["include_ignored"]["type"], "boolean");
        assert_eq!(schema["properties"]["include_ignored"]["default"], false);
        let temp = tempfile::tempdir().unwrap();
        for (name, text) in [
            (".gitignore", "target/\n"),
            (".ignore", "cache/\n"),
            (".hidden.rs", ""),
            ("src/lib.rs", ""),
            ("target/out.rs", ""),
            ("cache/out.rs", ""),
            (".git/config.rs", ""),
        ] {
            let path = temp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        for input in [
            serde_json::json!({"pattern": "*.rs"}),
            serde_json::json!({"pattern": "*.rs", "include_ignored": false}),
        ] {
            let result = GlobTool.execute(input, &ctx).await;
            assert!(!result.is_error, "{}", result.content);
            assert!(result.content.contains("Results 2/2"), "{}", result.content);
            assert!(result.content.contains(".hidden.rs"));
            assert!(!result.content.contains("target/out.rs"));
            assert!(!result.content.contains("cache/out.rs"));
        }
        let result = GlobTool
            .execute(
                serde_json::json!({"pattern": "*.rs", "include_ignored": true}),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("Results 4/4"), "{}", result.content);
        assert!(result.content.contains("target/out.rs"));
        assert!(result.content.contains("cache/out.rs"));
        assert!(!result.content.contains(".git/config.rs"));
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
    async fn no_matches_sets_presentation_state_and_suggests_widening() {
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
        assert!(result.content.starts_with("No files matched `*.rs` in ."));
        let resolved = result.presentation.as_ref().unwrap().resolve(start.clone());
        assert_eq!(resolved.result_state, ToolResultState::NoMatches);
        assert_eq!(resolved.display_kind, ToolDisplayKind::FilePathSearch);
        assert_eq!(resolved.summary.as_deref(), Some("*.rs"));
        assert_eq!(resolved.locations, start.locations);
        assert!(result.content.contains("`**/*.rs` matches at any depth"));
    }

    #[tokio::test]
    async fn pipe_is_literal_and_no_match_guidance_does_not_rewrite_it() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("a.rs"), "").unwrap();
        std::fs::write(temp.path().join("b.rs"), "").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = GlobTool
            .execute(serde_json::json!({"pattern": "a.rs|b.rs"}), &ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("No files matched `a.rs|b.rs`"));
        assert!(result.content.contains("`|` is literal in globs"));
        assert!(result.content.contains("`{a,b}` for alternatives"));
        let result = GlobTool
            .execute(serde_json::json!({"pattern": "{a,b}.rs"}), &ctx)
            .await;
        assert!(result.content.contains("Results 2/2"), "{}", result.content);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_name_containing_pipe_remains_searchable() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("a|b.rs"), "").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = GlobTool
            .execute(serde_json::json!({"pattern": "a|b.rs"}), &ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("Results 1/1"));
        assert!(result.content.contains("a|b.rs"));
        assert!(!result.content.contains("alternatives"));
    }

    #[tokio::test]
    async fn invalid_glob_remains_an_error() {
        let temp = tempfile::tempdir().unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = GlobTool
            .execute(
                serde_json::json!({"pattern": "[", "include_ignored": true}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("invalid pattern"),
            "{}",
            result.content
        );
    }

    #[tokio::test]
    async fn a_directory_pattern_is_answered_with_a_file_pattern() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir_all(temp.path().join("src/view")).unwrap();
        std::fs::write(temp.path().join("src/view/mod.rs"), "").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = GlobTool
            .execute(serde_json::json!({ "pattern": "**/view" }), &ctx)
            .await;
        assert!(
            result.content.contains("`**/view/**` lists the files"),
            "{}",
            result.content
        );
        assert!(!result.content.contains("`**/**/view`"));
        let result = GlobTool
            .execute(serde_json::json!({ "pattern": "**/view/**" }), &ctx)
            .await;
        assert!(
            result.content.contains("src/view/mod.rs"),
            "{}",
            result.content
        );
    }

    #[tokio::test]
    async fn braces_and_limits_shape_results() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        for name in [
            "AGENTS.md",
            "GUIDES.md",
            "docs/a.md",
            "docs/b.md",
            "docs/c.md",
        ] {
            let path = temp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = GlobTool
            .execute(
                serde_json::json!({ "pattern": "**/{AGENTS,GUIDES}.md" }),
                &ctx,
            )
            .await;
        assert!(result.content.contains("Results 2/2"), "{}", result.content);

        let result = GlobTool
            .execute(
                serde_json::json!({ "pattern": "**/*.md", "limit": 2 }),
                &ctx,
            )
            .await;
        assert!(result.content.contains("Results 2/5"), "{}", result.content);
        assert!(
            result.content.contains("Hidden: 3 more paths in docs (3)."),
            "{}",
            result.content
        );
        assert_eq!(result.details()["output_profile"]["total"], 5);
        assert_eq!(result.details()["output_profile"]["shown"], 2);

        // Observed: an absolute pattern, as models copy paths from results.
        let pattern = format!("{}/docs/*.md", temp.path().display());
        let result = GlobTool
            .execute(serde_json::json!({ "pattern": pattern }), &ctx)
            .await;
        assert!(result.content.contains("Results 3/3"), "{}", result.content);
    }
}
