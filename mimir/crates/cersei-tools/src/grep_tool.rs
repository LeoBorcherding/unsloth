//! `search_contents_by_grep` tool: search file contents with regex.

use crate::tool_primitives::search as psearch;
use crate::{
    PermissionLevel, RetrievalAnchor, RetrievalKind, RetrievalProfile, Tool, ToolCategory,
    ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation,
    ToolResult, ToolUseScope,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

pub struct GrepTool;

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &str {
        crate::tool_names::GREP
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::FileContentSearch
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Searching")
                .success("Searched")
                .no_matches("No matches for")
                .error("Search failed"),
        )
    }

    fn description(&self) -> &'static str {
        "Search file contents using regex patterns. Searches from the workspace by default; copy returned paths exactly for later file tools."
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
                "pattern": { "type": "string", "description": "Regex pattern to search for" },
                "path": { "type": "string", "description": crate::path_guidance::SEARCH_PATH_DESCRIPTION },
                "glob": { "type": "string", "description": "Glob pattern to filter files" }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Search file contents with a regex.",
            "Use search_contents_by_grep in default mode for exact strings, error messages, config keys, and other literal or regex text searches. Prefer search_code when you need semantic code discovery.",
            &[r#"{"pattern":"render_agent_contract","path":"crates","glob":"*.rs"}"#],
            "If there are no matches, check escaping/case or broaden the path. If results are noisy, add a path or glob filter and then read exact returned files.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            pattern: String,
            path: Option<String>,
            glob: Option<String>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let requested_path = input.path.as_deref().unwrap_or(".");
        let search_path = input.path.as_ref().map_or_else(
            || ctx.working_dir.clone(),
            |path| crate::permissions::resolve_path(path, &ctx.working_dir),
        );
        if !search_path.exists() {
            return ToolResult::error(crate::path_guidance::missing_path_error(
                "Search path",
                "path",
                requested_path,
                &search_path,
                &ctx.working_dir,
            ));
        }

        let opts = psearch::GrepOptions {
            glob_filter: input.glob,
            max_results: Some(250),
            case_insensitive: false,
        };

        match psearch::grep(&input.pattern, &search_path, opts).await {
            Ok(matches) => {
                if matches.is_empty() {
                    ToolResult::success("No matches found.")
                    .with_model_guidance(format!(
                        "Searched for pattern `{}` in `{}`. Try a broader regex or use search_paths_by_glob to locate candidate files, then copy returned paths exactly.",
                        input.pattern,
                        search_path.display()
                    ))
                    .with_presentation(
                        ToolPresentation::no_matches(ToolDisplayKind::FileContentSearch)
                            .with_summary(input.pattern)
                            .with_primary_anchor(search_path.display().to_string()),
                    )
                } else {
                    let output: Vec<String> = matches
                        .iter()
                        .map(|m| {
                            format!("{}:{}:{}", m.file.display(), m.line_number, m.line_content)
                        })
                        .collect();
                    ToolResult::success(output.join("\n"))
                        .with_output_profile(grep_output_profile(
                            &input.pattern,
                            requested_path,
                            &ctx.working_dir,
                            &matches,
                        ))
                        .with_model_guidance(format!(
                            "Search completed for pattern `{}` in `{}` with {} matches.",
                            input.pattern,
                            search_path.display(),
                            matches.len()
                        ))
                        .with_presentation(
                            ToolPresentation::new(ToolDisplayKind::FileContentSearch)
                                .with_summary(input.pattern)
                                .with_primary_anchor(search_path.display().to_string()),
                        )
                }
            }
            Err(e) => ToolResult::error(format!(
                "Search failed: {e}\nPattern: {}\nSearch path: {}\nHint: Check the regex syntax and use a workspace-relative search path when possible.",
                input.pattern,
                search_path.display()
            )),
        }
    }
}

fn grep_output_profile(
    pattern: &str,
    requested_path: &str,
    working_dir: &std::path::Path,
    matches: &[psearch::SearchMatch],
) -> ToolOutputProfile {
    let anchors = matches
        .iter()
        .map(|search_match| {
            let line = u64::try_from(search_match.line_number).ok();
            RetrievalAnchor {
                label: Some(format!(
                    "{}:{}",
                    display_path_hint(&search_match.file, working_dir),
                    search_match.line_number
                )),
                read_path: Some(display_path_hint(&search_match.file, working_dir)),
                start_line: line,
                end_line: line,
                open_handle: None,
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        kind: RetrievalKind::Search,
        subject: format!("pattern=\"{pattern}\"; path=\"{requested_path}\""),
        total: Some(matches.len() as u64),
        shown: Some(matches.len() as u64),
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
        std::fs::write(src.join("lib.rs"), "fn needle() {}\n").expect("fixture should be written");

        let result = GrepTool
            .execute(
                serde_json::json!({ "pattern": "needle", "path": "src" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("lib.rs"));
        assert!(result.content.contains("needle"));
    }

    #[tokio::test]
    async fn no_matches_reports_search_path() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("lib.rs"), "fn main() {}\n")
            .expect("fixture should be written");

        let result = GrepTool
            .execute(
                serde_json::json!({ "pattern": "missing_symbol" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert_eq!(result.content, "No matches found.");
        assert!(
            result.details()["model_guidance"]
                .as_str()
                .is_some_and(|guidance| guidance.contains("missing_symbol"))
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
    async fn single_file_search_reports_matches() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("lib.rs"),
            "pub struct Usage;\nfn main() {}\n",
        )
        .expect("fixture should be written");

        let result = GrepTool
            .execute(
                serde_json::json!({ "pattern": "^pub", "path": "lib.rs" }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert!(!result.content.contains("Grep: pattern=\"^pub\""));
        assert!(result.content.contains("lib.rs:1:pub struct Usage;"));
        assert!(!result.content.contains("No matches found"));
        assert!(
            result.details()["output_profile"]["anchors"][0]["read_path"]
                .as_str()
                .is_some_and(|path| path.ends_with("lib.rs"))
        );
        assert_eq!(
            result.details()["output_profile"]["anchors"][0]["start_line"],
            1
        );
    }
}
