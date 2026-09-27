//! `search_contents_by_grep` tool: search file contents with regex.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::tool_primitives::search as psearch;
use crate::{
    FileContextSource, PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolContext,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation, ToolPresentationOverride, ToolResult,
    ToolResultState, ToolUseScope, anchored_document, line_anchors,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

const MAX_GREP_CONTEXT_LINES: usize = 5;

pub struct GrepTool;

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &str {
        crate::tool_names::GREP
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(
            ToolDisplayKind::FileContentSearch,
            "Search file contents",
            input,
            "path",
        )
        .with_running_title("Searching file contents")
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
                "pattern": { "type": "string", "description": "Regex pattern to search for. Plain text is valid regex when escaped as needed." },
                "path": { "type": "string", "description": crate::path_guidance::SEARCH_PATH_DESCRIPTION },
                "glob": { "type": "string", "description": "Glob pattern to filter files, for example *.rs or **/*.toml." },
                "limit": { "type": "integer", "description": "Max matches to return after skip (default 250)." },
                "skip": { "type": "integer", "description": "Number of sorted command matches to skip for pagination (default 0)." },
                "case_sensitive": { "type": "boolean", "description": "Whether matching is case-sensitive (default false).", "default": false },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_GREP_CONTEXT_LINES,
                    "description": "Number of surrounding lines to show around each match; values above the maximum are clamped"
                },
                "include_anchors": {
                    "type": "boolean",
                    "description": "When true, show matched/context lines as Anchor§line output when available for edit_file",
                    "default": false
                }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Search file contents with a regex and return sorted matches. Scope large searches, paginate broad results, and request anchors when results will feed edit_file.",
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "grep execution keeps validation, search, and rendering close to preserve tool contract flow"
    )]
    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            pattern: String,
            path: Option<String>,
            glob: Option<String>,

            limit: Option<usize>,
            skip: Option<usize>,
            case_sensitive: Option<bool>,
            context_lines: Option<usize>,
            #[serde(default)]
            include_anchors: bool,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let requested_path = input.path.as_deref().unwrap_or(".");
        let search_path = input.path.as_ref().map_or_else(
            || ctx.working_dir.clone(),
            |path| crate::tool_primitives::fs::resolve_path(path, &ctx.working_dir),
        );
        match tokio::fs::metadata(&search_path).await {
            Ok(metadata) if metadata.is_file() || metadata.is_dir() => {}
            Ok(_) => {
                return ToolResult::error(format!(
                    "search_contents_by_grep requires a regular file or directory.\nRequested path: {requested_path}\nResolved path: {}",
                    search_path.display()
                ));
            }
            Err(error) => {
                return ToolResult::error(crate::path_guidance::path_io_error(
                    "Failed to inspect search path",
                    &error,
                    "path",
                    requested_path,
                    &search_path,
                    &ctx.working_dir,
                ));
            }
        }

        let limit = input.limit.unwrap_or(250);
        let skip = input.skip.unwrap_or_default();
        let case_sensitive = input.case_sensitive.unwrap_or(false);
        let opts = psearch::GrepOptions {
            glob_filter: input.glob.clone(),
            max_results: None,
            case_insensitive: !case_sensitive,
            skip: 0,
        };

        match psearch::grep(&input.pattern, &search_path, opts).await {
            Ok(matches) => {
                if matches.is_empty() {
                    ToolResult::success("No matches found.")
                    .with_model_guidance(format!(
                        "Searched for pattern `{}` in `{}`. Try a broader regex, adjust case_sensitive, or use search_paths_by_glob to locate candidate files, then copy returned paths exactly.",
                        input.pattern,
                        search_path.display()
                    ))
                    .with_presentation(
                        ToolPresentationOverride {
                            result_state: Some(ToolResultState::NoMatches),
                            summary: Some(input.pattern),
                            ..ToolPresentationOverride::default()
                        },
                    )
                } else {
                    let total = matches.len();
                    let shown_matches = matches
                        .iter()
                        .skip(skip)
                        .take(limit)
                        .cloned()
                        .collect::<Vec<_>>();
                    let context_lines = input
                        .context_lines
                        .unwrap_or_default()
                        .min(MAX_GREP_CONTEXT_LINES);
                    let rendered =
                        grep_output(&shown_matches, ctx, context_lines, input.include_anchors)
                            .await;
                    let shown = rendered.matches.len();
                    let continuation =
                        (shown > 0 && skip.saturating_add(shown) < total).then(|| {
                            let mut arguments = serde_json::json!({
                                "pattern": input.pattern,
                                "path": requested_path,
                                "limit": limit,
                                "skip": skip.saturating_add(shown),
                                "case_sensitive": case_sensitive,
                                "context_lines": context_lines,
                                "include_anchors": input.include_anchors,
                            });
                            if let Some(glob) = &input.glob {
                                arguments["glob"] = serde_json::json!(glob);
                            }
                            arguments
                        });
                    let mut output = grep_result_output(
                        &input.pattern,
                        requested_path,
                        input.glob.as_deref(),
                        case_sensitive,
                        skip,
                        total,
                        shown_matches.len(),
                        shown,
                        &rendered.body,
                    );
                    let mut guidance = format!(
                        "Search completed for pattern `{}` in `{}` with {} total matches and {} shown.",
                        input.pattern,
                        search_path.display(),
                        total,
                        shown
                    );
                    if let Some(arguments) = continuation {
                        output.push_str(&format!(
                            "\nNext search: search_contents_by_grep({arguments})"
                        ));
                        guidance.push_str(&format!(
                            " Continue with search_contents_by_grep({arguments})."
                        ));
                    }
                    ToolResult::success(output)
                        .with_output_profile(grep_output_profile(
                            &input.pattern,
                            requested_path,
                            &ctx.working_dir,
                            total,
                            &rendered.matches,
                        ))
                        .with_model_guidance(guidance)
                        .with_presentation(
                            ToolPresentationOverride::default().with_summary(input.pattern),
                        )
                }
            }
            Err(e) => ToolResult::error(format!(
                "Search failed: {e}\nPattern: {}\nSearch path: {}\nHint: Check the regex syntax, case_sensitive, and use a workspace-relative search path when possible.",
                input.pattern,
                search_path.display()
            )),
        }
    }
}

struct GrepFileContext {
    raw: String,
    lines: Vec<String>,
    anchors: Option<Arc<[String]>>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "search result rendering mirrors the model-facing fields without an intermediate allocation-only struct"
)]
fn grep_result_output(
    pattern: &str,
    requested_path: &str,
    glob: Option<&str>,
    case_sensitive: bool,
    skip: usize,
    total: usize,
    selected: usize,
    shown: usize,
    body: &str,
) -> String {
    let remaining = total.saturating_sub(skip.saturating_add(shown));
    let output_budget_truncated = shown < selected;
    let mut output = String::new();
    output.push_str("Search Results\n");
    output.push_str(&format!("Pattern: {pattern}\n"));
    output.push_str(&format!("Path: {requested_path}\n"));
    if let Some(glob) = glob {
        output.push_str(&format!("Glob: {glob}\n"));
    }
    output.push_str(&format!("Case-sensitive: {case_sensitive}\n"));
    if skip > 0 {
        output.push_str(&format!("Results {shown}/{total} (skipped: {skip})\n"));
    } else {
        output.push_str(&format!("Results {shown}/{total}\n"));
    }
    output.push('\n');

    if body.trim().is_empty() {
        output.push_str("No matches shown. Reduce skip or increase limit to view matches.\n");
    } else {
        output.push_str(body.trim_end());
        output.push('\n');
    }

    if remaining > 0 {
        let reason = if output_budget_truncated {
            "output budget"
        } else {
            "limit"
        };
        output.push_str(&format!(
            "\nHidden by {reason}: {remaining}. Refine pattern/path/glob or use the continuation arguments in model guidance.\n"
        ));
    }

    output.trim_end().to_string()
}

struct GrepOutput {
    body: String,
    matches: Vec<psearch::SearchMatch>,
}

struct ContextRender {
    body: String,
    shown_end: usize,
}

async fn grep_output(
    matches: &[psearch::SearchMatch],
    ctx: &ToolContext,
    context_lines: usize,
    include_anchors: bool,
) -> GrepOutput {
    let mut remaining_chars = anchored_document::MAX_PREVIEW_CHARS;
    if context_lines == 0 && !include_anchors {
        return raw_grep_output(matches, remaining_chars);
    }

    let mut files = HashMap::<PathBuf, Option<GrepFileContext>>::new();
    let mut sections = Vec::new();
    let mut rendered_matches = Vec::new();
    let mut index = 0;
    while let Some(search_match) = matches.get(index) {
        if remaining_chars == 0 {
            break;
        }
        let resolved = ctx.working_dir.join(&search_match.file);
        let file_context = match files.entry(resolved.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let loaded = load_grep_file_context(&resolved, ctx, include_anchors).await;
                entry.insert(loaded)
            }
        };
        let Some(file_context) = file_context.as_ref() else {
            let Some(line) = bounded_raw_grep_line(search_match, remaining_chars) else {
                break;
            };
            remaining_chars = remaining_chars.saturating_sub(line.len() + 1);
            sections.push(line);
            rendered_matches.push(search_match.clone());
            index += 1;
            continue;
        };

        let start_line = search_match
            .line_number
            .saturating_sub(context_lines)
            .max(1);
        let mut end_line = search_match
            .line_number
            .saturating_add(context_lines)
            .min(file_context.lines.len());
        let mut candidate_end = index + 1;
        while let Some(next) = matches.get(candidate_end) {
            if next.file != search_match.file
                || next.line_number.saturating_sub(context_lines).max(1)
                    > end_line.saturating_add(1)
            {
                break;
            }
            end_line = end_line.max(
                next.line_number
                    .saturating_add(context_lines)
                    .min(file_context.lines.len()),
            );
            candidate_end += 1;
        }

        let mut section = render_context_range(
            file_context,
            &resolved,
            &ctx.working_dir,
            ctx,
            start_line,
            end_line,
            remaining_chars,
        );
        let mut rendered_count = matches[index..candidate_end]
            .iter()
            .take_while(|candidate| candidate.line_number <= section.shown_end)
            .count();

        if rendered_count == 0 {
            // Context before a match can consume the page. Render the match
            // itself so pagination always makes progress.
            section = render_context_range(
                file_context,
                &resolved,
                &ctx.working_dir,
                ctx,
                search_match.line_number,
                search_match.line_number,
                remaining_chars,
            );
            rendered_count = usize::from(section.shown_end >= search_match.line_number);
        }
        if rendered_count == 0 {
            break;
        }

        remaining_chars = remaining_chars.saturating_sub(section.body.len() + 1);
        sections.push(section.body);
        rendered_matches.extend(matches[index..index + rendered_count].iter().cloned());
        index += rendered_count;
    }

    GrepOutput {
        body: sections.join("\n"),
        matches: rendered_matches,
    }
}

fn raw_grep_output(matches: &[psearch::SearchMatch], max_chars: usize) -> GrepOutput {
    let mut used_chars: usize = 0;
    let mut lines = Vec::new();
    let mut rendered_matches = Vec::new();
    for search_match in matches {
        let separator = usize::from(!lines.is_empty());
        let Some(line) = bounded_raw_grep_line(search_match, max_chars.saturating_sub(used_chars))
        else {
            break;
        };
        if used_chars.saturating_add(separator + line.len()) > max_chars {
            break;
        }
        used_chars = used_chars.saturating_add(separator + line.len());
        lines.push(line);
        rendered_matches.push(search_match.clone());
    }
    GrepOutput {
        body: lines.join("\n"),
        matches: rendered_matches,
    }
}

fn bounded_raw_grep_line(search_match: &psearch::SearchMatch, max_chars: usize) -> Option<String> {
    let line = raw_grep_line(search_match);
    if line.len() <= max_chars {
        return Some(line);
    }
    let marker = format!(
        "{}:{}: [line too long for bounded preview; inspection only]",
        search_match.file.display(),
        search_match.line_number
    );
    (marker.len() <= max_chars).then_some(marker)
}

fn raw_grep_line(search_match: &psearch::SearchMatch) -> String {
    format!(
        "{}:{}:{}",
        search_match.file.display(),
        search_match.line_number,
        search_match.line_content
    )
}

async fn load_grep_file_context(
    path: &Path,
    ctx: &ToolContext,
    include_anchors: bool,
) -> Option<GrepFileContext> {
    let raw = tokio::fs::read_to_string(path).await.ok()?;
    let split = line_anchors::split_file_text(&raw);
    let anchors = include_anchors
        .then(|| anchored_document::reconcile(ctx, path, &split.lines).ok())
        .flatten();
    Some(GrepFileContext {
        raw,
        lines: split.lines,
        anchors,
    })
}

fn render_context_range(
    file_context: &GrepFileContext,
    resolved: &Path,
    working_dir: &Path,
    ctx: &ToolContext,
    start_line: usize,
    end_line: usize,
    max_chars: usize,
) -> ContextRender {
    let total_lines = file_context.lines.len();
    let start_index = start_line.saturating_sub(1);
    let preview = anchored_document::bounded_source_preview(
        &file_context.lines,
        file_context.anchors.as_deref(),
        start_index,
        end_line,
        anchored_document::MAX_PREVIEW_LINES,
        max_chars.saturating_sub(128),
        true,
    );
    if preview.lines_returned > 0 {
        ctx.tool_runtime.record_file_context(
            resolved,
            &file_context.raw,
            FileContextSource::ReadTool,
        );
    }
    let shown_end = start_index.saturating_add(preview.lines_returned);
    ContextRender {
        body: format!(
            "--- {} ---\n[Lines: {start_line}-{shown_end} of {total_lines}]\n{body}",
            display_path_hint(resolved, working_dir),
            body = preview.text,
        ),
        shown_end,
    }
}

fn grep_output_profile(
    pattern: &str,
    requested_path: &str,
    working_dir: &std::path::Path,
    total: usize,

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
            }
        })
        .collect();

    ToolOutputProfile::Retrieval(RetrievalProfile {
        subject: format!("pattern=\"{pattern}\"; path=\"{requested_path}\""),
        total: Some(total as u64),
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
    async fn path_regression_missing_match_keeps_workspace_identity() {
        let temp = tempfile::tempdir().unwrap();
        // Cargo's process directory has this file; the tool workspace does not.
        assert!(Path::new("Cargo.toml").is_file());
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let matches = [psearch::SearchMatch {
            file: PathBuf::from("Cargo.toml"),
            line_number: 1,
            line_content: "stale search match".to_string(),
        }];
        let rendered = grep_output(&matches, &ctx, 0, true).await;
        assert!(
            rendered.body.contains("stale search match"),
            "{}",
            rendered.body
        );
        assert!(ctx.tool_runtime.drain_file_context_records().is_empty());
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(Path::new("Cargo.toml"))
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn path_regression_metadata_error_and_literal_wildcard() {
        let temp = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink("loop", temp.path().join("loop")).unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = GrepTool
            .execute(serde_json::json!({"pattern":"needle", "path":"loop"}), &ctx)
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("Failed to inspect search path"),
            "{}",
            result.content
        );
        assert!(!result.content.contains("not found"));
        let result = GrepTool
            .execute(serde_json::json!({"pattern":"needle", "path":"*.rs"}), &ctx)
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("literal"));
        assert!(result.content.contains("glob"));
        std::fs::write(temp.path().join("*.rs"), "needle").unwrap();
        let result = GrepTool
            .execute(serde_json::json!({"pattern":"needle", "path":"*.rs"}), &ctx)
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("needle"));
    }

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

        let input = serde_json::json!({ "pattern": "missing_symbol", "path": "." });
        let start = GrepTool.presentation(&input);
        let result = GrepTool
            .execute(
                input,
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
                .and_then(|presentation| presentation.result_state),
            Some(ToolResultState::NoMatches)
        );
        let resolved = result.presentation.as_ref().unwrap().resolve(start.clone());
        assert_eq!(resolved.result_state, ToolResultState::NoMatches);
        assert_eq!(resolved.display_kind, ToolDisplayKind::FileContentSearch);
        assert_eq!(resolved.title, start.title);
        assert_eq!(resolved.summary.as_deref(), Some("missing_symbol"));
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

    #[tokio::test]
    async fn context_lines_render_read_style_sections() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("lib.rs"),
            "before\nfn needle() {}\nafter\n",
        )
        .expect("fixture should be written");

        let result = GrepTool
            .execute(
                serde_json::json!({
                    "pattern": "needle",
                    "path": "lib.rs",
                    "context_lines": 1
                }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("--- lib.rs ---"));
        assert!(result.content.contains("[Lines: 1-3 of 4]"));
        assert!(result.content.contains("1:before"));
        assert!(result.content.contains("2:fn needle() {}"));
        assert!(result.content.contains("3:after"));
    }

    #[tokio::test]
    async fn merged_context_reports_rendered_progress_and_exact_continuation() {
        let temp = tempfile::tempdir().unwrap();
        let mut lines = vec!["x".repeat(1_800); 13];
        lines[5] = "needle first".to_string();
        lines[11] = "needle second".to_string();
        std::fs::write(temp.path().join("lib.rs"), lines.join("\n")).unwrap();

        let result = GrepTool
            .execute(
                serde_json::json!({
                    "pattern":"needle", "path":"lib.rs", "glob":"*.rs", "limit":2,
                    "skip":0, "case_sensitive":false, "context_lines":5, "include_anchors":false
                }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("Results 1/2"), "{}", result.content);
        assert!(result.content.contains("needle first"));
        assert!(!result.content.contains("needle second"));
        assert_eq!(result.details()["output_profile"]["shown"], 1);
        // Key order depends on serde_json's workspace-unified `preserve_order`
        // feature, so compare the continuation arguments structurally.
        let guidance = result.model_guidance.as_deref().expect("guidance");
        let arguments = guidance
            .split_once("Continue with search_contents_by_grep(")
            .and_then(|(_, rest)| rest.strip_suffix(")."))
            .expect("continuation call");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(arguments).unwrap(),
            serde_json::json!({
                "case_sensitive": false, "context_lines": 5, "glob": "*.rs",
                "include_anchors": false, "limit": 2, "path": "lib.rs",
                "pattern": "needle", "skip": 1
            }),
            "guidance: {guidance}"
        );
    }

    #[tokio::test]
    async fn oversized_match_renders_a_marker_instead_of_an_empty_page() {
        let temp = tempfile::tempdir().unwrap();
        let oversized = format!("needle {}", "x".repeat(20_000));
        std::fs::write(temp.path().join("lib.rs"), oversized).unwrap();

        let result = GrepTool
            .execute(
                serde_json::json!({ "pattern":"needle", "path":"lib.rs", "limit":1 }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("Results 1/1"));
        assert!(result.content.contains("line too long for bounded preview"));
        assert_eq!(result.details()["output_profile"]["shown"], 1);
    }

    #[tokio::test]
    async fn merged_windows_preserve_pagination_and_feed_edits() {
        let temp = tempfile::tempdir().unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        for file in ["a.txt", "b.txt"] {
            std::fs::write(
                temp.path().join(file),
                "before\n\tneedle one  \nneedle two\n\nneedle three\nafter\n",
            )
            .unwrap();
        }
        let result = GrepTool
            .execute(
                serde_json::json!({
                    "pattern":"needle", "glob":"*.txt", "context_lines":1, "include_anchors":true,
                    "skip":1, "limit":3
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(result.content.matches("--- a.txt ---").count(), 1);
        assert_eq!(result.content.matches("--- b.txt ---").count(), 1);
        assert!(result.content.find("--- a.txt ---") < result.content.find("--- b.txt ---"));
        assert!(result.content.contains("[Lines: 2-6 of 7]"));
        assert!(
            result
                .model_guidance
                .as_deref()
                .unwrap()
                .contains("6 total matches and 3 shown")
        );
        assert_eq!(
            result.details()["output_profile"]["anchors"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        let full_anchor = result
            .content
            .lines()
            .find(|line| line.ends_with("§\tneedle one  "))
            .unwrap();
        let edited = crate::anchor_edit::EditFileTool.execute(serde_json::json!({
            "files":[{"path":"a.txt", "edits":[{"edit_type":"replace", "anchor":full_anchor, "end_anchor":full_anchor, "text":"changed"}]}]
        }), &ctx).await;
        assert!(!edited.is_error, "{}", edited.content);
        assert_eq!(
            std::fs::read_to_string(temp.path().join("a.txt")).unwrap(),
            "before\nchanged\nneedle two\n\nneedle three\nafter\n"
        );
    }

    #[tokio::test]
    async fn anchored_search_output_reconciles_line_anchors() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("lib.rs");
        std::fs::write(&file, "before\nfn needle() {}\nafter\n")
            .expect("fixture should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = GrepTool
            .execute(
                serde_json::json!({
                    "pattern": "needle",
                    "path": "lib.rs",
                    "context_lines": 1,
                    "include_anchors": true
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("--- lib.rs ---"));
        assert!(result.content.contains("§fn needle() {}"));
        assert!(ctx.tool_runtime.has_line_anchor_state(&file));
    }

    #[tokio::test]
    async fn limit_skip_and_case_insensitive_search_shape_results() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("lib.rs"),
            "Needle one\nneedle two\nneedle three\n",
        )
        .expect("fixture should be written");

        let result = GrepTool
            .execute(
                serde_json::json!({
                    "pattern": "needle",
                    "path": "lib.rs",
                    "limit": 1,
                    "skip": 1
                }),
                &crate::test_support::tool_context(temp.path().to_path_buf()),
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("Results 1/3 (skipped: 1)"));
        assert!(result.content.contains("lib.rs:2:needle two"));
        assert!(!result.content.contains("Needle one"));
        assert!(result.content.contains("Hidden by limit: 1"));
        assert_eq!(result.details()["output_profile"]["total"], 3);
        assert_eq!(result.details()["output_profile"]["shown"], 1);
    }
}
