//! `search_contents_by_grep` tool: search file contents with a regex.

use std::{collections::BTreeMap, fmt::Write as _, path::Path};

use crate::tool_primitives::search as psearch;
use crate::{
    FileContextSource, PermissionLevel, RetrievalAnchor, RetrievalProfile, Tool, ToolContext,
    ToolDisplayKind, ToolOutputProfile, ToolPresentation, ToolPresentationOverride, ToolResult,
    ToolResultState, file_access, path_guidance::workspace_display, source_rows,
    text::split_file_text,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

const MAX_GREP_CONTEXT_LINES: usize = 5;
const DEFAULT_LIMIT: usize = 100;
/// Files named in the hidden-match summary.
const MAX_HIDDEN_FILES: usize = 8;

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

    fn orders_file_access(&self) -> bool {
        true
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": { "type": "string", "description": "Rust regex matched per line. A pattern that is not a valid regex is searched as literal text." },
                "path": { "type": "string", "description": crate::path_guidance::SEARCH_PATH_DESCRIPTION },
                "glob": { "type": "string", "description": "Optional file filter; empty or whitespace-only means no filter. Matched against paths relative to path or the workspace, or file names, for example *.rs, **/*.{ts,tsx}, or crates/*/src/**/*.rs. Use {a,b} for alternatives, not regex a|b." },
                "include_ignored": { "type": "boolean", "description": "Include files excluded by .gitignore, .ignore, and git excludes; .git is still skipped (default false).", "default": false },
                "limit": { "type": "integer", "minimum": 1, "description": "Max matches to show (default 100)." },
                "case_sensitive": { "type": "boolean", "description": "Default: smart case, which ignores case unless the pattern has an uppercase letter." },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_GREP_CONTEXT_LINES,
                    "description": "Lines of context around each match; values above the maximum are clamped."
                }
            },
            "required": ["pattern"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Search file contents with a regex. Matches return as N:line rows grouped by file, like grep -n (context rows use N-); the number and marker are not file content. A line longer than 2000 characters shows only its start and length; view or change such lines with shell. Respects ignore files unless include_ignored is true, includes hidden files, and always skips .git and binary files.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            pattern: String,
            path: Option<String>,
            glob: Option<String>,
            #[serde(default)]
            include_ignored: bool,
            limit: Option<usize>,
            case_sensitive: Option<bool>,
            context_lines: Option<usize>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        // Searched after earlier calls of the batch finish, and no write lands
        // between the search and its rows.
        let _files = file_access::read_files(ctx).await;
        let requested_path = input.path.as_deref().unwrap_or(".");
        let search_path =
            crate::tool_primitives::fs::resolve_path(requested_path, &ctx.working_dir);
        match tokio::fs::metadata(&search_path).await {
            Ok(metadata) if metadata.is_file() || metadata.is_dir() => {}
            Ok(_) => {
                return ToolResult::error(format!(
                    "search_contents_by_grep requires a regular file or directory.\nRequested path: {requested_path}\nResolved path: {}",
                    search_path.display()
                ));
            }
            Err(error) => {
                return ToolResult::error(
                    crate::path_guidance::path_io_error(
                        "Failed to inspect search path",
                        &error,
                        "path",
                        requested_path,
                        &search_path,
                        ctx,
                    )
                    .await,
                );
            }
        }

        let limit = input.limit.unwrap_or(DEFAULT_LIMIT).max(1);
        let glob = psearch::nonblank_glob(input.glob.as_deref());
        let request = psearch::GrepRequest {
            pattern: input.pattern.clone(),
            case_sensitive: input.case_sensitive,
            glob: glob.map(str::to_owned),
            include_ignored: input.include_ignored,
            keep: limit,
        };
        let found =
            match psearch::grep(request, &search_path, &ctx.working_dir, &ctx.cancel_token).await {
                Ok(found) => found,
                Err(error) => {
                    return ToolResult::error(format!(
                        "Search failed: {error}\nPattern: {}\nSearch path: {requested_path}",
                        input.pattern
                    ));
                }
            };
        let header = SearchHeader {
            pattern: &input.pattern,
            path: requested_path,
            glob,
            found: &found,
        };
        if found.total == 0 {
            return no_matches(&header);
        }

        let context_lines = input
            .context_lines
            .unwrap_or_default()
            .min(MAX_GREP_CONTEXT_LINES);
        let rendered = render_matches(&found.matches, ctx, context_lines).await;
        let mut output = header.render(rendered.shown.len());
        output.push('\n');
        output.push_str(&rendered.body);
        // Rows the output budget cut before the limit; the next one tells the
        // model where to continue.
        let budget_cut = found.matches.get(rendered.shown.len());
        if let Some(hidden) = hidden_summary(&found, &rendered.shown, budget_cut, &ctx.working_dir)
        {
            output.push_str("\n\n");
            output.push_str(&hidden);
        }
        ToolResult::success(output)
            .with_output_profile(grep_output_profile(
                &input.pattern,
                requested_path,
                &ctx.working_dir,
                found.total,
                &rendered.shown,
            ))
            .with_presentation(ToolPresentationOverride::default().with_summary(input.pattern))
    }
}

struct SearchHeader<'a> {
    pattern: &'a str,
    path: &'a str,
    glob: Option<&'a str>,
    found: &'a psearch::GrepMatches,
}

impl SearchHeader<'_> {
    fn render(&self, shown: usize) -> String {
        let found = self.found;
        let mut output = format!(
            "Search Results\nPattern: {}\nPath: {}\n",
            self.pattern, self.path
        );
        if let Some(glob) = self.glob {
            let _ = writeln!(output, "Glob: {glob}");
        }
        let _ = writeln!(output, "Case-sensitive: {}", found.case_sensitive);
        let at_least = if found.capped { "at least " } else { "" };
        let _ = writeln!(
            output,
            "Results {shown}/{at_least}{} in {} of {} files searched",
            found.total,
            found.per_file.len(),
            found.files_searched
        );
        // Binary files are routinely skipped; files too large or unreadable are
        // results the model may be missing.
        let skipped = psearch::Skipped {
            binary: 0,
            ..found.skipped
        };
        if skipped.total() > 0 {
            let _ = writeln!(output, "Not searched: {skipped}");
        }
        if let Some(error) = &found.literal_fallback {
            let _ = writeln!(
                output,
                "Pattern is not a valid regex ({}); it was searched as literal text.",
                error.lines().last().unwrap_or(error).trim()
            );
        }
        output
    }
}

fn no_matches(header: &SearchHeader<'_>) -> ToolResult {
    let mut output = header.render(0);
    let found = header.found;
    let summary = if found.files_searched == 0 && found.skipped.total() > 0 {
        let _ = write!(
            output,
            "\nNo files were searched as text: every candidate was skipped ({}). Use shell tools for binary or very large files.",
            found.skipped
        );
        "no text files searched"
    } else if found.files_searched == 0 {
        let _ = write!(
            output,
            "\nNo files were searched: {} left no candidate files. Check the path, or match the glob against paths relative to path or the workspace.",
            header
                .glob
                .map_or_else(|| "the path".to_string(), |glob| format!("glob `{glob}`"))
        );
        "no files searched"
    } else {
        let _ = write!(
            output,
            "\nNo matches found. Try a broader regex, a different case, or search_paths_by_glob to locate candidate files."
        );
        header.pattern
    };
    ToolResult::success(output).with_presentation(ToolPresentationOverride {
        result_state: Some(ToolResultState::NoMatches),
        summary: Some(summary.to_string()),
        ..ToolPresentationOverride::default()
    })
}

fn hidden_summary(
    found: &psearch::GrepMatches,
    shown: &[psearch::SearchMatch],
    budget_cut: Option<&psearch::SearchMatch>,
    working_dir: &Path,
) -> Option<String> {
    let mut shown_per_file = BTreeMap::<&Path, usize>::new();
    for search_match in shown {
        *shown_per_file.entry(&search_match.file).or_default() += 1;
    }
    let mut hidden = found
        .per_file
        .iter()
        .filter_map(|(path, count)| {
            let remaining = count - shown_per_file.get(path.as_path()).copied().unwrap_or(0);
            (remaining > 0).then_some((path, remaining))
        })
        .collect::<Vec<_>>();
    if hidden.is_empty() {
        return None;
    }
    let total = hidden.iter().map(|(_, count)| count).sum::<usize>();
    let files = hidden.len();
    hidden.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let mut listed = hidden
        .iter()
        .take(MAX_HIDDEN_FILES)
        .map(|(path, count)| format!("{} ({count})", workspace_display(path, working_dir)))
        .collect::<Vec<_>>();
    if files > MAX_HIDDEN_FILES {
        listed.push(format!("{} more files", files - MAX_HIDDEN_FILES));
    }
    let at_least = if found.capped { "at least " } else { "" };
    let next = budget_cut.map_or_else(
        || "Narrow path or glob, or raise limit.".to_string(),
        |next| {
            let path = workspace_display(&next.file, working_dir);
            format!(
                "The output budget filled before the limit; the next match is {path}:{}. Narrow path, glob, or pattern, or read {path} from start_line {}.",
                next.line_number, next.line_number
            )
        },
    );
    Some(format!(
        "Hidden: {at_least}{total} more matches in {files} files: {}. {next}",
        listed.join(", ")
    ))
}

struct RenderedMatches {
    body: String,
    shown: Vec<psearch::SearchMatch>,
}

/// Renders matches as numbered rows grouped by file, within one output budget.
async fn render_matches(
    matches: &[psearch::SearchMatch],
    ctx: &ToolContext,
    context_lines: usize,
) -> RenderedMatches {
    let mut remaining = source_rows::MAX_PREVIEW_CHARS;
    let mut sections = Vec::new();
    let mut shown = Vec::new();
    for group in matches.chunk_by(|a, b| a.file == b.file) {
        let file = &group[0].file;
        let header = format!("--- {} ---", workspace_display(file, &ctx.working_dir));
        if header.len() + 1 >= remaining {
            break;
        }
        let source = FileRows::load(file).await;
        let mut rows = vec![header];
        let mut used = rows[0].len() + 1;
        let mut previous_end = 0;
        let mut rendered = 0;
        for (index, search_match) in group.iter().enumerate() {
            let line = search_match.line_number;
            let start = line
                .saturating_sub(context_lines)
                .max(previous_end + 1)
                .max(1);
            let end = group.get(index + 1).map_or(line + context_lines, |next| {
                (line + context_lines).min(next.line_number.saturating_sub(1))
            });
            let gap = usize::from(previous_end > 0 && start > previous_end + 1) * 4;
            let window = (start..=end.max(line))
                .filter_map(|number| source.row(number, number == line, search_match))
                .collect::<Vec<_>>();
            let cost = window.iter().map(|row| row.len() + 1).sum::<usize>() + gap;
            if used + cost > remaining {
                break;
            }
            if previous_end > 0 && start > previous_end + 1 {
                rows.push("...".to_string());
            }
            rows.extend(window);
            used += cost;
            previous_end = end.max(line);
            rendered += 1;
        }
        if rendered == 0 {
            break;
        }
        if let Some(raw) = &source.raw {
            ctx.tool_runtime
                .record_file_context(file, raw, FileContextSource::ReadTool);
        }
        remaining -= used;
        sections.push(rows.join("\n"));
        shown.extend(group[..rendered].iter().cloned());
        if rendered < group.len() {
            break;
        }
    }
    RenderedMatches {
        body: sections.join("\n\n"),
        shown,
    }
}

/// Current rows of one matched file.
struct FileRows {
    raw: Option<String>,
    lines: Vec<String>,
}

impl FileRows {
    async fn load(path: &Path) -> Self {
        let Ok(raw) = tokio::fs::read_to_string(path).await else {
            return Self {
                raw: None,
                lines: Vec::new(),
            };
        };
        let lines = split_file_text(&raw).lines;
        Self {
            raw: Some(raw),
            lines,
        }
    }

    /// Renders one numbered row; `:` marks a match and `-` marks context.
    fn row(
        &self,
        number: usize,
        is_match: bool,
        search_match: &psearch::SearchMatch,
    ) -> Option<String> {
        let mark = if is_match {
            source_rows::RowMark::Match
        } else {
            source_rows::RowMark::Context
        };
        let line = match self.lines.get(number - 1) {
            Some(line) => line.as_str(),
            // The file changed or became unreadable since the search; keep the match itself.
            None if is_match => &search_match.line_content,
            None => return None,
        };
        Some(source_rows::row(number, mark, line))
    }
}

fn grep_output_profile(
    pattern: &str,
    requested_path: &str,
    working_dir: &Path,
    total: usize,
    matches: &[psearch::SearchMatch],
) -> ToolOutputProfile {
    let anchors = matches
        .iter()
        .map(|search_match| {
            let line = u64::try_from(search_match.line_number).ok();
            let path = workspace_display(&search_match.file, working_dir);
            RetrievalAnchor {
                label: Some(format!("{path}:{}", search_match.line_number)),
                read_path: Some(path),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(files: &[(&str, &str)]) -> (tempfile::TempDir, ToolContext) {
        let temp = tempfile::tempdir().unwrap();
        for (path, text) in files {
            let path = temp.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        (temp, ctx)
    }

    async fn grep(ctx: &ToolContext, input: Value) -> ToolResult {
        GrepTool.execute(input, ctx).await
    }

    #[tokio::test]
    async fn matches_are_numbered_rows_with_relative_paths() {
        let (temp, ctx) = fixture(&[("src/lib.rs", "pub struct Usage;\nfn main() {}\n")]);
        let result = grep(&ctx, serde_json::json!({"pattern": "^pub"})).await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("--- src/lib.rs ---"));
        assert!(!result.content.contains(&temp.path().display().to_string()));
        let row = result
            .content
            .lines()
            .find(|line| line.starts_with("1:"))
            .unwrap();
        assert_eq!(row, "1:pub struct Usage;");
        assert_eq!(
            result.details()["output_profile"]["anchors"][0]["read_path"],
            "src/lib.rs"
        );
        assert_eq!(ctx.tool_runtime.drain_file_context_records().len(), 1);
    }

    #[tokio::test]
    async fn blank_glob_is_absent_for_directories_and_explicit_files() {
        let (_temp, ctx) = fixture(&[("src/lib.rs", "needle\n")]);
        for path in [".", "src/lib.rs"] {
            let expected = grep(&ctx, serde_json::json!({"pattern": "needle", "path": path})).await;
            for glob in ["", " \t\n "] {
                let result = grep(
                    &ctx,
                    serde_json::json!({"pattern": "needle", "path": path, "glob": glob}),
                )
                .await;
                assert!(!result.is_error, "{}", result.content);
                assert_eq!(
                    result.content, expected.content,
                    "path={path}, glob={glob:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn include_ignored_is_explicit_and_preserves_git_exclusion() {
        let schema = GrepTool.input_schema();
        assert_eq!(schema["properties"]["include_ignored"]["type"], "boolean");
        assert_eq!(schema["properties"]["include_ignored"]["default"], false);
        let (_temp, ctx) = fixture(&[
            (".gitignore", "target/\n"),
            (".ignore", "cache/\n"),
            (".hidden.txt", "needle"),
            ("src/lib.rs", "needle"),
            ("target/out.rs", "needle"),
            ("cache/out.rs", "needle"),
            (".git/config", "needle"),
        ]);
        for input in [
            serde_json::json!({"pattern": "needle"}),
            serde_json::json!({"pattern": "needle", "include_ignored": false}),
        ] {
            let result = grep(&ctx, input).await;
            assert!(!result.is_error, "{}", result.content);
            assert!(result.content.contains("Results 2/2"), "{}", result.content);
            assert!(result.content.contains(".hidden.txt"));
            assert!(!result.content.contains("target/out.rs"));
            assert!(!result.content.contains("cache/out.rs"));
        }
        let result = grep(
            &ctx,
            serde_json::json!({"pattern": "needle", "include_ignored": true}),
        )
        .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("Results 4/4"), "{}", result.content);
        assert!(result.content.contains("target/out.rs"));
        assert!(result.content.contains("cache/out.rs"));
        assert!(!result.content.contains(".git/config"));
    }

    #[tokio::test]
    async fn context_rows_are_marked_and_feed_edits() {
        let (temp, ctx) = fixture(&[(
            "a.txt",
            "before\n\tneedle one  \nafter\n\nlater\nneedle two\n",
        )]);
        let result = grep(
            &ctx,
            serde_json::json!({"pattern": "needle", "path": "a.txt", "context_lines": 1}),
        )
        .await;

        assert!(!result.is_error, "{}", result.content);
        let rows = result.content.lines().collect::<Vec<_>>();
        assert!(rows.contains(&"1-before"));
        assert!(rows.contains(&"3-after"));
        assert!(rows.contains(&"..."));
        let copied = rows.iter().find(|row| row.starts_with("2:")).unwrap();
        let edited = crate::file_edit::EditFileTool
            .execute(
                serde_json::json!({"path": "a.txt", "old_string": copied, "new_string": "changed"}),
                &ctx,
            )
            .await;
        assert!(!edited.is_error, "{}", edited.content);
        assert_eq!(
            std::fs::read_to_string(temp.path().join("a.txt")).unwrap(),
            "before\nchanged\nafter\n\nlater\nneedle two\n"
        );
    }

    #[tokio::test]
    async fn truncation_names_the_files_with_hidden_matches() {
        let (_temp, ctx) = fixture(&[("a.txt", "x\nx\nx\n"), ("b.txt", "x\nx\n")]);
        let result = grep(&ctx, serde_json::json!({"pattern": "x", "limit": 2})).await;

        assert!(
            result
                .content
                .contains("Results 2/5 in 2 of 2 files searched"),
            "{}",
            result.content
        );
        assert!(
            result
                .content
                .contains("Hidden: 3 more matches in 2 files: b.txt (2), a.txt (1)."),
            "{}",
            result.content
        );
        assert_eq!(result.details()["output_profile"]["total"], 5);
        assert_eq!(result.details()["output_profile"]["shown"], 2);
    }

    #[tokio::test]
    async fn no_matches_distinguishes_an_empty_candidate_set() {
        let (_temp, ctx) = fixture(&[("lib.rs", "fn main() {}\n")]);
        let input = serde_json::json!({"pattern": "missing_symbol", "path": "."});
        let start = GrepTool.presentation(&input);
        let result = grep(&ctx, input).await;
        assert!(!result.is_error);
        assert!(result.content.contains("No matches found"));
        assert!(result.content.contains("1 files searched"));
        let resolved = result.presentation.as_ref().unwrap().resolve(start);
        assert_eq!(resolved.result_state, ToolResultState::NoMatches);
        assert_eq!(resolved.summary.as_deref(), Some("missing_symbol"));

        let result = grep(&ctx, serde_json::json!({"pattern": "fn", "glob": "*.py"})).await;
        assert!(
            result
                .content
                .contains("No files were searched: glob `*.py`"),
            "{}",
            result.content
        );
        assert!(!result.is_error);
        let presentation = result.presentation.as_ref().unwrap();
        assert_eq!(presentation.result_state, Some(ToolResultState::NoMatches));
        assert_eq!(presentation.summary.as_deref(), Some("no files searched"));
    }

    #[tokio::test]
    async fn a_budget_cut_names_where_to_continue() {
        let text = (0..300)
            .map(|index| format!("needle {index} {}", "x".repeat(200)))
            .collect::<Vec<_>>()
            .join("\n");
        let (_temp, ctx) = fixture(&[("big.txt", &text)]);
        let result = grep(&ctx, serde_json::json!({"pattern": "needle"})).await;
        assert!(
            result
                .content
                .contains("The output budget filled before the limit"),
            "{}",
            result.content
        );
        let shown = result.details()["output_profile"]["shown"]
            .as_u64()
            .unwrap();
        assert!(
            result
                .content
                .contains(&format!("the next match is big.txt:{}", shown + 1)),
            "{}",
            result.content
        );
    }

    #[tokio::test]
    async fn skipped_files_and_unknown_fields_are_explicit() {
        let (_temp, ctx) = fixture(&[("bin.dat", "needle\0")]);
        let result = grep(
            &ctx,
            serde_json::json!({"pattern": "needle", "path": "bin.dat"}),
        )
        .await;
        assert!(
            result
                .content
                .contains("every candidate was skipped (1 binary)"),
            "{}",
            result.content
        );
        assert!(!result.is_error);
        let presentation = result.presentation.as_ref().unwrap();
        assert_eq!(presentation.result_state, Some(ToolResultState::NoMatches));
        assert_eq!(
            presentation.summary.as_deref(),
            Some("no text files searched")
        );
    }

    #[tokio::test]
    async fn an_invalid_regex_is_searched_literally() {
        let (_temp, ctx) = fixture(&[("a.rs", "if x == Some('/') {}\n")]);
        let result = grep(&ctx, serde_json::json!({"pattern": "Some('/')|("})).await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("searched as literal text"));
    }

    #[tokio::test]
    async fn oversized_rows_show_their_start_and_length_without_content() {
        let (_temp, ctx) = fixture(&[("lib.rs", &format!("needle {}", "x".repeat(20_000)))]);
        let result = grep(&ctx, serde_json::json!({"pattern": "needle"})).await;
        assert!(
            result.content.contains(
                "1:[line of 20007 chars not shown; it starts \"needle xxxxxxxxxxxxxxxxxxxxxxx\"]"
            ),
            "{}",
            result.content
        );
        assert_eq!(result.details()["output_profile"]["shown"], 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn path_errors_are_reported_and_wildcard_names_stay_literal() {
        let (temp, ctx) = fixture(&[]);
        std::os::unix::fs::symlink("loop", temp.path().join("loop")).unwrap();
        let result = grep(
            &ctx,
            serde_json::json!({"pattern": "needle", "path": "loop"}),
        )
        .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("Failed to inspect search path"),
            "{}",
            result.content
        );
        let result = grep(
            &ctx,
            serde_json::json!({"pattern": "needle", "path": "*.rs"}),
        )
        .await;
        assert!(result.is_error);
        assert!(result.content.contains("glob"));
        std::fs::write(temp.path().join("*.rs"), "needle").unwrap();
        let result = grep(
            &ctx,
            serde_json::json!({"pattern": "needle", "path": "*.rs"}),
        )
        .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("needle"));
    }
}
