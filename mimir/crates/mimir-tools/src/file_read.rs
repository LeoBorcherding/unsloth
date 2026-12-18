//! File read tool.

use crate::{
    FileContextSource, FileReadEntry, FileReadProfile, PermissionLevel, Tool, ToolContext,
    ToolOutputProfile, ToolPresentation, ToolResult, ToolRetryPolicy,
};
use crate::{
    file_access, file_context::sha256_hex, path_guidance::workspace_display, source_rows,
    text::split_file_text,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

pub struct ReadFileTool;

/// The largest page one `read_file` call returns, scaled to the model's context
/// window and inserted into [`ToolContext`] extensions by the agent.
///
/// Files of a few hundred lines come back whole: partial reads of such files were
/// followed by ranged re-reads, and the number of turns, not observation size,
/// drives session cost. The character cap is about a quarter of the window
/// (about 8k tokens at 32k, 16k at 64k and above), so a page still leaves room
/// for the work at small windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadPage {
    lines: usize,
    chars: usize,
}

impl ReadPage {
    const MIN_CHARS: usize = 16 * 1024;
    const MAX_CHARS: usize = 64 * 1024;

    /// The page for a context window of `tokens`; zero means unknown.
    #[must_use]
    pub fn for_context_window(tokens: u64) -> Self {
        if tokens == 0 {
            return Self {
                lines: 400,
                chars: 32 * 1024,
            };
        }
        let tokens = usize::try_from(tokens).unwrap_or(usize::MAX);
        Self {
            lines: if tokens >= 64_000 { 800 } else { 400 },
            // About four characters per token: a quarter of the window.
            chars: tokens.clamp(Self::MIN_CHARS, Self::MAX_CHARS),
        }
    }
}

impl Default for ReadPage {
    fn default() -> Self {
        Self::for_context_window(0)
    }
}

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        crate::tool_names::READ_FILE
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        crate::tool_presentation::files(crate::ToolDisplayKind::FileRead, "Read", input, "paths")
            .with_running_title("Reading files")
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
                "paths": {
                    "type": "array",
                    "description": "Workspace-relative paths to regular text files preferred. Absolute paths are also accepted. Directory paths are not valid. A single string is accepted and normalized to a one-element array.",
                    "items": { "type": "string" },
                    "minItems": 1
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional 1-based first line to read. Defaults to line 1.",
                    "minimum": 1
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional 1-based final line to read, inclusive. Defaults to the end of each file.",
                    "minimum": 1
                }
            },
            "required": ["paths"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Read regular text files as numbered rows, `N<TAB>line`; the number and tab are not file content. A line too long for one page shows only its start and length; view or change such lines with shell. Directory paths are invalid. If a path is uncertain, locate it with search_paths_by_glob first instead of guessing a filename from a symbol. Batch failures retain successful files and report failed paths; retry only failed or unattempted paths. Large results are returned in bounded pages; use start_line and end_line for the next page.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input = match serde_json::from_value::<ReadFileInput>(input) {
            Ok(input) => input,
            Err(error) => {
                return contract_error(format!("Invalid input: {error}"));
            }
        };

        if input.paths.is_empty() {
            return contract_error("Invalid input: paths must contain at least one file path.");
        }
        if input.start_line == Some(0) {
            return contract_error("Invalid start_line: must be >= 1.");
        }
        if input.end_line == Some(0) {
            return contract_error("Invalid end_line: must be >= 1.");
        }
        if let (Some(start), Some(end)) = (input.start_line, input.end_line)
            && start > end
        {
            return contract_error(format!(
                "Invalid line range: start_line {start} cannot be greater than end_line {end}."
            ));
        }

        // Files are read after earlier calls of the batch finish, and no write
        // lands between a read and its rows.
        let _files = file_access::read_files(ctx).await;
        let page = ctx
            .extensions
            .get::<ReadPage>()
            .map_or_else(ReadPage::default, |page| *page);
        let mut sections = Vec::with_capacity(input.paths.len());
        let mut remaining_chars = page.chars;
        let mut entries = Vec::with_capacity(input.paths.len());
        let mut failed_paths = Vec::new();
        for (index, requested_path) in input.paths.iter().enumerate() {
            if remaining_chars < 512 {
                sections.push(format!("Output budget reached: {} paths not attempted, starting at paths[{}]. Read those paths separately.", input.paths.len() - index, index));
                break;
            }
            match read_one_file(requested_path, &input, ctx, page, &mut remaining_chars).await {
                Ok(read) => {
                    sections.push(read.section);
                    entries.push(read.entry);
                }
                Err(error) => {
                    failed_paths.push(format!(
                        "{requested_path} ({})",
                        error.lines().next().unwrap_or("read failed")
                    ));
                    let mut section = format!("Failed path: {requested_path}\n{error}");
                    if section.len() > remaining_chars {
                        let end = section.floor_char_boundary(remaining_chars.saturating_sub(64));
                        section.truncate(end);
                        section.push_str("\n[Diagnostic truncated by output budget]");
                    }
                    remaining_chars = remaining_chars.saturating_sub(section.len() + 2);
                    sections.push(section);
                }
            }
        }

        let content = sections.join("\n\n");
        let result = if failed_paths.is_empty() {
            ToolResult::success(content)
        } else {
            let mut summary = format!(
                "{} read, {} failed: {}",
                entries.len(),
                failed_paths.len(),
                failed_paths
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if failed_paths.len() > 3 {
                let _ = write!(summary, ", {} more", failed_paths.len() - 3);
            }
            let unattempted = input.paths.len() - entries.len() - failed_paths.len();
            if unattempted > 0 {
                let _ = write!(summary, "; {unattempted} not attempted");
            }
            ToolResult::error(content).with_presentation(crate::ToolPresentationOverride {
                title: Some("Read files".into()),
                summary: Some(summary),
                ..crate::ToolPresentationOverride::default()
            })
        };
        if entries.is_empty() {
            result
        } else {
            let profile = FileReadProfile {
                files: entries,
                content_fingerprint: sha256_hex(result.content.as_bytes()),
            };
            result.with_output_profile(ToolOutputProfile::FileRead(profile))
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadFileInput {
    paths: Vec<String>,
    start_line: Option<usize>,
    end_line: Option<usize>,
}

struct ReadFileOutput {
    section: String,
    entry: FileReadEntry,
}

async fn read_one_file(
    requested_path: &str,
    input: &ReadFileInput,
    ctx: &ToolContext,
    page: ReadPage,
    remaining_chars: &mut usize,
) -> Result<ReadFileOutput, String> {
    let path = crate::tool_primitives::fs::resolve_path(requested_path, &ctx.working_dir);
    validate_regular_file(requested_path, &path, ctx).await?;

    let raw = match tokio::fs::read_to_string(&path).await {
        Ok(raw) => raw,
        Err(error) => {
            return Err(crate::path_guidance::path_io_error(
                "Failed to read file",
                &error,
                "paths",
                requested_path,
                &path,
                ctx,
            )
            .await);
        }
    };
    let split = split_file_text(&raw);
    let total_lines = split.lines.len();
    let (start_index, requested_end_index) =
        selected_bounds(total_lines, input.start_line, input.end_line);
    let body_budget = (*remaining_chars)
        .saturating_sub(source_rows::PREVIEW_METADATA_RESERVE)
        .min(page.chars);
    let preview = source_rows::bounded_source_preview(
        &split.lines,
        start_index,
        requested_end_index,
        page.lines,
        body_budget,
    );
    let lines_returned = preview.lines_returned;
    let actual_start_line =
        (lines_returned > 0).then(|| usize_to_u64(start_index.saturating_add(1)));
    let actual_end_line = (lines_returned > 0).then(|| usize_to_u64(preview.end_index));
    let display_path = workspace_display(&path, &ctx.working_dir);
    let mut section = render_file_section(
        &display_path,
        actual_start_line,
        actual_end_line,
        total_lines,
        &preview.text,
    );
    preview.append_continuation(&mut section, &display_path, requested_end_index, page.lines);
    *remaining_chars = remaining_chars.saturating_sub(section.len().saturating_add(2));

    ctx.tool_runtime
        .record_file_context(&path, &raw, FileContextSource::ReadTool);
    let entry = FileReadEntry {
        path: display_path,
        start_line: actual_start_line,
        end_line: actual_end_line,
        total_lines: usize_to_u64(total_lines),
        lines_returned: usize_to_u64(lines_returned),
        requested_start_line: input.start_line.map(usize_to_u64),
        requested_end_line: input.end_line.map(usize_to_u64),
        content_fingerprint: sha256_hex(section.as_bytes()),
    };

    Ok(ReadFileOutput { section, entry })
}

async fn validate_regular_file(
    requested_path: &str,
    path: &Path,
    ctx: &ToolContext,
) -> Result<(), String> {
    let metadata = match tokio::fs::metadata(path).await {
        Ok(metadata) => metadata,
        Err(error) => {
            return Err(crate::path_guidance::path_io_error(
                "Failed to inspect file",
                &error,
                "paths",
                requested_path,
                path,
                ctx,
            )
            .await);
        }
    };
    if !metadata.is_file() {
        return Err(format!(
            "read_file reads regular text files only; directory paths are not valid.\nRequested path: {requested_path}\nResolved path: {}\nWorking directory: {}",
            path.display(),
            ctx.working_dir.display()
        ));
    }
    Ok(())
}

fn selected_bounds(
    total_lines: usize,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> (usize, usize) {
    let start = start_line.unwrap_or(1).saturating_sub(1).min(total_lines);
    let end = end_line.unwrap_or(total_lines).min(total_lines);
    if start > end {
        (start, start)
    } else {
        (start, end)
    }
}

fn render_file_section(
    path: &str,
    start_line: Option<u64>,
    end_line: Option<u64>,
    total_lines: usize,
    content: &str,
) -> String {
    let mut section = String::new();
    let _ = writeln!(section, "--- {path} ---");
    match (start_line, end_line) {
        (Some(start), Some(end)) => {
            let _ = writeln!(section, "[Lines: {start}-{end} of {total_lines}]");
        }
        _ => {
            let _ = writeln!(section, "[Lines: none of {total_lines}]");
        }
    }
    section.push_str(content);
    section
}

fn contract_error(content: impl Into<String>) -> ToolResult {
    ToolResult::error(content).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn path_regression_partial_batch_preserves_successes_and_context() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("first.txt"), "first contents").unwrap();
        std::fs::write(temp.path().join("last.txt"), "last contents").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = ReadFileTool
            .execute(
                serde_json::json!({
                    "paths": ["first.txt", "missing.txt", "last.txt"]
                }),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("1\tfirst contents"),
            "{}",
            result.content
        );
        assert!(result.content.contains("1\tlast contents"));
        assert!(result.content.contains("Failed path: missing.txt"));
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("successful reads must retain their profile");
        };
        assert_eq!(profile.files.len(), 2);
        assert_eq!(
            profile.content_fingerprint,
            sha256_hex(result.content.as_bytes())
        );
        let records = ctx.tool_runtime.drain_file_context_records();
        assert_eq!(records.len(), 2);
        for name in ["first.txt", "last.txt"] {
            assert!(
                records
                    .iter()
                    .any(|record| record.path == temp.path().join(name))
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn path_regression_metadata_error_is_not_missing() {
        let temp = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink("loop", temp.path().join("loop")).unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = ReadFileTool
            .execute(serde_json::json!({"paths":["loop"]}), &ctx)
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("Failed to inspect file"),
            "{}",
            result.content
        );
        assert!(!result.content.contains("not found"));
    }

    #[tokio::test]
    async fn path_regression_error_budget_does_not_claim_unread_files() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("last.txt"), "must not be read").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let mut paths = vec!["missing.txt"; 200];
        paths.push("last.txt");
        let result = ReadFileTool
            .execute(serde_json::json!({"paths":paths}), &ctx)
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("not attempted"),
            "{}",
            result.content
        );
        assert!(result.content.len() < ReadPage::default().chars + 1024);
        assert!(!result.content.contains("must not be read"));
        assert!(ctx.tool_runtime.drain_file_context_records().is_empty());
    }

    #[tokio::test]
    async fn path_regression_success_budget_records_only_attempted_files() {
        let temp = tempfile::tempdir().unwrap();
        let large = std::iter::repeat_n("x".repeat(200), 200)
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(temp.path().join("large.txt"), large).unwrap();
        std::fs::write(temp.path().join("last.txt"), "unread contents").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = ReadFileTool
            .execute(
                serde_json::json!({
                    "paths":["large.txt", "last.txt"]
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(
            result
                .content
                .contains("1 paths not attempted, starting at paths[1]")
        );
        assert!(result.content.contains("Next read:"));
        assert!(!result.content.contains("unread contents"));
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("file profile");
        };
        assert_eq!(profile.files.len(), 1);
        assert_eq!(ctx.tool_runtime.drain_file_context_records().len(), 1);
    }

    #[tokio::test]
    async fn batch_continues_after_non_text_and_directory_errors() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("binary"), [0xff, 0xfe]).unwrap();
        std::fs::write(temp.path().join("good.txt"), "good contents").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = ReadFileTool
            .execute(
                serde_json::json!({"paths":["binary", ".", "good.txt"]}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(result.content.contains("Failed path: binary"));
        assert!(result.content.contains("Failed path: ."));
        assert!(result.content.contains("good contents"));
        let presentation = result.presentation.as_ref().expect("failed batch summary");
        assert_eq!(presentation.title.as_deref(), Some("Read files"));
        let summary = presentation.summary.as_deref().unwrap();
        assert!(
            summary.starts_with("1 read, 2 failed: binary ("),
            "{summary}"
        );
        assert!(summary.contains(", . ("), "{summary}");
        assert_eq!(ctx.tool_runtime.drain_file_context_records().len(), 1);
    }

    #[test]
    fn schema_requires_non_empty_paths() {
        let schema = ReadFileTool.input_schema();

        assert_eq!(schema["required"][0], "paths");
        assert_eq!(schema["properties"]["paths"]["minItems"], 1);
        assert_eq!(schema["properties"]["start_line"]["minimum"], 1);
        assert_eq!(schema["properties"]["end_line"]["minimum"], 1);
    }

    /// Row contents without their line numbers.
    fn body(content: &str) -> String {
        content
            .lines()
            .filter_map(source_rows::split_numbered_row)
            .map(|(_, text)| text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn numbered_file(dir: &Path, name: &str, lines: usize) -> std::path::PathBuf {
        let path = dir.join(name);
        std::fs::write(
            &path,
            (1..=lines)
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        path
    }

    #[tokio::test]
    async fn reads_return_numbered_rows_and_record_context() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "alpha\nbeta\n").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 1-2 of 2]"));
        assert!(
            result.content.ends_with("1\talpha\n2\tbeta"),
            "{}",
            result.content
        );
        assert_eq!(body(&result.content), "alpha\nbeta");
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("read_file should produce a file-read profile");
        };
        assert_eq!(profile.files[0].start_line, Some(1));
        assert_eq!(profile.files[0].end_line, Some(2));
        assert_eq!(
            profile.content_fingerprint,
            sha256_hex(result.content.as_bytes())
        );
        let records = ctx.tool_runtime.drain_file_context_records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, FileContextSource::ReadTool);
        assert_eq!(records[0].path, path);
    }

    #[tokio::test]
    async fn an_empty_file_has_one_numbered_row() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("empty.txt"), "").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["empty.txt"] }), &ctx)
            .await;
        assert!(result.content.contains("[Lines: 1-1 of 1]"));
        assert!(result.content.ends_with("1\t"), "{}", result.content);
    }

    #[tokio::test]
    async fn explicit_ranges_are_capped_and_paginated() {
        let temp = tempfile::tempdir().unwrap();
        numbered_file(temp.path(), "range.txt", 1000);
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({"paths":["range.txt"],"start_line":10,"end_line":900}),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 10-409 of 1000]"));
        assert!(result.content.contains(
            r#"Next read: read_file({"paths":["range.txt"],"start_line":410,"end_line":809})"#
        ));
    }

    #[tokio::test]
    async fn large_full_reads_paginate_with_exact_continuation() {
        let temp = tempfile::tempdir().unwrap();
        numbered_file(temp.path(), "large.txt", 1000);
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({"paths":["large.txt"]}), &ctx)
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 1-400 of 1000]"));
        assert!(result.content.contains(
            r#"Next read: read_file({"paths":["large.txt"],"start_line":401,"end_line":800})"#
        ));
        assert!(!result.content.contains("401\tline 401"));
    }

    #[test]
    fn pages_scale_with_the_context_window() {
        let page = |tokens| {
            let page = ReadPage::for_context_window(tokens);
            (page.lines, page.chars)
        };
        assert_eq!(page(0), (400, 32 * 1024));
        assert_eq!(page(8_192), (400, 16 * 1024));
        assert_eq!(page(32_768), (400, 32_768));
        assert_eq!(page(65_536), (800, 64 * 1024));
        assert_eq!(page(1_000_000), (800, 64 * 1024));
    }

    #[tokio::test]
    async fn a_large_window_reads_a_few_hundred_lines_whole() {
        let temp = tempfile::tempdir().unwrap();
        numbered_file(temp.path(), "module.txt", 700);
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        ctx.extensions.insert(ReadPage::for_context_window(131_072));

        let result = ReadFileTool
            .execute(serde_json::json!({"paths":["module.txt"]}), &ctx)
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 1-700 of 700]"));
        assert!(!result.content.contains("Next read:"));
    }

    #[tokio::test]
    async fn line_ranges_select_the_requested_rows() {
        let temp = tempfile::tempdir().unwrap();
        numbered_file(temp.path(), "long.txt", 10);
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        for (input, expected) in [
            (
                serde_json::json!({"paths": ["long.txt"], "start_line": 3, "end_line": 5}),
                "line 3\nline 4\nline 5",
            ),
            (
                serde_json::json!({"paths": ["long.txt"], "start_line": 8}),
                "line 8\nline 9\nline 10",
            ),
            (
                serde_json::json!({"paths": ["long.txt"], "end_line": 2}),
                "line 1\nline 2",
            ),
        ] {
            let result = ReadFileTool.execute(input, &ctx).await;
            assert_eq!(body(&result.content), expected);
        }
    }

    #[tokio::test]
    async fn invalid_range_fails() {
        let temp = tempfile::tempdir().unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "start_line": 5, "end_line": 2 }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert_eq!(result.retry_policy, ToolRetryPolicy::ContractRejected);
        assert!(result.content.contains("cannot be greater than end_line"));
    }

    #[tokio::test]
    async fn sections_name_workspace_files_by_their_relative_path() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("src")).unwrap();
        let b = temp.path().join("src/b.txt");
        std::fs::write(temp.path().join("a.txt"), "alpha").unwrap();
        std::fs::write(&b, "beta").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        // Spellings of a workspace path all show the path grep and edit_file show.
        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["./a.txt", b.to_str().unwrap()] }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(
            result.content.starts_with("--- a.txt ---\n"),
            "{}",
            result.content
        );
        assert!(
            result.content.contains("\n--- src/b.txt ---\n"),
            "{}",
            result.content
        );
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("read_file should produce a file-read profile");
        };
        assert_eq!(profile.files[0].path, "a.txt");
        assert_eq!(profile.files[1].path, "src/b.txt");
    }

    #[tokio::test]
    async fn open_ended_ranges_near_the_end_succeed() {
        let temp = tempfile::tempdir().unwrap();
        numbered_file(temp.path(), "large.txt", 8_000);
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["large.txt"], "start_line": 7_999 }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert_eq!(body(&result.content), "line 7999\nline 8000");
    }

    #[test]
    fn read_file_authors_contextual_presentation() {
        let presentation = ReadFileTool
            .presentation(&serde_json::json!({"paths": ["src/lib.rs"], "start_line": 7}));
        assert_eq!(presentation.title, "Read: src/lib.rs");
        assert_eq!(presentation.locations[0].line, Some(7));
        assert_eq!(presentation.display_kind, crate::ToolDisplayKind::FileRead);
    }
}
