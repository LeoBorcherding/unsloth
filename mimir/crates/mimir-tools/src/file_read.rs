//! File read tool.

use crate::{
    FileContextSource, FileReadEntry, FileReadProfile, PermissionLevel, Tool, ToolContext,
    ToolOutputProfile, ToolPresentation, ToolResult, ToolRetryPolicy,
};
use crate::{anchored_document, line_anchors};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub struct ReadFileTool;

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
                },
                "include_anchors": {
                    "type": "boolean",
                    "description": "When true, return model-visible Anchor§line output for edit_file.",
                    "default": false
                }
            },
            "required": ["paths"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::compact_contract(
            self,
            "Read regular text files; directory paths are invalid. Batch failures retain successful files and report failed paths; retry only failed or unattempted paths. Large results are returned in bounded pages; use start_line and end_line for the next page. Use include_anchors=true to obtain exact edit_file anchors.",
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

        let mut sections = Vec::with_capacity(input.paths.len());
        let mut remaining_chars = anchored_document::MAX_PREVIEW_CHARS;
        let mut entries = Vec::with_capacity(input.paths.len());
        let mut failed = false;
        for (index, requested_path) in input.paths.iter().enumerate() {
            if remaining_chars < 512 {
                sections.push(format!("Output budget reached: {} paths not attempted, starting at paths[{}]. Read those paths separately.", input.paths.len() - index, index));
                break;
            }
            match read_one_file(requested_path, &input, ctx, &mut remaining_chars).await {
                Ok(read) => {
                    sections.push(read.section);
                    entries.push(read.entry);
                }
                Err(error) => {
                    failed = true;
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
        let result = if failed {
            ToolResult::error(content)
        } else {
            ToolResult::success(content)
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
    #[serde(default)]
    include_anchors: bool,
}

struct ReadFileOutput {
    section: String,
    entry: FileReadEntry,
}

async fn read_one_file(
    requested_path: &str,
    input: &ReadFileInput,
    ctx: &ToolContext,
    remaining_chars: &mut usize,
) -> Result<ReadFileOutput, String> {
    let path = crate::tool_primitives::fs::resolve_path(requested_path, &ctx.working_dir);
    validate_regular_file(requested_path, &path, ctx).await?;

    let raw = tokio::fs::read_to_string(&path).await.map_err(|error| {
        crate::path_guidance::path_io_error(
            "Failed to read file",
            &error,
            "paths",
            requested_path,
            &path,
            &ctx.working_dir,
        )
    })?;
    let file_hash = line_anchors::content_hash_hex(&raw);
    let split = line_anchors::split_file_text(&raw);
    let total_lines = if raw.is_empty() && !input.include_anchors {
        0
    } else {
        split.lines.len()
    };
    let (start_index, requested_end_index) =
        selected_bounds(total_lines, input.start_line, input.end_line);
    let anchors = if input.include_anchors {
        Some(reconcile_read_anchors(ctx, &path, &split.lines)?)
    } else {
        None
    };

    let body_budget = (*remaining_chars)
        .saturating_sub(anchored_document::PREVIEW_METADATA_RESERVE)
        .min(anchored_document::MAX_PREVIEW_CHARS);
    let preview = anchored_document::bounded_source_preview(
        &split.lines,
        anchors.as_deref(),
        start_index,
        requested_end_index,
        anchored_document::MAX_PREVIEW_LINES,
        body_budget,
        false,
    );
    let lines_returned = preview.lines_returned;
    let actual_start_line =
        (lines_returned > 0).then(|| usize_to_u64(start_index.saturating_add(1)));
    let actual_end_line = (lines_returned > 0).then(|| usize_to_u64(preview.end_index));
    let display_path = canonical_display_path(&path);
    let mut section = render_file_section(
        &display_path,
        actual_start_line,
        actual_end_line,
        total_lines,
        &file_hash,
        &preview.text,
    );
    preview.append_continuation(
        &mut section,
        requested_path,
        requested_end_index,
        input.include_anchors,
    );
    *remaining_chars = remaining_chars.saturating_sub(section.len().saturating_add(2));

    ctx.tool_runtime
        .record_file_context(&path, &raw, FileContextSource::ReadTool);
    let entry = FileReadEntry {
        path: display_path,
        include_anchors: input.include_anchors,
        file_hash,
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
    let metadata = tokio::fs::metadata(path).await.map_err(|error| {
        crate::path_guidance::path_io_error(
            "Failed to inspect file",
            &error,
            "paths",
            requested_path,
            path,
            &ctx.working_dir,
        )
    })?;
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

fn reconcile_read_anchors(
    ctx: &ToolContext,
    path: &Path,
    lines: &[String],
) -> Result<std::sync::Arc<[String]>, String> {
    anchored_document::reconcile(ctx, path, lines)
        .map_err(|error| anchor_unavailable_message(path, error))
}

fn anchor_unavailable_message(path: &Path, error: line_anchors::AnchorStateError) -> String {
    match error {
        line_anchors::AnchorStateError::MassiveFile { line_count } => {
            format!(
                "Anchored mode is unavailable for {}: file has {line_count} lines, above the {} line limit.\nRecovery: use unanchored read_file with a narrower start_line/end_line range for inspection; edit_file anchored editing is unavailable for this file.",
                path.display(),
                line_anchors::MAX_TRACKED_LINES
            )
        }
    }
}

fn render_file_section(
    path: &str,
    start_line: Option<u64>,
    end_line: Option<u64>,
    total_lines: usize,
    file_hash: &str,
    content: &str,
) -> String {
    let mut section = String::new();
    let _ = writeln!(section, "--- {path} ---");
    let _ = writeln!(section, "[File Hash: {file_hash}]");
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

fn canonical_display_path(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| PathBuf::from(path))
        .display()
        .to_string()
}

fn contract_error(content: impl Into<String>) -> ToolResult {
    ToolResult::error(content).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(output, "{byte:02x}");
    }
    output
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
                    "paths": ["first.txt", "missing.txt", "last.txt"], "include_anchors": true
                }),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("§first contents"),
            "{}",
            result.content
        );
        assert!(result.content.contains("§last contents"));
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
                ctx.tool_runtime
                    .has_line_anchor_state(&temp.path().join(name))
            );
            assert!(
                records
                    .iter()
                    .any(|record| record.path == temp.path().join(name))
            );
        }
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&temp.path().join("missing.txt"))
        );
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
            .execute(
                serde_json::json!({"paths":paths, "include_anchors":true}),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(
            result.content.contains("not attempted"),
            "{}",
            result.content
        );
        assert!(result.content.len() < anchored_document::MAX_PREVIEW_CHARS + 1024);
        assert!(!result.content.contains("must not be read"));
        assert!(ctx.tool_runtime.drain_file_context_records().is_empty());
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&temp.path().join("last.txt"))
        );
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
                    "paths":["large.txt", "last.txt"], "include_anchors":true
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
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&temp.path().join("last.txt"))
        );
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

    #[tokio::test]
    async fn single_file_full_read_works() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\nbeta\n")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("--- "));
        assert!(result.content.contains("[File Hash:"));
        assert!(result.content.contains("alpha\nbeta\n"));
        assert!(!result.content.contains("1  alpha"));
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("read_file should produce a file-read profile");
        };
        assert_eq!(profile.files.len(), 1);
        assert_eq!(profile.files[0].start_line, Some(1));
        assert_eq!(profile.files[0].end_line, Some(3));
        assert_eq!(profile.files[0].lines_returned, 3);
        assert_eq!(
            profile.content_fingerprint,
            sha256_hex(result.content.as_bytes())
        );
        let records = ctx.tool_runtime.drain_file_context_records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, FileContextSource::ReadTool);
        assert!(!records[0].requires_reread);
        assert_eq!(records[0].path, temp.path().join("sample.txt"));
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&temp.path().join("sample.txt"))
        );
    }

    #[tokio::test]
    async fn explicit_ranges_are_capped_and_paginated() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("range.txt");
        std::fs::write(
            &path,
            (1..=500)
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({"paths":["range.txt"],"start_line":10,"end_line":400}),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 10-249 of 500]"));
        assert!(result.content.contains(
            r#"Next read: read_file({"paths":["range.txt"],"start_line":250,"end_line":400,"include_anchors":false})"#
        ));
    }

    #[tokio::test]
    async fn large_full_reads_paginate_with_exact_continuation() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("large.txt");
        std::fs::write(
            &path,
            (1..=500)
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({"paths":["large.txt"]}), &ctx)
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 1-240 of 500]"));
        assert!(result.content.contains(
            r#"Next read: read_file({"paths":["large.txt"],"start_line":241,"end_line":480,"include_anchors":false})"#
        ));
        assert!(!result.content.contains("line 241"));
    }

    #[tokio::test]
    async fn repeated_full_reads_return_current_content() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\nbeta\n")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let first = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;
        let repeated = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(!first.is_error);
        assert!(!repeated.is_error);
        assert!(repeated.content.contains("alpha\nbeta\n"));
        assert!(matches!(
            repeated.output_profile,
            ToolOutputProfile::FileRead(_)
        ));
    }

    #[tokio::test]
    async fn changed_full_read_returns_content_after_prior_hash() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "alpha\n").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let first = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;
        assert!(!first.is_error);
        std::fs::write(&path, "alpha\nbeta\n").expect("fixture file should be updated");

        let changed = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(!changed.is_error);
        assert!(changed.content.contains("alpha\nbeta\n"));
        assert!(!changed.content.contains("Unchanged"));
        assert!(matches!(
            changed.output_profile,
            ToolOutputProfile::FileRead(_)
        ));
    }

    #[tokio::test]
    async fn ranged_reads_are_not_suppressed() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "alpha\nbeta\n").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let first = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;
        assert!(!first.is_error);

        let ranged = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "start_line": 1, "end_line": 1 }),
                &ctx,
            )
            .await;

        assert!(!ranged.is_error);
        assert!(ranged.content.contains("alpha"));
        assert!(!ranged.content.contains("Unchanged"));
        assert!(!ctx.tool_runtime.has_line_anchor_state(&path));
    }

    #[tokio::test]
    async fn full_read_after_ranged_read_is_not_suppressed() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\nbeta\n")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let ranged = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "start_line": 1, "end_line": 1 }),
                &ctx,
            )
            .await;
        assert!(!ranged.is_error);

        let full = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(!full.is_error);
        assert!(full.content.contains("alpha\nbeta\n"));
        assert!(!full.content.contains("Unchanged"));
    }

    #[tokio::test]
    async fn anchored_and_plain_full_read_hashes_are_separate() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\n")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let plain = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;
        assert!(!plain.is_error);

        let anchored_reread = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "include_anchors": true }),
                &ctx,
            )
            .await;
        let plain_reread = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(
            !anchored_reread
                .content
                .contains("Unchanged")
        );
        assert!(plain_reread.content.contains("alpha\n"));
    }

    #[tokio::test]
    async fn anchored_full_reread_after_anchor_eviction_returns_current_anchors() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "alpha\n").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let first = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "include_anchors": true }),
                &ctx,
            )
            .await;
        assert!(!first.is_error, "{}", first.content);
        assert!(first.content.contains("§alpha"));

        let lines = vec!["filler".to_string()];
        for index in 0..=line_anchors::MAX_TRACKED_FILES {
            let filler = temp.path().join(format!("filler-{index}.txt"));
            ctx.tool_runtime
                .reconcile_line_anchors(&filler, &lines)
                .expect("filler anchors should reconcile");
        }
        assert!(!ctx.tool_runtime.has_line_anchor_state(&path));

        let reread = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "include_anchors": true }),
                &ctx,
            )
            .await;

        assert!(!reread.is_error, "{}", reread.content);
        assert!(!reread.content.contains("Unchanged"));
        assert!(reread.content.contains("§alpha"));
        assert!(ctx.tool_runtime.has_line_anchor_state(&path));
    }

    #[tokio::test]
    async fn mixed_multi_file_read_returns_all_files() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let a = temp.path().join("a.txt");
        let b = temp.path().join("b.txt");
        std::fs::write(&a, "alpha").expect("fixture file should be written");
        std::fs::write(&b, "beta").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let first = ReadFileTool
            .execute(serde_json::json!({ "paths": ["a.txt", "b.txt"] }), &ctx)
            .await;
        assert!(!first.is_error);
        std::fs::write(&b, "beta changed").expect("fixture file should be updated");

        let mixed = ReadFileTool
            .execute(serde_json::json!({ "paths": ["a.txt", "b.txt"] }), &ctx)
            .await;

        assert!(!mixed.is_error);
        assert!(mixed.content.contains("alpha"));
        assert!(mixed.content.contains("beta changed"));
        let ToolOutputProfile::FileRead(profile) = mixed.output_profile else {
            panic!("mixed read should keep a file-read profile for shown content");
        };
        assert_eq!(profile.files.len(), 2);
        assert_eq!(profile.files[0].path, canonical_display_path(&a));
        assert_eq!(profile.files[1].path, canonical_display_path(&b));
    }

    #[tokio::test]
    async fn multi_file_read_works_with_per_file_headers() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("a.txt"), "alpha").expect("fixture file should be written");
        std::fs::write(temp.path().join("b.txt"), "beta").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["a.txt", "b.txt"] }), &ctx)
            .await;

        assert!(!result.is_error);
        assert_eq!(result.content.matches("--- ").count(), 2);
        assert!(result.content.contains("a.txt"));
        assert!(result.content.contains("b.txt"));
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("read_file should produce a file-read profile");
        };
        assert_eq!(profile.files.len(), 2);
    }

    #[tokio::test]
    async fn plain_empty_file_read_reports_zero_lines() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("empty.txt"), "").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["empty.txt"] }), &ctx)
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("[Lines: none of 0]"));
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("read_file should produce a file-read profile");
        };
        assert_eq!(profile.files[0].start_line, None);
        assert_eq!(profile.files[0].end_line, None);
        assert_eq!(profile.files[0].total_lines, 0);
        assert_eq!(profile.files[0].lines_returned, 0);
    }

    #[tokio::test]
    async fn line_ranges_work() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("long.txt"),
            (1..=10)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let bounded = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["long.txt"], "start_line": 3, "end_line": 5 }),
                &ctx,
            )
            .await;
        let from_start = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["long.txt"], "start_line": 8 }),
                &ctx,
            )
            .await;
        let through_end = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["long.txt"], "end_line": 2 }),
                &ctx,
            )
            .await;

        assert!(bounded.content.contains("line 3\nline 4\nline 5"));
        assert!(!bounded.content.contains("line 2"));
        assert!(!bounded.content.contains("line 6"));
        assert!(from_start.content.contains("line 8\nline 9\nline 10"));
        assert!(through_end.content.contains("line 1\nline 2"));
        assert!(!through_end.content.contains("line 3"));
    }

    #[tokio::test]
    async fn invalid_range_fails() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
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
    async fn large_full_file_is_bounded_instead_of_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("large.txt");
        std::fs::write(
            &path,
            (1..=500)
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["large.txt"] }), &ctx)
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 1-240 of 500]"));
        assert!(result.content.contains("Next read:"));
    }

    #[tokio::test]
    async fn open_ended_ranges_are_paginated_without_rejection() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("large.txt");
        std::fs::write(
            &path,
            (1..=500)
                .map(|i| format!("line {i}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({"paths":["large.txt"],"start_line":1}),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("[Lines: 1-240 of 500]"));
        assert!(result.content.contains("Next read:"));
        assert!(!ctx.tool_runtime.drain_file_context_records().is_empty());
    }

    #[tokio::test]
    async fn small_open_ended_range_succeeds() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("large.txt"),
            (1..=8_000)
                .map(|index| format!("line {index} {}", "x".repeat(20)))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["large.txt"], "start_line": 7_999 }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("line 7999"));
        assert!(result.content.contains("line 8000"));
        assert!(!result.content.contains("line 7998"));
    }

    #[tokio::test]
    async fn ranged_read_over_limit_succeeds() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("large.txt"),
            (1..=8_000)
                .map(|index| format!("line {index} {}", "x".repeat(20)))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["large.txt"], "start_line": 1, "end_line": 3 }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("line 1"));
        assert!(result.content.contains("line 3"));
    }

    #[tokio::test]
    async fn plain_ranged_read_does_not_seed_hidden_anchor_state() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "alpha\nbeta\ngamma\n").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "start_line": 2, "end_line": 3 }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("beta\ngamma"));
        assert!(!result.content.contains("alpha\nbeta"));
        assert!(!ctx.tool_runtime.has_line_anchor_state(&path));
    }

    #[tokio::test]
    async fn plain_ranged_read_of_massive_file_succeeds_without_anchor_state() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("massive.txt");
        std::fs::write(
            &path,
            (0..=line_anchors::MAX_TRACKED_LINES)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({
                    "paths": ["massive.txt"],
                    "start_line": 1,
                    "end_line": 2
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("line 0\nline 1"));
        assert!(!ctx.tool_runtime.has_line_anchor_state(&path));
    }

    #[tokio::test]
    async fn anchored_reads_produce_anchor_prefixed_lines() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\nbeta\ngamma")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({
                    "paths": ["sample.txt"],
                    "start_line": 2,
                    "include_anchors": true
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(!result.content.contains("2  beta"));
        assert!(result.content.contains("§beta"));
        assert!(result.content.contains("§gamma"));
        let ToolOutputProfile::FileRead(profile) = result.output_profile else {
            panic!("read_file should produce a file-read profile");
        };
        assert!(profile.files[0].include_anchors);
        assert_eq!(profile.files[0].start_line, Some(2));
        assert_eq!(profile.files[0].end_line, Some(3));
    }

    #[tokio::test]
    async fn anchored_read_after_plain_read_creates_anchor_state() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("sample.txt");
        std::fs::write(&path, "alpha\nbeta\n").expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let plain = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;
        assert!(!plain.is_error);
        assert!(!ctx.tool_runtime.has_line_anchor_state(&path));

        let anchored = ReadFileTool
            .execute(
                serde_json::json!({
                    "paths": ["sample.txt"],
                    "include_anchors": true
                }),
                &ctx,
            )
            .await;

        assert!(!anchored.is_error, "{}", anchored.content);
        assert!(anchored.content.contains("§alpha"));
        assert!(ctx.tool_runtime.has_line_anchor_state(&path));
    }

    #[tokio::test]
    async fn anchored_read_of_massive_file_explains_edit_unavailable() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("massive.txt"),
            (0..=line_anchors::MAX_TRACKED_LINES)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({
                    "paths": ["massive.txt"],
                    "start_line": 1,
                    "end_line": 2,
                    "include_anchors": true
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Anchored mode is unavailable"));
        assert!(
            result
                .content
                .contains("edit_file anchored editing is unavailable")
        );
        assert!(!result.content.contains(
            "smaller start_line/end_line range and include_anchors=true before edit_file"
        ));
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
