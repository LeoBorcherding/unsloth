//! File read tool.

use crate::line_anchors;
use crate::{
    FileContextSource, FileReadEntry, FileReadProfile, PermissionLevel, Tool, ToolCategory,
    ToolContext, ToolDisplayLabels, ToolOutputProfile, ToolPresentation, ToolResult,
    ToolRetryPolicy,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const MAX_FULL_FILE_READ_BYTES: u64 = 50 * 1024;

pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        crate::tool_names::READ_FILE
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileRead
    }

    fn presentation(&self) -> ToolPresentation {
        read_file_presentation()
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Read one or more regular text files, optionally limited to an inclusive line range."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn permission_targets(
        &self,
        input: &Value,
        ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        path_permission_targets(input, ctx)
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "paths": {
                    "type": "array",
                    "description": "Workspace-relative paths to regular text files preferred. Absolute paths are also accepted. Directory paths are not valid.",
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
        crate::explicit_contract(
            self,
            "Read one or more regular text files.",
            "Capability: returns text from existing regular files at concrete paths. Inputs are paths plus an optional inclusive start_line/end_line range applied to every path. Directory paths are not valid. Output is one section per file, or a hash notice for unchanged full-file rereads; full-file reads and open-ended ranges above 50 KiB are rejected, so specify a bounded line range for large files. Set include_anchors=true when the output will supply full-line anchors for edit_file; anchored output uses Anchor§line. Compaction resets the read hash state.",
            &[
                r#"{"paths":["crates/mimir-cli/src/app/mod.rs"],"start_line":120,"end_line":180}"#,
                r#"{"paths":["src/lib.rs"],"include_anchors":true}"#,
                r#"{"paths":["Cargo.toml","crates/cersei-tools/Cargo.toml"]}"#,
            ],
            "If a path is missing, copy an exact path from search results and retry. If a full or open-ended read is rejected as too large, rerun read_file with both start_line and end_line for the smaller range you need. To edit, read the affected range with include_anchors=true so you have current full-line anchors; never invent anchor words from code text.",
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
        let mut entries = Vec::with_capacity(input.paths.len());
        for requested_path in &input.paths {
            let read = match read_one_file(requested_path, &input, ctx).await {
                Ok(read) => read,
                Err(result) => return result,
            };
            sections.push(read.section);
            if let Some(entry) = read.entry {
                entries.push(entry);
            }
        }

        let content = sections.join("\n\n");
        let result = ToolResult::success(content);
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
    entry: Option<FileReadEntry>,
}

fn read_file_presentation() -> ToolPresentation {
    ToolPresentation::new(crate::ToolDisplayKind::FileRead).with_labels(
        ToolDisplayLabels::new()
            .success("Read file")
            .error("Read file failed"),
    )
}

fn path_permission_targets(
    input: &Value,
    ctx: &ToolContext,
) -> Vec<crate::permissions::PermissionTarget> {
    let Some(paths) = input.get("paths").and_then(Value::as_array) else {
        return vec![crate::permissions::PermissionTarget::category(
            ToolCategory::FileSystem,
        )];
    };

    let targets = paths
        .iter()
        .filter_map(Value::as_str)
        .map(|path| {
            crate::permissions::PermissionTarget::path_in_workdir(
                path,
                crate::permissions::PathAccess::Read,
                &ctx.working_dir,
            )
        })
        .collect::<Vec<_>>();
    if targets.is_empty() {
        vec![crate::permissions::PermissionTarget::category(
            ToolCategory::FileSystem,
        )]
    } else {
        targets
    }
}

async fn read_one_file(
    requested_path: &str,
    input: &ReadFileInput,
    ctx: &ToolContext,
) -> Result<ReadFileOutput, ToolResult> {
    let path = crate::permissions::resolve_path(requested_path, &ctx.working_dir);
    validate_regular_file(requested_path, &path, ctx).await?;

    let full_file_read = input.start_line.is_none() && input.end_line.is_none();
    if full_file_read {
        reject_large_full_file(requested_path, &path, ctx).await?;
    }

    let raw = tokio::fs::read_to_string(&path).await.map_err(|error| {
        ToolResult::error(crate::path_guidance::path_io_error(
            "Failed to read file",
            &error,
            "paths",
            requested_path,
            &path,
            &ctx.working_dir,
        ))
    })?;
    let file_hash = line_anchors::content_hash_hex(&raw);
    let split = line_anchors::split_file_text(&raw);
    let total_lines = if raw.is_empty() && !input.include_anchors {
        0
    } else {
        split.lines.len()
    };
    let (start_index, end_index) = selected_bounds(total_lines, input.start_line, input.end_line);
    let visible_lines = &split.lines[start_index..end_index];
    if let Some(message) =
        large_open_ended_selection_error(requested_path, input, visible_lines, split.newline)
    {
        return Err(contract_error(message));
    }

    ctx.tool_runtime
        .record_file_context(&ctx.session_id, &path, &raw, FileContextSource::ReadTool);
    if let Some(last_hash) = unchanged_full_read_hash(input, ctx, &path, full_file_read, &file_hash)
    {
        let display_path = canonical_display_path(&path);
        let section = render_unchanged_file_section(&display_path, &last_hash);
        return Ok(ReadFileOutput {
            section,
            entry: None,
        });
    }

    let anchors = if input.include_anchors {
        Some(reconcile_read_anchors(ctx, &path, &split.lines).map_err(ToolResult::error)?)
    } else {
        None
    };
    let lines_returned = visible_lines.len();
    let rendered = match anchors.as_deref() {
        Some(anchors) => format_anchored_lines(&split.lines, anchors, start_index, end_index),
        None => line_anchors::join_file_text(visible_lines, split.newline),
    };
    let actual_start_line =
        (lines_returned > 0).then(|| usize_to_u64(start_index.saturating_add(1)));
    let actual_end_line = (lines_returned > 0).then(|| usize_to_u64(end_index));
    let display_path = canonical_display_path(&path);
    let section = render_file_section(
        &display_path,
        actual_start_line,
        actual_end_line,
        total_lines,
        &file_hash,
        &rendered,
    );
    if full_file_read {
        ctx.tool_runtime.record_read_file_hash(
            &ctx.session_id,
            &path,
            input.include_anchors,
            file_hash.clone(),
        );
    }
    let entry = FileReadEntry {
        path: display_path,
        include_anchors: input.include_anchors,
        file_hash: file_hash.clone(),
        start_line: actual_start_line,
        end_line: actual_end_line,
        total_lines: usize_to_u64(total_lines),
        lines_returned: usize_to_u64(lines_returned),
        requested_start_line: input.start_line.map(usize_to_u64),
        requested_end_line: input.end_line.map(usize_to_u64),
        content_fingerprint: sha256_hex(section.as_bytes()),
    };

    Ok(ReadFileOutput {
        section,
        entry: Some(entry),
    })
}

async fn validate_regular_file(
    requested_path: &str,
    path: &Path,
    ctx: &ToolContext,
) -> Result<(), ToolResult> {
    if !path.exists() {
        return Err(ToolResult::error(crate::path_guidance::missing_path_error(
            "File",
            "paths",
            requested_path,
            path,
            &ctx.working_dir,
        )));
    }
    let metadata = tokio::fs::metadata(path).await.map_err(|error| {
        ToolResult::error(crate::path_guidance::path_io_error(
            "Failed to inspect file",
            &error,
            "paths",
            requested_path,
            path,
            &ctx.working_dir,
        ))
    })?;
    if !metadata.is_file() {
        return Err(ToolResult::error(format!(
            "read_file reads regular text files only; directory paths are not valid.\nRequested path: {requested_path}\nResolved path: {}\nWorking directory: {}",
            path.display(),
            ctx.working_dir.display()
        )));
    }
    Ok(())
}

async fn reject_large_full_file(
    requested_path: &str,
    path: &Path,
    ctx: &ToolContext,
) -> Result<(), ToolResult> {
    let metadata = tokio::fs::metadata(path).await.map_err(|error| {
        ToolResult::error(crate::path_guidance::path_io_error(
            "Failed to inspect file",
            &error,
            "paths",
            requested_path,
            path,
            &ctx.working_dir,
        ))
    })?;
    if metadata.len() <= MAX_FULL_FILE_READ_BYTES {
        return Ok(());
    }

    Err(contract_error(format!(
        "Full-file read rejected for {requested_path}: file is {} bytes, above the {} byte limit. Recovery: rerun read_file with start_line and/or end_line for the range you need.",
        metadata.len(),
        MAX_FULL_FILE_READ_BYTES
    )))
}

fn large_open_ended_selection_error(
    requested_path: &str,
    input: &ReadFileInput,
    visible_lines: &[String],
    newline: line_anchors::NewlineStyle,
) -> Option<String> {
    if input.end_line.is_some() {
        return None;
    }

    let selected_bytes = selected_text_bytes(visible_lines, newline);
    if selected_bytes <= MAX_FULL_FILE_READ_BYTES {
        return None;
    }

    Some(format!(
        "Open-ended read rejected for {requested_path}: selected range is {selected_bytes} bytes, above the {MAX_FULL_FILE_READ_BYTES} byte limit. Recovery: rerun read_file with both start_line and end_line for the smaller range you need."
    ))
}

fn selected_text_bytes(lines: &[String], newline: line_anchors::NewlineStyle) -> u64 {
    let line_bytes = lines
        .iter()
        .map(|line| usize_to_u64(line.len()))
        .fold(0_u64, u64::saturating_add);
    let separator_bytes = usize_to_u64(lines.len().saturating_sub(1))
        .saturating_mul(usize_to_u64(newline.as_str().len()));
    line_bytes.saturating_add(separator_bytes)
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

fn unchanged_full_read_hash(
    input: &ReadFileInput,
    ctx: &ToolContext,
    path: &Path,
    full_file_read: bool,
    file_hash: &str,
) -> Option<String> {
    if !full_file_read {
        return None;
    }
    let last_hash =
        ctx.tool_runtime
            .read_file_hash(&ctx.session_id, path, input.include_anchors)?;
    if last_hash != file_hash {
        return None;
    }
    if input.include_anchors
        && !ctx
            .tool_runtime
            .has_line_anchor_state(&ctx.session_id, path)
    {
        return None;
    }
    Some(last_hash)
}

fn reconcile_read_anchors(
    ctx: &ToolContext,
    path: &Path,
    lines: &[String],
) -> Result<Vec<String>, String> {
    ctx.tool_runtime
        .reconcile_line_anchors(&ctx.session_id, path, lines)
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

fn format_anchored_lines(
    all_lines: &[String],
    anchors: &[String],
    start_index: usize,
    end_index: usize,
) -> String {
    line_anchors::format_lines(
        &all_lines[start_index..end_index],
        &anchors[start_index..end_index],
    )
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

fn render_unchanged_file_section(path: &str, hash: &str) -> String {
    format!(
        "--- {path} ---\nUnchanged (Hash: {hash})"
    )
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

    #[test]
    fn schema_requires_non_empty_paths() {
        let schema = ReadFileTool.input_schema();

        assert_eq!(schema["required"][0], "paths");
        assert_eq!(schema["properties"]["paths"]["minItems"], 1);
        assert_eq!(schema["properties"]["start_line"]["minimum"], 1);
        assert_eq!(schema["properties"]["end_line"]["minimum"], 1);
    }

    #[test]
    fn read_file_contract_rejects_directory_paths() {
        let contract = ReadFileTool.contract();

        assert!(contract.summary.contains("regular text files"));
        assert!(contract.usage.contains("Directory paths are not valid"));
        assert!(contract.usage.contains("include_anchors=true"));
        assert!(contract.recovery.contains("read_file"));
        assert!(contract.recovery.contains("never invent anchor words"));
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
        let records = ctx.tool_runtime.drain_file_context_records(&ctx.session_id);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].source, FileContextSource::ReadTool);
        assert!(!records[0].requires_reread);
        assert_eq!(records[0].path, temp.path().join("sample.txt"));
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &temp.path().join("sample.txt"))
        );
    }

    #[tokio::test]
    async fn unchanged_full_read_suppresses_after_prior_full_read() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\nbeta\n")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let first = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;
        assert!(!first.is_error);
        let suppressed = ReadFileTool
            .execute(serde_json::json!({ "paths": ["sample.txt"] }), &ctx)
            .await;

        assert!(!suppressed.is_error);
        assert!(
            suppressed
                .content
                .contains("Unchanged")
        );
        assert!(matches!(
            suppressed.output_profile,
            ToolOutputProfile::Generic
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
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );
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
        assert!(plain_reread.content.contains("Unchanged"));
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
        for index in 0..=line_anchors::MAX_TRACKED_FILES_PER_SESSION {
            let filler = temp.path().join(format!("filler-{index}.txt"));
            ctx.tool_runtime
                .reconcile_line_anchors(&ctx.session_id, &filler, &lines)
                .expect("filler anchors should reconcile");
        }
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );

        let reread = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["sample.txt"], "include_anchors": true }),
                &ctx,
            )
            .await;

        assert!(!reread.is_error, "{}", reread.content);
        assert!(!reread.content.contains("Unchanged"));
        assert!(reread.content.contains("§alpha"));
        assert!(
            ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );
    }

    #[tokio::test]
    async fn mixed_multi_file_read_suppresses_only_unchanged_files() {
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
        assert!(mixed.content.contains("Unchanged"));
        assert!(mixed.content.contains("beta changed"));
        let ToolOutputProfile::FileRead(profile) = mixed.output_profile else {
            panic!("mixed read should keep a file-read profile for shown content");
        };
        assert_eq!(profile.files.len(), 1);
        assert_eq!(profile.files[0].path, canonical_display_path(&b));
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
    async fn full_file_over_limit_fails() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("large.txt"), "x".repeat(50 * 1024 + 1))
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(serde_json::json!({ "paths": ["large.txt"] }), &ctx)
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Full-file read rejected"));
        assert!(result.content.contains("start_line"));
        assert!(result.content.contains("end_line"));
    }

    #[tokio::test]
    async fn open_ended_range_over_limit_fails_without_recording_context() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("large.txt");
        std::fs::write(
            &path,
            (1..=8_000)
                .map(|index| format!("line {index} {}", "x".repeat(20)))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ReadFileTool
            .execute(
                serde_json::json!({ "paths": ["large.txt"], "start_line": 1 }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert_eq!(result.retry_policy, ToolRetryPolicy::ContractRejected);
        assert!(result.content.contains("Open-ended read rejected"));
        assert!(result.content.contains("both start_line and end_line"));
        assert!(
            ctx.tool_runtime
                .drain_file_context_records(&ctx.session_id)
                .is_empty()
        );
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );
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
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );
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
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );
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
        assert!(
            !ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );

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
        assert!(
            ctx.tool_runtime
                .has_line_anchor_state(&ctx.session_id, &path)
        );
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
    fn read_file_uses_presentation_labels() {
        let presentation = ReadFileTool.presentation();

        assert_eq!(presentation.labels.success.as_deref(), Some("Read file"));
        assert_eq!(
            presentation.labels.error.as_deref(),
            Some("Read file failed")
        );
    }
}
