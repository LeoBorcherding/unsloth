//! File viewport tools.

use crate::line_anchors;
use crate::tool_primitives::fs as pfs;
use crate::{
    FILE_SCROLL_LINES, FILE_SCROLL_OVERLAP_LINES, FILE_SCROLL_WINDOW_LINES, FILE_VIEWPORT_LINES,
    FileViewport, PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayLabels,
    ToolOutputProfile, ToolPresentation, ToolResult,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

pub struct OpenTool;
pub struct OpenEntireFileTool;
pub struct ScrollDownTool;
pub struct ScrollUpTool;

#[async_trait]
impl Tool for OpenTool {
    fn name(&self) -> &str {
        crate::tool_names::OPEN
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileOpen
    }

    fn presentation(&self) -> ToolPresentation {
        file_view_presentation()
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Open a 100-line viewport into a regular text file. Directory paths are not valid."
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
                "file_path": { "type": "string", "description": open_file_path_description() },
                "line_number": { "type": "integer", "description": "Optional 1-based line number for the first visible line. Defaults to 1." },
                "include_anchors": { "type": "boolean", "description": "When true, return Anchor§line output for use with edit_file instead of numeric line prefixes.", "default": false }
            },
            "required": ["file_path"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Open a 100-line viewport into a regular text file.",
            "Use open only when you already have a concrete regular file path. Do not pass directory paths. It returns exactly one viewport starting at line_number or line 1 and records that viewport for scroll_down and scroll_up. Set include_anchors=true when you intend to use edit_file; anchored output uses Anchor§line and does not include numeric prefixes.",
            &[
                r#"{"file_path":"crates/mimir-cli/src/app/mod.rs","line_number":120}"#,
                r#"{"file_path":"src/lib.rs","include_anchors":true}"#,
            ],
            "If the path is missing, copy an exact path from search results and retry. If you need nearby context, call scroll_down or scroll_up instead of opening a broad range. Before edit_file, reopen the needed range with include_anchors=true.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            file_path: String,
            line_number: Option<usize>,
            #[serde(default)]
            include_anchors: bool,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };
        let start_line = input.line_number.unwrap_or(1).max(1);
        open_file_view(
            &input.file_path,
            start_line,
            FILE_VIEWPORT_LINES,
            ctx,
            true,
            None,
            input.include_anchors,
        )
        .await
    }
}

#[async_trait]
impl Tool for OpenEntireFileTool {
    fn name(&self) -> &str {
        crate::tool_names::OPEN_ENTIRE_FILE
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileOpen
    }

    fn presentation(&self) -> ToolPresentation {
        entire_file_presentation()
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Request an entire regular text file from disk. Directory paths are not valid. Model-visible output is still bounded and may be compacted."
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
                "file_path": { "type": "string", "description": open_file_path_description() },
                "include_anchors": { "type": "boolean", "description": "When true, return Anchor§line output for use with edit_file instead of numeric line prefixes.", "default": false }
            },
            "required": ["file_path"]
        })
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Open an entire regular text file as an exceptional full-file read.",
            "Use open_entire_file only when the full regular file is genuinely required, such as reviewing a short file or preserving exact generated output. It requests the whole file from disk, but model-visible output is bounded by the 500-line pre-context cap and may be compacted. Do not pass directory paths. Set include_anchors=true only when you need every line addressable by edit_file. Prefer open plus scroll_down/scroll_up for normal investigation.",
            &[
                r#"{"file_path":"crates/cersei-tools/src/submit_plan.rs"}"#,
                r#"{"file_path":"src/lib.rs","include_anchors":true}"#,
            ],
            "If output is compacted or capped, do not claim you inspected the file; use open at the exact line range you still need. Before edit_file, reopen the affected range with include_anchors=true.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            file_path: String,
            #[serde(default)]
            include_anchors: bool,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };
        open_file_view(
            &input.file_path,
            1,
            0,
            ctx,
            true,
            Some("Full-file reads are costly; prefer open plus scroll tools for normal investigation."),
            input.include_anchors,
        )
        .await
    }
}

#[async_trait]
impl Tool for ScrollDownTool {
    fn name(&self) -> &str {
        crate::tool_names::SCROLL_DOWN
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileOpen
    }

    fn presentation(&self) -> ToolPresentation {
        scroll_down_presentation()
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Scroll down in the current file, returning about 300 new lines plus overlap."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn permission_targets(
        &self,
        _input: &Value,
        ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        viewport_permission_targets(ctx)
    }

    fn input_schema(&self) -> Value {
        empty_scroll_schema()
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Scroll down in the current file, returning about 300 new lines plus overlap.",
            "Use scroll_down after open or open_entire_file when the next needed context is lower in the same file. It does not accept a file_path; it uses the current file viewport and repeats a small overlap from the previous viewport.",
            &[r"{}"],
            "If no file is open, call open with an exact file_path first. If you need a specific distant line, call open with line_number.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        if let Err(e) = serde_json::from_value::<EmptyInput>(input) {
            return ToolResult::error(format!("Invalid input: {e}"));
        }
        scroll_file_view(ctx, ScrollDirection::Down).await
    }
}

#[async_trait]
impl Tool for ScrollUpTool {
    fn name(&self) -> &str {
        crate::tool_names::SCROLL_UP
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::FileOpen
    }

    fn presentation(&self) -> ToolPresentation {
        scroll_up_presentation()
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Scroll up in the current file, returning about 300 previous lines plus overlap."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::FileSystem
    }

    fn permission_targets(
        &self,
        _input: &Value,
        ctx: &ToolContext,
    ) -> Vec<crate::permissions::PermissionTarget> {
        viewport_permission_targets(ctx)
    }

    fn input_schema(&self) -> Value {
        empty_scroll_schema()
    }

    fn contract(&self) -> crate::ToolContract {
        crate::explicit_contract(
            self,
            "Scroll up in the current file, returning about 300 previous lines plus overlap.",
            "Use scroll_up after open or open_entire_file when the previous needed context is higher in the same file. It does not accept a file_path; it uses the current file viewport and repeats a small overlap from the previous viewport.",
            &[r"{}"],
            "If no file is open, call open with an exact file_path first. If you need a specific distant line, call open with line_number.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        if let Err(e) = serde_json::from_value::<EmptyInput>(input) {
            return ToolResult::error(format!("Invalid input: {e}"));
        }
        scroll_file_view(ctx, ScrollDirection::Up).await
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyInput {}

#[derive(Debug, Clone, Copy)]
enum ScrollDirection {
    Down,
    Up,
}

fn file_view_presentation() -> ToolPresentation {
    ToolPresentation::new(crate::ToolDisplayKind::FileOpen).with_labels(
        ToolDisplayLabels::new()
            .running("Opening file")
            .success("Opened file")
            .error("File open failed"),
    )
}

fn entire_file_presentation() -> ToolPresentation {
    ToolPresentation::new(crate::ToolDisplayKind::FileOpen).with_labels(
        ToolDisplayLabels::new()
            .running("Opening entire file")
            .success("Opened entire file")
            .error("Full-file open failed"),
    )
}

fn scroll_down_presentation() -> ToolPresentation {
    ToolPresentation::new(crate::ToolDisplayKind::FileOpen).with_labels(
        ToolDisplayLabels::new()
            .running("Scrolling down")
            .success("Scrolled down")
            .error("Scroll down failed"),
    )
}

fn scroll_up_presentation() -> ToolPresentation {
    ToolPresentation::new(crate::ToolDisplayKind::FileOpen).with_labels(
        ToolDisplayLabels::new()
            .running("Scrolling up")
            .success("Scrolled up")
            .error("Scroll up failed"),
    )
}

fn path_permission_targets(
    input: &Value,
    ctx: &ToolContext,
) -> Vec<crate::permissions::PermissionTarget> {
    input.get("file_path").and_then(Value::as_str).map_or_else(
        || {
            vec![crate::permissions::PermissionTarget::category(
                ToolCategory::FileSystem,
            )]
        },
        |path| {
            vec![crate::permissions::PermissionTarget::path_in_workdir(
                path,
                crate::permissions::PathAccess::Read,
                &ctx.working_dir,
            )]
        },
    )
}

fn open_file_path_description() -> &'static str {
    "Workspace-relative path to a regular text file preferred, for example crates/foo/src/lib.rs. Absolute paths are also accepted. Directory paths are not valid."
}

fn viewport_permission_targets(ctx: &ToolContext) -> Vec<crate::permissions::PermissionTarget> {
    ctx.tool_runtime.file_viewport(&ctx.session_id).map_or_else(
        || {
            vec![crate::permissions::PermissionTarget::category(
                ToolCategory::FileSystem,
            )]
        },
        |viewport| {
            vec![crate::permissions::PermissionTarget::path_in_workdir(
                &viewport.path,
                crate::permissions::PathAccess::Read,
                &ctx.working_dir,
            )]
        },
    )
}

fn empty_scroll_schema() -> Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {}
    })
}

async fn scroll_file_view(ctx: &ToolContext, direction: ScrollDirection) -> ToolResult {
    let Some(viewport) = ctx.tool_runtime.file_viewport(&ctx.session_id) else {
        return ToolResult::error(
            "No file is open. Call open with a file_path before using scroll_down or scroll_up.",
        );
    };
    let (start_line, limit) = scrolled_window(&viewport, direction);
    open_file_view(
        &viewport.path,
        start_line,
        limit,
        ctx,
        true,
        None,
        viewport.include_anchors,
    )
    .await
}

fn scrolled_window(viewport: &FileViewport, direction: ScrollDirection) -> (usize, usize) {
    match direction {
        ScrollDirection::Down => {
            let Some(current_end_line) = viewport_end_line(viewport) else {
                return (viewport.start_line, FILE_SCROLL_WINDOW_LINES);
            };
            if current_end_line >= viewport.total_lines {
                bottom_viewport_window(viewport, current_end_line)
            } else {
                (
                    current_end_line
                        .saturating_sub(FILE_SCROLL_OVERLAP_LINES.saturating_sub(1))
                        .max(1),
                    FILE_SCROLL_WINDOW_LINES,
                )
            }
        }
        ScrollDirection::Up => {
            if viewport.start_line <= 1 {
                (viewport.start_line, same_viewport_limit(viewport))
            } else {
                (
                    viewport.start_line.saturating_sub(FILE_SCROLL_LINES).max(1),
                    FILE_SCROLL_WINDOW_LINES,
                )
            }
        }
    }
}

fn bottom_viewport_window(viewport: &FileViewport, current_end_line: usize) -> (usize, usize) {
    let limit = same_viewport_limit(viewport);
    (
        current_end_line
            .saturating_sub(limit.saturating_sub(1))
            .max(1),
        limit,
    )
}

fn viewport_end_line(viewport: &FileViewport) -> Option<usize> {
    (viewport.lines_returned > 0).then(|| {
        viewport
            .start_line
            .saturating_add(viewport.lines_returned - 1)
    })
}

fn same_viewport_limit(viewport: &FileViewport) -> usize {
    if viewport.lines_returned == 0 {
        FILE_SCROLL_WINDOW_LINES
    } else {
        viewport.lines_returned.min(FILE_SCROLL_WINDOW_LINES)
    }
}

async fn open_file_view(
    requested_path: &str,
    start_line: usize,
    limit: usize,
    ctx: &ToolContext,
    record_viewport: bool,
    model_guidance: Option<&str>,
    include_anchors: bool,
) -> ToolResult {
    let path = crate::permissions::resolve_path(requested_path, &ctx.working_dir);
    if !path.exists() {
        return ToolResult::error(crate::path_guidance::missing_path_error(
            "File",
            "file_path",
            requested_path,
            &path,
            &ctx.working_dir,
        ));
    }
    if path.is_dir() {
        return ToolResult::error(format!(
            "File open tools read regular files only; directory paths are not valid.\nRequested file_path: {requested_path}\nResolved path: {}\nWorking directory: {}",
            path.display(),
            ctx.working_dir.display()
        ));
    }

    let offset = start_line.saturating_sub(1);
    if include_anchors {
        return open_anchored_file_view(
            requested_path,
            &path,
            offset,
            limit,
            ctx,
            record_viewport,
            model_guidance,
        )
        .await;
    }

    match pfs::read_file(&path, offset, limit).await {
        Ok(fc) => {
            let actual_start_line = (fc.lines_returned > 0)
                .then(|| u64::try_from(fc.offset.saturating_add(1)).unwrap_or(u64::MAX));
            let actual_end_line = (fc.lines_returned > 0).then(|| {
                u64::try_from(fc.offset.saturating_add(fc.lines_returned)).unwrap_or(u64::MAX)
            });
            if record_viewport {
                let viewport_start = usize::try_from(actual_start_line.unwrap_or(1)).unwrap_or(1);
                ctx.tool_runtime.set_file_viewport(
                    &ctx.session_id,
                    FileViewport {
                        path: fc.path.clone(),
                        start_line: viewport_start,
                        total_lines: fc.total_lines,
                        lines_returned: fc.lines_returned,
                        include_anchors,
                    },
                );
            }
            let mut result =
                ToolResult::success(fc.content).with_output_profile(ToolOutputProfile::FileRead {
                    path: fc.path,
                    anchors: Some(false),
                    start_line: actual_start_line,
                    end_line: actual_end_line,
                    total_lines: Some(u64::try_from(fc.total_lines).unwrap_or(u64::MAX)),
                    lines_returned: Some(u64::try_from(fc.lines_returned).unwrap_or(u64::MAX)),
                    requested_offset: Some(u64::try_from(offset).unwrap_or(u64::MAX)),
                    requested_limit: Some(u64::try_from(limit).unwrap_or(u64::MAX)),
                });
            if let Some(guidance) = model_guidance {
                result = result.with_model_guidance(guidance);
            }
            result
        }
        Err(e) => ToolResult::error(crate::path_guidance::path_io_error(
            "Failed to open file",
            &e,
            "file_path",
            requested_path,
            &path,
            &ctx.working_dir,
        )),
    }
}

async fn open_anchored_file_view(
    requested_path: &str,
    path: &std::path::Path,
    offset: usize,
    limit: usize,
    ctx: &ToolContext,
    record_viewport: bool,
    model_guidance: Option<&str>,
) -> ToolResult {
    let raw = match tokio::fs::read_to_string(path).await {
        Ok(raw) => raw,
        Err(e) => {
            return ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to open file",
                &e,
                "file_path",
                requested_path,
                path,
                &ctx.working_dir,
            ));
        }
    };
    let split = line_anchors::split_file_text(&raw);
    let total_lines = split.lines.len();
    let anchors = match ctx
        .tool_runtime
        .reconcile_line_anchors(&ctx.session_id, path, &split.lines)
    {
        Ok(anchors) => anchors,
        Err(line_anchors::AnchorStateError::MassiveFile { line_count }) => {
            return ToolResult::error(format!(
                "Anchored mode is unavailable for {requested_path}: file has {line_count} lines, above the {} line limit.\nRecovery: open a smaller range with include_anchors=true before edit_file, or use replace_symbol for whole-symbol source edits.",
                line_anchors::MAX_TRACKED_LINES
            ));
        }
    };

    let end = if limit == 0 {
        total_lines
    } else {
        offset.saturating_add(limit).min(total_lines)
    };
    let bounded_offset = offset.min(total_lines);
    let visible_lines = &split.lines[bounded_offset..end];
    let visible_anchors = &anchors[bounded_offset..end];
    let lines_returned = visible_lines.len();
    let actual_start_line =
        (lines_returned > 0).then(|| u64::try_from(bounded_offset + 1).unwrap_or(u64::MAX));
    let actual_end_line = (lines_returned > 0)
        .then(|| u64::try_from(bounded_offset + lines_returned).unwrap_or(u64::MAX));

    if record_viewport {
        let viewport_start = usize::try_from(actual_start_line.unwrap_or(1)).unwrap_or(1);
        ctx.tool_runtime.set_file_viewport(
            &ctx.session_id,
            FileViewport {
                path: path.display().to_string(),
                start_line: viewport_start,
                total_lines,
                lines_returned,
                include_anchors: true,
            },
        );
    }

    let mut result =
        ToolResult::success(line_anchors::format_lines(visible_lines, visible_anchors))
            .with_output_profile(ToolOutputProfile::FileRead {
                path: path.display().to_string(),
                anchors: Some(true),
                start_line: actual_start_line,
                end_line: actual_end_line,
                total_lines: Some(u64::try_from(total_lines).unwrap_or(u64::MAX)),
                lines_returned: Some(u64::try_from(lines_returned).unwrap_or(u64::MAX)),
                requested_offset: Some(u64::try_from(offset).unwrap_or(u64::MAX)),
                requested_limit: Some(u64::try_from(limit).unwrap_or(u64::MAX)),
            });
    if let Some(guidance) = model_guidance {
        result = result.with_model_guidance(guidance);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCROLL_WINDOW_LINES_U64: u64 = FILE_SCROLL_WINDOW_LINES as u64;

    #[test]
    fn schema_prefers_workspace_relative_paths() {
        let schema = OpenTool.input_schema();
        let description = schema["properties"]["file_path"]["description"]
            .as_str()
            .expect("file_path description should be a string");

        assert!(description.contains("Workspace-relative path to a regular text file preferred"));
        assert!(description.contains("Absolute paths are also accepted"));
        assert!(description.contains("Directory paths are not valid"));
    }

    #[test]
    fn open_contract_rejects_directory_paths() {
        let open_contract = OpenTool.contract();
        let entire_contract = OpenEntireFileTool.contract();

        assert!(open_contract.summary.contains("regular text file"));
        assert!(open_contract.usage.contains("Do not pass directory paths"));
        assert!(entire_contract.summary.contains("regular text file"));
        assert!(entire_contract.usage.contains("500-line pre-context cap"));
        assert!(
            entire_contract
                .usage
                .contains("Do not pass directory paths")
        );
    }

    #[tokio::test]
    async fn missing_file_error_guides_exact_path_retry() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = OpenTool
            .execute(
                serde_json::json!({ "file_path": "crates/cerei/src/lib.rs" }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("Requested file_path: crates/cerei/src/lib.rs")
        );
        assert!(result.content.contains("Working directory:"));
        assert!(result.content.contains("copy the exact returned path"));
    }

    #[tokio::test]
    async fn directory_path_reports_file_only_error() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::create_dir(temp.path().join("src")).expect("fixture directory should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let result = OpenTool
            .execute(serde_json::json!({ "file_path": "src" }), &ctx)
            .await;

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("File open tools read regular files only")
        );
        assert!(result.content.contains("directory paths are not valid"));
        assert!(result.content.contains("Requested file_path: src"));
        assert!(result.content.contains("Resolved path:"));
        assert!(result.content.contains("Working directory:"));
    }

    #[tokio::test]
    async fn open_output_profile_includes_visible_range_metadata() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("big-file.ts"),
            (1..=10)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = OpenTool
            .execute(
                serde_json::json!({
                    "file_path": "big-file.ts",
                    "line_number": 3
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(3),
                end_line: Some(10),
                total_lines: Some(10),
                lines_returned: Some(8),
                requested_offset: Some(2),
                requested_limit: Some(100),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn open_defaults_to_first_hundred_lines() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("long.txt"),
            (1..=150)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = OpenTool
            .execute(serde_json::json!({ "file_path": "long.txt" }), &ctx)
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("1  line 1"));
        assert!(result.content.contains("100  line 100"));
        assert!(!result.content.contains("101  line 101"));
    }

    #[tokio::test]
    async fn anchored_open_outputs_anchor_prefixed_lines() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("sample.txt"), "alpha\nbeta\ngamma")
            .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = OpenTool
            .execute(
                serde_json::json!({
                    "file_path": "sample.txt",
                    "line_number": 2,
                    "include_anchors": true
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(!result.content.contains("2  beta"));
        assert!(result.content.contains("§beta"));
        assert!(result.content.contains("§gamma"));
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::FileRead {
                anchors: Some(true),
                start_line: Some(2),
                end_line: Some(3),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn scroll_preserves_anchored_mode() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("long.txt"),
            (1..=700)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let open = OpenTool
            .execute(
                serde_json::json!({
                    "file_path": "long.txt",
                    "include_anchors": true
                }),
                &ctx,
            )
            .await;
        assert!(!open.is_error);

        let down = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;

        assert!(!down.is_error);
        assert!(!down.content.contains("91  line 91"));
        assert!(down.content.contains("§line 91"));
        assert!(down.content.contains("§line 400"));
        assert_eq!(down.content.lines().count(), FILE_SCROLL_WINDOW_LINES);
        assert!(matches!(
            down.output_profile,
            ToolOutputProfile::FileRead {
                anchors: Some(true),
                start_line: Some(91),
                end_line: Some(400),
                lines_returned: Some(SCROLL_WINDOW_LINES_U64),
                requested_limit: Some(SCROLL_WINDOW_LINES_U64),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn scroll_down_returns_three_hundred_new_lines_with_overlap() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("long.txt"),
            (1..=700)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let open = OpenTool
            .execute(serde_json::json!({ "file_path": "long.txt" }), &ctx)
            .await;
        assert!(!open.is_error);

        let down = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;
        assert!(!down.is_error);
        assert!(down.content.contains("91  line 91"));
        assert!(down.content.contains("100  line 100"));
        assert!(down.content.contains("101  line 101"));
        assert!(down.content.contains("400  line 400"));
        assert!(!down.content.contains("90  line 90"));
        assert!(!down.content.contains("401  line 401"));
        assert_eq!(down.content.lines().count(), FILE_SCROLL_WINDOW_LINES);
        assert!(matches!(
            down.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(91),
                end_line: Some(400),
                lines_returned: Some(SCROLL_WINDOW_LINES_U64),
                requested_limit: Some(SCROLL_WINDOW_LINES_U64),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn consecutive_scrolls_preserve_overlap() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("long.txt"),
            (1..=900)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let open = OpenTool
            .execute(serde_json::json!({ "file_path": "long.txt" }), &ctx)
            .await;
        assert!(!open.is_error);

        let first_down = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;
        assert!(!first_down.is_error);
        let second_down = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;
        assert!(!second_down.is_error);

        let up = ScrollUpTool.execute(serde_json::json!({}), &ctx).await;
        assert!(!up.is_error);
        assert!(up.content.contains("91  line 91"));
        assert!(up.content.contains("400  line 400"));
        assert!(!up.content.contains("90  line 90"));
        assert!(!up.content.contains("401  line 401"));
        assert_eq!(up.content.lines().count(), FILE_SCROLL_WINDOW_LINES);
        assert!(matches!(
            second_down.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(391),
                end_line: Some(700),
                lines_returned: Some(SCROLL_WINDOW_LINES_U64),
                requested_limit: Some(SCROLL_WINDOW_LINES_U64),
                ..
            }
        ));
        assert!(matches!(
            up.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(91),
                end_line: Some(400),
                lines_returned: Some(SCROLL_WINDOW_LINES_U64),
                requested_limit: Some(SCROLL_WINDOW_LINES_U64),
                ..
            }
        ));
    }

    #[test]
    fn scroll_tools_use_scroll_presentation_labels() {
        let down = ScrollDownTool.presentation();
        assert_eq!(down.labels.running.as_deref(), Some("Scrolling down"));
        assert_eq!(down.labels.success.as_deref(), Some("Scrolled down"));
        assert_eq!(down.labels.error.as_deref(), Some("Scroll down failed"));

        let up = ScrollUpTool.presentation();
        assert_eq!(up.labels.running.as_deref(), Some("Scrolling up"));
        assert_eq!(up.labels.success.as_deref(), Some("Scrolled up"));
        assert_eq!(up.labels.error.as_deref(), Some("Scroll up failed"));
    }

    #[tokio::test]
    async fn scroll_down_from_tail_viewport_does_not_move_upward() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("long.txt"),
            (1..=550)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let open = OpenTool
            .execute(
                serde_json::json!({ "file_path": "long.txt", "line_number": 500 }),
                &ctx,
            )
            .await;
        assert!(!open.is_error);

        let down = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;

        assert!(!down.is_error);
        assert!(down.content.contains("500  line 500"));
        assert!(!down.content.contains("451  line 451"));
    }

    #[tokio::test]
    async fn scroll_down_after_full_file_open_replays_bounded_tail_window() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("medium.txt"),
            (1..=473)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let open = OpenEntireFileTool
            .execute(serde_json::json!({ "file_path": "medium.txt" }), &ctx)
            .await;
        assert!(!open.is_error);

        let down = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;

        assert!(!down.is_error);
        assert!(down.content.contains("164  line 164"));
        assert!(down.content.contains("473  line 473"));
        assert!(!down.content.contains("163  line 163"));
        assert_eq!(down.content.lines().count(), FILE_SCROLL_WINDOW_LINES);
        assert!(matches!(
            down.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(164),
                end_line: Some(473),
                lines_returned: Some(SCROLL_WINDOW_LINES_U64),
                requested_limit: Some(SCROLL_WINDOW_LINES_U64),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn scroll_without_open_fails_with_recovery_guidance() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = ScrollDownTool.execute(serde_json::json!({}), &ctx).await;

        assert!(result.is_error);
        assert!(result.content.contains("No file is open"));
        assert!(result.content.contains("Call open"));
    }

    #[tokio::test]
    async fn open_entire_file_outputs_full_file_profile() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            temp.path().join("small.txt"),
            (1..=10)
                .map(|index| format!("line {index}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .expect("fixture file should be written");
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());

        let result = OpenEntireFileTool
            .execute(serde_json::json!({ "file_path": "small.txt" }), &ctx)
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("1  line 1"));
        assert!(result.content.contains("10  line 10"));
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::FileRead {
                start_line: Some(1),
                end_line: Some(10),
                total_lines: Some(10),
                lines_returned: Some(10),
                requested_offset: Some(0),
                requested_limit: Some(0),
                ..
            }
        ));
        assert!(
            result
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("Full-file reads are costly"))
        );
    }

    #[test]
    fn open_entire_file_uses_full_file_presentation_labels() {
        let presentation = OpenEntireFileTool.presentation();

        assert_eq!(
            presentation.labels.running.as_deref(),
            Some("Opening entire file")
        );
        assert_eq!(
            presentation.labels.success.as_deref(),
            Some("Opened entire file")
        );
        assert_eq!(
            presentation.labels.error.as_deref(),
            Some("Full-file open failed")
        );
    }
}
