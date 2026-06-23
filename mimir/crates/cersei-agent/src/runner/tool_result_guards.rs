use std::path::Path;

use cersei_tools::{
    ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolOutputProfile, ToolPresentation,
    ToolResult, ToolRetryPolicy,
};

use super::tool_state::ToolExecutionState;

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

pub(super) fn read_before_edit_preflight(
    _files_read: &std::collections::HashSet<String>,
    tool_ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<ToolResult> {
    if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT_FILE) {
        return anchored_read_before_edit_preflight(tool_ctx, tool_input);
    }
    None
}

fn anchored_read_before_edit_preflight(
    tool_ctx: &ToolContext,
    tool_input: &serde_json::Value,
) -> Option<ToolResult> {
    let files = tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)?;
    for file in files {
        let Some(path) = file.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let resolved_path = cersei_tools::permissions::resolve_path(path, &tool_ctx.working_dir);
        if !resolved_path.exists() {
            continue;
        }
        if tool_ctx
            .tool_runtime
            .has_line_anchor_state(&tool_ctx.session_id, &resolved_path)
        {
            continue;
        }
        return Some(
            ToolResult::error(format!(
                "open {path} with include_anchors=true before using edit_file."
            ))
            .with_retry_policy(ToolRetryPolicy::ContractRejected)
            .with_model_guidance(format!(
                "Call open on `{path}` with include_anchors=true before retrying edit_file. Do not retry the same edit_file call unchanged; once anchors are current, batch only independent non-overlapping edits you are confident about."
            ))
            .with_presentation(
                ToolPresentation::new(ToolDisplayKind::FileChange)
                    .with_labels(ToolDisplayLabels::new().error("edit_file needs anchored read first"))
                    .with_summary(path),
            ),
        );
    }
    None
}

pub(super) fn record_read_before_edit_observation(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &ToolResult,
) {
    if result.is_error {
        return;
    }

    if is_file_open_tool(tool_name)
        && tool_input
            .get("include_anchors")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        && let ToolOutputProfile::FileRead {
            path,
            anchors: Some(true),
            ..
        } = &result.output_profile
    {
        let resolved = cersei_tools::permissions::resolve_path(path, &state.tool_ctx.working_dir);
        let resolved_key = resolved.to_string_lossy();
        state.files_read.insert(tool_path_key(
            resolved_key.as_ref(),
            &state.tool_ctx.working_dir,
        ));
    }
}

fn is_file_open_tool(tool_name: &str) -> bool {
    tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::OPEN)
        || tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::OPEN_ENTIRE_FILE)
}

pub(super) fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if !result.is_error {
        state.tool_error_counts.remove(&key);
        return;
    }

    match result.retry_policy {
        ToolRetryPolicy::Retryable => {
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            let remaining = MAX_TOOL_ERRORS_PER_TOOL.saturating_sub(*count);
            let guidance = if is_file_open_tool(tool_name) && *count >= 2 {
                format!(
                    "Tool '{tool_name}' failed {count} time(s) with the same file_path. {remaining} attempts remaining. Do not retry this exact file_path again; correct the path before calling '{tool_name}' again."
                )
            } else {
                format!(
                    "Tool '{tool_name}' failed {count} time(s). {remaining} attempts remaining. Analyze the error and try a different approach."
                )
            };
            append_model_guidance(result, guidance);
        }
        ToolRetryPolicy::ContractRejected
            if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT_FILE) =>
        {
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' rejected the call contract {count} time(s). Use corrected arguments or refresh anchors; do not retry the same call unchanged."
                ),
            );
            if *count >= 2 {
                append_model_guidance(
                    result,
                    edit_file_recovery_guidance(tool_input, result, *count, &state.tool_ctx),
                );
            }
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' rejected the call contract. Use the tool's requested prerequisite or corrected arguments; do not retry the same call unchanged."
                ),
            );
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' is unavailable in the current mode or policy. Use a visible allowed tool instead."
                ),
            );
        }
    }
}

fn append_model_guidance(result: &mut ToolResult, guidance: String) {
    result.model_guidance = match result.model_guidance.take() {
        Some(existing) if !existing.trim().is_empty() => Some(format!("{existing}\n{guidance}")),
        _ => Some(guidance),
    };
}

fn edit_file_recovery_guidance(
    tool_input: &serde_json::Value,
    result: &ToolResult,
    count: u32,
    tool_ctx: &ToolContext,
) -> String {
    if edit_file_shape_is_bad(tool_input) {
        return format!(
            "Repeated malformed edit_file call ({count} failures). Required JSON shape: {{\"files\":[{{\"path\":\"src/lib.rs\",\"edits\":[{{\"edit_type\":\"replace\",\"anchor\":\"Beacon§old line\",\"end_anchor\":\"Beacon§old line\",\"text\":\"new line\"}}]}}]}}. The top-level `files` value must be an array, each file must include `path`, and each edit must include `edit_type`, `anchor`, and `text`."
        );
    }

    if edit_file_anchor_schema_is_bad(tool_input, result) {
        return "Repeated edit_file anchor/schema failure. Anchors and end_anchor must each be exactly one full Anchor§line from the latest anchored read. For a full rewrite, use write_to_file with complete final content; otherwise split the work into smaller anchored edits."
            .to_string();
    }

    if edit_file_anchor_state_is_missing(tool_input, result, tool_ctx) {
        return "Repeated edit_file anchor failure. Reopen the affected file or exact range with open(..., include_anchors=true) before retrying edit_file so the model has the latest anchors."
            .to_string();
    }

    "Repeated edit_file contract failure. Reopen the latest affected range with include_anchors=true, then retry with smaller non-overlapping edits or use write_to_file for a complete file rewrite."
        .to_string()
}

fn edit_file_shape_is_bad(tool_input: &serde_json::Value) -> bool {
    let Some(files) = tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)
    else {
        return true;
    };
    files.iter().any(|file| {
        file.get("path")
            .and_then(serde_json::Value::as_str)
            .is_none()
            || file
                .get("edits")
                .and_then(serde_json::Value::as_array)
                .is_none()
    })
}

fn edit_file_anchor_state_is_missing(
    tool_input: &serde_json::Value,
    result: &ToolResult,
    tool_ctx: &ToolContext,
) -> bool {
    let content = result.content.to_lowercase();
    if content.contains("missing anchored read")
        || content.contains("include_anchors=true")
        || content.contains("not found in the file")
        || content.contains("line content does not match")
    {
        return true;
    }

    edit_file_paths(tool_input).any(|path| {
        let resolved = cersei_tools::permissions::resolve_path(&path, &tool_ctx.working_dir);
        !tool_ctx
            .tool_runtime
            .has_line_anchor_state(&tool_ctx.session_id, &resolved)
    })
}

fn edit_file_anchor_schema_is_bad(tool_input: &serde_json::Value, result: &ToolResult) -> bool {
    let content = result.content.to_lowercase();
    content.contains("anchor is invalid")
        || content.contains("missing delimiter")
        || content.contains("contains a newline")
        || content.contains("invalid type")
        || edit_file_anchor_values(tool_input).any(|anchor| anchor.contains(['\n', '\r']))
}

fn edit_file_paths(tool_input: &serde_json::Value) -> impl Iterator<Item = String> + '_ {
    tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| file.get("path").and_then(serde_json::Value::as_str))
        .map(ToString::to_string)
}

fn edit_file_anchor_values(tool_input: &serde_json::Value) -> impl Iterator<Item = String> + '_ {
    tool_input
        .get("files")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| file.get("edits").and_then(serde_json::Value::as_array))
        .flatten()
        .flat_map(|edit| {
            ["anchor", "end_anchor"]
                .into_iter()
                .filter_map(|field| edit.get(field).and_then(serde_json::Value::as_str))
        })
        .map(ToString::to_string)
}

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &Path,
) -> String {
    if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT_FILE)
        && let Some(paths) = edit_file_input_paths_key(tool_input, working_dir)
    {
        return format!("{tool_name}:paths:{paths}:input:{tool_input}");
    }

    if let Some(path) = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(serde_json::Value::as_str)
    {
        return format!("{tool_name}:path:{}", tool_path_key(path, working_dir));
    }

    let input = serde_json::to_string(tool_input).unwrap_or_else(|_| tool_input.to_string());
    format!("{tool_name}:input:{input}")
}

fn edit_file_input_paths_key(tool_input: &serde_json::Value, working_dir: &Path) -> Option<String> {
    let files = tool_input.get("files")?.as_array()?;
    let mut paths = files
        .iter()
        .filter_map(|file| file.get("path").and_then(serde_json::Value::as_str))
        .map(|path| tool_path_key(path, working_dir))
        .collect::<Vec<_>>();
    if paths.is_empty() {
        return None;
    }
    paths.sort();
    Some(paths.join("|"))
}

pub(super) fn tool_path_key(path: &str, working_dir: &Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}
