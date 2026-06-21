use std::path::Path;

use cersei_tools::{
    ToolContext, ToolDisplayKind, ToolDisplayLabels, ToolPresentation, ToolResult, ToolRetryPolicy,
};

use super::tool_state::ToolExecutionState;

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

pub(super) fn read_before_edit_preflight(
    files_read: &std::collections::HashSet<String>,
    tool_ctx: &ToolContext,
    tool_name: &str,
    tool_input: &serde_json::Value,
) -> Option<ToolResult> {
    let working_dir = &tool_ctx.working_dir;
    if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT_FILE) {
        return anchored_read_before_edit_preflight(tool_ctx, tool_input);
    }
    if !tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT) {
        return None;
    }

    let path = tool_input
        .get("file_path")
        .and_then(serde_json::Value::as_str)?;
    let path_key = tool_path_key(path, working_dir);
    if files_read.contains(&path_key) {
        return None;
    }

    let resolved_path = cersei_tools::permissions::resolve_path(path, working_dir);
    resolved_path.exists().then(|| {
        ToolResult::error(format!("open {path} before editing it."))
            .with_retry_policy(ToolRetryPolicy::ContractRejected)
            .with_model_guidance(format!(
                "Call open on `{path}` before retrying search_replace. Do not retry the same search_replace call unchanged."
            ))
            .with_presentation(
                ToolPresentation::new(ToolDisplayKind::FileChange)
                    .with_labels(ToolDisplayLabels::new().error("search_replace needs a read first"))
                    .with_summary(path),
            )
    })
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
                "Call open on `{path}` with include_anchors=true before retrying edit_file. Do not retry the same edit_file call unchanged."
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
        && let Some(path) = tool_input
            .get("file_path")
            .and_then(serde_json::Value::as_str)
    {
        state
            .files_read
            .insert(tool_path_key(path, &state.tool_ctx.working_dir));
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
            append_model_guidance(
                result,
                format!(
                    "Tool '{tool_name}' failed {count} time(s). {remaining} attempts remaining. Analyze the error and try a different approach."
                ),
            );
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

fn tool_error_count_key(
    tool_name: &str,
    tool_input: &serde_json::Value,
    working_dir: &Path,
) -> String {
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

pub(super) fn tool_path_key(path: &str, working_dir: &Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}
