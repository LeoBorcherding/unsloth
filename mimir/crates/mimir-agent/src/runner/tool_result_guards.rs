use std::path::Path;

use mimir_tools::{ToolResult, ToolResultState, ToolRetryPolicy};

use super::tool_state::ToolExecutionState;

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

#[cfg(test)]
pub(super) fn record_visible_anchor_observation(
    state: &mut ToolExecutionState,
    tool_call_id: &str,
    tool_name: &str,
    result: &ToolResult,
    visible_content: &str,
) {
    state.context_ledger.ingest_visible_tool_result(
        tool_call_id,
        tool_name,
        result,
        visible_content,
        &state.tool_ctx.working_dir,
    );
}

fn is_file_read_tool(tool_name: &str) -> bool {
    tool_name == mimir_tools::tool_names::READ_FILE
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
            let guidance = if is_file_read_tool(tool_name) && *count >= 2 {
                format!(
                    "Tool '{tool_name}' failed {count} time(s) with the same paths/range. {remaining} attempts remaining. Do not retry this exact paths/range again; correct the path set or line range before calling '{tool_name}' again."
                )
            } else {
                format!(
                    "Tool '{tool_name}' failed {count} time(s). {remaining} attempts remaining. Analyze the error and try a different approach."
                )
            };
            append_model_guidance(result, guidance);
        }
        ToolRetryPolicy::ContractRejected if tool_name == mimir_tools::tool_names::EDIT_FILE => {
            let malformed_shape = edit_file_shape_is_bad(tool_input);
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            if malformed_shape {
                append_model_guidance(
                    result,
                    format!(
                        "Malformed edit_file argument shape ({count} failure(s)). `files` must be a native JSON array of file objects, not a string. Correct the call arguments; do not delete or recreate an existing file to work around this error."
                    ),
                );
            } else {
                append_model_guidance(
                    result,
                    format!(
                        "Tool '{tool_name}' rejected the call contract {count} time(s). Use corrected arguments or refresh anchors; do not retry the same call unchanged."
                    ),
                );
                if *count >= 2 {
                    append_model_guidance(result, edit_file_recovery_guidance(tool_input, result));
                }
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

pub(super) fn tool_outcome_guidance(tool_name: &str, result: &ToolResult) -> Option<String> {
    if !result.is_error && !tool_result_has_no_matches(result) {
        return None;
    }
    let guidance = result.model_guidance.as_deref()?.trim();
    if guidance.is_empty() {
        return None;
    }
    Some(format!("{tool_name}: {guidance}"))
}

fn tool_result_has_no_matches(result: &ToolResult) -> bool {
    result
        .presentation
        .as_ref()
        .is_some_and(|presentation| presentation.result_state == ToolResultState::NoMatches)
}

fn append_model_guidance(result: &mut ToolResult, guidance: String) {
    result.model_guidance = match result.model_guidance.take() {
        Some(existing) if !existing.trim().is_empty() => Some(format!("{existing}\n{guidance}")),
        _ => Some(guidance),
    };
}

fn edit_file_recovery_guidance(tool_input: &serde_json::Value, result: &ToolResult) -> String {
    if edit_file_anchor_schema_is_bad(tool_input, result) {
        return "Repeated edit_file anchor/schema failure. Anchors and end_anchor must each be exactly one full visible Anchor§line copied from anchored output. For a new file, use create with complete final content; otherwise split the work into smaller anchored edits."
            .to_string();
    }

    if edit_file_anchor_resolution_failed(result) {
        return "Repeated edit_file anchor failure. Rerun read_file for the affected file or exact range with include_anchors=true before retrying edit_file so the model can supply anchors whose word and line content match the current file."
            .to_string();
    }

    "Repeated edit_file contract failure. Rerun read_file for the affected range with include_anchors=true, then retry with smaller anchored edits or use create only when making a new file."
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

fn edit_file_anchor_resolution_failed(result: &ToolResult) -> bool {
    let content = result.content.to_lowercase();
    content.contains("include_anchors=true")
        || content.contains("not found in the file")
        || content.contains("line content does not match")
}

fn edit_file_anchor_schema_is_bad(tool_input: &serde_json::Value, result: &ToolResult) -> bool {
    let content = result.content.to_lowercase();
    content.contains("anchor is invalid")
        || content.contains("missing delimiter")
        || content.contains("contains a newline")
        || content.contains("invalid type")
        || edit_file_anchor_values(tool_input).any(|anchor| anchor.contains(['\n', '\r']))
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
    if tool_name == mimir_tools::tool_names::EDIT_FILE && edit_file_shape_is_bad(tool_input) {
        return format!("{tool_name}:malformed-shape");
    }
    if tool_name == mimir_tools::tool_names::EDIT_FILE
        && let Some(paths) = edit_file_input_paths_key(tool_input, working_dir)
    {
        return format!("{tool_name}:paths:{paths}:input:{tool_input}");
    }

    if let Some(path) = tool_input
        .get("file_path")
        .or_else(|| tool_input.get("path"))
        .and_then(serde_json::Value::as_str)
    {
        return format!(
            "{tool_name}:path:{}",
            super::context::normalized_path(path, working_dir)
        );
    }

    let input = serde_json::to_string(tool_input).unwrap_or_else(|_| tool_input.to_string());
    format!("{tool_name}:input:{input}")
}

fn edit_file_input_paths_key(tool_input: &serde_json::Value, working_dir: &Path) -> Option<String> {
    let files = tool_input.get("files")?.as_array()?;
    let mut paths = files
        .iter()
        .filter_map(|file| file.get("path").and_then(serde_json::Value::as_str))
        .map(|path| super::context::normalized_path(path, working_dir))
        .collect::<Vec<_>>();
    if paths.is_empty() {
        return None;
    }
    paths.sort();
    Some(paths.join("|"))
}
