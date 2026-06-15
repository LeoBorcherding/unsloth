use std::path::Path;

use cersei_tools::{ToolResult, ToolRetryPolicy};

use super::tool_state::ToolExecutionState;

const MAX_TOOL_ERRORS_PER_TOOL: u32 = 3;

pub(super) fn apply_read_before_edit_guard(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    if result.is_error {
        return;
    }

    if tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::READ) {
        if let Some(path) = tool_input
            .get("file_path")
            .and_then(serde_json::Value::as_str)
        {
            state
                .files_read
                .insert(tool_path_key(path, &state.tool_ctx.working_dir));
        }
        return;
    }

    if !tool_name.eq_ignore_ascii_case(cersei_tools::tool_names::EDIT) {
        return;
    }

    let Some(path) = tool_input
        .get("file_path")
        .and_then(serde_json::Value::as_str)
    else {
        return;
    };
    let path_key = tool_path_key(path, &state.tool_ctx.working_dir);
    if state.files_read.contains(&path_key) {
        return;
    }

    let resolved_path = cersei_tools::permissions::resolve_path(path, &state.tool_ctx.working_dir);
    if resolved_path.exists() {
        *result = ToolResult::error(format!(
            "You must Read '{path}' before editing it. Read the file first to understand its current contents."
        ));
    }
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
            result.content = format!(
                "{}\n\n[Tool '{}' failed {} time(s). {} attempts remaining. Analyze the error and try a different approach.]",
                result.content, tool_name, count, remaining
            );
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            result.content = format!(
                "{}\n\n[Tool '{}' rejected the arguments. Change the input; do not retry the same call.]",
                result.content, tool_name
            );
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            result.content = format!(
                "{}\n\n[Tool '{}' is unavailable in the current mode or policy. Use a visible allowed tool instead.]",
                result.content, tool_name
            );
        }
    }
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

fn tool_path_key(path: &str, working_dir: &Path) -> String {
    let resolved = cersei_tools::permissions::resolve_path(path, working_dir);
    let canonical = resolved.canonicalize().unwrap_or(resolved);
    canonical.to_string_lossy().replace('\\', "/")
}
