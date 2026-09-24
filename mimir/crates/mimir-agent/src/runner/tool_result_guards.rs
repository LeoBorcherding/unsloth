//! Bounded retry accounting for tools without their own recovery diagnostics.

use std::path::Path;

use mimir_tools::{ToolResult, ToolResultState, ToolRetryPolicy};

use super::tool_state::ToolExecutionState;

pub(super) fn annotate_tool_error_counts(
    state: &mut ToolExecutionState,
    tool_name: &str,
    tool_input: &serde_json::Value,
    result: &mut ToolResult,
) {
    // Edit errors already identify the failed operation and supply fresh context
    // or a specific argument correction. A second generic nudge obscures that.
    if tool_name == mimir_tools::tool_names::EDIT_FILE
        && result.retry_policy != ToolRetryPolicy::PolicyDenied
    {
        return;
    }
    let key = tool_error_count_key(tool_name, tool_input, &state.tool_ctx.working_dir);
    if !result.is_error {
        state.tool_error_counts.remove(&key);
        return;
    }

    let guidance = match result.retry_policy {
        ToolRetryPolicy::Retryable => {
            if state.tool_error_counts.len() >= 256 && !state.tool_error_counts.contains_key(&key) {
                state.tool_error_counts.clear();
            }
            let count = state.tool_error_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            if tool_name == mimir_tools::tool_names::READ_FILE && *count >= 2 {
                format!(
                    "Tool '{tool_name}' failed {count} time(s) with the same paths/range. Do not retry this exact paths/range again; correct the path set or line range before calling '{tool_name}' again."
                )
            } else {
                format!(
                    "Tool '{tool_name}' failed {count} time(s). Use the error to correct arguments, refresh evidence, or change approach. Retry unchanged only with a reason to expect a different result."
                )
            }
        }
        ToolRetryPolicy::ContractRejected => {
            state.tool_error_counts.remove(&key);
            format!(
                "Tool '{tool_name}' rejected the call contract. Use the tool's requested prerequisite or corrected arguments; do not retry the same call unchanged."
            )
        }
        ToolRetryPolicy::PolicyDenied => {
            state.tool_error_counts.remove(&key);
            format!(
                "Tool '{tool_name}' is unavailable in the current mode or policy. Use a visible allowed tool instead."
            )
        }
        ToolRetryPolicy::Unavailable => {
            state.tool_error_counts.remove(&key);
            format!(
                "Tool '{tool_name}' cannot run while its provider is down. Continue other work; do not call it again until it is back."
            )
        }
    };
    result.model_guidance.get_or_insert(guidance);
}

pub(super) fn tool_outcome_guidance(tool_name: &str, result: &ToolResult) -> Option<String> {
    if tool_name == mimir_tools::tool_names::EDIT_FILE {
        return None;
    }
    let no_matches = result
        .presentation
        .as_ref()
        .is_some_and(|presentation| presentation.result_state == Some(ToolResultState::NoMatches));
    if !result.is_error && !no_matches {
        return None;
    }
    let guidance = result.model_guidance.as_deref()?.trim();
    if guidance.is_empty() {
        return None;
    }
    Some(format!("{tool_name}: {guidance}"))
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
        return format!(
            "{tool_name}:path:{}",
            super::context::normalized_path(path, working_dir)
        );
    }

    // Keep command bodies and replacement payloads out of retained retry keys.
    let digest = mimir_tools::file_context::sha256_hex(tool_input.to_string().as_bytes());
    format!("{tool_name}:input:{digest}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_keys_do_not_retain_argument_payloads() {
        let first = tool_error_count_key(
            "shell",
            &serde_json::json!({"command": "x".repeat(100_000)}),
            Path::new("."),
        );
        let second = tool_error_count_key(
            "shell",
            &serde_json::json!({"command": "y".repeat(100_000)}),
            Path::new("."),
        );
        assert!(first.len() < 100);
        assert_ne!(first, second);
    }

    #[test]
    fn edit_recovery_is_not_duplicated_into_system_guidance() {
        let result = ToolResult::error("Current anchors: Beacon§new")
            .with_model_guidance("Use the supplied current anchors.");
        assert!(tool_outcome_guidance(mimir_tools::tool_names::EDIT_FILE, &result).is_none());
    }
}
