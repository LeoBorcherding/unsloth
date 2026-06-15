use super::kind::{GET_CODE_SNIPPET_TOOL, TRACE_PATH_TOOL};
use super::protocol::parse_last_json_line;
use crate::{ToolResult, tool_names};
use serde_json::{Value, json};

mod anchors;
mod retrieval_profile;
mod schema;
mod text_renderer;

use schema::{compact_raw_json_capped, regex_escape, set_metadata_field, with_metadata_fields};
use text_renderer::format_codebase_output;

pub(super) fn tool_result_from_output(
    public_tool: &str,
    mcp_tool: &str,
    project: &str,
    args: &Value,
    output: &str,
) -> ToolResult {
    let mut metadata = json!({
        "source": "codebase_memory",
        "tool": public_tool,
        "mcp_tool": mcp_tool,
        "project": project,
        "arguments": args,
    });

    let Some(parsed) = parse_last_json_line(output) else {
        set_metadata_field(&mut metadata, "format", json!("raw"));
        return ToolResult::success(output).with_metadata(metadata);
    };

    if let Some(message) = codebase_error_message(mcp_tool, &parsed, args) {
        set_metadata_field(&mut metadata, "format", json!("error"));
        append_codebase_error_metadata(&mut metadata, mcp_tool, args);
        return ToolResult::error(message).with_metadata(metadata);
    }

    if let Some(formatted) = format_codebase_output(public_tool, mcp_tool, &parsed, args) {
        metadata = with_metadata_fields(metadata, &formatted.metadata);
        let mut result = ToolResult::success(formatted.content)
            .with_metadata(metadata)
            .with_presentation(formatted.presentation);
        if let Some(profile) = formatted.profile {
            result = result.with_output_profile(profile);
        }
        result
    } else {
        set_metadata_field(&mut metadata, "format", json!("raw_json"));
        ToolResult::success(compact_raw_json_capped(&parsed)).with_metadata(metadata)
    }
}

pub(super) fn codebase_tool_error(tool_name: &str, error: impl std::fmt::Display) -> String {
    let mut message = format!("Codebase tool failed: {error}");
    append_codebase_recovery_hint(tool_name, None, &mut message);
    message
}

fn codebase_error_message(tool_name: &str, value: &Value, args: &Value) -> Option<String> {
    let error = value.get("error").and_then(Value::as_str)?;
    let mut message = format!("Codebase tool failed: {error}");
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        message.push_str("\nHint: ");
        message.push_str(hint);
    }
    append_codebase_recovery_hint(tool_name, Some(args), &mut message);
    Some(message)
}

fn append_codebase_recovery_hint(tool_name: &str, args: Option<&Value>, message: &mut String) {
    if tool_name == GET_CODE_SNIPPET_TOOL {
        message.push_str(
            "\nHint: copy an exact `open:` handle from find_code or search_text. \
Do not construct qualified names. Use Read for file/module paths.",
        );
    }
    if tool_name == TRACE_PATH_TOOL {
        message.push_str("\nRecovery: run find_code");
        if let Some(pattern) = args.and_then(trace_recovery_name_pattern) {
            message.push_str(" with name_pattern=");
            message.push_str(&serde_json::to_string(&pattern).unwrap_or_else(|_| pattern.clone()));
        }
        message.push_str(
            ", then retry trace_symbol with the returned exact qualified_name/open handle. Do not guess handles.",
        );
    }
}

fn append_codebase_error_metadata(metadata: &mut Value, tool_name: &str, args: &Value) {
    if tool_name != TRACE_PATH_TOOL {
        return;
    }

    set_metadata_field(
        metadata,
        "recovery_tool",
        json!(tool_names::CODEBASE_FIND_CODE),
    );
    if let Some(pattern) = trace_recovery_name_pattern(args) {
        set_metadata_field(metadata, "recovery_name_pattern", json!(pattern));
    }
    set_metadata_field(
        metadata,
        "recovery_action",
        json!(
            "Search exact symbol candidates, then retry trace_symbol with a returned qualified_name/open handle."
        ),
    );
}

fn trace_recovery_name_pattern(args: &Value) -> Option<String> {
    let function_name = args.get("function_name").and_then(Value::as_str)?;
    let parts = function_name
        .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(regex_escape)
        .collect::<Vec<_>>();

    if parts.is_empty() {
        Some(format!(".*{}.*", regex_escape(function_name)))
    } else {
        Some(format!(".*{}.*", parts.join(".*")))
    }
}
