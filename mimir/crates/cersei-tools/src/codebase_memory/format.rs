use super::kind::CodebaseToolKind;
use super::protocol::parse_last_json_line;
use crate::{ToolResult, tool_names};
use serde_json::{Value, json};

mod anchors;
mod retrieval_profile;
mod schema;
mod text_renderer;

use schema::{regex_escape, set_metadata_field, with_metadata_fields};
use text_renderer::format_codebase_output;

pub(super) fn tool_result_from_output(
    kind: CodebaseToolKind,
    project: &str,
    args: &Value,
    output: &str,
) -> ToolResult {
    let mut metadata = codebase_metadata(kind, project, args);

    let Some(parsed) = parse_last_json_line(output) else {
        return codebase_protocol_error(
            kind,
            project,
            args,
            "invalid_json",
            "Graph tool returned malformed protocol output",
        );
    };

    if let Some(message) = codebase_error_message(kind, &parsed, args) {
        set_metadata_field(&mut metadata, "format", json!("error"));
        append_codebase_error_metadata(&mut metadata, kind, args);
        return ToolResult::error(message).with_metadata(metadata);
    }

    let Some(formatted) = format_codebase_output(kind, &parsed, args) else {
        return codebase_protocol_error(
            kind,
            project,
            args,
            "invalid_shape",
            "Graph tool returned an unsupported protocol shape",
        );
    };

    metadata = with_metadata_fields(metadata, &formatted.metadata);
    let mut result = ToolResult::success(formatted.content)
        .with_metadata(metadata)
        .with_presentation(formatted.presentation);
    if let Some(profile) = formatted.profile {
        result = result.with_output_profile(profile);
    }
    result
}

pub(super) fn codebase_tool_error(kind: CodebaseToolKind, error: impl std::fmt::Display) -> String {
    let mut message = format!(
        "Graph tool failed: {}",
        public_tool_error_text(kind, &error.to_string())
    );
    append_codebase_recovery_hint(kind, None, &mut message);
    message
}

fn codebase_metadata(kind: CodebaseToolKind, project: &str, args: &Value) -> Value {
    json!({
        "source": "codebase_memory",
        "tool": kind.name(),
        "mcp_tool": kind.mcp_name(),
        "project": project,
        "arguments": args,
    })
}

fn codebase_protocol_error(
    kind: CodebaseToolKind,
    project: &str,
    args: &Value,
    code: &'static str,
    message: &'static str,
) -> ToolResult {
    let mut metadata = codebase_metadata(kind, project, args);
    set_metadata_field(&mut metadata, "format", json!("protocol_error"));
    set_metadata_field(&mut metadata, "error_code", json!(code));
    ToolResult::error(message)
        .with_metadata(metadata)
        .with_presentation(kind.presentation())
}

fn codebase_error_message(kind: CodebaseToolKind, value: &Value, args: &Value) -> Option<String> {
    let error = value.get("error").and_then(Value::as_str)?;
    let mut message = format!("Graph tool failed: {}", public_tool_error_text(kind, error));
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        message.push_str("\nHint: ");
        message.push_str(&public_tool_error_text(kind, hint));
    }
    append_codebase_recovery_hint(kind, Some(args), &mut message);
    Some(message)
}

fn public_tool_error_text(kind: CodebaseToolKind, message: &str) -> String {
    let trace_tool = if kind == CodebaseToolKind::FindCallers {
        tool_names::GRAPH_FIND_CALLERS
    } else {
        tool_names::GRAPH_TRACE_SYMBOL
    };
    message
        .replace("search_graph", tool_names::GRAPH_FIND_CODE)
        .replace("search_code", tool_names::GRAPH_SEARCH_TEXT)
        .replace("get_code_snippet", tool_names::GRAPH_OPEN_SYMBOL)
        .replace("trace_path", trace_tool)
}

fn append_codebase_recovery_hint(
    kind: CodebaseToolKind,
    args: Option<&Value>,
    message: &mut String,
) {
    match kind {
        CodebaseToolKind::FindCodeContext
        | CodebaseToolKind::ReadCodeContext
        | CodebaseToolKind::CheckCodeImpact => {}
        CodebaseToolKind::OpenSymbol => message.push_str(
            "\nHint: copy an exact `open:` handle from find_code or search_text. \
Do not construct qualified names.",
        ),
        CodebaseToolKind::FindCallers => {
            message.push_str("\nRecovery: open a concrete symbol first, then retry find_callers");
            if let Some(pattern) = args.and_then(trace_recovery_name_pattern) {
                message.push_str(" after checking name_pattern=");
                message
                    .push_str(&serde_json::to_string(&pattern).unwrap_or_else(|_| pattern.clone()));
            }
            message.push_str(".");
        }
        CodebaseToolKind::TraceSymbol => {
            if args.is_some_and(trace_args_are_inbound_calls) {
                message.push_str("\nRecovery: run find_code");
                if let Some(pattern) = args.and_then(trace_recovery_name_pattern) {
                    message.push_str(" with name_pattern=");
                    message.push_str(
                        &serde_json::to_string(&pattern).unwrap_or_else(|_| pattern.clone()),
                    );
                }
                message.push_str(
                    ", open the returned exact symbol, then use find_callers for inbound callers. Do not guess handles.",
                );
                return;
            }

            message.push_str("\nRecovery: run find_code");
            if let Some(pattern) = args.and_then(trace_recovery_name_pattern) {
                message.push_str(" with name_pattern=");
                message
                    .push_str(&serde_json::to_string(&pattern).unwrap_or_else(|_| pattern.clone()));
            }
            message.push_str(
                ", then retry trace_symbol with the returned exact qualified_name/open handle. Do not guess handles.",
            );
        }
        CodebaseToolKind::FindCode | CodebaseToolKind::SearchText => {}
    }
}

fn append_codebase_error_metadata(metadata: &mut Value, kind: CodebaseToolKind, args: &Value) {
    if !matches!(
        kind,
        CodebaseToolKind::FindCallers | CodebaseToolKind::TraceSymbol
    ) {
        return;
    }

    set_metadata_field(
        metadata,
        "recovery_tool",
        json!(tool_names::GRAPH_FIND_CODE),
    );
    if let Some(pattern) = trace_recovery_name_pattern(args) {
        set_metadata_field(metadata, "recovery_name_pattern", json!(pattern));
    }
    let recovery_action = if kind == CodebaseToolKind::TraceSymbol
        && trace_args_are_inbound_calls(args)
    {
        "Search exact symbol candidates, open the selected symbol, then use find_callers for inbound callers."
    } else {
        "Search exact symbol candidates, then retry the tracing tool with a returned qualified_name/open handle."
    };
    set_metadata_field(metadata, "recovery_action", json!(recovery_action));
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

fn trace_args_are_inbound_calls(args: &Value) -> bool {
    let mode_is_calls = match args.get("mode").and_then(Value::as_str).map(str::trim) {
        Some(mode) if !mode.is_empty() => mode.eq_ignore_ascii_case("calls"),
        Some(_) | None => true,
    };
    let direction_is_inbound = args
        .get("direction")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|direction| {
            matches!(
                direction.to_ascii_lowercase().as_str(),
                "inbound" | "caller" | "callers"
            )
        });

    mode_is_calls && direction_is_inbound
}
