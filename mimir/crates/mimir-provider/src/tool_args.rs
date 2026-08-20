//! Tool-call argument helpers shared by provider adapters.

/// Returns tool-call arguments in the object shape expected by tool schemas.
#[must_use]
pub(crate) fn normalize_tool_arguments(arguments: serde_json::Value) -> serde_json::Value {
    match arguments {
        serde_json::Value::Object(_) => arguments,
        _ => serde_json::json!({}),
    }
}

/// Parses streamed tool-call arguments and falls back to an empty object.
#[must_use]
pub(crate) fn parse_tool_arguments(json: &str) -> serde_json::Value {
    serde_json::from_str(json).map_or_else(|_| serde_json::json!({}), normalize_tool_arguments)
}

/// Serializes tool-call arguments for OpenAI Chat Completions history replay.
#[must_use]
pub(crate) fn tool_arguments_json(arguments: &serde_json::Value) -> String {
    if arguments.is_object() {
        arguments.to_string()
    } else {
        "{}".to_string()
    }
}
