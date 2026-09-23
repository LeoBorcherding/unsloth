//! Secret-free rendering of MCP definitions for read-only inspection.
use serde_json::Value;

const REDACTED: &str = "[REDACTED]";

fn visible_policy(field: &str, value: &Value) -> bool {
    value.is_null()
        || match field {
            "enabled" | "serializeRequests" => value.is_boolean(),
            "connectTimeoutMs" | "requestTimeoutMs" => value.is_u64(),
            "transport" => matches!(value.as_str(), Some("http" | "sse")),
            // Raw executable/path values are useful to edit; never expand them.
            "command" | "cwd" => value.is_string(),
            _ => false,
        }
}

pub(super) fn inspect(raw: &Value) -> Value {
    match raw {
        Value::Null => Value::Null,
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(field, value)| {
                    (
                        field.clone(),
                        if visible_policy(field, value) {
                            value.clone()
                        } else {
                            Value::String(REDACTED.into())
                        },
                    )
                })
                .collect(),
        ),
        _ => Value::String(REDACTED.into()),
    }
}
