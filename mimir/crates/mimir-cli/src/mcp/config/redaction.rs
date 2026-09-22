//! The MCP definition privacy boundary for read-only inspection and edit forms.
use serde_json::{Map, Value};

const KEEP_PREFIX: &str = "[MIMIR_KEEP:";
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

/// Masks are unique to a draft and position-bound when restored. Array edits
/// which shift retained values must replace those values explicitly, not move
/// opaque markers. This prevents accidentally transplanting a secret.
pub(super) fn mask(raw: &Value) -> Value {
    let nonce = uuid::Uuid::new_v4();
    let mut next = 0;
    let mut leaf = || {
        next += 1;
        Value::String(format!("{KEEP_PREFIX}{nonce}:{next}]"))
    };
    match raw.as_object() {
        Some(fields) => Value::Object(
            fields
                .iter()
                .map(|(field, value)| {
                    (
                        field.clone(),
                        if visible_policy(field, value) {
                            value.clone()
                        } else {
                            mask_value(value, &mut leaf)
                        },
                    )
                })
                .collect(),
        ),
        None => mask_value(raw, &mut leaf),
    }
}

fn mask_value(value: &Value, leaf: &mut impl FnMut() -> Value) -> Value {
    match value {
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, value)| (key.clone(), mask_value(value, leaf)))
                .collect(),
        ),
        Value::Array(values) => {
            Value::Array(values.iter().map(|value| mask_value(value, leaf)).collect())
        }
        Value::Null => Value::Null,
        _ => leaf(),
    }
}

pub(super) fn restore(
    edited: Value,
    masked: Option<&Value>,
    original: Option<&Value>,
) -> Result<Value, String> {
    match edited {
        Value::String(ref text) if reserved(text) => {
            if masked == Some(&edited) {
                original.cloned().ok_or_else(mask_error)
            } else {
                Err(mask_error())
            }
        }
        Value::Object(fields) => {
            let mut restored = Map::new();
            for (key, value) in fields {
                if reserved(&key) {
                    return Err(mask_error());
                }
                restored.insert(
                    key.clone(),
                    restore(
                        value,
                        masked.and_then(|value| value.get(&key)),
                        original.and_then(|value| value.get(&key)),
                    )?,
                );
            }
            Ok(Value::Object(restored))
        }
        Value::Array(values) => values
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                restore(
                    value,
                    masked.and_then(|value| value.get(index)),
                    original.and_then(|value| value.get(index)),
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
        _ => Ok(edited),
    }
}

fn reserved(text: &str) -> bool {
    text.contains(KEEP_PREFIX) || text.contains(REDACTED)
}

fn mask_error() -> String {
    "MCP secret masks must stay unchanged at their original positions; replace moved values explicitly".into()
}
