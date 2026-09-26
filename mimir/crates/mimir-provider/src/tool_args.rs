//! Lossless tool-call argument conversion shared by provider adapters.

/// Preserve valid JSON values and exact malformed argument text separately.
pub(crate) fn parse_tool_arguments(json: &str) -> (serde_json::Value, Option<String>) {
    match serde_json::from_str(json) {
        Ok(value) if json_property_count(json) == value_property_count(&value) => (value, None),
        Ok(_) => (serde_json::Value::Null, Some(json.to_owned())),
        Err(_) => (serde_json::Value::Null, Some(json.to_owned())),
    }
}

// A valid JSON colon outside a string introduces exactly one object property.
// Comparing with the parsed value detects duplicate keys, including duplicate
// containers whose descendants would otherwise disappear during parsing.
fn json_property_count(json: &str) -> usize {
    let (mut quoted, mut escaped, mut count) = (false, false, 0);
    for ch in json.chars() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
        } else if ch == '"' {
            quoted = true;
        } else if ch == ':' {
            count += 1;
        }
    }
    count
}

fn value_property_count(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Object(object) => {
            object.len() + object.values().map(value_property_count).sum::<usize>()
        }
        serde_json::Value::Array(array) => array.iter().map(value_property_count).sum(),
        _ => 0,
    }
}

/// Replay the original provider argument representation, never execution repairs.
pub(crate) fn tool_arguments_json(arguments: &serde_json::Value, raw: Option<&str>) -> String {
    raw.map_or_else(|| arguments.to_string(), str::to_owned)
}

/// JSON-only history transports represent malformed input as a string value.
pub(crate) fn tool_arguments_value(
    arguments: &serde_json::Value,
    raw: Option<&str>,
) -> serde_json::Value {
    raw.map_or_else(
        || arguments.clone(),
        |text| serde_json::Value::String(text.to_owned()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_survive_persistence_and_both_replay_shapes() {
        for text in [
            "{\"path\":\"a\",\"path\":\"b\"}",
            "{\"files\":[",
            "[1,2]",
            "\"source\"",
            "null",
            r#"{"z":1,"a":{"right":2,"left":3}}"#,
            "{\"text\":\"λ } ,]\\n\"}",
        ] {
            let (arguments, raw_arguments) = parse_tool_arguments(text);
            let call = mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "call".into(),
                name: "edit_file".into(),
                arguments,
                raw_arguments,
                provider_data: serde_json::Value::Null,
                provider_metadata: mimir_types::ProviderMetadata::default(),
            };
            let saved = serde_json::to_string(&call).unwrap();
            let restored: mimir_types::ContentBlock = serde_json::from_str(&saved).unwrap();
            assert_eq!(restored, call);
            let mimir_types::ContentBlock::ToolCall {
                arguments,
                raw_arguments,
                ..
            } = restored
            else {
                unreachable!()
            };
            assert_eq!(
                tool_arguments_json(&arguments, raw_arguments.as_deref()),
                text
            );
            if let Some(raw) = raw_arguments {
                assert!(arguments.is_null());
                assert_eq!(
                    tool_arguments_value(&arguments, Some(&raw)),
                    serde_json::Value::String(text.into())
                );
            }
        }
    }
}
