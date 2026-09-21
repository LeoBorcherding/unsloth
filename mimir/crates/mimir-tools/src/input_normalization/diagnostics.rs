//! Bounded schema feedback: explain the expected shape before showing an example.
use jsonschema::error::{ValidationError, ValidationErrorKind};
use serde_json::Value;

use crate::ToolContract;

pub(crate) fn describe(error: &ValidationError<'_>, contract: &ToolContract) -> String {
    let pointer = error.instance_path().to_string();
    let field = mimir_types::text::take_chars(&super::describe_pointer(&pointer), 120);
    let schema_path = error.schema_path().to_string();
    let parent = schema_path
        .rsplit_once('/')
        .map_or("", |(parent, _)| parent);
    let schema = contract.schema.pointer(parent).unwrap_or(&contract.schema);
    let expected = match error.kind() {
        ValidationErrorKind::Required { property } => {
            let shape = schema
                .get("properties")
                .and_then(|props| property.as_str().and_then(|key| props.get(key)));
            format!(
                "missing required field {property}{}",
                shape.map_or_else(String::new, |shape| format!(
                    "; expected {}",
                    schema_shape(shape)
                ))
            )
        }
        ValidationErrorKind::AdditionalProperties { unexpected } => {
            format!(
                "unexpected fields {}; resolve competing values before retrying",
                unexpected.join(", ")
            )
        }
        _ => format!("expected {}", schema_shape(schema)),
    };
    let mut message = format!(
        "Schema validation failed at {field}: {}. No valid bounded repair was found; input was not executed.",
        mimir_types::text::take_chars(&expected, 500)
    );
    if let Some(text) = error.instance().as_str() {
        if text.len() > 1024 * 1024 {
            message.push_str(" Repair input exceeds the 1 MiB limit.");
        } else if text.trim_start().starts_with(['{', '['])
            && let Err(parse) = serde_json::from_str::<Value>(text)
        {
            message.push_str(&format!(
                " Container text cannot be decoded at line {}, column {}.",
                parse.line(),
                parse.column()
            ));
        }
    }
    if let Some(example) = contract.examples.first() {
        message.push_str(" Canonical example: ");
        message.push_str(&mimir_types::text::take_chars(example, 500));
    }
    message
}

fn schema_shape(schema: &Value) -> String {
    if let Some(branches) = schema
        .get("oneOf")
        .or_else(|| schema.get("anyOf"))
        .and_then(Value::as_array)
    {
        return branches
            .iter()
            .take(3)
            .map(object_shape)
            .collect::<Vec<_>>()
            .join(" or ");
    }
    object_shape(schema)
}

fn object_shape(schema: &Value) -> String {
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        let fields = required
            .iter()
            .filter_map(Value::as_str)
            .take(6)
            .map(|key| {
                let property = &schema["properties"][key];
                let value = property
                    .get("const")
                    .or_else(|| property.get("enum"))
                    .map_or_else(
                        || {
                            property.get("type").map_or_else(
                                || "value matching its schema".to_string(),
                                |kind| {
                                    kind.as_str()
                                        .map_or_else(|| kind.to_string(), str::to_string)
                                },
                            )
                        },
                        Value::to_string,
                    );
                format!("{key}: {value}")
            })
            .collect::<Vec<_>>()
            .join(", ");
        return format!("object {{{fields}}}");
    }
    // Scalar constraints matter too: type alone would hide enum/minimum failures.
    let constraints = [
        "type",
        "const",
        "enum",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minItems",
        "maxItems",
        "uniqueItems",
    ]
    .into_iter()
    .filter_map(|key| schema.get(key).map(|value| format!("{key}={value}")))
    .collect::<Vec<_>>();
    if constraints.is_empty() {
        "a value matching the declared schema".into()
    } else {
        constraints.join(", ")
    }
}
