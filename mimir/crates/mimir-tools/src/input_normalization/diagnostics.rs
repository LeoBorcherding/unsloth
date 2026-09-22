//! Bounded schema feedback: explain the expected shape before showing an example.
use jsonschema::error::{ValidationError, ValidationErrorKind};
use serde_json::Value;

use crate::ToolContract;

pub(crate) fn describe(error: &ValidationError<'_>, contract: &ToolContract) -> String {
    let pointer = error.instance_path().to_string();
    let field = mimir_types::text::take_chars(&super::describe_pointer(&pointer), 120);
    let expected = expectation(error, &contract.schema, 0);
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
    let example = if let Some(action) = error.instance().get("action") {
        contract.examples.iter().find(|example| {
            serde_json::from_str::<Value>(example)
                .is_ok_and(|value| value.get("action") == Some(action))
        })
    } else {
        contract.examples.first()
    };
    if let Some(example) = example {
        message.push_str(" Canonical example: ");
        message.push_str(&mimir_types::text::take_chars(example, 500));
    }
    message
}

// Follow only local references, with a bound for recursive schemas. Diagnostics
// must never fetch external resources or change the rejected input.
fn resolve<'a>(mut schema: &'a Value, root: &'a Value) -> &'a Value {
    for _ in 0..8 {
        let Some(target) = schema
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
            .and_then(|pointer| root.pointer(pointer))
        else {
            break;
        };
        schema = target;
    }
    schema
}

fn expectation(error: &ValidationError<'_>, root: &Value, depth: usize) -> String {
    let path = error.schema_path().to_string();
    let parent = path.rsplit_once('/').map_or("", |(parent, _)| parent);
    let schema = resolve(root.pointer(parent).unwrap_or(root), root);
    if depth < 8 {
        let contexts = match error.kind() {
            ValidationErrorKind::AnyOf { context }
            | ValidationErrorKind::OneOfNotValid { context } => Some(context),
            _ => None,
        };
        if let Some(contexts) = contexts {
            let branches = schema
                .get("oneOf")
                .or_else(|| schema.get("anyOf"))
                .and_then(Value::as_array);
            if let Some(branches) = branches {
                let matches = diagnostic_branches(branches, root, error.instance());
                if let [(index, branch)] = matches.as_slice() {
                    let details = contexts
                        .get(*index)
                        .into_iter()
                        .flatten()
                        .take(4)
                        .map(|child| {
                            format!(
                                "{}: {}",
                                super::describe_pointer(&child.instance_path().to_string()),
                                expectation(child, root, depth + 1)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("; ");
                    return format!(
                        "expected {}; {details}",
                        object_shape(resolve(branch, root), root)
                    );
                }
                return format!(
                    "expected one of {}",
                    branches
                        .iter()
                        .take(32)
                        .map(|branch| branch_label(branch, root))
                        .collect::<Vec<_>>()
                        .join(" | ")
                );
            }
        }
    }
    match error.kind() {
        ValidationErrorKind::Required { property } => {
            let shape = schema
                .get("properties")
                .and_then(|props| property.as_str().and_then(|key| props.get(key)));
            format!(
                "missing required field {property}{}",
                shape.map_or_else(String::new, |shape| format!(
                    "; expected {}",
                    object_shape(resolve(shape, root), root)
                ))
            )
        }
        ValidationErrorKind::AdditionalProperties { unexpected } => format!(
            "unexpected fields {}; remove unsupported fields or resolve competing values before retrying",
            unexpected.join(", ")
        ),
        _ => format!("expected {}", object_shape(schema, root)),
    }
}

// Select an unambiguous intended branch for feedback only. Literal tags take
// precedence; otherwise a uniquely present required field distinguishes untagged
// object alternatives such as an inline record versus a manifest path.
fn diagnostic_branches<'a>(
    branches: &'a [Value],
    root: &Value,
    instance: &Value,
) -> Vec<(usize, &'a Value)> {
    let tagged: Vec<_> = branches
        .iter()
        .enumerate()
        .filter(|(_, branch)| {
            resolve(branch, root)
                .get("properties")
                .and_then(Value::as_object)
                .is_some_and(|props| {
                    props.iter().any(|(key, value)| {
                        resolve(value, root)
                            .get("const")
                            .is_some_and(|literal| instance.get(key) == Some(literal))
                    })
                })
        })
        .collect();
    if !tagged.is_empty() {
        return tagged;
    }
    branches
        .iter()
        .enumerate()
        .filter(|(index, branch)| {
            resolve(branch, root)
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(|field| {
                    instance.get(field).is_some()
                        && branches.iter().enumerate().all(|(other, candidate)| {
                            other == *index
                                || resolve(candidate, root)
                                    .get("properties")
                                    .is_none_or(|props| props.get(field).is_none())
                        })
                })
        })
        .collect()
}

fn branch_label(branch: &Value, root: &Value) -> String {
    let branch = resolve(branch, root);
    let literals = branch
        .get("properties")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(key, value)| {
            resolve(value, root)
                .get("const")
                .map(|v| format!("{key}: {v}"))
        })
        .collect::<Vec<_>>();
    if literals.is_empty() {
        object_shape(branch, root)
    } else {
        literals.join(", ")
    }
}

fn object_shape(schema: &Value, root: &Value) -> String {
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        let fields = required
            .iter()
            .filter_map(Value::as_str)
            .take(6)
            .map(|key| {
                let property = resolve(&schema["properties"][key], root);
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rejection(input: Value) -> String {
        let schema = json!({
            "$defs": {"Evidence": {"type":"object", "required":["check","status"],
                "properties":{"check":{"type":"string"},"status":{"enum":["passed","blocked"]}},"additionalProperties":false}},
            "oneOf":[
                {"type":"object","required":["action"],"properties":{"action":{"const":"list"}},"additionalProperties":false},
                {"type":"object","required":["action","id","evidence"],"properties":{"action":{"const":"evidence"},"id":{"type":"string"},"evidence":{"$ref":"#/$defs/Evidence"}},"additionalProperties":false},
                {"type":"object","required":["action","id","summary"],"properties":{"action":{"const":"finish"},"id":{"type":"string"},"summary":{"type":"string"}},"additionalProperties":false},
                {"type":"object","required":["action","id","revision","base_revision"],"properties":{"action":{"const":"pin"},"id":{"type":"string"},"revision":{"type":"string"},"base_revision":{"type":"string"}},"additionalProperties":false}
            ]
        });
        let validator = jsonschema::validator_for(&schema).unwrap();
        let error = validator.validate(&input).unwrap_err();
        describe(
            &error,
            &ToolContract {
                name: "task".into(),
                summary: String::new(),
                usage: String::new(),
                schema,
                examples: vec![],
                recovery: String::new(),
            },
        )
    }

    #[test]
    fn discriminator_selects_attempted_action_beyond_first_three_branches() {
        let message =
            rejection(json!({"action":"pin","id":"t","revision":"abc","role":"baseline"}));
        assert!(message.contains("base_revision"), "{message}");
        assert!(message.contains("unexpected fields role"), "{message}");
        assert!(!message.contains("action: \"list\""), "{message}");
    }

    #[test]
    fn nested_reference_reports_the_rejected_evidence_field() {
        let message = rejection(
            json!({"action":"evidence","id":"t","evidence":{"check":"proof","status":"success"}}),
        );
        assert!(message.contains("evidence.status"), "{message}");
        assert!(message.contains("passed"), "{message}");
        assert!(message.contains("blocked"), "{message}");
    }

    #[test]
    fn misplaced_evidence_is_explained_without_mutating_it() {
        let message =
            rejection(json!({"action":"evidence","id":"t","check":"proof","status":"passed"}));
        assert!(
            message.contains("missing required field \"evidence\""),
            "{message}"
        );
        assert!(message.contains("check: string"), "{message}");
    }

    #[test]
    fn finish_reports_unsupported_field_and_missing_summary() {
        let message = rejection(json!({"action":"finish","id":"t","limitations":"none"}));
        assert!(message.contains("summary"), "{message}");
        assert!(
            message.contains("unexpected fields limitations"),
            "{message}"
        );
    }

    #[test]
    fn unknown_action_lists_all_discriminators() {
        let message = rejection(json!({"action":"wait","id":"t"}));
        for action in ["list", "evidence", "finish", "pin"] {
            assert!(
                message.contains(&format!("action: \"{action}\"")),
                "{message}"
            );
        }
    }
    #[test]
    fn untagged_nested_record_reports_missing_input_provenance() {
        let schema = json!({"oneOf":[
            {"type":"object","required":["record"],"properties":{"record":{"type":"object","required":["inputs"],"properties":{"inputs":{"type":"array"}}}}},
            {"type":"object","required":["manifest"],"properties":{"manifest":{"type":"string"}}}
        ]});
        let validator = jsonschema::validator_for(&schema).unwrap();
        let input = json!({"record":{}});
        let error = validator.validate(&input).unwrap_err();
        let contract = ToolContract {
            name: "fixture".into(),
            summary: String::new(),
            usage: String::new(),
            schema: schema.clone(),
            examples: vec![],
            recovery: String::new(),
        };
        let message = describe(&error, &contract);
        assert!(message.contains("record"), "{message}");
        assert!(
            message.contains("missing required field \"inputs\""),
            "{message}"
        );
        assert_eq!(input, json!({"record":{}}));
        let ambiguous = json!({"record":{},"manifest":3});
        let error = validator.validate(&ambiguous).unwrap_err();
        let message = describe(&error, &contract);
        assert!(message.contains("expected one of"), "{message}");
    }
}
