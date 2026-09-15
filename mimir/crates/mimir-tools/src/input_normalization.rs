//! Schema-directed decoding of stringified tool argument containers.

use jsonschema::{
    JsonType, ValidationError, Validator,
    error::{TypeKind, ValidationErrorKind},
};
use serde_json::Value;

pub(crate) fn normalize(validator: &Validator, input: Value) -> Value {
    if validator.is_valid(&input) {
        return input;
    }
    let mut candidate = input.clone();
    loop {
        let mut repairs = Vec::new();
        for error in validator.iter_errors(&candidate) {
            collect_repairs(&error, &mut repairs);
        }
        let mut changed = false;
        for (path, decoded) in repairs {
            if let Some(value) = candidate.pointer_mut(&path)
                && value.is_string()
            {
                *value = decoded;
                changed = true;
            }
        }
        if !changed {
            return input;
        }
        if validator.is_valid(&candidate) {
            return candidate;
        }
    }
}

fn collect_repairs(error: &ValidationError<'_>, repairs: &mut Vec<(String, Value)>) {
    match error.kind() {
        ValidationErrorKind::AnyOf { context } | ValidationErrorKind::OneOfNotValid { context } => {
            for branch in context {
                for error in branch {
                    collect_repairs(error, repairs);
                }
            }
        }
        ValidationErrorKind::Type { kind } => {
            let Some(encoded) = error.instance().as_str() else {
                return;
            };
            let Ok(decoded) = serde_json::from_str::<Value>(encoded) else {
                return;
            };
            let expected = match &decoded {
                Value::Object(_) => JsonType::Object,
                Value::Array(_) => JsonType::Array,
                _ => return,
            };
            let matches = match kind {
                TypeKind::Single(ty) => *ty == expected,
                TypeKind::Multiple(types) => types.contains(expected),
            };
            if matches {
                repairs.push((error.instance_path().to_string(), decoded));
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn decodes_nested_arrays_objects_and_references() {
        let schema = json!({
            "type": "object",
            "properties": {"files": {"type": "array", "items": {"$ref": "#/$defs/file"}}},
            "$defs": {"file": {"type": "object", "properties": {
                "edits": {"type": "array", "items": {"type": "object"}},
                "text": {"type": "string"}
            }, "required": ["edits", "text"]}},
            "required": ["files"]
        });
        let validator = jsonschema::validator_for(&schema).unwrap();
        let expected = json!({"files": [{"edits": [{}], "text": "{\"literal\":true}"}]});
        let input = json!({"files": json!([json!({
            "edits": "[\"{}\"]", "text": "{\"literal\":true}"
        }).to_string()]).to_string()});
        assert_eq!(normalize(&validator, input), expected);
    }

    #[test]
    fn decodes_union_branch_fields() {
        for keyword in ["oneOf", "anyOf"] {
            let schema = json!({keyword: [
                {"type": "object", "properties": {"kind": {"const": "launch"}, "brief": {"type": "object"}}, "required": ["kind", "brief"]},
                {"type": "object", "properties": {"kind": {"const": "continue"}, "handle": {"type": "string"}}, "required": ["kind", "handle"]}
            ]});
            let validator = jsonschema::validator_for(&schema).unwrap();
            assert_eq!(
                normalize(&validator, json!({"kind": "launch", "brief": "{}"})),
                json!({"kind": "launch", "brief": {}})
            );
            assert_eq!(
                normalize(&validator, json!("{\"kind\":\"launch\",\"brief\":{}}")),
                json!({"kind": "launch", "brief": {}})
            );
        }
    }

    #[test]
    fn preserves_valid_strings_and_rejects_incomplete_repairs() {
        let validator = jsonschema::validator_for(&json!({
            "type": "object", "properties": {
                "data": {"type": ["string", "object"]},
                "items": {"type": "array", "items": {"type": "integer"}}
            }, "required": ["items"], "additionalProperties": false
        }))
        .unwrap();
        for input in [
            json!({"data": "{}", "items": []}),
            json!({"data": "{}", "items": "[1]", "unexpected": true}),
            json!({"items": "[\"1\"]"}),
            json!({"items": "not json"}),
            json!({"items": "1"}),
            json!({"data": "{}"}),
        ] {
            assert_eq!(normalize(&validator, input.clone()), input);
        }
        assert_eq!(
            normalize(&validator, json!({"data": "{}", "items": "[1]"})),
            json!({"data": "{}", "items": [1]})
        );
    }
}
