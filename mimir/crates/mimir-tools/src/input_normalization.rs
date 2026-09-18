//! Schema-directed decoding and structural repair of tool arguments.
//!
//! One normalizer owns every automatic input correction: stringified JSON
//! containers, misplaced properties, unwrapped array items, singular names
//! and single strings for required arrays, and numeric maximum violations. A repair is kept
//! only when the fully repaired input validates against the pinned schema,
//! so the strict schema remains the single contract and this module the
//! single forgiver.

use jsonschema::{
    JsonType, Validator,
    error::{TypeKind, ValidationError, ValidationErrorKind},
};
use serde_json::Value;

/// Normalization passes before giving up. Every applied repair either
/// removes validation errors or moves stray fields one schema level deeper,
/// so real inputs finish far below this bound.
const MAX_PASSES: usize = 8;

/// One automatic correction derived from validation errors.
#[derive(Debug, Clone, PartialEq)]
enum RepairAction {
    /// Moves a misplaced property from an ancestor object to the object
    /// that requires it.
    Hoist {
        from: String,
        to: String,
        key: String,
    },
    /// Wraps an object's stray fields into its missing required
    /// array-of-objects property as a single item.
    Wrap {
        at: String,
        property: String,
        keys: Vec<String>,
    },
    /// Converts a singular sibling property into the required array form.
    SingularToArray {
        at: String,
        from: String,
        to: String,
    },
    /// Clamps a number to the schema maximum.
    Clamp { at: String, limit: Value },
}

/// Owned facts extracted from one validation pass. Validation errors borrow
/// the candidate input, so the facts are collected while that borrow is
/// live and repairs are applied after it ends.
#[derive(Default)]
struct ValidationFacts {
    missing: Vec<(String, String)>,
    forbidden: Vec<(String, Vec<String>)>,
    maximums: Vec<(String, Value)>,
    decodes: Vec<(String, Value)>,

    array_strings: Vec<String>,
}

/// Decodes stringified containers and repairs common structural slips.
///
/// Returns the effective input plus one short description per applied
/// repair. The descriptions are empty when the input was already valid or
/// when no repair produced a fully valid input; in that case the original
/// input is returned unchanged so validation reports the real problem.
pub(crate) fn normalize(
    validator: &Validator,
    schema: &Value,
    input: Value,
) -> (Value, Vec<String>) {
    if validator.is_valid(&input) {
        return (input, Vec::new());
    }
    let original = input.clone();
    let mut candidate = input;
    let mut repairs = Vec::new();
    for _ in 0..MAX_PASSES {
        let mut facts = ValidationFacts::default();
        for error in validator.iter_errors(&candidate) {
            collect_facts(&error, &mut facts);
        }
        let mut changed = false;
        for (action, description) in derive_repairs(schema, &facts) {
            if apply(&mut candidate, &action) {
                repairs.push(description);
                changed = true;
            }
        }
        for (path, decoded) in facts.decodes {
            if let Some(value) = candidate.pointer_mut(&path)
                && value.is_string()
            {
                *value = decoded;
                repairs.push(format!(
                    "\"{}\" decoded from a JSON string",
                    describe_pointer(&path)
                ));
                changed = true;
            }
        }

        for path in facts.array_strings {
            if let Some(value) = candidate.pointer_mut(&path)
                && value.is_string()
            {
                *value = Value::Array(vec![value.clone()]);
                repairs.push(format!(
                    "\"{}\" wrapped a single string into a one-element array",
                    describe_pointer(&path)
                ));
                changed = true;
            }
        }
        if !changed {
            return (original, Vec::new());
        }
        if validator.is_valid(&candidate) {
            return (candidate, repairs);
        }
    }
    (original, Vec::new())
}

/// Renders an instance pointer for short repair and rejection messages.
pub(crate) fn describe_pointer(pointer: &str) -> String {
    if pointer.is_empty() {
        return "the request root".to_string();
    }
    let mut out = String::new();
    for token in pointer.split('/').filter(|token| !token.is_empty()) {
        if is_index_token(token) {
            out.push('[');
            out.push_str(token);
            out.push(']');
        } else {
            if !out.is_empty() {
                out.push('.');
            }
            out.push_str(token);
        }
    }
    out
}

fn is_index_token(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_digit())
}

fn collect_facts(error: &ValidationError<'_>, facts: &mut ValidationFacts) {
    match error.kind() {
        ValidationErrorKind::AnyOf { .. }
        | ValidationErrorKind::OneOfNotValid { .. }
        | ValidationErrorKind::Type { .. } => {
            collect_string_facts(error, facts);
        }
        ValidationErrorKind::Required { property } => {
            if let Some(name) = property.as_str() {
                facts
                    .missing
                    .push((error.instance_path().to_string(), name.to_string()));
            }
        }
        ValidationErrorKind::AdditionalProperties { unexpected } if !unexpected.is_empty() => {
            let pointer = error.instance_path().to_string();
            match facts.forbidden.iter_mut().find(|(at, _)| *at == pointer) {
                Some((_, keys)) => keys.extend(unexpected.iter().cloned()),
                None => facts.forbidden.push((pointer, unexpected.clone())),
            }
        }
        ValidationErrorKind::Maximum { limit } if limit.is_number() => {
            facts
                .maximums
                .push((error.instance_path().to_string(), limit.clone()));
        }
        _ => {}
    }
}

/// Derives structural repairs from one pass of validation facts.
fn derive_repairs(schema: &Value, facts: &ValidationFacts) -> Vec<(RepairAction, String)> {
    let mut repairs = Vec::new();

    // Move a misplaced property from an ancestor to the sole object that
    // requires it. More than one object missing the property stays
    // ambiguous and is left to schema rejection.
    for (target, key) in &facts.missing {
        let sources = facts
            .forbidden
            .iter()
            .filter(|(at, keys)| keys.contains(key) && is_ancestor(at, target))
            .collect::<Vec<_>>();
        let missing_count = facts.missing.iter().filter(|(_, name)| name == key).count();
        if sources.len() == 1 && missing_count == 1 {
            let (source, _) = sources[0];
            repairs.push((
                RepairAction::Hoist {
                    from: source.clone(),
                    to: target.clone(),
                    key: key.clone(),
                },
                format!(
                    "\"{key}\" moved from {} into {}",
                    describe_pointer(source),
                    describe_pointer(target)
                ),
            ));
        }
    }

    // Wrap stray fields into the missing required array-of-objects property
    // of the same object.
    for (at, keys) in &facts.forbidden {
        for (missing_at, property) in &facts.missing {
            if missing_at != at {
                continue;
            }
            let Some(property_schema) = schema_at(schema, at)
                .and_then(|object| object.get("properties"))
                .and_then(|properties| properties.get(property))
            else {
                continue;
            };
            if !is_array_of_objects(property_schema) {
                continue;
            }
            repairs.push((
                RepairAction::Wrap {
                    at: at.clone(),
                    property: property.clone(),
                    keys: keys.clone(),
                },
                format!(
                    "stray fields at {} wrapped into \"{property}\"",
                    describe_pointer(at)
                ),
            ));
            break;
        }
    }

    // Convert a singular sibling of a missing required array-of-strings
    // property (for example `path` for `paths`).
    for (at, property) in &facts.missing {
        let Some(property_schema) = schema_at(schema, at)
            .and_then(|object| object.get("properties"))
            .and_then(|properties| properties.get(property))
        else {
            continue;
        };
        if !is_array_of_strings(property_schema) {
            continue;
        }
        if let Some((_, keys)) = facts
            .forbidden
            .iter()
            .find(|(forbidden_at, _)| forbidden_at == at)
        {
            for key in keys {
                if property == &format!("{key}s") || property == &format!("{key}es") {
                    repairs.push((
                        RepairAction::SingularToArray {
                            at: at.clone(),
                            from: key.clone(),
                            to: property.clone(),
                        },
                        format!("\"{key}\" converted to required array \"{property}\""),
                    ));
                    break;
                }
            }
        }
    }

    // Clamp numeric maximum violations to the schema limit.
    for (pointer, limit) in &facts.maximums {
        repairs.push((
            RepairAction::Clamp {
                at: pointer.clone(),
                limit: limit.clone(),
            },
            format!(
                "value at {} clamped to {}",
                describe_pointer(pointer),
                limit.as_f64().unwrap_or_default()
            ),
        ));
    }

    repairs
}

/// Applies one repair; returns `false` without mutating when the action no
/// longer fits the candidate.
fn apply(candidate: &mut Value, action: &RepairAction) -> bool {
    match action {
        RepairAction::Hoist { from, to, key } => {
            let value = candidate
                .pointer(from)
                .and_then(|object| object.get(key))
                .cloned();
            let Some(value) = value else {
                return false;
            };
            let source_object = candidate
                .pointer(from)
                .is_some_and(serde_json::Value::is_object);
            let Some(target) = candidate.pointer(to).and_then(Value::as_object) else {
                return false;
            };
            if !source_object || target.contains_key(key) {
                return false;
            }
            if let Some(source) = candidate.pointer_mut(from).and_then(Value::as_object_mut) {
                source.remove(key);
            }
            if let Some(target) = candidate.pointer_mut(to).and_then(Value::as_object_mut) {
                target.insert(key.clone(), value);
            }
            true
        }
        RepairAction::Wrap { at, property, keys } => {
            let Some(object) = candidate.pointer_mut(at).and_then(Value::as_object_mut) else {
                return false;
            };
            if object.contains_key(property) || keys.is_empty() {
                return false;
            }
            let mut item = serde_json::Map::new();
            for key in keys {
                if let Some(value) = object.remove(key) {
                    item.insert(key.clone(), value);
                }
            }
            if item.is_empty() {
                return false;
            }
            object.insert(property.clone(), Value::Array(vec![Value::Object(item)]));
            true
        }
        RepairAction::SingularToArray { at, from, to } => {
            let Some(object) = candidate.pointer_mut(at).and_then(Value::as_object_mut) else {
                return false;
            };
            let Some(existing) = object.get(from) else {
                return false;
            };
            if !existing.is_string() && !existing.is_array() || object.contains_key(to) {
                return false;
            }
            let Some(value) = object.remove(from) else {
                return false;
            };
            let array = match value {
                Value::String(text) => Value::Array(vec![Value::String(text)]),
                Value::Array(items) => Value::Array(items),
                _ => return false,
            };
            object.insert(to.clone(), array);
            true
        }
        RepairAction::Clamp { at, limit } => {
            let Some(value) = candidate.pointer_mut(at) else {
                return false;
            };
            let Some(current) = value.as_f64() else {
                return false;
            };
            let Some(bound) = limit.as_f64() else {
                return false;
            };
            if current <= bound {
                return false;
            }
            *value = limit.clone();
            true
        }
    }
}

fn is_ancestor(ancestor: &str, descendant: &str) -> bool {
    if ancestor.is_empty() {
        return !descendant.is_empty();
    }
    descendant.starts_with(&format!("{ancestor}/"))
}

/// Resolves the sub-schema that governs one instance pointer by walking
/// object properties and array items. Returns `None` when the schema cannot
/// be statically resolved (for example across `$ref` targets).
fn schema_at<'a>(schema: &'a Value, pointer: &str) -> Option<&'a Value> {
    let mut current = schema;
    for token in pointer.split('/').filter(|token| !token.is_empty()) {
        if is_index_token(token) && current.get("items").is_some() {
            current = current.get("items")?;
        } else {
            current = current
                .get("properties")
                .and_then(|properties| properties.get(token))?;
        }
    }
    Some(current)
}

fn is_array_of_objects(schema: &Value) -> bool {
    schema.get("type") == Some(&Value::String("array".into()))
        && schema
            .get("items")
            .and_then(|items| items.get("type"))
            .is_some_and(|kind| kind == "object")
}

fn is_array_of_strings(schema: &Value) -> bool {
    schema.get("type") == Some(&Value::String("array".into()))
        && schema
            .get("items")
            .and_then(|items| items.get("type"))
            .is_some_and(|kind| kind == "string")
}

/// Collects string-shape repairs from one validation error, recursing
/// through union branches: JSON-encoded containers decode in place, and a
/// plain string where an array is required wraps into a one-element array.
fn collect_string_facts(error: &ValidationError<'_>, facts: &mut ValidationFacts) {
    match error.kind() {
        ValidationErrorKind::AnyOf { context } | ValidationErrorKind::OneOfNotValid { context } => {
            for branch in context {
                for error in branch {
                    collect_string_facts(error, facts);
                }
            }
        }
        ValidationErrorKind::Type { kind } => {
            collect_string_repair(error, kind, &mut facts.decodes);
            if expects_array(kind) && error.instance().is_string() {
                facts.array_strings.push(error.instance_path().to_string());
            }
        }
        _ => {}
    }
}

/// Returns true when the expected type set includes an array.
fn expects_array(kind: &TypeKind) -> bool {
    match kind {
        TypeKind::Single(ty) => *ty == JsonType::Array,
        TypeKind::Multiple(types) => types.contains(JsonType::Array),
    }
}

fn collect_string_repair(
    error: &ValidationError<'_>,
    kind: &TypeKind,
    repairs: &mut Vec<(String, Value)>,
) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn edit_shape_schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "files": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "path": {"type": "string"},
                            "edits": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "properties": {
                                        "edit_type": {"type": "string"},
                                        "anchor": {"type": "string"},
                                        "text": {"type": "string"}
                                    },
                                    "required": ["edit_type", "anchor", "text"]
                                }
                            }
                        },
                        "required": ["path", "edits"]
                    }
                }
            },
            "required": ["files"]
        })
    }

    fn read_shape_schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1}
            },
            "required": ["paths"]
        })
    }

    fn clamp_schema() -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": {"type": "string"},
                "context_lines": {"type": "integer", "minimum": 0, "maximum": 5}
            },
            "required": ["pattern"]
        })
    }

    fn run(schema: &Value, input: Value) -> (Value, Vec<String>) {
        let validator = jsonschema::validator_for(schema).unwrap();
        normalize(&validator, schema, input)
    }

    #[test]
    fn valid_input_passes_through_without_repairs() {
        let schema = edit_shape_schema();
        let input = json!({"files": [{"path": "a.rs", "edits": [
            {"edit_type": "replace", "anchor": "Beacon§old", "text": "new"}
        ]}]});
        let (value, repairs) = run(&schema, input.clone());
        assert_eq!(value, input);
        assert!(repairs.is_empty());
    }

    #[test]
    fn hoists_top_level_property_into_the_object_requiring_it() {
        let schema = edit_shape_schema();
        let input = json!({
            "files": [{"edits": [{"edit_type": "replace", "anchor": "Beacon§old", "text": "new"}]}],
            "path": "a.rs"
        });
        let (value, repairs) = run(&schema, input);
        assert_eq!(
            value,
            json!({"files": [{"path": "a.rs", "edits": [
                {"edit_type": "replace", "anchor": "Beacon§old", "text": "new"}
            ]}]})
        );
        assert_eq!(
            repairs,
            vec!["\"path\" moved from the request root into files[0]".to_string()]
        );
    }

    #[test]
    fn ambiguous_hoist_targets_stay_rejected() {
        let schema = edit_shape_schema();
        let input = json!({
            "files": [
                {"edits": [{"edit_type": "replace", "anchor": "A§x", "text": "n"}]},
                {"edits": [{"edit_type": "replace", "anchor": "B§y", "text": "m"}]}
            ],
            "path": "a.rs"
        });
        let (value, repairs) = run(&schema, input.clone());
        assert_eq!(value, input);
        assert!(repairs.is_empty());
    }

    #[test]
    fn wraps_bare_edit_fields_into_the_required_array() {
        let schema = edit_shape_schema();
        let input = json!({
            "files": [{
                "path": "a.rs",
                "edit_type": "replace",
                "anchor": "Beacon§old",
                "text": "new"
            }]
        });
        let (value, repairs) = run(&schema, input);
        assert_eq!(
            value,
            json!({"files": [{"path": "a.rs", "edits": [
                {"edit_type": "replace", "anchor": "Beacon§old", "text": "new"}
            ]}]})
        );
        assert_eq!(
            repairs,
            vec!["stray fields at files[0] wrapped into \"edits\"".to_string()]
        );
    }

    #[test]
    fn wraps_top_level_single_edit_in_two_passes() {
        let schema = edit_shape_schema();
        let input = json!({
            "path": "a.rs",
            "edit_type": "replace",
            "anchor": "Beacon§old",
            "text": "new"
        });
        let (value, repairs) = run(&schema, input);
        assert_eq!(
            value,
            json!({"files": [{"path": "a.rs", "edits": [
                {"edit_type": "replace", "anchor": "Beacon§old", "text": "new"}
            ]}]})
        );
        assert_eq!(
            repairs,
            vec![
                "stray fields at the request root wrapped into \"files\"".to_string(),
                "stray fields at files[0] wrapped into \"edits\"".to_string()
            ]
        );
    }

    #[test]
    fn bare_fields_without_any_path_stay_rejected() {
        let schema = edit_shape_schema();
        let input = json!({"files": [{
            "edit_type": "replace",
            "anchor": "Beacon§old",
            "text": "new"
        }]});
        let (value, repairs) = run(&schema, input.clone());
        assert_eq!(value, input);
        assert!(repairs.is_empty());
    }

    #[test]
    fn converts_singular_property_to_required_array() {
        let schema = read_shape_schema();
        let (value, repairs) = run(&schema, json!({"path": "sample.txt"}));
        assert_eq!(value, json!({"paths": ["sample.txt"]}));
        assert_eq!(
            repairs,
            vec!["\"path\" converted to required array \"paths\"".to_string()]
        );
    }

    #[test]
    fn wraps_a_single_string_value_into_the_required_array() {
        let schema = read_shape_schema();
        let (value, repairs) = run(&schema, json!({"paths": "sample.txt"}));
        assert_eq!(value, json!({"paths": ["sample.txt"]}));
        assert_eq!(
            repairs,
            vec!["\"paths\" wrapped a single string into a one-element array".to_string()]
        );
    }

    #[test]
    fn clamps_numbers_above_the_schema_maximum() {
        let schema = clamp_schema();
        let (value, repairs) = run(&schema, json!({"pattern": "x", "context_lines": 12}));
        assert_eq!(value, json!({"pattern": "x", "context_lines": 5}));
        assert_eq!(
            repairs,
            vec!["value at context_lines clamped to 5".to_string()]
        );
    }

    #[test]
    fn irreparable_input_returns_original_without_repairs() {
        let schema = read_shape_schema();
        let input = json!({"file": "sample.txt"});
        let (value, repairs) = run(&schema, input.clone());
        assert_eq!(value, input);
        assert!(repairs.is_empty());
    }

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
        let (value, repairs) = normalize(&validator, &schema, input);
        assert_eq!(value, expected);
        assert_eq!(
            repairs,
            vec![
                "\"files\" decoded from a JSON string".to_string(),
                "\"files[0]\" decoded from a JSON string".to_string(),
                "\"files[0].edits\" decoded from a JSON string".to_string(),
                "\"files[0].edits[0]\" decoded from a JSON string".to_string(),
            ]
        );
    }

    #[test]
    fn decodes_union_branch_fields() {
        for keyword in ["oneOf", "anyOf"] {
            let schema = json!({keyword: [
                {"type": "object", "properties": {"kind": {"const": "launch"}, "brief": {"type": "object"}}, "required": ["kind", "brief"]},
                {"type": "object", "properties": {"kind": {"const": "continue"}, "handle": {"type": "string"}}, "required": ["kind", "handle"]}
            ]});
            let validator = jsonschema::validator_for(&schema).unwrap();
            let (value, repairs) = normalize(
                &validator,
                &schema,
                json!({"kind": "launch", "brief": "{}"}),
            );
            assert_eq!(value, json!({"kind": "launch", "brief": {}}));
            assert_eq!(
                repairs,
                vec!["\"brief\" decoded from a JSON string".to_string()]
            );
            let (value, repairs) = normalize(
                &validator,
                &schema,
                json!("{\"kind\":\"launch\",\"brief\":{}}"),
            );
            assert_eq!(value, json!({"kind": "launch", "brief": {}}));
            assert_eq!(
                repairs,
                vec!["\"the request root\" decoded from a JSON string".to_string()]
            );
        }
    }

    #[test]
    fn preserves_valid_strings_and_rejects_incomplete_repairs() {
        let schema = json!({
            "type": "object", "properties": {
                "data": {"type": ["string", "object"]},
                "items": {"type": "array", "items": {"type": "integer"}}
            }, "required": ["items"], "additionalProperties": false
        });
        let validator = jsonschema::validator_for(&schema).unwrap();
        for input in [
            json!({"data": "{}", "items": []}),
            json!({"data": "{}", "items": "[1]", "unexpected": true}),
            json!({"items": "[\"1\"]"}),
            json!({"items": "not json"}),
            json!({"items": "1"}),
            json!({"data": "{}"}),
        ] {
            let (value, repairs) = normalize(&validator, &schema, input.clone());
            assert_eq!(value, input);
            assert!(repairs.is_empty());
        }
        let (value, repairs) =
            normalize(&validator, &schema, json!({"data": "{}", "items": "[1]"}));
        assert_eq!(value, json!({"data": "{}", "items": [1]}));
        assert_eq!(
            repairs,
            vec!["\"items\" decoded from a JSON string".to_string()]
        );
    }
}
