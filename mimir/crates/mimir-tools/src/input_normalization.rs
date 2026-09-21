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

pub(crate) mod diagnostics;
mod json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Policy {
    Schema,
    Edit,
    FinishGoal,
}

/// Normalization passes before giving up. Every applied repair either
/// removes validation errors or moves stray fields one schema level deeper,
/// so real inputs finish far below this bound.
const MAX_PASSES: usize = 8;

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
    policy: Policy,
) -> (Value, Vec<String>) {
    if validator.is_valid(&input) {
        return (input, Vec::new());
    }
    if input.to_string().len() > 1024 * 1024 || !within_depth_budget(&input) {
        return (input, Vec::new());
    }
    let original = input.clone();
    let mut candidate = input;
    let mut repairs = Vec::new();
    for _ in 0..MAX_PASSES {
        if !within_depth_budget(&candidate) {
            return (original, Vec::new());
        }
        let repairs_before = repairs.len();
        match policy {
            Policy::Schema => {}
            Policy::Edit => repair_edit_shape(&mut candidate, &mut repairs),
            Policy::FinishGoal => repair_goal_deliverable(&mut candidate, &mut repairs),
        }
        let mut facts = ValidationFacts::default();
        for error in validator.iter_errors(&candidate) {
            collect_facts(&error, &mut facts);
        }
        let mut changed = apply_repairs(schema, &facts, &mut candidate, &mut repairs)
            || repairs.len() != repairs_before;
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
        if within_depth_budget(&candidate) && validator.is_valid(&candidate) {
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

/// Derives and applies structural repairs from one validation pass, preserving
/// their established order.
fn apply_repairs(
    schema: &Value,
    facts: &ValidationFacts,
    candidate: &mut Value,
    repairs: &mut Vec<String>,
) -> bool {
    let mut changed = false;

    // Move a misplaced property from an ancestor to the sole object that
    // requires it. More than one object missing the property stays ambiguous.
    for (target, key) in &facts.missing {
        let mut sources = facts
            .forbidden
            .iter()
            .filter(|(at, keys)| keys.contains(key) && is_ancestor(at, target));
        let source = sources.next();
        let unambiguous = source.is_some()
            && sources.next().is_none()
            && facts.missing.iter().filter(|(_, name)| name == key).count() == 1;
        if unambiguous {
            let (source, _) = source.expect("checked above");
            if move_property(candidate, source, target, key) {
                repairs.push(format!(
                    "\"{key}\" moved from {} into {}",
                    describe_pointer(source),
                    describe_pointer(target)
                ));
                changed = true;
            }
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
            if is_array_of_objects(property_schema) && wrap_fields(candidate, at, property, keys) {
                repairs.push(format!(
                    "stray fields at {} wrapped into \"{property}\"",
                    describe_pointer(at)
                ));
                changed = true;
            }
            if is_array_of_objects(property_schema) {
                break;
            }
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
        let Some((_, keys)) = facts
            .forbidden
            .iter()
            .find(|(forbidden_at, _)| forbidden_at == at)
        else {
            continue;
        };
        for key in keys {
            if property == &format!("{key}s") || property == &format!("{key}es") {
                if singular_to_array(candidate, at, key, property) {
                    repairs.push(format!(
                        "\"{key}\" converted to required array \"{property}\""
                    ));
                    changed = true;
                }
                break;
            }
        }
    }

    // Clamp numeric maximum violations to the schema limit.
    for (pointer, limit) in &facts.maximums {
        let Some(value) = candidate.pointer_mut(pointer) else {
            continue;
        };
        if value
            .as_f64()
            .zip(limit.as_f64())
            .is_some_and(|(current, bound)| current > bound)
        {
            *value = limit.clone();
            repairs.push(format!(
                "value at {} clamped to {}",
                describe_pointer(pointer),
                limit.as_f64().unwrap_or_default()
            ));
            changed = true;
        }
    }

    changed
}

fn within_depth_budget(value: &Value) -> bool {
    let mut pending = vec![(value, 0)];
    while let Some((value, depth)) = pending.pop() {
        if depth > 64 {
            return false;
        }
        match value {
            Value::Array(array) => pending.extend(array.iter().map(|v| (v, depth + 1))),
            Value::Object(object) => pending.extend(object.values().map(|v| (v, depth + 1))),
            _ => {}
        }
    }
    true
}

/// Recover only observed single-file envelopes with complete edit values.
/// This never closes a source string, edit object, or edits array.
fn parse_single_file_fragment(fragment: &str, root_path: Option<&Value>) -> Option<Value> {
    let fragment = fragment.trim();
    if fragment.len() > 1024 * 1024 || !fragment.starts_with('[') {
        return None;
    }
    // An intact edits array followed by an explicit path and file/list closers.
    if let Some(tail) = fragment.strip_suffix(']')
        && let Some(file) = json::parse(&format!("{{\"edits\":{tail}"))
        && let Some(object) = file.as_object()
        && object.len() == 2
        && object.get("path").is_some_and(Value::is_string)
        && object.get("edits").is_some_and(Value::is_array)
    {
        return Some(file);
    }
    // [{"edits": [<complete edits>] with only the enclosing file/list left open.
    // The separately supplied root path must be the sole possible owner.
    root_path?.as_str()?;
    let completed = json::parse(&format!("{fragment}}}]"))?;
    let files = completed.as_array()?;
    let [file] = files.as_slice() else {
        return None;
    };
    let object = file.as_object()?;
    (object.len() == 1 && object.get("edits").is_some_and(Value::is_array)).then(|| file.clone())
}

/// Only a sole prose deliverable has an unambiguous held-answer interpretation.
/// Container-looking strings remain owned by schema-directed JSON decoding.
fn repair_goal_deliverable(candidate: &mut Value, repairs: &mut Vec<String>) {
    let Some(root) = candidate.as_object_mut() else {
        return;
    };
    if root.contains_key("final_answer") || root.contains_key("existing_assistant") {
        return;
    }
    let Some(Value::String(text)) = root.get("deliverable") else {
        return;
    };
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.starts_with(['{', '[']) || trimmed.starts_with("```") {
        return;
    }
    let answer = serde_json::json!({"kind":"final_answer", "text":text});
    root.insert("deliverable".into(), answer);
    repairs.push("plain-text deliverable wrapped as final_answer; text preserved".into());
}

/// Native edit policy is captured by type identity in the pinned descriptor.
fn repair_edit_shape(candidate: &mut Value, repairs: &mut Vec<String>) {
    let Some(root) = candidate.as_object_mut() else {
        return;
    };
    rename_edit_path(root, repairs);
    let root_path = root.get("path").cloned();
    if let Some(files) = root.get_mut("files") {
        if let Some(fragment) = files.as_str()
            && let Some(file) = parse_single_file_fragment(fragment, root_path.as_ref())
        {
            *files = Value::Array(vec![file]);
            repairs.push("single-file envelope reconstructed; edit text preserved".into());
        }
        if files.is_object() {
            *files = Value::Array(vec![files.clone()]);
            repairs.push("files object wrapped in an array".into());
        }
        if let Some(files) = files.as_array_mut() {
            for file in files.iter_mut().filter_map(Value::as_object_mut) {
                repair_file_shape(file, repairs);
            }
            if let [file] = files.as_mut_slice()
                && let Some(file) = file.as_object_mut()
                && !file.contains_key("path")
                && let Some(path) = root_path
            {
                file.insert("path".into(), path);
                root.remove("path");
                repairs.push("path moved from the request root into files[0]".into());
            }
        }
    } else {
        repair_file_shape(root, repairs);
    }
}

fn rename_edit_path(file: &mut serde_json::Map<String, Value>, repairs: &mut Vec<String>) {
    if !file.contains_key("path")
        && let Some(path) = file.remove("file_path")
    {
        file.insert("path".into(), path);
        repairs.push("file_path renamed to path".into());
    }
}

/// The same file shape is used directly at the root or inside a batch.
fn repair_file_shape(file: &mut serde_json::Map<String, Value>, repairs: &mut Vec<String>) {
    rename_edit_path(file, repairs);
    if !file.contains_key("edits") && file.contains_key("anchor") {
        let edit = ["anchor", "end_anchor", "edit_type", "text"]
            .into_iter()
            .filter_map(|key| file.remove(key).map(|value| (key.to_string(), value)))
            .collect::<serde_json::Map<_, _>>();
        file.insert("edits".into(), Value::Array(vec![Value::Object(edit)]));
        repairs.push("bare edit fields wrapped into edits".into());
    }
    let mut numbered = file
        .keys()
        .filter_map(|key| {
            let suffix = key.strip_prefix("edits")?;
            let index = suffix.parse::<usize>().ok()?;
            (index >= 2 && suffix == index.to_string()).then(|| (index, key.clone()))
        })
        .collect::<Vec<_>>();
    numbered.sort();
    if file.get("edits").is_some_and(Value::is_array)
        && numbered
            .iter()
            .all(|(_, key)| file.get(key).is_some_and(Value::is_array))
    {
        for (_, key) in numbered {
            let Value::Array(extra) = file.remove(&key).unwrap() else {
                unreachable!()
            };
            file.get_mut("edits")
                .unwrap()
                .as_array_mut()
                .unwrap()
                .extend(extra);
            repairs.push(format!("{key} appended to edits"));
        }
    }
}

fn move_property(candidate: &mut Value, from: &str, to: &str, key: &str) -> bool {
    let value = candidate
        .pointer(from)
        .and_then(|object| object.get(key))
        .cloned();
    let Some(value) = value else {
        return false;
    };
    if !candidate.pointer(from).is_some_and(Value::is_object)
        || candidate
            .pointer(to)
            .and_then(Value::as_object)
            .is_none_or(|target| target.contains_key(key))
    {
        return false;
    }
    if let Some(source) = candidate.pointer_mut(from).and_then(Value::as_object_mut) {
        source.remove(key);
    }
    if let Some(target) = candidate.pointer_mut(to).and_then(Value::as_object_mut) {
        target.insert(key.to_string(), value);
    }
    true
}

fn wrap_fields(candidate: &mut Value, at: &str, property: &str, keys: &[String]) -> bool {
    let Some(object) = candidate.pointer_mut(at).and_then(Value::as_object_mut) else {
        return false;
    };
    if object.contains_key(property) || keys.is_empty() {
        return false;
    }
    let item = keys
        .iter()
        .filter_map(|key| object.remove(key).map(|value| (key.clone(), value)))
        .collect::<serde_json::Map<_, _>>();
    if item.is_empty() {
        return false;
    }
    object.insert(
        property.to_string(),
        Value::Array(vec![Value::Object(item)]),
    );
    true
}

fn singular_to_array(candidate: &mut Value, at: &str, from: &str, to: &str) -> bool {
    let Some(object) = candidate.pointer_mut(at).and_then(Value::as_object_mut) else {
        return false;
    };
    if object.contains_key(to) {
        return false;
    }
    let value = match object.get(from) {
        Some(Value::String(text)) => Value::Array(vec![Value::String(text.clone())]),
        Some(Value::Array(items)) => Value::Array(items.clone()),
        _ => return false,
    };
    object.remove(from);
    object.insert(to.to_string(), value);
    true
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
    let Some(decoded) = json::parse(encoded) else {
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
                                        "end_anchor": {"type": "string"},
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
        normalize(&validator, schema, input, Policy::Schema)
    }

    #[test]
    fn observed_single_file_fragment_preserves_every_field() {
        // ChatGPT session 2026-09-21T07-51-12, user payload at line 114.
        let fragment = r#"[{"anchor": "Lemma§)", "edit_type": "replace", "end_anchor": "Found§)", "text": ")"}], "path": "/tmp/h3prompt/chain.py"}]"#;
        let schema = edit_shape_schema();
        let validator = jsonschema::validator_for(&schema).unwrap();
        let (value, repairs) =
            normalize(&validator, &schema, json!({"files":fragment}), Policy::Edit);
        assert_eq!(
            value,
            json!({"files":[{"path":"/tmp/h3prompt/chain.py", "edits":[{"anchor":"Lemma§)","edit_type":"replace","end_anchor":"Found§)","text":")"}]}]})
        );
        assert_eq!(repairs.len(), 1);
        for invalid in [
            fragment.trim_end_matches(']'),
            r#"[{"anchor":"Lemma","text":"truncated}], "path":"x"}]"#,
            r#"[], "path":"a", "path":"b"}]"#,
        ] {
            assert!(parse_single_file_fragment(invalid, None).is_none());
        }
    }

    #[test]
    fn incomplete_envelope_repair_rejects_missing_content_and_ambiguous_ownership() {
        let schema = crate::Tool::input_schema(&crate::anchor_edit::EditFileTool);
        let validator = jsonschema::validator_for(&schema).unwrap();
        for fragment in [
            r#"[{"edits":[{"anchor":"Beacon","text":"truncated"#,
            r#"[{"edits":[{"anchor":"Beacon","text":"complete"#,
            r#"[{"edits":[{"anchor":"Beacon","text":"a","text":"b"}]"#,
            r#"[{"path":"other","edits":[{"anchor":"Beacon","text":"new"}]"#,
            r#"[{"edits":[{"anchor":"Beacon","text":"a"}]},{"edits":[{"anchor":"Cedar","text":"b"}]"#,
            r#"[{"edits":[{"anchor":"Beacon","text":"a","unknown_operation":true}]"#,
        ] {
            let input = serde_json::json!({"path":"a", "files":fragment});
            assert_eq!(
                normalize(&validator, &schema, input.clone(), Policy::Edit),
                (input, vec![])
            );
        }
        let fragment = r#"[{"edits":[{"anchor":"Beacon","text":"new"}]"#;
        for input in [
            serde_json::json!({"files":fragment}),
            serde_json::json!({"path":7,"files":fragment}),
        ] {
            assert_eq!(
                normalize(&validator, &schema, input.clone(), Policy::Edit),
                (input, vec![])
            );
        }
        let input = serde_json::json!({"path":"a", "files":fragment});
        assert_eq!(
            normalize(&validator, &schema, input.clone(), Policy::Schema),
            (input, vec![])
        );
    }

    #[test]
    fn native_edit_repairs_preserve_all_operations_and_reject_conflicts() {
        let schema = crate::Tool::input_schema(&crate::anchor_edit::EditFileTool);
        let validator = jsonschema::validator_for(&schema).unwrap();
        let edit = json!({"anchor":"Beacon", "text":"λ braces } and ,] with \\ escapes"});
        let input = json!({"files":{"file_path":"a.rs","edits":[edit.clone()],"edits3":[edit.clone()],"edits2":[edit]}});
        let (value, repairs) = normalize(&validator, &schema, input.clone(), Policy::Edit);
        assert!(validator.is_valid(&value));
        assert_eq!(value["files"][0]["edits"].as_array().unwrap().len(), 3);
        assert!(!repairs.is_empty());
        assert_eq!(
            normalize(&validator, &schema, input.clone(), Policy::Schema).0,
            input
        );
        let conflict = json!({"files":[{"path":"a", "file_path":"b","edits":[]}]});
        assert_eq!(
            normalize(&validator, &schema, conflict.clone(), Policy::Edit),
            (conflict, vec![])
        );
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
        let (value, repairs) = normalize(&validator, &schema, input, Policy::Schema);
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
                Policy::Schema,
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
                Policy::Schema,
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
            let (value, repairs) = normalize(&validator, &schema, input.clone(), Policy::Schema);
            assert_eq!(value, input);
            assert!(repairs.is_empty());
        }
        let (value, repairs) = normalize(
            &validator,
            &schema,
            json!({"data": "{}", "items": "[1]"}),
            Policy::Schema,
        );
        assert_eq!(value, json!({"data": "{}", "items": [1]}));
        assert_eq!(
            repairs,
            vec!["\"items\" decoded from a JSON string".to_string()]
        );
    }
}
