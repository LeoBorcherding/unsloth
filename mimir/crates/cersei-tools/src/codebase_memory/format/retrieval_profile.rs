use serde_json::{Map, Value};

use super::schema::{compact_summary_value, quoted};

pub(super) fn codebase_result_metadata(
    format: &str,
    total: u64,
    shown: u64,
    has_more: bool,
    args: &Value,
    anchor_count: usize,
    extra: Map<String, Value>,
) -> Value {
    let mut metadata = Map::new();
    metadata.insert("format".to_string(), Value::String(format.to_string()));
    metadata.insert("total".to_string(), Value::from(total));
    metadata.insert("shown".to_string(), Value::from(shown));
    metadata.insert("has_more".to_string(), Value::from(has_more));
    metadata.insert("zero_result".to_string(), Value::from(total == 0));
    metadata.insert("anchor_count".to_string(), Value::from(anchor_count));
    copy_arg_field(args, &mut metadata, "query");
    copy_arg_field(args, &mut metadata, "name_pattern");
    copy_arg_field(args, &mut metadata, "qn_pattern");
    copy_arg_field(args, &mut metadata, "pattern");
    copy_arg_field(args, &mut metadata, "path_filter");
    metadata.extend(extra);
    Value::Object(metadata)
}

pub(super) fn extra_metadata<const N: usize>(items: [(&str, Value); N]) -> Map<String, Value> {
    items
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

pub(super) fn copy_arg_field(args: &Value, target: &mut Map<String, Value>, key: &str) {
    if let Some(value) = args.get(key) {
        target.insert(key.to_string(), value.clone());
    }
}

pub(super) fn append_search_subject_fields(lines: &mut Vec<String>, args: &Value) {
    append_arg_string_field(lines, args, "query");
    append_arg_string_field(lines, args, "name_pattern");
    append_arg_string_field(lines, args, "qn_pattern");
    append_arg_string_field(lines, args, "pattern");
    append_arg_string_field(lines, args, "file_pattern");
    append_arg_string_field(lines, args, "path_filter");
    if let Some(semantic_query) = args.get("semantic_query") {
        lines.push(format!("semantic_query: {semantic_query}"));
    }
}

fn append_arg_string_field(lines: &mut Vec<String>, args: &Value, key: &str) {
    if let Some(value) = args.get(key).and_then(Value::as_str) {
        lines.push(format!("{key}: {}", quoted(&compact_summary_value(value))));
    }
}

pub(super) fn search_subject_label(args: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(query) = args.get("query").and_then(Value::as_str) {
        parts.push(format!("query=\"{}\"", compact_summary_value(query)));
    }
    if let Some(pattern) = args.get("name_pattern").and_then(Value::as_str) {
        parts.push(format!(
            "name_pattern=\"{}\"",
            compact_summary_value(pattern)
        ));
    }
    if let Some(pattern) = args.get("qn_pattern").and_then(Value::as_str) {
        parts.push(format!("qn_pattern=\"{}\"", compact_summary_value(pattern)));
    }
    if let Some(pattern) = args.get("pattern").and_then(Value::as_str) {
        parts.push(format!("pattern=\"{}\"", compact_summary_value(pattern)));
    }
    if let Some(path) = args.get("file_pattern").and_then(Value::as_str) {
        parts.push(format!("file_pattern=\"{}\"", compact_summary_value(path)));
    }
    if let Some(path) = args.get("path_filter").and_then(Value::as_str) {
        parts.push(format!("path_filter=\"{}\"", compact_summary_value(path)));
    }

    parts.join("; ")
}
