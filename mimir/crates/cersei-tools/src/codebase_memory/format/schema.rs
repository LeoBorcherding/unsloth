use serde_json::Value;

pub(super) fn compact_summary_value(value: &str) -> String {
    const MAX_SUMMARY_CHARS: usize = 120;
    let mut summary = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if summary.len() > MAX_SUMMARY_CHARS {
        let end = char_boundary_at_or_before(&summary, MAX_SUMMARY_CHARS);
        summary.truncate(end);
        summary.push_str("...");
    }
    summary
}

pub(super) fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

pub(super) fn quoted(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| format!("\"{value}\""))
}

pub(super) fn regex_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(
            ch,
            '\\' | '^' | '$' | '.' | '|' | '?' | '*' | '+' | '(' | ')' | '[' | ']' | '{' | '}'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

pub(super) fn with_metadata_fields(mut metadata: Value, fields: &Value) -> Value {
    if let (Some(metadata), Some(fields)) = (metadata.as_object_mut(), fields.as_object()) {
        for (key, value) in fields {
            metadata.insert(key.clone(), value.clone());
        }
    }
    metadata
}

pub(super) fn set_metadata_field(metadata: &mut Value, key: &str, value: Value) {
    if let Some(metadata) = metadata.as_object_mut() {
        metadata.insert(key.to_string(), value);
    }
}
