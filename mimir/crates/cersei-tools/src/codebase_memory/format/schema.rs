use serde_json::Value;

const MAX_RAW_JSON_CHARS: usize = 4_000;

/// Parses the final JSON line from codebase-memory output.
#[must_use]
pub fn parse_last_json_line(output: &str) -> Option<Value> {
    output
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str(line.trim()).ok())
}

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

pub(super) fn compact_raw_json_capped(value: &Value) -> String {
    let mut content = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    if content.len() > MAX_RAW_JSON_CHARS {
        let end = char_boundary_at_or_before(&content, MAX_RAW_JSON_CHARS);
        content.truncate(end);
        content.push_str("\n[truncated]");
    }
    content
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
