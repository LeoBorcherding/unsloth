//! Bounded repair parsing; quoted source text is copied byte for byte.
use serde_json::Value;

pub(super) fn parse(text: &str) -> Option<Value> {
    if text.len() > 1024 * 1024 {
        return None;
    }
    let text = text.trim();
    let text = if text.starts_with("```json\n") || text.starts_with("```\n") {
        text.split_once('\n')?.1.strip_suffix("```")?.trim()
    } else {
        text
    };
    if !text.starts_with(['{', '[']) {
        return None;
    }
    let mut cleaned = String::with_capacity(text.len());
    let mut quoted = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut keys = Vec::<std::collections::HashSet<String>>::new();
    let mut string_start = 0;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if quoted {
            cleaned.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
                if chars.clone().find(|c| !c.is_whitespace()) == Some(':') {
                    let key: String = serde_json::from_str(&cleaned[string_start..]).ok()?;
                    if !keys.last_mut()?.insert(key) {
                        return None;
                    }
                }
            }
            continue;
        }
        match ch {
            '"' => {
                quoted = true;
                string_start = cleaned.len();
            }
            '{' | '[' => {
                keys.push(std::collections::HashSet::new());
                depth += 1;
                if depth > 64 {
                    return None;
                }
            }
            '}' | ']' => {
                keys.pop()?;
                depth = depth.checked_sub(1)?;
            }
            ',' => {
                if matches!(chars.clone().find(|c| !c.is_whitespace()), Some('}' | ']')) {
                    continue;
                }
            }
            _ => {}
        }
        cleaned.push(ch);
    }
    if quoted || depth != 0 {
        return None;
    }
    serde_json::from_str(&cleaned).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_repairs_delimiters_outside_strings() {
        let source = "braces }, commas ,] and Unicode λ with \\\"escapes";
        let encoded = serde_json::to_string(source).unwrap();
        let input = format!("```json\n{{\"text\":{encoded},}}\n```");
        assert_eq!(parse(&input).unwrap()["text"], source);
        assert!(parse("{\"text\":\"truncated}").is_none());
        assert!(parse("{\"path\":\"a\",\"path\":\"b\"}").is_none());
        assert!(parse(&format!("{}{}", "[".repeat(65), "]".repeat(65))).is_none());
        assert!(parse(&format!("[\"{}\"]", "x".repeat(1024 * 1024))).is_none());
    }
}
