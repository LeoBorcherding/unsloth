//! Text boundary helpers shared across runtime crates.

/// Returns at most `max_chars` Unicode scalar values.
#[must_use]
pub fn take_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

/// Truncates text at the end and appends `marker` when needed.
#[must_use]
pub fn truncate_end_with_marker(text: &str, max_chars: usize, marker: &str) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }

    let marker_chars = marker.chars().count();
    let keep_chars = max_chars.saturating_sub(marker_chars);
    let mut truncated = take_chars(text, keep_chars);
    truncated.push_str(marker);
    truncated
}

/// Truncates the middle of text and inserts `marker` when needed.
#[must_use]
pub fn truncate_middle_with_marker(text: &str, max_chars: usize, marker: &str) -> String {
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }

    let marker_chars = marker.chars().count();
    if max_chars <= marker_chars {
        return marker.trim().to_string();
    }

    let keep_chars = max_chars - marker_chars;
    let head_chars = keep_chars / 2;
    let tail_chars = keep_chars - head_chars;
    let head = take_chars(text, head_chars);
    let tail = text
        .chars()
        .rev()
        .take(tail_chars)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<String>();
    format!("{head}{marker}{tail}")
}

/// Returns a prefix bounded by bytes without splitting a character.
#[must_use]
pub fn prefix_bytes_on_char_boundary(value: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(value.len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// Returns a suffix bounded by bytes without splitting a character.
#[must_use]
pub fn suffix_bytes_on_char_boundary(value: &str, max_bytes: usize) -> &str {
    let mut start = value.len().saturating_sub(max_bytes);
    while !value.is_char_boundary(start) {
        start += 1;
    }
    &value[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_chars_does_not_split_multibyte_text() {
        assert_eq!(take_chars("åßcd", 3), "åßc");
    }

    #[test]
    fn end_truncation_preserves_existing_marker_behavior() {
        assert_eq!(truncate_end_with_marker("abcdef", 5, "..."), "ab...");
        assert_eq!(truncate_end_with_marker("abcdef", 2, "..."), "...");
    }

    #[test]
    fn middle_truncation_keeps_head_and_tail() {
        assert_eq!(
            truncate_middle_with_marker("abcdefghij", 7, "..."),
            "ab...ij"
        );
    }

    #[test]
    fn byte_helpers_keep_valid_utf8_boundaries() {
        assert_eq!(prefix_bytes_on_char_boundary("åbc", 1), "");
        assert_eq!(suffix_bytes_on_char_boundary("abå", 1), "");
    }
}
