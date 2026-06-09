use ratatui::text::Line;

pub(super) fn is_plain_section_heading(line: &Line<'_>, preformatted: bool) -> bool {
    if preformatted || line.spans.is_empty() {
        return false;
    }

    let text = line_text(line);
    let trimmed = text.trim();
    is_title_case_heading_text(trimmed)
}

pub(super) fn is_sentence_case_section_heading(line: &Line<'_>, preformatted: bool) -> bool {
    if preformatted || line.spans.is_empty() {
        return false;
    }

    let text = line_text(line);
    let trimmed = text.trim();
    is_sentence_case_heading_text(trimmed)
}

pub(super) fn is_section_heading_phrase(text: &str) -> bool {
    is_title_case_heading_text(text.trim()) || is_sentence_case_heading_text(text.trim())
}

fn is_title_case_heading_text(trimmed: &str) -> bool {
    if !heading_base_shape(trimmed) {
        return false;
    }

    let mut word_count = 0usize;
    for word in trimmed.split_whitespace().map(clean_heading_word) {
        if word.is_empty() || word == "&" {
            continue;
        }
        word_count = word_count.saturating_add(1);
        if !is_title_heading_word(word) {
            return false;
        }
    }

    (2..=8).contains(&word_count)
}

fn is_sentence_case_heading_text(trimmed: &str) -> bool {
    if !heading_base_shape(trimmed) {
        return false;
    }

    let mut words = trimmed
        .split_whitespace()
        .map(clean_heading_word)
        .filter(|word| !word.is_empty() && *word != "&");
    let Some(first) = words.next() else {
        return false;
    };
    if !starts_with_uppercase_alpha(first) {
        return false;
    }

    let mut word_count = 1usize;
    for word in words {
        word_count = word_count.saturating_add(1);
        if word_count > 6 || !is_sentence_heading_word(word) {
            return false;
        }
    }

    (2..=6).contains(&word_count)
}

fn heading_base_shape(trimmed: &str) -> bool {
    !(trimmed.len() > 80 || trimmed.ends_with(['.', ',', ';']) || starts_with_plain_marker(trimmed))
}

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn starts_with_plain_marker(text: &str) -> bool {
    let marker = text.chars().next().is_some_and(|ch| {
        matches!(
            ch,
            '#' | '>' | '|' | '│' | '┌' | '└' | '●' | '•' | '-' | '*'
        )
    });
    marker || text.chars().next().is_some_and(char::is_numeric)
}

fn clean_heading_word(word: &str) -> &str {
    word.trim_matches(|ch: char| {
        matches!(
            ch,
            '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | ':' | '/'
        )
    })
}

fn is_title_heading_word(word: &str) -> bool {
    const CONNECTORS: &[&str] = &[
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the",
        "to", "via", "with", "vs",
    ];

    let lowercase = word.to_ascii_lowercase();
    if CONNECTORS.contains(&lowercase.as_str()) {
        return true;
    }

    word.chars()
        .find(|ch| ch.is_alphabetic())
        .is_some_and(char::is_uppercase)
}

fn is_sentence_heading_word(word: &str) -> bool {
    if is_all_caps_word(word) {
        return true;
    }

    word.chars()
        .find(|ch| ch.is_alphabetic())
        .is_some_and(char::is_lowercase)
}

fn starts_with_uppercase_alpha(word: &str) -> bool {
    word.chars()
        .find(|ch| ch.is_alphabetic())
        .is_some_and(char::is_uppercase)
}

fn is_all_caps_word(word: &str) -> bool {
    let mut has_alpha = false;
    for ch in word.chars().filter(|ch| ch.is_alphabetic()) {
        has_alpha = true;
        if ch.is_lowercase() {
            return false;
        }
    }
    has_alpha
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_short_title_case_section_heading() {
        assert!(is_plain_section_heading(
            &Line::from("Summary of Capabilities"),
            false
        ));
    }

    #[test]
    fn ignores_wrapped_sentence_continuation() {
        assert!(!is_plain_section_heading(
            &Line::from("that continues naturally."),
            false
        ));
    }

    #[test]
    fn ignores_list_or_table_lines() {
        assert!(!is_plain_section_heading(
            &Line::from("- Summary Item"),
            false
        ));
        assert!(!is_plain_section_heading(
            &Line::from("| Component | Technology |"),
            false
        ));
    }

    #[test]
    fn ignores_preformatted_heading_like_text() {
        assert!(!is_plain_section_heading(
            &Line::from("Summary of Capabilities"),
            true
        ));
    }

    #[test]
    fn detects_short_sentence_case_section_heading_phrase() {
        assert!(is_sentence_case_section_heading(
            &Line::from("Summary table"),
            false
        ));
    }

    #[test]
    fn shared_phrase_classifier_accepts_title_or_sentence_case() {
        assert!(is_section_heading_phrase("Summary of Capabilities"));
        assert!(is_section_heading_phrase("Summary table"));
    }
}
