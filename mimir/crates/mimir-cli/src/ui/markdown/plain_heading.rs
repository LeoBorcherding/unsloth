use ratatui::text::Line;

pub(super) fn is_plain_section_heading(line: &Line<'_>, preformatted: bool) -> bool {
    if preformatted || line.spans.is_empty() {
        return false;
    }

    let text = line_text(line);
    let trimmed = text.trim();
    if trimmed.len() > 80 || trimmed.ends_with(['.', ',', ';']) || starts_with_plain_marker(trimmed)
    {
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
}
