//! Markdown helpers shared by plans, skills, subagent definitions and memory.

/// Split a document that opens with a `---` frontmatter block into its YAML
/// and body. A leading BOM and CRLF line endings are accepted; both delimiters
/// must be whole lines. `None` when there is no complete block.
#[must_use]
pub fn split_frontmatter(markdown: &str) -> Option<(&str, &str)> {
    let markdown = markdown.strip_prefix('\u{feff}').unwrap_or(markdown);
    let after_open = markdown
        .strip_prefix("---\n")
        .or_else(|| markdown.strip_prefix("---\r\n"))?;
    let mut yaml_len = 0;
    for line in after_open.split_inclusive('\n') {
        if line.trim_end_matches(['\r', '\n']) == "---" {
            return Some((
                &after_open[..yaml_len],
                &after_open[yaml_len + line.len()..],
            ));
        }
        yaml_len += line.len();
    }
    None
}

/// The body after a frontmatter block, or the whole document without one.
#[must_use]
pub fn strip_frontmatter(markdown: &str) -> &str {
    split_frontmatter(markdown).map_or(markdown, |(_, body)| body)
}

/// Each line with whether it is ordinary text: fence delimiters and the lines
/// between them are not. Fences may be indented (e.g. inside list items).
pub fn fenced_lines(markdown: &str) -> impl Iterator<Item = (&str, bool)> {
    let mut fence: Option<(char, usize)> = None;
    markdown.lines().map(move |line| {
        let text = line.trim_start();
        let marker = text.chars().next().unwrap_or_default();
        let count = text.chars().take_while(|ch| *ch == marker).count();
        let was_fenced = fence.is_some();
        if let Some((open, length)) = fence {
            if marker == open && count >= length && text[count..].trim().is_empty() {
                fence = None;
            }
        } else if matches!(marker, '`' | '~') && count >= 3 {
            fence = Some((marker, count));
        }
        (line, !was_fenced && fence.is_none())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontmatter_needs_whole_line_delimiters() {
        assert_eq!(
            split_frontmatter("\u{feff}---\r\nname: a\r\n---\r\nbody"),
            Some(("name: a\r\n", "body"))
        );
        assert_eq!(split_frontmatter("---\n---\n"), Some(("", "")));
        assert_eq!(split_frontmatter("---\nname: a\n----\nbody"), None);
        assert_eq!(strip_frontmatter("no frontmatter"), "no frontmatter");
        assert_eq!(strip_frontmatter("---\na: 1\n---\n# Title"), "# Title");
    }

    #[test]
    fn fenced_lines_mark_fences_and_their_contents() {
        let text = "a\n  ```rust\n# not a heading\n  ```\n~~~~\nb\n~~~\n~~~~\nc";
        let outside = fenced_lines(text)
            .filter(|(_, outside)| *outside)
            .map(|(line, _)| line)
            .collect::<Vec<_>>();
        assert_eq!(outside, ["a", "c"]);
    }
}
