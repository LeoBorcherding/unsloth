use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::{MarkdownLine, MarkdownLineKind};

#[must_use]
pub(super) fn is_mermaid_language(language: &str) -> bool {
    language.eq_ignore_ascii_case("mermaid")
}

pub(super) fn render_body(
    source: &str,
    width: u16,
    style: Style,
) -> Result<Vec<MarkdownLine>, mermaid_text::Error> {
    let max_width = usize::from(width.max(1));
    let rendered = mermaid_text::render_with_width(source, Some(max_width))?;

    Ok(rendered
        .lines()
        .map(|line| MarkdownLine {
            line: Line::from(Span::styled(line.to_owned(), style)),
            kind: MarkdownLineKind::Preformatted,
        })
        .collect())
}
