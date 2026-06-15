use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::{MarkdownLine, MarkdownLineKind};

// Mimir runs `mermaid-ascii` with tight spacing (`-x 2 -y 1`). This is the
// closest `mermaid-text` equivalent for flowchart and state diagrams.
pub(super) const COMPACT_FLOWCHART_GAPS: (usize, usize) = (2, 1);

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
    let rendered = mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(max_width),
            gaps_override: Some(COMPACT_FLOWCHART_GAPS),
            ..mermaid_text::RenderOptions::default()
        },
    )?;

    Ok(rendered
        .lines()
        .map(|line| MarkdownLine {
            line: Line::from(Span::styled(line.to_owned(), style)),
            kind: MarkdownLineKind::Preformatted,
        })
        .collect())
}
