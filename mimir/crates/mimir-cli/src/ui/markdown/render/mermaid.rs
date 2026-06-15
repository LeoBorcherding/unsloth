use ratatui::buffer::CellWidth;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::{MarkdownLine, MarkdownLineKind};

// Mimir runs `mermaid-ascii` with tight spacing (`-x 2 -y 1`). This is the
// closest `mermaid-text` equivalent for flowchart and state diagrams. In
// `mermaid-text`, overriding gaps bypasses its width-compaction fallback, so
// keep the override only while it fits the active terminal width.
pub(super) const COMPACT_FLOWCHART_GAPS: (usize, usize) = (2, 1);

// Keep large diagrams inside a stable transcript-sized canvas. Wider terminals
// should not let Mermaid consume the full screen, while narrower terminals clip
// intact box-art rows instead of forcing geometry-breaking text wraps.
pub(super) const MAX_MERMAID_RENDER_WIDTH: usize = 150;

#[must_use]
pub(super) fn is_mermaid_language(language: &str) -> bool {
    language.eq_ignore_ascii_case("mermaid")
}

pub(super) fn render_body(
    source: &str,
    width: u16,
    style: Style,
) -> Result<Vec<MarkdownLine>, mermaid_text::Error> {
    let max_width = render_width_for_terminal(width);
    let compact = render_compact(source, max_width)?;
    let rendered = if rendered_fits_width(&compact, max_width) {
        compact
    } else {
        render_width_compacted(source, max_width)?
    };

    Ok(rendered
        .lines()
        .map(|line| MarkdownLine {
            line: Line::from(Span::styled(line.to_owned(), style)),
            kind: MarkdownLineKind::Preformatted,
        })
        .collect())
}

#[must_use]
pub(super) fn render_width_for_terminal(width: u16) -> usize {
    usize::from(width.max(1)).min(MAX_MERMAID_RENDER_WIDTH)
}

fn render_compact(source: &str, max_width: usize) -> Result<String, mermaid_text::Error> {
    mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(max_width),
            gaps_override: Some(COMPACT_FLOWCHART_GAPS),
            ..mermaid_text::RenderOptions::default()
        },
    )
}

fn render_width_compacted(source: &str, max_width: usize) -> Result<String, mermaid_text::Error> {
    mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(max_width),
            ..mermaid_text::RenderOptions::default()
        },
    )
}

fn rendered_fits_width(rendered: &str, max_width: usize) -> bool {
    rendered
        .lines()
        .all(|line| rendered_line_width(line) <= max_width)
}

fn rendered_line_width(line: &str) -> usize {
    line.chars().map(char_width).sum()
}

fn char_width(ch: char) -> usize {
    let mut buffer = [0; 4];
    usize::from(ch.encode_utf8(&mut buffer).cell_width())
}
