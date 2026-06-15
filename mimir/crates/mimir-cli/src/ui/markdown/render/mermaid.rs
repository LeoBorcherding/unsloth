use ratatui::buffer::CellWidth;
use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::{MarkdownLine, MarkdownLineKind};

// Mimir runs `mermaid-ascii` with tight spacing (`-x 2 -y 1`). This is the
// closest `mermaid-text` equivalent for flowchart and state diagrams. In
// `mermaid-text`, overriding gaps bypasses its width-compaction fallback, so
// keep the override only while it fits the active terminal width.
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
    let compact = render_compact(source, max_width)?;
    let rendered = if rendered_fits_width(&compact, max_width) {
        compact
    } else {
        render_width_compacted(source, max_width)?
    };

    Ok(rendered
        .lines()
        .flat_map(|line| wrap_rendered_line(line, max_width))
        .map(|line| MarkdownLine {
            line: Line::from(Span::styled(line, style)),
            kind: MarkdownLineKind::Preformatted,
        })
        .collect())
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

fn wrap_rendered_line(line: &str, max_width: usize) -> Vec<String> {
    if rendered_line_width(line) <= max_width {
        return vec![line.to_owned()];
    }

    let mut wrapped = Vec::new();
    let mut current = String::new();
    let mut current_width = 0usize;

    for ch in line.chars() {
        let width = char_width(ch);
        if current_width > 0 && current_width.saturating_add(width) > max_width {
            wrapped.push(std::mem::take(&mut current));
            current_width = 0;
        }

        current.push(ch);
        current_width = current_width.saturating_add(width);
    }

    if !current.is_empty() {
        wrapped.push(current);
    }
    if wrapped.is_empty() {
        wrapped.push(String::new());
    }

    wrapped
}
