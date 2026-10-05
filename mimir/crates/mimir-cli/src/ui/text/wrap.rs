//! Width-aware Ratatui line wrapping.
//!
//! Adapted from the OpenAI TUI wrapping helpers, licensed Apache-2.0.

use std::{borrow::Cow, ops::Range};

use ratatui::{
    buffer::CellWidth,
    text::{Line, Span},
};
use textwrap::{Options, WordSeparator};

#[derive(Debug, Clone)]
pub struct WrappedLine {
    pub line: Line<'static>,
    pub source_range: Range<usize>,
}

#[derive(Debug, Clone)]
pub struct WrapOptions {
    width: usize,
    initial_indent: String,
    subsequent_indent: String,
    preserve_break_spaces: bool,
    greedy: bool,
}

impl WrapOptions {
    pub fn new(width: usize) -> Self {
        Self {
            width: width.max(1),
            initial_indent: String::new(),
            subsequent_indent: String::new(),
            preserve_break_spaces: false,
            greedy: false,
        }
    }

    /// Uses first-fit wrapping without inserted hyphens instead of balancing rows.
    pub fn greedy(mut self) -> Self {
        self.greedy = true;
        self
    }

    pub fn initial_indent(mut self, indent: impl Into<String>) -> Self {
        self.initial_indent = indent.into();
        self
    }

    pub fn subsequent_indent(mut self, indent: impl Into<String>) -> Self {
        self.subsequent_indent = indent.into();
        self
    }

    pub fn preserve_break_spaces(mut self) -> Self {
        self.preserve_break_spaces = true;
        self
    }
}

pub fn adaptive_wrap_line(line: &Line<'_>, options: &WrapOptions) -> Vec<Line<'static>> {
    adaptive_wrap_line_with_ranges(line, options)
        .into_iter()
        .map(|wrapped| wrapped.line)
        .collect()
}

pub fn adaptive_wrap_line_with_ranges(line: &Line<'_>, options: &WrapOptions) -> Vec<WrappedLine> {
    let text = line_plain_text(line);
    if text.is_empty() {
        return vec![WrappedLine {
            line: Line::default(),
            source_range: 0..0,
        }];
    }

    let total_width = line.width() + Span::raw(&options.initial_indent).width();
    if total_width <= options.width {
        return vec![WrappedLine {
            line: prefix_line(line, &options.initial_indent),
            source_range: 0..text.len(),
        }];
    }

    let mut textwrap_options = Options::new(options.width)
        .initial_indent(&options.initial_indent)
        .subsequent_indent(&options.subsequent_indent);
    if options.greedy {
        textwrap_options = textwrap_options
            .wrap_algorithm(textwrap::WrapAlgorithm::FirstFit)
            .word_splitter(textwrap::WordSplitter::NoHyphenation);
    }

    if text_contains_url_like(&text) {
        textwrap_options = textwrap_options.word_separator(WordSeparator::AsciiSpace);
    }

    let mut cursor = 0usize;
    let mut lines = Vec::new();
    for (index, wrapped) in textwrap::wrap(&text, &textwrap_options)
        .into_iter()
        .enumerate()
    {
        let synthetic_prefix = if index == 0 {
            options.initial_indent.as_str()
        } else {
            options.subsequent_indent.as_str()
        };
        let range = match wrapped {
            Cow::Borrowed(slice) => borrowed_slice_range(&text, slice).unwrap_or_else(|| {
                map_owned_wrapped_line_to_range(&text, cursor, slice, synthetic_prefix)
            }),
            Cow::Owned(ref owned) => {
                map_owned_wrapped_line_to_range(&text, cursor, owned, synthetic_prefix)
            }
        };
        if options.preserve_break_spaces && range.start > cursor {
            append_preserved_tail(line, cursor..range.start, &mut lines, options, false);
        }
        cursor = cursor.max(range.end);

        let mut spans = Vec::new();
        if !synthetic_prefix.is_empty() {
            spans.push(Span::raw(synthetic_prefix.to_string()));
        }
        spans.extend(spans_for_range(line, range.clone()));
        lines.push(WrappedLine {
            line: Line::from(spans),
            source_range: range,
        });
    }
    append_preserved_tail(line, cursor..text.len(), &mut lines, options, true);
    lines
}

pub fn leading_whitespace(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .flat_map(|span| span.content.chars())
        .take_while(|ch| ch.is_whitespace())
        .collect()
}

fn prefix_line(line: &Line<'_>, prefix: &str) -> Line<'static> {
    if prefix.is_empty() {
        return line_to_static(line);
    }

    let mut spans = vec![Span::raw(prefix.to_string())];
    spans.extend(
        line.spans
            .iter()
            .map(|span| Span::styled(span.content.to_string(), span.style)),
    );
    Line::from(spans)
}

fn line_to_static(line: &Line<'_>) -> Line<'static> {
    Line::from(
        line.spans
            .iter()
            .map(|span| Span::styled(span.content.to_string(), span.style))
            .collect::<Vec<_>>(),
    )
}

fn append_preserved_tail(
    source: &Line<'_>,
    tail: Range<usize>,
    lines: &mut Vec<WrappedLine>,
    options: &WrapOptions,
    allow_wrap: bool,
) {
    if tail.is_empty() {
        return;
    }
    if lines.is_empty() {
        lines.push(indented_wrapped_line(&options.initial_indent, tail.start));
    }

    for (offset, ch, style) in styled_chars_for_range(source, tail) {
        let text = ch.to_string();
        let ch_width = usize::from(text.as_str().cell_width());
        let current_width = lines.last().map_or(0, |wrapped| wrapped.line.width());
        if current_width > 0 && current_width.saturating_add(ch_width) > options.width {
            if !allow_wrap {
                break;
            }
            lines.push(indented_wrapped_line(&options.subsequent_indent, offset));
        }
        if let Some(wrapped) = lines.last_mut() {
            wrapped.line.spans.push(Span::styled(text, style));
            if wrapped.source_range.is_empty() {
                wrapped.source_range.start = offset;
            }
            wrapped.source_range.end = offset.saturating_add(ch.len_utf8());
        }
    }
}
fn styled_chars_for_range(
    line: &Line<'_>,
    range: Range<usize>,
) -> Vec<(usize, char, ratatui::style::Style)> {
    let mut span_offset = 0usize;
    let mut chars = Vec::new();
    for span in &line.spans {
        let text = span.content.as_ref();
        let span_start = span_offset;
        let span_end = span_start + text.len();
        span_offset = span_end;
        let start = range.start.max(span_start);
        let end = range.end.min(span_end);
        if start >= end {
            continue;
        }
        let relative_start = start - span_start;
        let relative_end = end - span_start;
        if let Some(part) = text.get(relative_start..relative_end) {
            chars.extend(
                part.char_indices()
                    .map(|(index, ch)| (start + index, ch, span.style)),
            );
        }
    }
    chars
}

fn indented_wrapped_line(indent: &str, source_offset: usize) -> WrappedLine {
    WrappedLine {
        line: indented_line(indent),
        source_range: source_offset..source_offset,
    }
}

fn indented_line(indent: &str) -> Line<'static> {
    if indent.is_empty() {
        Line::default()
    } else {
        Line::from(Span::raw(indent.to_string()))
    }
}

fn line_plain_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn spans_for_range(line: &Line<'_>, range: Range<usize>) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut offset = 0usize;
    for span in &line.spans {
        let text = span.content.as_ref();
        let span_start = offset;
        let span_end = span_start + text.len();
        offset = span_end;

        let start = range.start.max(span_start);
        let end = range.end.min(span_end);
        if start >= end {
            continue;
        }

        let relative_start = start - span_start;
        let relative_end = end - span_start;
        if text.is_char_boundary(relative_start)
            && text.is_char_boundary(relative_end)
            && let Some(part) = text.get(relative_start..relative_end)
        {
            spans.push(Span::styled(part.to_string(), span.style));
        }
    }
    spans
}

fn borrowed_slice_range(text: &str, slice: &str) -> Option<Range<usize>> {
    let text_start = text.as_ptr() as usize;
    let text_end = text_start.checked_add(text.len())?;
    let slice_start = slice.as_ptr() as usize;
    let slice_end = slice_start.checked_add(slice.len())?;

    if slice_start < text_start || slice_end > text_end {
        return None;
    }

    Some((slice_start - text_start)..(slice_end - text_start))
}

fn map_owned_wrapped_line_to_range(
    text: &str,
    cursor: usize,
    wrapped: &str,
    synthetic_prefix: &str,
) -> Range<usize> {
    let wrapped = wrapped.strip_prefix(synthetic_prefix).unwrap_or(wrapped);
    let mut start = cursor;
    while start < text.len() && !wrapped.starts_with(' ') {
        let Some(ch) = text[start..].chars().next() else {
            break;
        };
        if ch != ' ' {
            break;
        }
        start += ch.len_utf8();
    }

    let mut end = start;
    for ch in wrapped.chars() {
        if end < text.len()
            && let Some(source) = text[end..].chars().next()
            && ch == source
        {
            end += source.len_utf8();
        }
    }

    start..end
}

fn text_contains_url_like(text: &str) -> bool {
    text.split_ascii_whitespace().any(is_url_like_token)
}

fn is_url_like_token(raw: &str) -> bool {
    let token = raw.trim_matches(|ch: char| {
        matches!(
            ch,
            '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | '!' | '"' | '\''
        )
    });
    if token.is_empty() {
        return false;
    }
    if url::Url::parse(token).is_ok_and(|url| url.has_host()) {
        return true;
    }
    token.starts_with("localhost:")
        || token.starts_with("www.")
        || token.contains(".com/")
        || token.contains(".org/")
        || token.contains(".net/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::style::{Color, Style, Stylize};

    #[test]
    fn wraps_styled_lines_without_losing_style() {
        let line = Line::from(vec!["hello world".red()]);
        let wrapped = adaptive_wrap_line(&line, &WrapOptions::new(7));

        assert_eq!(wrapped.len(), 2);
        assert_eq!(wrapped[0].spans[0].style, line.spans[0].style);
    }

    #[test]
    fn applies_subsequent_indent() {
        let line = Line::from("hello world");
        let wrapped = adaptive_wrap_line(
            &line,
            &WrapOptions::new(8)
                .initial_indent("- ")
                .subsequent_indent("  "),
        );
        let text = wrapped.iter().map(line_plain_text).collect::<Vec<_>>();

        assert_eq!(text, ["- hello", "  world"]);
    }

    #[test]
    fn preserves_wrapped_trailing_spaces() {
        let cursor = Style::default().bg(Color::Red);
        let line = Line::from(vec![Span::raw("hello"), Span::styled(" ", cursor)]);
        let wrapped = adaptive_wrap_line(&line, &WrapOptions::new(5));
        let text = wrapped.iter().map(line_plain_text).collect::<Vec<_>>();

        assert_eq!(text, ["hello", " "]);
        assert_eq!(wrapped[1].spans[0].style, cursor);
    }

    #[test]
    fn preserves_all_space_lines() {
        let line = Line::from("      ");
        let wrapped = adaptive_wrap_line(&line, &WrapOptions::new(3));
        let text = wrapped.iter().map(line_plain_text).collect::<Vec<_>>();

        assert_eq!(text, ["   ", "   "]);
    }

    #[test]
    fn preserves_cursor_on_skipped_break_space() {
        let cursor = Style::default().bg(Color::Red);
        let line = Line::from(vec![
            Span::raw("hello"),
            Span::styled(" ", cursor),
            Span::raw("world"),
        ]);
        let wrapped = adaptive_wrap_line(&line, &WrapOptions::new(6).preserve_break_spaces());
        let text = wrapped.iter().map(line_plain_text).collect::<Vec<_>>();

        assert_eq!(text, ["hello ", "world"]);
        assert_eq!(wrapped[0].spans[1].style, cursor);
    }

    #[test]
    fn greedy_wrapping_keeps_earlier_rows_stable_as_words_are_appended() {
        let options = WrapOptions::new(9).greedy();
        let before = adaptive_wrap_line(&Line::from("aaaa bbbb cccc"), &options);
        let after = adaptive_wrap_line(&Line::from("aaaa bbbb cccc dddd"), &options);
        let before_text = before.iter().map(line_plain_text).collect::<Vec<_>>();
        let after_text = after.iter().map(line_plain_text).collect::<Vec<_>>();

        assert_eq!(before_text, ["aaaa bbbb", "cccc"]);
        assert_eq!(after_text, ["aaaa bbbb", "cccc dddd"]);
        assert_eq!(
            before_text[0], after_text[0],
            "the first row must not reflow"
        );
    }

    #[test]
    fn greedy_wrapping_splits_an_unbreakable_word_without_a_hyphen() {
        let line = Line::from("supercalifragilistic");
        let wrapped = adaptive_wrap_line(&line, &WrapOptions::new(6).greedy());
        let text = wrapped.iter().map(line_plain_text).collect::<Vec<_>>();

        assert_eq!(text, ["superc", "alifra", "gilist", "ic"]);
        assert!(!text.iter().any(|row| row.contains('-')));
    }
}
