//! ChatGPT-derived Markdown rendering for Ratatui text.
//!
//! This module is adapted from OpenAI's Rust TUI markdown renderer
//! licensed under Apache-2.0.
//! Mimir intentionally keeps a smaller non-ChatGPT-specific subset for the
//! foundation: headings, emphasis, lists, block quotes, inline code, fenced
//! code highlighting, width-aware wrapping, and Ratatui `Line` output.

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use super::highlight;

#[derive(Clone, Copy, Debug)]
struct MarkdownStyles {
    h1: Style,
    h2: Style,
    h3: Style,
    code: Style,
    emphasis: Style,
    strong: Style,
    strikethrough: Style,
    list_marker: Style,
    blockquote: Style,
}

impl Default for MarkdownStyles {
    fn default() -> Self {
        Self {
            h1: Style::default().add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            h2: Style::default().add_modifier(Modifier::BOLD),
            h3: Style::default().add_modifier(Modifier::BOLD | Modifier::ITALIC),
            code: Style::default().fg(Color::Cyan),
            emphasis: Style::default().add_modifier(Modifier::ITALIC),
            strong: Style::default().add_modifier(Modifier::BOLD),
            strikethrough: Style::default().add_modifier(Modifier::CROSSED_OUT),
            list_marker: Style::default().fg(Color::Blue),
            blockquote: Style::default().fg(Color::Green),
        }
    }
}

#[derive(Debug)]
struct RenderState {
    styles: MarkdownStyles,
    lines: Vec<Line<'static>>,
    spans: Vec<Span<'static>>,
    in_code_block: bool,
    code_lang: String,
    code_buffer: String,
    bold: bool,
    italic: bool,
    strike: bool,
    heading_level: u8,
    list_depth: usize,
    quote_depth: usize,
}

impl RenderState {
    fn new() -> Self {
        Self {
            styles: MarkdownStyles::default(),
            lines: Vec::new(),
            spans: Vec::new(),
            in_code_block: false,
            code_lang: String::new(),
            code_buffer: String::new(),
            bold: false,
            italic: false,
            strike: false,
            heading_level: 0,
            list_depth: 0,
            quote_depth: 0,
        }
    }

    fn flush_line(&mut self) {
        if !self.spans.is_empty() {
            self.lines.push(Line::from(std::mem::take(&mut self.spans)));
        }
    }

    fn push_text(&mut self, text: &str) {
        let mut style = Style::default();
        if self.bold {
            style = style.patch(self.styles.strong);
        }
        if self.italic {
            style = style.patch(self.styles.emphasis);
        }
        if self.strike {
            style = style.patch(self.styles.strikethrough);
        }
        self.spans.push(Span::styled(text.to_string(), style));
    }

    fn push_heading(&mut self) {
        let text: String = self
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect();
        self.spans.clear();
        let style = match self.heading_level {
            1 => self.styles.h1,
            2 => self.styles.h2,
            _ => self.styles.h3,
        };
        self.spans.push(Span::styled(
            format!("{} {text}", "#".repeat(usize::from(self.heading_level))),
            style,
        ));
        self.flush_line();
        self.heading_level = 0;
    }

    fn push_quote_prefix(&mut self) {
        if self.quote_depth > 0 {
            self.spans.push(Span::styled("│ ", self.styles.blockquote));
        }
    }

    fn start_code_block(&mut self, kind: CodeBlockKind<'_>) {
        self.flush_line();
        self.in_code_block = true;
        self.code_buffer.clear();
        self.code_lang = match kind {
            CodeBlockKind::Fenced(lang) => lang.to_string(),
            CodeBlockKind::Indented => String::new(),
        };
        let label = if self.code_lang.is_empty() {
            "code"
        } else {
            &self.code_lang
        };
        self.lines.push(Line::from(Span::styled(
            format!("┌─ {label}"),
            Style::default().fg(Color::DarkGray),
        )));
    }

    fn finish_code_block(&mut self) {
        self.lines.extend(highlight::highlight_code_to_lines(
            &self.code_buffer,
            &self.code_lang,
        ));
        self.lines.push(Line::from(Span::styled(
            "└─",
            Style::default().fg(Color::DarkGray),
        )));
        self.in_code_block = false;
        self.code_buffer.clear();
        self.code_lang.clear();
    }
}

/// Renders Markdown text into width-aware Ratatui lines.
pub fn render_markdown(text: &str, width: u16) -> Vec<Line<'static>> {
    let mut options = Options::empty();
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TABLES);

    let mut state = RenderState::new();
    let parser = Parser::new_ext(text, options);

    for event in parser {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                state.flush_line();
                state.heading_level = level as u8;
            }
            Event::End(TagEnd::Heading(_)) => state.push_heading(),
            Event::Start(Tag::CodeBlock(kind)) => state.start_code_block(kind),
            Event::End(TagEnd::CodeBlock) => state.finish_code_block(),
            Event::Start(Tag::Strong) => state.bold = true,
            Event::End(TagEnd::Strong) => state.bold = false,
            Event::Start(Tag::Emphasis) => state.italic = true,
            Event::End(TagEnd::Emphasis) => state.italic = false,
            Event::Start(Tag::Strikethrough) => state.strike = true,
            Event::End(TagEnd::Strikethrough) => state.strike = false,
            Event::Start(Tag::List(_)) => state.list_depth = state.list_depth.saturating_add(1),
            Event::End(TagEnd::List(_)) => {
                state.list_depth = state.list_depth.saturating_sub(1);
            }
            Event::Start(Tag::Item) => {
                state.flush_line();
                state.push_quote_prefix();
                let indent = "  ".repeat(state.list_depth.saturating_sub(1));
                state.spans.push(Span::raw(indent));
                state
                    .spans
                    .push(Span::styled("• ", state.styles.list_marker));
            }
            Event::End(TagEnd::Item) => state.flush_line(),
            Event::Start(Tag::BlockQuote(_)) => {
                state.flush_line();
                state.quote_depth = state.quote_depth.saturating_add(1);
                state.push_quote_prefix();
            }
            Event::End(TagEnd::BlockQuote(_)) => {
                state.flush_line();
                state.quote_depth = state.quote_depth.saturating_sub(1);
            }
            Event::End(TagEnd::Paragraph) => {
                state.flush_line();
                state.lines.push(Line::default());
            }
            Event::Text(text) => {
                if state.in_code_block {
                    state.code_buffer.push_str(&text);
                } else {
                    state.push_text(&text);
                }
            }
            Event::Code(code) => state
                .spans
                .push(Span::styled(format!("`{code}`"), state.styles.code)),
            Event::SoftBreak | Event::HardBreak => state.flush_line(),
            _ => {}
        }
    }

    state.flush_line();
    trim_trailing_blank_lines(&mut state.lines);
    wrap_lines(state.lines, usize::from(width))
}

fn trim_trailing_blank_lines(lines: &mut Vec<Line<'static>>) {
    while lines.last().is_some_and(|line| line.spans.is_empty()) {
        lines.pop();
    }
}

fn wrap_lines(lines: Vec<Line<'static>>, max_width: usize) -> Vec<Line<'static>> {
    if max_width == 0 {
        return lines;
    }

    let mut wrapped = Vec::with_capacity(lines.len());
    for line in lines {
        if line_width(&line) <= max_width {
            wrapped.push(line);
            continue;
        }

        let mut current = Vec::new();
        let mut current_width = 0_usize;
        for span in line.spans {
            for chunk in split_span(
                span,
                max_width.saturating_sub(current_width).max(1),
                max_width,
            ) {
                let chunk_width = UnicodeWidthStr::width(chunk.content.as_ref());
                if current_width + chunk_width > max_width && !current.is_empty() {
                    wrapped.push(Line::from(std::mem::take(&mut current)));
                    current_width = 0;
                }
                current_width += chunk_width;
                current.push(chunk);
                if current_width >= max_width {
                    wrapped.push(Line::from(std::mem::take(&mut current)));
                    current_width = 0;
                }
            }
        }
        if !current.is_empty() {
            wrapped.push(Line::from(current));
        }
    }

    wrapped
}

fn line_width(line: &Line<'_>) -> usize {
    line.spans
        .iter()
        .map(|span| UnicodeWidthStr::width(span.content.as_ref()))
        .sum()
}

fn split_span(span: Span<'static>, first_width: usize, max_width: usize) -> Vec<Span<'static>> {
    let mut chunks = Vec::new();
    let mut remaining = span.content.to_string();
    let mut target_width = first_width;

    while !remaining.is_empty() {
        let split = split_at_width(&remaining, target_width);
        let chunk = remaining[..split].to_string();
        chunks.push(Span::styled(chunk, span.style));
        remaining = remaining[split..].to_string();
        target_width = max_width;
    }

    chunks
}

fn split_at_width(value: &str, width: usize) -> usize {
    if width == 0 {
        return value.chars().next().map(char::len_utf8).unwrap_or(0);
    }

    let mut byte_index = 0_usize;
    let mut used = 0_usize;
    for character in value.chars() {
        let character_width = unicode_width::UnicodeWidthChar::width(character).unwrap_or(0);
        if used + character_width > width {
            break;
        }
        used += character_width;
        byte_index += character.len_utf8();
    }

    if byte_index == 0 {
        value.chars().next().map(char::len_utf8).unwrap_or(0)
    } else {
        byte_index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_heading_as_styled_line() {
        let lines = render_markdown("# Hello", 80);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].spans[0].content.contains("# Hello"));
    }

    #[test]
    fn renders_fenced_code_block() {
        let lines = render_markdown("```rust\nfn main() {}\n```", 80);
        let rendered: String = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect();
        assert!(rendered.contains("rust"));
        assert!(rendered.contains("fn main"));
    }

    #[test]
    fn wraps_wide_text_without_byte_boundary_panics() {
        let lines = render_markdown("ééééé", 3);
        assert!(lines.len() > 1);
    }
}
