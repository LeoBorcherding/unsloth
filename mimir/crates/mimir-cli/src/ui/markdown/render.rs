//! Markdown rendering for Mimir transcript cells.
//!
//! Adapted from the OpenAI TUI markdown renderer, licensed Apache-2.0.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::ui::{highlight, text::wrap};

static MARKDOWN_CACHE: OnceLock<Mutex<MarkdownCache>> = OnceLock::new();

const MAX_CACHED_MARKDOWN_BYTES: usize = 256 * 1024;
const MARKDOWN_CACHE_LIMIT: usize = 128;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct MarkdownCacheKey {
    text: String,
    width: u16,
}

impl MarkdownCacheKey {
    fn new(text: &str, width: u16) -> Option<Self> {
        if text.len() > MAX_CACHED_MARKDOWN_BYTES {
            return None;
        }

        Some(Self {
            text: text.to_string(),
            width,
        })
    }
}

#[derive(Debug, Default)]
struct MarkdownCache {
    lines_by_key: HashMap<MarkdownCacheKey, Vec<Line<'static>>>,
    order: VecDeque<MarkdownCacheKey>,
}

impl MarkdownCache {
    fn get(&self, key: &MarkdownCacheKey) -> Option<Vec<Line<'static>>> {
        self.lines_by_key.get(key).cloned()
    }

    fn insert(&mut self, key: MarkdownCacheKey, lines: Vec<Line<'static>>) {
        if self.lines_by_key.contains_key(&key) {
            return;
        }

        if self.lines_by_key.len() >= MARKDOWN_CACHE_LIMIT
            && let Some(expired_key) = self.order.pop_front()
        {
            self.lines_by_key.remove(&expired_key);
        }

        self.order.push_back(key.clone());
        self.lines_by_key.insert(key, lines);
    }
}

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
struct MarkdownLine {
    line: Line<'static>,
    preformatted: bool,
}

#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "markdown parsing tracks independent inline states from pulldown-cmark events"
)]
struct RenderState {
    styles: MarkdownStyles,
    lines: Vec<MarkdownLine>,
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
            self.lines.push(MarkdownLine {
                line: Line::from(std::mem::take(&mut self.spans)),
                preformatted: false,
            });
        }
    }

    fn push_blank_line(&mut self) {
        self.lines.push(MarkdownLine {
            line: Line::default(),
            preformatted: false,
        });
    }

    fn push_preformatted(&mut self, line: Line<'static>) {
        self.lines.push(MarkdownLine {
            line,
            preformatted: true,
        });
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
            CodeBlockKind::Fenced(lang) => lang
                .split([',', ' ', '\t'])
                .next()
                .unwrap_or_default()
                .to_string(),
            CodeBlockKind::Indented => String::new(),
        };
        let label = if self.code_lang.is_empty() {
            "code"
        } else {
            &self.code_lang
        };
        self.push_preformatted(Line::from(Span::styled(
            format!("┌─ {label}"),
            Style::default().fg(Color::DarkGray),
        )));
    }

    fn finish_code_block(&mut self) {
        self.lines.extend(
            highlight::highlight_code_to_lines(&self.code_buffer, &self.code_lang)
                .into_iter()
                .map(|line| MarkdownLine {
                    line,
                    preformatted: true,
                }),
        );
        self.push_preformatted(Line::from(Span::styled(
            "└─",
            Style::default().fg(Color::DarkGray),
        )));
        self.in_code_block = false;
        self.code_buffer.clear();
        self.code_lang.clear();
    }
}

pub fn render_markdown(text: &str, width: u16) -> Vec<Line<'static>> {
    let cache_key = MarkdownCacheKey::new(text, width);
    if let Some(cache_key) = &cache_key
        && let Some(lines) = cached_markdown(cache_key)
    {
        return lines;
    }

    let lines = render_markdown_uncached(text, width);
    if let Some(cache_key) = cache_key {
        cache_markdown(cache_key, &lines);
    }
    lines
}

fn render_markdown_uncached(text: &str, width: u16) -> Vec<Line<'static>> {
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
            Event::End(TagEnd::Item) | Event::SoftBreak | Event::HardBreak => state.flush_line(),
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
                state.push_blank_line();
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
            _ => {}
        }
    }

    state.flush_line();
    trim_trailing_blank_lines(&mut state.lines);
    wrap_markdown_lines(state.lines, width)
}

fn wrap_markdown_lines(lines: Vec<MarkdownLine>, width: u16) -> Vec<Line<'static>> {
    let width = usize::from(width.max(1));
    let mut wrapped = Vec::with_capacity(lines.len());
    for line in lines {
        if line.preformatted {
            wrapped.push(line.line);
        } else {
            let continuation_indent = wrap::leading_whitespace(&line.line);
            wrapped.extend(wrap::adaptive_wrap_line(
                &line.line,
                &wrap::WrapOptions::new(width).subsequent_indent(continuation_indent),
            ));
        }
    }
    wrapped
}

fn markdown_cache() -> &'static Mutex<MarkdownCache> {
    MARKDOWN_CACHE.get_or_init(|| Mutex::new(MarkdownCache::default()))
}

fn cached_markdown(key: &MarkdownCacheKey) -> Option<Vec<Line<'static>>> {
    let cache = markdown_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.get(key)
}

fn cache_markdown(key: MarkdownCacheKey, lines: &[Line<'static>]) {
    let mut cache = markdown_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.insert(key, lines.to_vec());
}

fn trim_trailing_blank_lines(lines: &mut Vec<MarkdownLine>) {
    while lines.last().is_some_and(|line| line.line.spans.is_empty()) {
        lines.pop();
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
    fn renders_fenced_code_block_without_wrapping_code() {
        let lines = render_markdown("```rust\nfn main() {}\n```", 8);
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

    #[test]
    fn reuses_cached_markdown_lines() {
        let text = "```typescript\nconst value: number = 1;\n```";
        let key = MarkdownCacheKey::new(text, 80).expect("small markdown should be cached");

        let _ = render_markdown(text, 80);

        assert!(cached_markdown(&key).is_some());
    }
}
