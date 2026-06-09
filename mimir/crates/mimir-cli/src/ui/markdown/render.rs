//! Markdown rendering for Mimir transcript cells.
//!
//! Adapted from the OpenAI TUI markdown renderer, licensed Apache-2.0.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use crate::ui::{highlight, markdown::plain_heading, text::wrap, theme};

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
    code_block_border: Style,
}

impl Default for MarkdownStyles {
    fn default() -> Self {
        Self {
            h1: theme::heading_style(1),
            h2: theme::heading_style(2),
            h3: theme::heading_style(3),
            code: theme::inline_code_style(),
            emphasis: Style::default().add_modifier(Modifier::ITALIC),
            strong: Style::default().add_modifier(Modifier::BOLD),
            strikethrough: Style::default().add_modifier(Modifier::CROSSED_OUT),
            list_marker: theme::list_marker_style(),
            blockquote: theme::blockquote_style(),
            code_block_border: theme::code_block_border_style(),
        }
    }
}

#[derive(Clone, Debug)]
struct MarkdownLine {
    line: Line<'static>,
    kind: MarkdownLineKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MarkdownLineKind {
    Paragraph,
    ListItem,
    Quote,
    Heading,
    Preformatted,
    Blank,
}

#[derive(Clone, Copy, Debug)]
struct ListFrame {
    next_ordered: Option<u64>,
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
    list_stack: Vec<ListFrame>,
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
            list_stack: Vec::new(),
            quote_depth: 0,
        }
    }

    fn flush_line(&mut self) {
        if !self.spans.is_empty() {
            self.lines.push(MarkdownLine {
                line: Line::from(std::mem::take(&mut self.spans)),
                kind: self.current_line_kind(),
            });
        }
    }

    fn push_blank_line(&mut self) {
        self.lines.push(MarkdownLine {
            line: Line::default(),
            kind: MarkdownLineKind::Blank,
        });
    }

    fn push_preformatted(&mut self, line: Line<'static>) {
        self.lines.push(MarkdownLine {
            line,
            kind: MarkdownLineKind::Preformatted,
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
        self.spans.push(Span::styled(text, style));
        self.flush_line();
        self.push_blank_line();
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
            self.styles.code_block_border,
        )));
    }

    fn finish_code_block(&mut self) {
        self.lines.extend(
            highlight::highlight_code_to_lines(&self.code_buffer, &self.code_lang)
                .into_iter()
                .map(|line| MarkdownLine {
                    line,
                    kind: MarkdownLineKind::Preformatted,
                }),
        );
        self.push_preformatted(Line::from(Span::styled(
            "└─",
            self.styles.code_block_border,
        )));
        self.in_code_block = false;
        self.code_buffer.clear();
        self.code_lang.clear();
    }

    fn current_line_kind(&self) -> MarkdownLineKind {
        if self.heading_level > 0 {
            MarkdownLineKind::Heading
        } else if !self.list_stack.is_empty() {
            MarkdownLineKind::ListItem
        } else if self.quote_depth > 0 {
            MarkdownLineKind::Quote
        } else {
            MarkdownLineKind::Paragraph
        }
    }

    fn list_depth(&self) -> usize {
        self.list_stack.len()
    }

    fn push_list_marker(&mut self) {
        let indent = "  ".repeat(self.list_depth().saturating_sub(1));
        self.spans.push(Span::raw(indent));
        let marker = self
            .list_stack
            .last_mut()
            .and_then(|frame| {
                let next = frame.next_ordered.as_mut()?;
                let marker = format!("{next}. ");
                *next = next.saturating_add(1);
                Some(marker)
            })
            .unwrap_or_else(|| "• ".to_string());
        self.spans
            .push(Span::styled(marker, self.styles.list_marker));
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
            Event::Start(Tag::List(start)) => {
                state.list_stack.push(ListFrame {
                    next_ordered: start,
                });
            }
            Event::End(TagEnd::List(_)) => {
                state.list_stack.pop();
            }
            Event::Start(Tag::Item) => {
                state.flush_line();
                state.push_quote_prefix();
                state.push_list_marker();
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
                .push(Span::styled(code.to_string(), state.styles.code)),
            _ => {}
        }
    }

    state.flush_line();
    insert_plain_section_heading_spacing(&mut state.lines);
    trim_trailing_blank_lines(&mut state.lines);
    wrap_markdown_lines(state.lines, width)
}

fn insert_plain_section_heading_spacing(lines: &mut Vec<MarkdownLine>) {
    let mut spaced = Vec::with_capacity(lines.len());
    let original = std::mem::take(lines);
    let contexts = heading_contexts(&original);
    let mut previous_blank = true;

    for (index, line) in original.into_iter().enumerate() {
        if !previous_blank
            && is_section_spacing_target(
                &line,
                contexts.previous[index].as_ref(),
                contexts.next[index].as_ref(),
            )
        {
            spaced.push(MarkdownLine {
                line: Line::default(),
                kind: MarkdownLineKind::Blank,
            });
        }

        previous_blank = is_blank_line(&line);
        spaced.push(line);
    }

    *lines = spaced;
}

#[derive(Debug, Clone)]
struct HeadingContext {
    kind: MarkdownLineKind,
    text: String,
}

impl HeadingContext {
    fn from_line(line: &MarkdownLine) -> Self {
        Self {
            kind: line.kind,
            text: line_text(&line.line),
        }
    }
}

struct HeadingContexts {
    previous: Vec<Option<HeadingContext>>,
    next: Vec<Option<HeadingContext>>,
}

fn heading_contexts(lines: &[MarkdownLine]) -> HeadingContexts {
    let mut previous = Vec::with_capacity(lines.len());
    let mut last_nonblank = None;
    for line in lines {
        previous.push(last_nonblank.clone());
        if !is_blank_line(line) {
            last_nonblank = Some(HeadingContext::from_line(line));
        }
    }

    let mut next = vec![None; lines.len()];
    let mut next_nonblank = None;
    for index in (0..lines.len()).rev() {
        next[index].clone_from(&next_nonblank);
        if !is_blank_line(&lines[index]) {
            next_nonblank = Some(HeadingContext::from_line(&lines[index]));
        }
    }

    HeadingContexts { previous, next }
}

fn is_section_spacing_target(
    line: &MarkdownLine,
    previous: Option<&HeadingContext>,
    next: Option<&HeadingContext>,
) -> bool {
    match line.kind {
        MarkdownLineKind::Heading => true,
        MarkdownLineKind::Paragraph => {
            plain_heading::is_plain_section_heading(&line.line, false)
                || (plain_heading::is_sentence_case_section_heading(&line.line, false)
                    && sentence_heading_has_context(previous, next))
                || numbered_section_heading_title(&line.line)
                    .is_some_and(|title| numbered_heading_has_context(&title, previous))
        }
        MarkdownLineKind::ListItem => numbered_section_heading_title(&line.line)
            .is_some_and(|title| numbered_heading_has_context(&title, previous)),
        MarkdownLineKind::Quote | MarkdownLineKind::Preformatted | MarkdownLineKind::Blank => false,
    }
}

fn sentence_heading_has_context(
    previous: Option<&HeadingContext>,
    next: Option<&HeadingContext>,
) -> bool {
    let Some(previous) = previous else {
        return false;
    };
    let Some(next) = next else {
        return false;
    };

    ends_section_context(&previous.text) && !starts_with_lowercase_alpha(&next.text)
}

fn numbered_heading_has_context(title: &str, previous: Option<&HeadingContext>) -> bool {
    if !plain_heading::is_section_heading_phrase(title) {
        return false;
    }
    !previous.is_some_and(|previous| {
        previous.kind == MarkdownLineKind::ListItem
            && ordered_marker_title(&previous.text).is_some()
    })
}

fn numbered_section_heading_title(line: &Line<'_>) -> Option<String> {
    ordered_marker_title(&line_text(line))
}

fn ordered_marker_title(text: &str) -> Option<String> {
    let trimmed = text.trim_start();
    let digit_count = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digit_count == 0 || trimmed.as_bytes().get(digit_count) != Some(&b'.') {
        return None;
    }
    let title = trimmed.get(digit_count.saturating_add(1)..)?.trim_start();
    (!title.is_empty()).then(|| title.to_string())
}

fn ends_section_context(text: &str) -> bool {
    text.trim_end()
        .chars()
        .last()
        .is_some_and(|ch| matches!(ch, '.' | ':' | ';' | ')' | ']'))
}

fn starts_with_lowercase_alpha(text: &str) -> bool {
    text.chars()
        .find(|ch| ch.is_alphabetic())
        .is_some_and(char::is_lowercase)
}

fn is_blank_line(line: &MarkdownLine) -> bool {
    line.line.spans.is_empty()
}

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn wrap_markdown_lines(lines: Vec<MarkdownLine>, width: u16) -> Vec<Line<'static>> {
    let width = usize::from(width.max(1));
    let mut wrapped = Vec::with_capacity(lines.len());
    for line in lines {
        if line.kind == MarkdownLineKind::Preformatted {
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

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn renders_heading_as_styled_line() {
        let lines = render_markdown("# Hello", 80);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].spans[0].content.as_ref(), "Hello");
        assert_eq!(lines[0].spans[0].style.fg, Some(theme::PINK));
        assert!(
            lines[0].spans[0]
                .style
                .add_modifier
                .contains(Modifier::BOLD)
        );
    }

    #[test]
    fn renders_blank_line_after_heading_before_body() {
        let lines = render_markdown("## Section\nBody text", 80);

        assert_eq!(lines[0].spans[0].content.as_ref(), "Section");
        assert!(lines[1].spans.is_empty());
        assert_eq!(lines[2].spans[0].content.as_ref(), "Body text");
    }

    #[test]
    fn inserts_blank_line_before_explicit_heading() {
        let lines = render_markdown("Prior paragraph.\n### Summary table\nMore detail.", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            ["Prior paragraph.", "", "Summary table", "", "More detail."]
        );
    }

    #[test]
    fn inserts_blank_line_before_plain_section_heading() {
        let lines = render_markdown(
            "Provide mechanisms for memory and lifecycle hooks.\nSummary of Capabilities\nMore detail.",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "Provide mechanisms for memory and lifecycle hooks.",
                "",
                "Summary of Capabilities",
                "More detail."
            ]
        );
    }

    #[test]
    fn inserts_blank_line_before_sentence_case_plain_section_heading() {
        let lines = render_markdown(
            "The process is complete.\nSummary table\n| Gate | Purpose |",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "The process is complete.",
                "",
                "Summary table",
                "| Gate | Purpose |"
            ]
        );
    }

    #[test]
    fn inserts_blank_line_before_numbered_section_heading() {
        let lines = render_markdown(
            "The first section is complete.\n2. State Management\nThe system stores state.",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "The first section is complete.",
                "",
                "2. State Management",
                "The system stores state."
            ]
        );
    }

    #[test]
    fn plain_heading_spacing_does_not_split_wrapped_sentence() {
        let lines = render_markdown("This is a sentence\nthat continues naturally.", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            ["This is a sentence", "that continues naturally."]
        );
    }

    #[test]
    fn ordered_list_markers_are_preserved() {
        let lines = render_markdown("1. Edit\n2. ApplyPatch", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["1. Edit", "2. ApplyPatch"]);
    }

    #[test]
    fn ordered_list_items_do_not_trigger_plain_heading_spacing() {
        let lines = render_markdown("1. Edit Tool\n2. ApplyPatch Tool", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(
            !rendered
                .windows(2)
                .any(|pair| pair == ["", "2. ApplyPatch Tool"])
        );
        assert_eq!(rendered, ["1. Edit Tool", "2. ApplyPatch Tool"]);
    }

    #[test]
    fn tight_numbered_sections_do_not_get_extra_spacing() {
        let lines = render_markdown("1. State Setup\n2. State Management", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["1. State Setup", "2. State Management"]);
    }

    #[test]
    fn markdown_tables_remain_readable_without_table_renderer() {
        let lines = render_markdown(
            "| Component | Technology |\n| --- | --- |\n| Language | Rust |",
            80,
        );
        let rendered = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert!(rendered.contains("| Component | Technology |"));
        assert!(!rendered.contains("ComponentTechnology"));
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

    #[test]
    fn styles_inline_code_with_dracula_tokens() {
        let lines = render_markdown("Use `cargo test`.", 80);
        let code = lines[0]
            .spans
            .iter()
            .find(|span| span.content.contains("cargo test"))
            .expect("inline code span should render");

        assert_eq!(code.style.fg, Some(theme::ORANGE));
        assert_eq!(code.style.bg, None);
    }

    #[test]
    fn styles_list_markers_and_blockquotes() {
        let list = render_markdown("- item", 80);
        let marker = list[0]
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "• ")
            .expect("list marker should render");
        assert_eq!(marker.style.fg, Some(theme::CYAN));

        let quote = render_markdown("> note", 80);
        assert_eq!(quote[0].spans[0].content.as_ref(), "│ ");
        assert_eq!(quote[0].spans[0].style.fg, Some(theme::COMMENT));
    }

    #[test]
    fn styles_code_block_borders_with_dracula_comment() {
        let lines = render_markdown("```rust\nfn main() {}\n```", 80);

        assert_eq!(lines[0].spans[0].style.fg, Some(theme::COMMENT));
        assert_eq!(
            lines.last().unwrap().spans[0].style.fg,
            Some(theme::COMMENT)
        );
    }
}
