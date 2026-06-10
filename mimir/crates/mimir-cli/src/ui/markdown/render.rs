//! Markdown rendering for Mimir transcript cells.
//!
//! Adapted from the OpenAI TUI markdown renderer, licensed Apache-2.0.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use pulldown_cmark::{Alignment, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use crate::ui::{highlight, markdown::table, text::wrap, theme};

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
    link: Style,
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
            link: theme::link_style(),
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
    Table,
    Preformatted,
    Blank,
}

#[derive(Clone, Copy, Debug)]
struct ListFrame {
    next_ordered: Option<u64>,
}

#[derive(Clone, Debug)]
struct LinkFrame {
    span_start: usize,
    url: String,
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
    link_stack: Vec<LinkFrame>,
    quote_depth: usize,
    table: Option<table::TableBuilder>,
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
            link_stack: Vec::new(),
            quote_depth: 0,
            table: None,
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

    fn start_link(&mut self, url: &str) {
        self.link_stack.push(LinkFrame {
            span_start: self.spans.len(),
            url: url.to_string(),
        });
    }

    fn finish_link(&mut self) {
        let Some(frame) = self.link_stack.pop() else {
            return;
        };
        if frame.span_start > self.spans.len() {
            return;
        }

        let link_text = self.spans[frame.span_start..]
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();
        for span in &mut self.spans[frame.span_start..] {
            span.style = span.style.patch(self.styles.link);
        }

        if link_text.trim().is_empty() {
            self.spans.push(Span::styled(frame.url, self.styles.link));
        } else if link_text.trim() != frame.url.trim() {
            self.spans
                .push(Span::styled(format!(" ({})", frame.url), self.styles.link));
        }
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
        self.push_blank_line();
        self.in_code_block = false;
        self.code_buffer.clear();
        self.code_lang.clear();
    }

    fn current_line_kind(&self) -> MarkdownLineKind {
        if self.heading_level > 0 {
            MarkdownLineKind::Heading
        } else if self.table.is_some() {
            MarkdownLineKind::Table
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

    fn start_table(&mut self, alignments: Vec<Alignment>) {
        self.flush_line();
        self.table = Some(table::TableBuilder::new(alignments));
    }

    fn finish_table(&mut self, width: u16) {
        let Some(table) = self.table.take() else {
            return;
        };
        self.spans.clear();
        self.lines.extend(
            table::render(&table.finish(), width)
                .into_iter()
                .map(|line| MarkdownLine {
                    line,
                    kind: MarkdownLineKind::Table,
                }),
        );
        self.push_blank_line();
    }

    fn start_table_cell(&mut self) {
        self.spans.clear();
    }

    fn finish_table_cell(&mut self) {
        let spans = std::mem::take(&mut self.spans);
        if let Some(table) = &mut self.table {
            table.push_cell(spans);
        }
    }

    fn handle_event(&mut self, event: Event<'_>, width: u16) {
        match event {
            Event::Start(tag) => self.handle_start_tag(tag),
            Event::End(tag) => self.handle_end_tag(tag, width),
            Event::SoftBreak | Event::HardBreak => self.handle_break(),
            Event::Text(text) => self.handle_text(&text),
            Event::Code(code) => self.push_inline_code(&code),
            _ => {}
        }
    }

    fn handle_start_tag(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Table(alignments) => self.start_table(alignments),
            Tag::TableHead => {
                if let Some(table) = &mut self.table {
                    table.start_header();
                }
            }
            Tag::TableRow => {
                if let Some(table) = &mut self.table {
                    table.start_row();
                }
            }
            Tag::TableCell => self.start_table_cell(),
            Tag::Heading { level, .. } => {
                self.flush_line();
                self.heading_level = level as u8;
            }
            Tag::CodeBlock(kind) => self.start_code_block(kind),
            Tag::Link { dest_url, .. } => self.start_link(&dest_url),
            Tag::Strong => self.bold = true,
            Tag::Emphasis => self.italic = true,
            Tag::Strikethrough => self.strike = true,
            Tag::List(start) => {
                self.list_stack.push(ListFrame {
                    next_ordered: start,
                });
            }
            Tag::Item => {
                self.flush_line();
                self.push_quote_prefix();
                self.push_list_marker();
            }
            Tag::BlockQuote(_) => {
                self.flush_line();
                self.quote_depth = self.quote_depth.saturating_add(1);
                self.push_quote_prefix();
            }
            _ => {}
        }
    }

    fn handle_end_tag(&mut self, tag: TagEnd, width: u16) {
        match tag {
            TagEnd::Table => self.finish_table(width),
            TagEnd::TableHead => {
                if let Some(table) = &mut self.table {
                    table.finish_header();
                }
            }
            TagEnd::TableRow => {
                if let Some(table) = &mut self.table {
                    table.finish_row();
                }
            }
            TagEnd::TableCell => self.finish_table_cell(),
            TagEnd::Heading(_) => self.push_heading(),
            TagEnd::CodeBlock => self.finish_code_block(),
            TagEnd::Link => self.finish_link(),
            TagEnd::Strong => self.bold = false,
            TagEnd::Emphasis => self.italic = false,
            TagEnd::Strikethrough => self.strike = false,
            TagEnd::List(_) => {
                self.list_stack.pop();
                if self.list_stack.is_empty() {
                    self.push_blank_line();
                }
            }
            TagEnd::Item => self.flush_line(),
            TagEnd::BlockQuote(_) => {
                self.flush_line();
                self.quote_depth = self.quote_depth.saturating_sub(1);
            }
            TagEnd::Paragraph if self.table.is_none() => {
                self.flush_line();
                self.push_blank_line();
            }
            _ => {}
        }
    }

    fn handle_break(&mut self) {
        if self.table.is_some() {
            self.push_text("\n");
        } else {
            self.flush_line();
        }
    }

    fn handle_text(&mut self, text: &str) {
        if self.in_code_block {
            self.code_buffer.push_str(text);
        } else {
            self.push_text(text);
        }
    }

    fn push_inline_code(&mut self, code: &str) {
        self.spans
            .push(Span::styled(code.to_string(), self.styles.code));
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
        state.handle_event(event, width);
    }

    state.flush_line();
    trim_trailing_blank_lines(&mut state.lines);
    wrap_markdown_lines(state.lines, width)
}

fn wrap_markdown_lines(lines: Vec<MarkdownLine>, width: u16) -> Vec<Line<'static>> {
    let width = usize::from(width.max(1));
    let mut wrapped = Vec::with_capacity(lines.len());
    for line in lines {
        if matches!(
            line.kind,
            MarkdownLineKind::Preformatted | MarkdownLineKind::Table
        ) {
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
    fn renders_no_blank_line_after_heading_before_body() {
        let lines = render_markdown("## Section\nBody text", 80);

        assert_eq!(lines[0].spans[0].content.as_ref(), "Section");
        assert_eq!(lines[1].spans[0].content.as_ref(), "Body text");
    }

    #[test]
    fn paragraph_before_explicit_heading_has_one_section_gap() {
        let lines = render_markdown("Prior paragraph.\n### Summary table\nMore detail.", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            ["Prior paragraph.", "", "Summary table", "More detail."]
        );
    }

    #[test]
    fn list_before_explicit_heading_has_one_section_gap() {
        let lines = render_markdown("- Prior item\n## Next Heading\nMore detail.", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            ["• Prior item", "", "Next Heading", "More detail."]
        );
    }

    #[test]
    fn table_before_explicit_heading_has_one_section_gap() {
        let lines = render_markdown(
            "| Component | Technology |\n| --- | --- |\n| Language | Rust |\n## Next Heading",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
        let heading_index = rendered
            .iter()
            .position(|line| line == "Next Heading")
            .expect("heading should render");

        assert_eq!(rendered[heading_index.saturating_sub(1)], "");
        assert!(rendered[heading_index.saturating_sub(2)].starts_with('╰'));
    }

    #[test]
    fn plain_title_lines_no_longer_trigger_section_spacing() {
        let lines = render_markdown(
            "Provide mechanisms for memory and lifecycle hooks.\nSummary of Capabilities\nMore detail.",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "Provide mechanisms for memory and lifecycle hooks.",
                "Summary of Capabilities",
                "More detail."
            ]
        );
    }

    #[test]
    fn sentence_case_plain_title_no_longer_triggers_section_spacing() {
        let lines = render_markdown(
            "The process is complete.\nSummary table\n| Gate | Purpose |",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "The process is complete.",
                "Summary table",
                "| Gate | Purpose |"
            ]
        );
    }

    #[test]
    fn numbered_plain_title_no_longer_triggers_section_spacing() {
        let lines = render_markdown(
            "The first section is complete.\n2. State Management\nThe system stores state.",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(
            rendered,
            [
                "The first section is complete.",
                "2. State Management",
                "The system stores state."
            ]
        );
    }

    #[test]
    fn adjacent_paragraph_lines_do_not_get_extra_spacing() {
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
    fn ordered_list_items_remain_tight() {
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
    fn renders_gfm_table_with_rounded_borders() {
        let lines = render_markdown(
            "| Component | Technology |\n| --- | --- |\n| Language | Rust |",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(rendered[0].starts_with('╭'));
        assert!(rendered[0].contains('┬'));
        assert!(rendered[0].ends_with('╮'));
        assert!(rendered[1].contains("Component"));
        assert!(rendered[2].starts_with('├'));
        assert!(rendered[2].contains('┼'));
        assert!(rendered.last().unwrap().starts_with('╰'));
        assert!(rendered.last().unwrap().contains('┴'));
    }

    #[test]
    fn table_alignment_is_honored() {
        let lines = render_markdown(
            "| Left | Center | Right |\n| :--- | :----: | ----: |\n| a | b | c |",
            80,
        );
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[3], "│ a    │   b    │     c │");
    }

    #[test]
    fn narrow_table_wraps_cell_content_inside_border() {
        let lines = render_markdown("| Value |\n| --- |\n| alpha/beta.gamma-delta epsilon |", 18);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(rendered.len() > 5);
        assert!(lines.iter().all(|line| line.width() <= 18));
        assert!(rendered.iter().any(|line| line.contains("alpha")));
        assert!(rendered.iter().any(|line| line.contains("epsilon")));
    }

    #[test]
    fn table_uses_header_and_border_styles() {
        let lines = render_markdown("| Col |\n| --- |\n| Cell |", 80);
        let header = lines[1]
            .spans
            .iter()
            .find(|span| span.content.contains("Col"))
            .expect("header cell should render");

        assert_eq!(lines[0].spans[0].style.fg, Some(theme::BRIGHT_BLACK));
        assert_eq!(header.style.fg, Some(theme::FOREGROUND));
        assert!(header.style.add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn inline_code_inside_table_keeps_inline_code_color() {
        let lines = render_markdown("| Command |\n| --- |\n| `cargo test` |", 80);
        let code = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .find(|span| span.content.contains("cargo test"))
            .expect("inline code span should render inside table");

        assert_eq!(code.style.fg, Some(theme::ORANGE));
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
    fn renders_code_block_body_without_gutter_prefix() {
        let lines = render_markdown("```rust\nfn main() {}\n```", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "┌─ rust");
        assert!(rendered.iter().any(|line| line.starts_with("  fn main")));
        assert!(!rendered.iter().any(|line| line.starts_with("  │ ")));
    }

    #[test]
    fn renders_markdown_links_with_visible_target() {
        let lines = render_markdown("Read [the docs](https://example.com/docs).", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered, ["Read the docs (https://example.com/docs)."]);
        let link = lines[0]
            .spans
            .iter()
            .find(|span| span.content.contains("the docs"))
            .expect("link label should render");
        assert_eq!(link.style.fg, Some(theme::CYAN));
        assert!(link.style.add_modifier.contains(Modifier::UNDERLINED));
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
