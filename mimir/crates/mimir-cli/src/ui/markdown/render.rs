//! Markdown rendering for Mimir transcript cells.
//!
//! Adapted from the OpenAI TUI markdown renderer, licensed Apache-2.0.

use pulldown_cmark::{Alignment, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use crate::ui::{highlight, markdown::table, text::wrap, theme};

mod cache;
mod mermaid;

#[cfg(test)]
mod tests;

use self::cache::{MarkdownCacheKey, cache_markdown, cached_markdown};

#[derive(Clone, Copy, Debug)]
struct MarkdownStyles {
    body: Style,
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
            body: theme::body_style(),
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
        let label = if mermaid::is_mermaid_language(&self.code_lang) {
            "Mermaid"
        } else if self.code_lang.is_empty() {
            "code"
        } else {
            &self.code_lang
        };
        self.push_preformatted(Line::from(Span::styled(
            format!("┌─ {label}"),
            self.styles.code_block_border,
        )));
    }

    fn finish_code_block(&mut self, width: u16) {
        if mermaid::is_mermaid_language(&self.code_lang) {
            self.push_mermaid_body(width);
        } else {
            self.push_highlighted_code_body();
        }
        self.push_preformatted(Line::from(Span::styled(
            "└─",
            self.styles.code_block_border,
        )));
        self.push_blank_line();
        self.in_code_block = false;
        self.code_buffer.clear();
        self.code_lang.clear();
    }

    fn push_highlighted_code_body(&mut self) {
        self.lines.extend(
            highlight::highlight_code_to_lines(&self.code_buffer, &self.code_lang)
                .into_iter()
                .map(|line| MarkdownLine {
                    line,
                    kind: MarkdownLineKind::Preformatted,
                }),
        );
    }

    fn push_mermaid_body(&mut self, width: u16) {
        match mermaid::render_body(&self.code_buffer, width, self.styles.body) {
            Ok(lines) => self.lines.extend(lines),
            Err(error) => {
                self.push_preformatted(Line::from(Span::styled(
                    format!("Mermaid diagram unavailable: {error}"),
                    self.styles.code_block_border,
                )));
                self.push_highlighted_code_body();
            }
        }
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
            TagEnd::CodeBlock => self.finish_code_block(width),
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

fn trim_trailing_blank_lines(lines: &mut Vec<MarkdownLine>) {
    while lines.last().is_some_and(|line| line.line.spans.is_empty()) {
        lines.pop();
    }
}
