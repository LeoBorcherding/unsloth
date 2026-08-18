//! Markdown rendering for Mimir transcript cells.
//!
//! Adapted from the OpenAI TUI markdown renderer, licensed Apache-2.0.

use pulldown_cmark::{Alignment, BrokenLink, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use std::{cell::Cell, sync::Arc};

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
    list_item: Option<ListItemLine>,
}

impl MarkdownLine {
    fn new(line: Line<'static>, kind: MarkdownLineKind, list_item: Option<ListItemLine>) -> Self {
        Self {
            line,
            kind,
            list_item,
        }
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ListItemLine {
    id: usize,
    depth: usize,
    continuation_indent: usize,
}

#[derive(Clone, Copy, Debug)]
struct ListFrame {
    next_ordered: Option<u64>,
    current_item_id: Option<usize>,
    current_continuation_indent: usize,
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
    next_list_item_id: usize,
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
            next_list_item_id: 0,
            link_stack: Vec::new(),
            quote_depth: 0,
            table: None,
        }
    }

    fn flush_line(&mut self) {
        if !self.spans.is_empty() {
            let line = Line::from(std::mem::take(&mut self.spans));
            self.push_markdown_line(line, self.current_line_kind());
        }
    }

    fn push_blank_line(&mut self) {
        if self
            .lines
            .last()
            .is_some_and(|line| line.kind == MarkdownLineKind::Blank)
        {
            return;
        }
        self.push_markdown_line(Line::default(), MarkdownLineKind::Blank);
    }

    fn push_preformatted(&mut self, line: Line<'static>) {
        self.push_markdown_line(line, MarkdownLineKind::Preformatted);
    }

    fn push_markdown_line(&mut self, line: Line<'static>, kind: MarkdownLineKind) {
        self.lines
            .push(MarkdownLine::new(line, kind, self.current_list_item()));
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
        let list_item = self.current_list_item();
        self.lines.extend(
            highlight::highlight_code_to_lines(&self.code_buffer, &self.code_lang)
                .into_iter()
                .map(|line| MarkdownLine::new(line, MarkdownLineKind::Preformatted, list_item)),
        );
    }

    fn push_mermaid_body(&mut self, width: u16) {
        match mermaid::render_body(&self.code_buffer, width, self.styles.body) {
            Ok(lines) => {
                let list_item = self.current_list_item();
                self.lines.extend(lines.into_iter().map(|mut line| {
                    line.list_item = list_item;
                    line
                }));
            }
            Err(error) => {
                self.push_preformatted(Line::from(Span::styled(
                    format!("Mermaid diagram unavailable: {error}"),
                    self.styles.code_block_border,
                )));
                self.push_highlighted_code_body();
            }
        }
    }

    fn current_list_item(&self) -> Option<ListItemLine> {
        self.list_stack
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, frame)| {
                Some(ListItemLine {
                    id: frame.current_item_id?,
                    depth: index.saturating_add(1),
                    continuation_indent: frame.current_continuation_indent,
                })
            })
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
        let depth = self.list_depth();
        let indent_width = depth.saturating_sub(1).saturating_mul(2);
        let indent = "  ".repeat(depth.saturating_sub(1));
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
        let continuation_indent = indent_width.saturating_add(marker.chars().count());
        if let Some(frame) = self.list_stack.last_mut() {
            frame.current_continuation_indent = continuation_indent;
        }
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
        let list_item = self.current_list_item();
        self.lines.extend(
            table::render(&table.finish(), width)
                .into_iter()
                .map(|line| MarkdownLine::new(line, MarkdownLineKind::Table, list_item)),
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
            Event::Html(html) | Event::InlineHtml(html) => self.handle_text(&html),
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
                    current_item_id: None,
                    current_continuation_indent: 0,
                });
            }
            Tag::Item => {
                self.flush_line();
                let item_id = self.next_list_item_id;
                self.next_list_item_id = self.next_list_item_id.saturating_add(1);
                if let Some(frame) = self.list_stack.last_mut() {
                    frame.current_item_id = Some(item_id);
                    frame.current_continuation_indent = 0;
                }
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
            TagEnd::Item => {
                self.flush_line();
                if let Some(frame) = self.list_stack.last_mut() {
                    frame.current_item_id = None;
                    frame.current_continuation_indent = 0;
                }
            }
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

#[derive(Debug, Default, Clone)]
pub(crate) struct StreamingMarkdownCache {
    width: u16,
    stable_prefix: String,
    stable_lines: Arc<[Line<'static>]>,
    stable_revision: u64,

    theme_revision: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct StreamingMarkdownSegments {
    pub(crate) stable_prefix_len: usize,
    pub(crate) stable_revision: u64,
    pub(crate) stable_lines: Arc<[Line<'static>]>,
    pub(crate) unstable_lines: Vec<Line<'static>>,
}

impl StreamingMarkdownCache {
    pub(crate) fn render_segments(&mut self, text: &str, width: u16) -> StreamingMarkdownSegments {
        let theme_revision = theme::theme_revision();
        if self.theme_revision != theme_revision {
            self.clear_for_width(width);
            self.theme_revision = theme_revision;
        }
        if self.width != width || !text.starts_with(&self.stable_prefix) {
            self.clear_for_width(width);
        }

        let Some(stable_end) = stable_markdown_prefix_end(text) else {
            if !self.stable_prefix.is_empty() || !self.stable_lines.is_empty() {
                self.clear_for_width(width);
            }
            return StreamingMarkdownSegments {
                stable_prefix_len: 0,
                stable_revision: self.stable_revision,
                stable_lines: self.stable_lines.clone(),
                unstable_lines: render_markdown(text, width),
            };
        };
        if stable_end > self.stable_prefix.len() {
            let extension = &text[self.stable_prefix.len()..stable_end];
            let extension_lines = render_markdown(extension, width);
            let mut stable_lines = Vec::with_capacity(
                self.stable_lines
                    .len()
                    .saturating_add(extension_lines.len())
                    .saturating_add(1),
            );
            stable_lines.extend(self.stable_lines.iter().cloned());
            if !stable_lines.is_empty() && !extension_lines.is_empty() {
                stable_lines.push(Line::default());
            }
            stable_lines.extend(extension_lines);
            self.stable_prefix.push_str(extension);
            self.stable_lines = Arc::from(stable_lines.into_boxed_slice());
            self.stable_revision = self.stable_revision.saturating_add(1);
        }

        let suffix = &text[self.stable_prefix.len()..];
        let mut unstable_lines = if suffix.trim().is_empty() {
            Vec::new()
        } else {
            render_markdown(suffix, width)
        };
        if !self.stable_lines.is_empty()
            && !unstable_lines.is_empty()
            && self.stable_prefix.ends_with("\n\n")
        {
            unstable_lines.insert(0, Line::default());
        }

        StreamingMarkdownSegments {
            stable_prefix_len: self.stable_prefix.len(),
            stable_revision: self.stable_revision,
            stable_lines: self.stable_lines.clone(),
            unstable_lines,
        }
    }

    fn clear_for_width(&mut self, width: u16) {
        self.width = width;
        self.stable_prefix.clear();
        self.stable_lines = Arc::default();
        self.stable_revision = self.stable_revision.saturating_add(1);
    }
}
fn stable_markdown_prefix_end(text: &str) -> Option<usize> {
    let has_unresolved_reference = Cell::new(false);
    let callback = |_: BrokenLink<'_>| {
        has_unresolved_reference.set(true);
        None
    };
    let parser = Parser::new_with_broken_link_callback(text, markdown_options(), Some(callback));
    let has_reference_definition = parser.reference_definitions().iter().next().is_some();
    let mut stable_end = 0;
    let mut tag_depth = 0usize;
    let mut saw_top_level_block = false;

    for (event, range) in parser.into_offset_iter() {
        match event {
            Event::Start(_) => {
                if tag_depth == 0 {
                    if saw_top_level_block
                        && range.start < text.len()
                        && text[..range.start].ends_with("\n\n")
                    {
                        stable_end = range.start;
                    }
                    saw_top_level_block = true;
                }
                tag_depth = tag_depth.saturating_add(1);
            }
            Event::End(_) => tag_depth = tag_depth.saturating_sub(1),
            _ => {}
        }
    }

    (!has_reference_definition && !has_unresolved_reference.get()).then_some(stable_end)
}

fn markdown_options() -> Options {
    let mut options = Options::empty();
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TABLES);
    options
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
    let options = markdown_options();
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
    let mut current_list_item = None;
    for line in lines {
        let line_list_item = line.list_item;
        if let Some(list_item) = line_list_item {
            push_list_separator_if_needed(&mut wrapped, current_list_item, list_item);
        }
        let before = wrapped.len();
        match line.kind {
            MarkdownLineKind::Table => wrapped.push(line.line),
            MarkdownLineKind::Preformatted => {
                let continuation_indent = wrap::leading_whitespace(&line.line);
                wrapped.extend(wrap::adaptive_wrap_line(
                    &line.line,
                    &wrap::WrapOptions::new(width)
                        .subsequent_indent(continuation_indent)
                        .preserve_break_spaces(),
                ));
            }
            _ => {
                let continuation_indent = line_list_item.map_or_else(
                    || wrap::leading_whitespace(&line.line),
                    list_continuation_indent,
                );
                wrapped.extend(wrap::adaptive_wrap_line(
                    &line.line,
                    &wrap::WrapOptions::new(width).subsequent_indent(continuation_indent),
                ));
            }
        }
        current_list_item = current_list_item_after_line(
            current_list_item,
            line_list_item,
            wrapped.len().saturating_sub(before),
        );
    }
    wrapped
}

#[derive(Clone, Copy, Debug)]
struct WrappedListItem {
    info: ListItemLine,
    line_count: usize,
}

fn push_list_separator_if_needed(
    lines: &mut Vec<Line<'static>>,
    current: Option<WrappedListItem>,
    next: ListItemLine,
) {
    let Some(current) = current else {
        return;
    };
    if current.info.id == next.id
        || current.info.depth != next.depth
        || current.line_count <= 1
        || lines.last().is_some_and(|line| line.spans.is_empty())
    {
        return;
    }
    lines.push(Line::default());
}

fn current_list_item_after_line(
    current: Option<WrappedListItem>,
    line_item: Option<ListItemLine>,
    line_count: usize,
) -> Option<WrappedListItem> {
    let info = line_item?;
    match current {
        Some(mut current) if current.info.id == info.id => {
            current.line_count = current.line_count.saturating_add(line_count);
            Some(current)
        }
        _ => Some(WrappedListItem { info, line_count }),
    }
}

fn list_continuation_indent(info: ListItemLine) -> String {
    " ".repeat(info.continuation_indent)
}

fn trim_trailing_blank_lines(lines: &mut Vec<MarkdownLine>) {
    while lines.last().is_some_and(|line| line.line.spans.is_empty()) {
        lines.pop();
    }
}
