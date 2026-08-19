//! Syntax highlighting helpers for Ratatui lines.
//!
//! Adapted from OpenAI's Rust TUI highlighter under Apache-2.0.
//! Mimir keeps a subset: bundled syntaxes,
//! bundled themes, guardrails, and conversion from syntect styles to
//! Ratatui spans.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

use super::theme;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle, Style as SyntectStyle};
use syntect::parsing::{SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
static HIGHLIGHT_CACHE: OnceLock<Mutex<HighlightCache>> = OnceLock::new();

// Large generated blocks should stay responsive, so they render as plain code.
const MAX_HIGHLIGHT_BYTES: usize = 128 * 1024;
const MAX_HIGHLIGHT_LINES: usize = 2_000;
const MAX_CACHED_CODE_BYTES: usize = MAX_HIGHLIGHT_BYTES;
// A short chat history can contain several code blocks; this bounds memory use.
const HIGHLIGHT_CACHE_LIMIT: usize = 64;
const CODE_BODY_INDENT: &str = "  ";

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct HighlightCacheKey {
    code: String,
    lang: String,

    theme_revision: u64,
}

impl HighlightCacheKey {
    fn new(code: &str, lang: &str) -> Option<Self> {
        if code.len() > MAX_CACHED_CODE_BYTES {
            return None;
        }

        Some(Self {
            code: code.to_string(),
            lang: lang.to_string(),

            theme_revision: theme::theme_revision(),
        })
    }
}

#[derive(Debug, Default)]
struct HighlightCache {
    spans_by_key: HashMap<HighlightCacheKey, Vec<Vec<Span<'static>>>>,
    order: VecDeque<HighlightCacheKey>,
}

impl HighlightCache {
    fn get(&self, key: &HighlightCacheKey) -> Option<Vec<Vec<Span<'static>>>> {
        self.spans_by_key.get(key).cloned()
    }

    fn insert(&mut self, key: HighlightCacheKey, spans: Vec<Vec<Span<'static>>>) {
        if self.spans_by_key.contains_key(&key) {
            return;
        }

        if self.spans_by_key.len() >= HIGHLIGHT_CACHE_LIMIT
            && let Some(expired_key) = self.order.pop_front()
        {
            self.spans_by_key.remove(&expired_key);
        }

        self.order.push_back(key.clone());
        self.spans_by_key.insert(key, spans);
    }
}

fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(two_face::syntax::extra_newlines)
}

fn highlight_cache() -> &'static Mutex<HighlightCache> {
    HIGHLIGHT_CACHE.get_or_init(|| Mutex::new(HighlightCache::default()))
}

/// Highlights code into indented Ratatui lines.
pub fn highlight_code_to_lines(code: &str, lang: &str) -> Vec<Line<'static>> {
    highlight_code_to_styled_spans(code, lang).map_or_else(
        || plain_code_lines(code),
        |lines| lines.into_iter().map(indented_code_line).collect(),
    )
}
/// Converts code into cached, unindented styled spans when highlighting is within guardrails.
pub fn highlight_code_to_styled_spans(code: &str, lang: &str) -> Option<Vec<Vec<Span<'static>>>> {
    let cache_key = HighlightCacheKey::new(code, normalized_language(lang))?;
    if let Some(spans) = cached_highlight(&cache_key) {
        return Some(spans);
    }

    let spans = highlight_code_to_styled_spans_uncached(code, lang)?;
    cache_highlight(cache_key, &spans);
    Some(spans)
}

fn highlight_code_to_styled_spans_uncached(
    code: &str,
    lang: &str,
) -> Option<Vec<Vec<Span<'static>>>> {
    if code.is_empty() {
        return None;
    }
    if code.len() > MAX_HIGHLIGHT_BYTES || code.lines().count() > MAX_HIGHLIGHT_LINES {
        return None;
    }

    let syntax = find_syntax(lang)?;

    let selected_theme = theme::syntect_theme();
    let mut highlighter = HighlightLines::new(syntax, &selected_theme);
    let mut highlighted_lines = Vec::new();

    for line in LinesWithEndings::from(code) {
        let ranges = highlighter.highlight_line(line, syntax_set()).ok()?;
        let mut spans = Vec::new();
        for (style, text) in ranges {
            let text = text.trim_end_matches(['\n', '\r']);
            if text.is_empty() {
                continue;
            }
            spans.push(Span::styled(
                text.to_string(),
                syntect_style_to_ratatui(style),
            ));
        }
        if spans.is_empty() {
            spans.push(Span::raw(String::new()));
        }
        highlighted_lines.push(spans);
    }

    Some(highlighted_lines)
}
fn normalized_language(lang: &str) -> &str {
    match lang.trim() {
        "js" | "mjs" | "cjs" | "jsx" => "javascript",
        "ts" | "mts" | "cts" | "tsx" => "typescript",
        "rs" => "rust",
        "py" => "python",
        "sh" | "zsh" | "shell" => "bash",
        "yml" => "yaml",
        other => other,
    }
}

fn find_syntax(lang: &str) -> Option<&'static SyntaxReference> {
    let normalized = normalized_language(lang);
    if normalized.is_empty() {
        return None;
    }

    syntax_set()
        .find_syntax_by_token(normalized)
        .or_else(|| syntax_set().find_syntax_by_name(normalized))
        .or_else(|| syntax_set().find_syntax_by_extension(normalized))
}

fn syntect_style_to_ratatui(style: SyntectStyle) -> Style {
    let mut ratatui_style = Style::default().fg(Color::Rgb(
        style.foreground.r,
        style.foreground.g,
        style.foreground.b,
    ));

    if style.font_style.contains(FontStyle::BOLD) {
        ratatui_style = ratatui_style.add_modifier(Modifier::BOLD);
    }
    if style.font_style.contains(FontStyle::ITALIC) {
        ratatui_style = ratatui_style.add_modifier(Modifier::ITALIC);
    }
    if style.font_style.contains(FontStyle::UNDERLINE) {
        ratatui_style = ratatui_style.add_modifier(Modifier::UNDERLINED);
    }

    ratatui_style
}

fn plain_code_lines(code: &str) -> Vec<Line<'static>> {
    let mut lines = code
        .lines()
        .map(|line| indented_code_line(vec![Span::raw(line.to_string())]))
        .collect::<Vec<_>>();
    if lines.is_empty() {
        lines.push(indented_code_line(Vec::new()));
    }
    lines
}

fn indented_code_line(mut spans: Vec<Span<'static>>) -> Line<'static> {
    spans.insert(0, Span::raw(CODE_BODY_INDENT));
    Line::from(spans)
}

fn cached_highlight(key: &HighlightCacheKey) -> Option<Vec<Vec<Span<'static>>>> {
    let cache = highlight_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.get(key)
}

fn cache_highlight(key: HighlightCacheKey, spans: &[Vec<Span<'static>>]) {
    let mut cache = highlight_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.insert(key, spans.to_vec());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_language_preserves_source_and_applies_syntax_roles() {
        let lines = highlight_code_to_lines("fn main() {}", "rust");
        let rendered = lines[0]
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert_eq!(lines.len(), 1);
        assert_eq!(rendered, "  fn main() {}");
        assert_eq!(lines[0].spans[0], Span::raw(CODE_BODY_INDENT));
        assert!(
            lines[0]
                .spans
                .iter()
                .skip(1)
                .any(|span| span.style.fg.is_some()),
            "known Rust syntax should produce at least one highlighted span"
        );
    }

    #[test]
    fn shell_alias_uses_bash_syntax() {
        let code = "if [ -f Cargo.toml ]; then\nprintf ok\nfi";
        let shell = highlight_code_to_styled_spans(code, "shell").unwrap();
        let bash = highlight_code_to_styled_spans(code, "bash").unwrap();

        assert_eq!(shell, bash);
    }

    #[test]
    fn shell_spans_reuse_theme_aware_cache() {
        let code = "if [ -f unique-mimir-cache-probe ]; then\nprintf ok\nfi";
        let key = HighlightCacheKey::new(code, "bash").expect("cacheable shell command");
        let first = highlight_code_to_styled_spans(code, "bash").expect("highlighted shell");

        assert_eq!(first.len(), 3);
        assert!(first.iter().flatten().any(|span| span.style.fg.is_some()));
        assert_eq!(cached_highlight(&key), Some(first.clone()));
        assert_eq!(highlight_code_to_styled_spans(code, "shell"), Some(first));

        let other_theme = HighlightCacheKey {
            theme_revision: key.theme_revision.saturating_add(1),
            ..key
        };
        assert!(cached_highlight(&other_theme).is_none());
    }

    #[test]
    fn oversized_input_falls_back_to_exact_plain_code() {
        let exact_byte_limit = "x".repeat(MAX_HIGHLIGHT_BYTES);
        let over_byte_limit = "x".repeat(MAX_HIGHLIGHT_BYTES + 1);
        let exact_line_limit = "x\n".repeat(MAX_HIGHLIGHT_LINES);
        let over_line_limit = "x\n".repeat(MAX_HIGHLIGHT_LINES + 1);

        assert!(highlight_code_to_styled_spans(&exact_byte_limit, "rust").is_some());
        assert!(highlight_code_to_styled_spans(&over_byte_limit, "rust").is_none());
        assert!(highlight_code_to_styled_spans(&exact_line_limit, "rust").is_some());
        assert!(highlight_code_to_styled_spans(&over_line_limit, "rust").is_none());
        let code = over_byte_limit;
        let lines = highlight_code_to_lines(&code, "rust");
        let rendered = lines[0]
            .spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>();

        assert_eq!(lines.len(), 1);
        assert_eq!(rendered, format!("{CODE_BODY_INDENT}{code}"));
        assert!(
            lines[0]
                .spans
                .iter()
                .all(|span| span.style == Style::default()),
            "oversized code should remain readable without partial highlighting"
        );
    }
}
