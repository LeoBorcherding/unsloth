//! Syntax highlighting helpers for Ratatui lines.
//!
//! Adapted from OpenAI's Rust TUI highlighter under Apache-2.0.
//! Mimir keeps a subset: bundled syntaxes,
//! bundled themes, guardrails, and conversion from syntect styles to
//! Ratatui spans.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock, RwLock};

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle, Style as SyntectStyle, Theme};
use syntect::parsing::{SyntaxReference, SyntaxSet};
use syntect::util::LinesWithEndings;
use two_face::theme::EmbeddedThemeName;

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
static THEME: OnceLock<RwLock<Theme>> = OnceLock::new();
static HIGHLIGHT_CACHE: OnceLock<Mutex<HighlightCache>> = OnceLock::new();

// Large generated blocks should stay responsive, so they render as plain code.
const MAX_HIGHLIGHT_BYTES: usize = 128 * 1024;
const MAX_HIGHLIGHT_LINES: usize = 2_000;
const MAX_CACHED_CODE_BYTES: usize = MAX_HIGHLIGHT_BYTES;
// A short chat history can contain several code blocks; this bounds memory use.
const HIGHLIGHT_CACHE_LIMIT: usize = 64;
const DEFAULT_THEME: EmbeddedThemeName = EmbeddedThemeName::CatppuccinMocha;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct HighlightCacheKey {
    code: String,
    lang: String,
}

impl HighlightCacheKey {
    fn new(code: &str, lang: &str) -> Option<Self> {
        if code.len() > MAX_CACHED_CODE_BYTES {
            return None;
        }

        Some(Self {
            code: code.to_string(),
            lang: lang.to_string(),
        })
    }
}

#[derive(Debug, Default)]
struct HighlightCache {
    lines_by_key: HashMap<HighlightCacheKey, Vec<Line<'static>>>,
    order: VecDeque<HighlightCacheKey>,
}

impl HighlightCache {
    fn get(&self, key: &HighlightCacheKey) -> Option<Vec<Line<'static>>> {
        self.lines_by_key.get(key).cloned()
    }

    fn insert(&mut self, key: HighlightCacheKey, lines: Vec<Line<'static>>) {
        if self.lines_by_key.contains_key(&key) {
            return;
        }

        if self.lines_by_key.len() >= HIGHLIGHT_CACHE_LIMIT
            && let Some(expired_key) = self.order.pop_front()
        {
            self.lines_by_key.remove(&expired_key);
        }

        self.order.push_back(key.clone());
        self.lines_by_key.insert(key, lines);
    }
}

fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(two_face::syntax::extra_newlines)
}

fn theme() -> &'static RwLock<Theme> {
    THEME.get_or_init(|| RwLock::new(two_face::theme::extra().get(DEFAULT_THEME).clone()))
}

fn highlight_cache() -> &'static Mutex<HighlightCache> {
    HIGHLIGHT_CACHE.get_or_init(|| Mutex::new(HighlightCache::default()))
}

/// Highlights code into prefixed Ratatui lines.
pub fn highlight_code_to_lines(code: &str, lang: &str) -> Vec<Line<'static>> {
    let cache_key = HighlightCacheKey::new(code, lang);
    if let Some(cache_key) = &cache_key
        && let Some(lines) = cached_highlight(cache_key)
    {
        return lines;
    }

    let lines = highlight_code_to_styled_spans(code, lang)
        .map(|lines| {
            lines
                .into_iter()
                .map(|spans| {
                    let mut line_spans =
                        vec![Span::styled("  │ ", Style::default().fg(Color::DarkGray))];
                    line_spans.extend(spans);
                    Line::from(line_spans)
                })
                .collect()
        })
        .unwrap_or_else(|| plain_code_lines(code));
    if let Some(cache_key) = cache_key {
        cache_highlight(cache_key, &lines);
    }
    lines
}

/// Converts code into styled spans when highlighting is within guardrails.
pub fn highlight_code_to_styled_spans(code: &str, lang: &str) -> Option<Vec<Vec<Span<'static>>>> {
    if code.is_empty() {
        return None;
    }
    if code.len() > MAX_HIGHLIGHT_BYTES || code.lines().count() > MAX_HIGHLIGHT_LINES {
        return None;
    }

    let syntax = find_syntax(lang)?;

    let selected_theme = match theme().read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let mut highlighter = HighlightLines::new(syntax, &selected_theme);
    let mut highlighted = Vec::new();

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
        highlighted.push(spans);
    }

    Some(highlighted)
}

fn find_syntax(lang: &str) -> Option<&'static SyntaxReference> {
    let lang = lang.trim();
    if lang.is_empty() {
        return None;
    }

    let normalized = match lang {
        "js" | "mjs" | "cjs" => "javascript",
        "jsx" => "javascript",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "typescript",
        "rs" => "rust",
        "py" => "python",
        "sh" | "zsh" | "shell" => "bash",
        "yml" => "yaml",
        other => other,
    };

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
        .map(|line| {
            Line::from(vec![
                Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                Span::raw(line.to_string()),
            ])
        })
        .collect::<Vec<_>>();
    if lines.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
            Span::raw(String::new()),
        ]));
    }
    lines
}

fn cached_highlight(key: &HighlightCacheKey) -> Option<Vec<Line<'static>>> {
    let cache = highlight_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.get(key)
}

fn cache_highlight(key: HighlightCacheKey, lines: &[Line<'static>]) {
    let mut cache = highlight_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.insert(key, lines.to_vec());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_known_language() {
        let lines = highlight_code_to_lines("fn main() {}", "rust");
        assert!(!lines.is_empty());
    }

    #[test]
    fn falls_back_for_large_input() {
        let code = "x".repeat(MAX_HIGHLIGHT_BYTES + 1);
        assert!(highlight_code_to_styled_spans(&code, "rust").is_none());
    }

    #[test]
    fn reuses_cached_highlight_lines() {
        let code = "const value: number = 1;";
        let key = HighlightCacheKey {
            code: code.to_string(),
            lang: "typescript".to_string(),
        };

        let _ = highlight_code_to_lines(code, "typescript");

        assert!(cached_highlight(&key).is_some());
    }
}
