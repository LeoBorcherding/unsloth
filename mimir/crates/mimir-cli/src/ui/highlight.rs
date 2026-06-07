//! Syntax highlighting helpers for Ratatui lines.
//!
//! Adapted from OpenAI's Rust TUI highlighter under Apache-2.0.
//! Mimir keeps a subset: bundled syntaxes,
//! bundled themes, guardrails, and conversion from syntect styles to
//! Ratatui spans.

use std::sync::{OnceLock, RwLock};

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle, Style as SyntectStyle, Theme};
use syntect::parsing::SyntaxSet;
use two_face::theme::EmbeddedThemeName;

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
static THEME: OnceLock<RwLock<Theme>> = OnceLock::new();

const MAX_HIGHLIGHT_BYTES: usize = 512 * 1024;
const MAX_HIGHLIGHT_LINES: usize = 10_000;
const DEFAULT_THEME: EmbeddedThemeName = EmbeddedThemeName::CatppuccinMocha;

fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(two_face::syntax::extra_newlines)
}

fn theme() -> &'static RwLock<Theme> {
    THEME.get_or_init(|| RwLock::new(two_face::theme::extra().get(DEFAULT_THEME).clone()))
}

/// Highlights code into prefixed Ratatui lines.
pub fn highlight_code_to_lines(code: &str, lang: &str) -> Vec<Line<'static>> {
    highlight_code_to_styled_spans(code, lang)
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
        .unwrap_or_else(|| plain_code_lines(code))
}

/// Converts code into styled spans when highlighting is within guardrails.
pub fn highlight_code_to_styled_spans(code: &str, lang: &str) -> Option<Vec<Vec<Span<'static>>>> {
    if code.len() > MAX_HIGHLIGHT_BYTES || code.lines().count() > MAX_HIGHLIGHT_LINES {
        return None;
    }

    let syntax = syntax_set()
        .find_syntax_by_token(lang)
        .or_else(|| syntax_set().find_syntax_by_extension(lang))
        .unwrap_or_else(|| syntax_set().find_syntax_plain_text());

    let selected_theme = match theme().read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let mut highlighter = HighlightLines::new(syntax, &selected_theme);
    let mut highlighted = Vec::new();

    for line in code.lines() {
        let ranges = highlighter.highlight_line(line, syntax_set()).ok()?;
        let mut spans = Vec::new();
        for (style, text) in ranges {
            spans.push(Span::styled(
                text.to_string(),
                syntect_style_to_ratatui(style),
            ));
        }
        highlighted.push(spans);
    }

    Some(highlighted)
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
    code.lines()
        .map(|line| {
            Line::from(vec![
                Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                Span::raw(line.to_string()),
            ])
        })
        .collect()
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
}
