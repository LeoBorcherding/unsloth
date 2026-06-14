use std::time::Duration;
use std::{env, path::Path};

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use tui_shimmer::shimmer_spans_with_style;

use crate::app::{App, CodebaseFooterState};

use super::theme::{ACCENT, APP_BG, GREEN, MUTED_TEXT, RED, TEXT};

const RUNE_FRAMES: [&str; 6] = ["ᚠ ᚱ ᛟ", "ᛉ ᚨ ᚢ", "ᚦ ᛜ ᚲ", "ᛏ ᚹ ᛇ", "ᚺ ᛒ ᛞ", "ᚾ ᛟ ᛋ"];
const RUNE_FRAME_MS: u128 = 140;

pub(super) fn render_status_area(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(footer_line(app, area.width))
        .style(Style::default().fg(TEXT).bg(APP_BG))
        .render(area, buf);
}

pub(super) fn render_working_status_area(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(working_line(app))
        .style(Style::default().fg(TEXT).bg(APP_BG))
        .render(area, buf);
}

fn footer_line(app: &App, width: u16) -> Line<'static> {
    let chip = codebase_chip(app.codebase_footer_state());
    let chip_width = text_width(&chip.text);
    let available_left = usize::from(width)
        .saturating_sub(chip_width)
        .saturating_sub(2);
    let left = truncate_start(&footer_left(app), available_left);
    let left_width = text_width(&left);
    let gap = usize::from(width).saturating_sub(left_width.saturating_add(chip_width));

    Line::from(vec![
        Span::styled(left, Style::default().fg(MUTED_TEXT)),
        Span::raw(" ".repeat(gap)),
        Span::styled(chip.text, chip.style),
    ])
}

fn working_line(app: &App) -> Line<'static> {
    if app.state.view.compacting_context {
        return Line::from(shimmer_spans_with_style(
            "Compacting context... (Esc to cancel)",
            Style::default().fg(TEXT),
        ));
    }

    let elapsed = app.state.stream_elapsed().unwrap_or_default();
    let seconds = elapsed.as_secs().max(1);
    let mut spans = vec![
        Span::styled(
            rune_frame(elapsed),
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
    ];
    spans.extend(shimmer_spans_with_style(
        &format!("Working ({seconds}s • esc to interrupt)"),
        Style::default().fg(TEXT),
    ));
    Line::from(spans)
}

fn rune_frame(elapsed: Duration) -> &'static str {
    let frame_count = u128::try_from(RUNE_FRAMES.len()).unwrap_or(1);
    let index = usize::try_from((elapsed.as_millis() / RUNE_FRAME_MS) % frame_count).unwrap_or(0);
    RUNE_FRAMES[index]
}

fn footer_left(app: &App) -> String {
    let cwd = shorten_cwd(app.footer_cwd());
    let model_label = app.footer_model_label();
    let model = model_label.as_deref().map(model_tail).unwrap_or("no model");
    format!("{cwd}  {model}")
}

fn shorten_cwd(path: &Path) -> String {
    let Some(home) = env::var_os("HOME").map(std::path::PathBuf::from) else {
        return path.display().to_string();
    };
    if path == home {
        return "~".to_string();
    }
    path.strip_prefix(&home).map_or_else(
        |_| path.display().to_string(),
        |relative| format!("~/{}", relative.display()),
    )
}

fn model_tail(label: &str) -> &str {
    label.rsplit('/').next().unwrap_or(label)
}

struct Chip {
    text: String,
    style: Style,
}

fn codebase_chip(state: CodebaseFooterState) -> Chip {
    match state {
        CodebaseFooterState::On => Chip {
            text: "[Codebase: On]".to_string(),
            style: Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
        },
        CodebaseFooterState::Off => Chip {
            text: "[Codebase: Off]".to_string(),
            style: Style::default().fg(MUTED_TEXT),
        },
        CodebaseFooterState::Error => Chip {
            text: "[Codebase: Error]".to_string(),
            style: Style::default().fg(RED).add_modifier(Modifier::BOLD),
        },
    }
}

fn text_width(text: &str) -> usize {
    text.chars().count()
}

fn truncate_start(text: &str, max_chars: usize) -> String {
    if text_width(text) <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let keep = max_chars.saturating_sub(3);
    let suffix = text
        .chars()
        .rev()
        .take(keep)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<String>();
    format!("...{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>()
    }

    #[tokio::test]
    async fn footer_line_renders_cwd_model_and_codebase_chip() {
        let app = App::new();

        let text = line_text(&footer_line(&app, 120));

        assert!(text.contains("no model"));
        assert!(text.contains("[Codebase: Off]"));
        assert!(!text.contains("ctx 0"));
        assert!(!text.contains("session 0"));
    }

    #[tokio::test]
    async fn working_status_line_uses_runes_and_interrupt_copy() {
        let mut app = App::new();
        app.state.begin_stream();

        let text = line_text(&working_line(&app));

        assert!(RUNE_FRAMES.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Working ("));
        assert!(text.contains("esc to interrupt"));
        assert!(!text.contains("ᛗᛁᛗᛁᚱ"));
    }

    #[tokio::test]
    async fn compacting_status_line_uses_compaction_copy() {
        let mut app = App::new();
        app.state
            .begin_context_compaction(cersei::events::ContextCompactionStart {
                turn: 1,
                tokens_before: 100,
                messages_before: 10,
            });

        let text = line_text(&working_line(&app));

        assert_eq!(text, "Compacting context... (Esc to cancel)");
    }

    #[test]
    fn footer_helpers_shorten_cwd_and_model_tail() {
        if let Some(home) = std::env::var_os("HOME") {
            let cwd = Path::new(&home).join("code/cersei");
            assert_eq!(shorten_cwd(&cwd), "~/code/cersei");
        } else {
            assert_eq!(shorten_cwd(Path::new("/tmp/cersei")), "/tmp/cersei");
        }
        assert_eq!(
            model_tail("openrouter/anthropic/claude-sonnet-4.5"),
            "claude-sonnet-4.5"
        );
        assert_eq!(
            codebase_chip(CodebaseFooterState::On).text,
            "[Codebase: On]"
        );
        assert_eq!(
            codebase_chip(CodebaseFooterState::Off).text,
            "[Codebase: Off]"
        );
        assert_eq!(
            codebase_chip(CodebaseFooterState::Error).text,
            "[Codebase: Error]"
        );
    }
}
