use std::time::Duration;

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use tui_shimmer::shimmer_spans_with_style;

use crate::app::App;

use super::theme::{ACCENT, APP_BG, MUTED_TEXT, TEXT};

const RUNE_FRAMES: [&str; 6] = ["ᚠ ᚱ ᛟ", "ᛉ ᚨ ᚢ", "ᚦ ᛜ ᚲ", "ᛏ ᚹ ᛇ", "ᚺ ᛒ ᛞ", "ᚾ ᛟ ᛋ"];
const RUNE_FRAME_MS: u128 = 140;

pub(super) fn render_status_area(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(status_line(app))
        .style(Style::default().bg(APP_BG))
        .render(area, buf);
}

fn status_line(app: &App) -> Line<'static> {
    if app.state.is_streaming {
        return working_line(app);
    }

    Line::from(Span::styled(
        format!(
            "{} · turns {} · tools {} · in {} / out {} · ${:.4}",
            app.state.status,
            app.state.turn_count,
            app.state.tool_count,
            app.state.input_tokens,
            app.state.output_tokens,
            app.state.cost_usd,
        ),
        Style::default().fg(MUTED_TEXT).bg(APP_BG),
    ))
}

fn working_line(app: &App) -> Line<'static> {
    let elapsed = app.state.stream_elapsed().unwrap_or_default();
    let seconds = elapsed.as_secs().max(1);
    let mut spans = vec![
        Span::styled(
            rune_frame(elapsed),
            Style::default()
                .fg(ACCENT)
                .bg(APP_BG)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
    ];
    spans.extend(shimmer_spans_with_style(
        &format!("Working ({seconds}s • esc to interrupt)"),
        Style::default().fg(TEXT).bg(APP_BG),
    ));
    Line::from(spans)
}

fn rune_frame(elapsed: Duration) -> &'static str {
    let frame_count = u128::try_from(RUNE_FRAMES.len()).unwrap_or(1);
    let index = usize::try_from((elapsed.as_millis() / RUNE_FRAME_MS) % frame_count).unwrap_or(0);
    RUNE_FRAMES[index]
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
    async fn idle_status_line_uses_status_summary() {
        let app = App::new();

        let text = line_text(&status_line(&app));

        assert!(text.contains("Ready"));
        assert!(text.contains("turns 0"));
    }

    #[tokio::test]
    async fn working_status_line_uses_runes_and_interrupt_copy() {
        let mut app = App::new();
        app.state.begin_stream();

        let text = line_text(&status_line(&app));

        assert!(RUNE_FRAMES.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Working ("));
        assert!(text.contains("esc to interrupt"));
        assert!(!text.contains("ᛗᛁᛗᛁᚱ"));
    }
}
