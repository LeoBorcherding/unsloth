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
        .style(Style::default().fg(TEXT).bg(APP_BG))
        .render(area, buf);
}

pub(super) fn render_working_status_area(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(working_line(app))
        .style(Style::default().fg(TEXT).bg(APP_BG))
        .render(area, buf);
}

fn status_line(app: &App) -> Line<'static> {
    let stats = &app.state.stats;
    let session_tokens = stats
        .cumulative_input_tokens
        .saturating_add(stats.cumulative_output_tokens);
    let last_turn_tokens = stats
        .last_input_tokens
        .saturating_add(stats.last_output_tokens);
    Line::from(Span::styled(
        format!(
            "{} · session {} (in{}/out{}) · ctx {} · tool {}/{} · comp:{} · last {} (in{}/out{})",
            app.state.view.status,
            compact_count(session_tokens),
            compact_count(stats.cumulative_input_tokens),
            compact_count(stats.cumulative_output_tokens),
            compact_count(stats.context_token_estimate),
            compact_count(stats.tool_result_chars),
            compact_count(stats.tool_result_budget),
            compression_label(&stats.compression_level),
            compact_count(last_turn_tokens),
            compact_count(stats.last_input_tokens),
            compact_count(stats.last_output_tokens),
        ),
        Style::default().fg(MUTED_TEXT),
    ))
}

fn working_line(app: &App) -> Line<'static> {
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

fn compact_count(value: impl TryInto<u64>) -> String {
    let value = value.try_into().unwrap_or(u64::MAX);
    if value < 1_000 {
        return value.to_string();
    }

    let mut whole = value / 1_000;
    let remainder = value % 1_000;
    let rendered = if whole < 100 && remainder != 0 {
        let mut decimal = (remainder + 50) / 100;
        if decimal == 10 {
            whole = whole.saturating_add(1);
            decimal = 0;
        }
        if decimal == 0 {
            whole.to_string()
        } else {
            format!("{whole}.{decimal}")
        }
    } else {
        whole.to_string()
    };
    format!("{rendered}k")
}

fn compression_label(level: &str) -> &str {
    match level {
        "minimal" => "min",
        "aggressive" => "aggr",
        "off" => "off",
        other => other,
    }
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
        assert!(text.contains("ctx 0"));
        assert!(text.contains("tool 0/0"));
        assert!(text.contains("session 0 (in0/out0)"));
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
    async fn streaming_status_line_keeps_status_summary() {
        let mut app = App::new();
        app.state.begin_stream();

        let text = line_text(&status_line(&app));

        assert!(text.contains("Streaming"));
        assert!(text.contains("ctx 0"));
        assert!(!text.contains("Working ("));
    }

    #[tokio::test]
    async fn status_line_renders_context_and_usage_summary() {
        let mut app = App::new();
        app.state.stats.context_token_estimate = 15_700;
        app.state.stats.tool_result_chars = 49_800;
        app.state.stats.tool_result_budget = 50_000;
        app.state.stats.compression_level = "off".to_string();
        app.state.stats.cumulative_input_tokens = 104_000;
        app.state.stats.cumulative_output_tokens = 3_300;
        app.state.stats.last_input_tokens = 15_700;
        app.state.stats.last_output_tokens = 1_800;

        let text = line_text(&status_line(&app));

        assert!(text.contains("session 107k (in104k/out3.3k)"));
        assert!(text.contains("ctx 15.7k"));
        assert!(text.contains("tool 49.8k/50k"));
        assert!(text.contains("comp:off"));
        assert!(text.contains("last 17.5k (in15.7k/out1.8k)"));
        assert!(!text.contains('%'));
    }
}
