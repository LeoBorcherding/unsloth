use std::time::Duration;

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use tui_shimmer::shimmer_spans_with_style;

use crate::app::App;

use super::theme::{
    ACCENT, APP_BG, ERROR, INFO, INFO_HIGHLIGHT, MUTED_TEXT, SUCCESS, TEXT, WARNING,
};

const SPINNER_FRAMES: [&str; 4] = ["-", "\\", "|", "/"];
const SPINNER_FRAME_MS: u128 = 120;
// Nerd Font Octicon renders tighter than the Powerline branch glyph near text.
const GIT_BRANCH_ICON: &str = "";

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
    let width = usize::from(width);
    if width == 0 {
        return Line::from(Vec::<Span<'static>>::new());
    }

    let right_spans = footer_right_spans(app);
    let right_width = spans_width(&right_spans);
    let available_left = width.saturating_sub(right_width).saturating_sub(1);
    let mut spans = truncate_spans_to_width(footer_left_spans(app), available_left);
    let left_width = spans_width(&spans);
    let gap = width.saturating_sub(left_width.saturating_add(right_width));

    spans.push(Span::raw(" ".repeat(gap)));
    spans.extend(right_spans);
    Line::from(truncate_spans_to_width(spans, width))
}

fn working_line(app: &App) -> Line<'static> {
    let elapsed = app.state.stream_elapsed().unwrap_or_default();
    let seconds = elapsed.as_secs().max(1);
    let message = if app.state.view.compacting_context {
        "Compacting context... (Esc to cancel)".to_string()
    } else if let Some(retry) = &app.state.view.provider_retry {
        let remaining = retry.remaining_delay(std::time::Instant::now());
        format!(
            "Retrying provider in {:.1}s ({}/{}) - esc to interrupt",
            remaining.as_secs_f64(),
            retry.attempt,
            retry.max_attempts
        )
    } else {
        format!("Working ({seconds}s - esc to interrupt)")
    };

    let mut spans = vec![
        Span::styled(spinner_frame(elapsed), Style::default().fg(ACCENT)),
        Span::raw("  "),
    ];
    spans.extend(shimmer_spans_with_style(
        &message,
        Style::default().fg(TEXT),
    ));
    Line::from(spans)
}

fn spinner_frame(elapsed: Duration) -> &'static str {
    let frame_count = u128::try_from(SPINNER_FRAMES.len()).unwrap_or(1);
    let index =
        usize::try_from((elapsed.as_millis() / SPINNER_FRAME_MS) % frame_count).unwrap_or(0);
    SPINNER_FRAMES[index]
}

fn footer_left_spans(app: &App) -> Vec<Span<'static>> {
    let stats = &app.state.stats;
    let mut spans = Vec::new();

    push_pipe_segment(
        &mut spans,
        vec![
            Span::styled("↑", Style::default().fg(SUCCESS)),
            value_span(compact_tokens(stats.context_input_token_estimate)),
        ],
    );
    push_pipe_segment(
        &mut spans,
        vec![
            Span::styled("↓", Style::default().fg(ERROR)),
            value_span(compact_tokens(stats.context_output_token_estimate)),
        ],
    );
    push_pipe_segment(
        &mut spans,
        vec![Span::styled(
            format!("${}", format_cost_value(stats.cost_usd)),
            Style::default().fg(WARNING),
        )],
    );
    if let Some(meter) = active_context_meter(app) {
        push_pipe_segment(
            &mut spans,
            vec![
                Span::styled(meter.used, meter.style),
                Span::styled(format!("/{}", meter.limit), Style::default().fg(MUTED_TEXT)),
            ],
        );
    }
    let cache_tokens = stats
        .cache_read_tokens
        .saturating_add(stats.cache_write_tokens);
    if cache_tokens > 0 {
        let mut cache_segment = vec![
            Span::styled("cache ", Style::default().fg(MUTED_TEXT)),
            value_span(compact_tokens(cache_tokens)),
        ];
        if let Some(hit_rate) = stats.cache_hit_rate_percent_rounded() {
            cache_segment.push(Span::styled(
                format!(" {hit_rate}%"),
                Style::default().fg(MUTED_TEXT),
            ));
        }
        push_pipe_segment(&mut spans, cache_segment);
    }
    if let Some(tokens_per_second) = stats.last_tokens_per_second {
        push_pipe_segment(
            &mut spans,
            vec![
                value_span(tokens_per_second.to_string()),
                Span::styled(" t/s", Style::default().fg(MUTED_TEXT)),
            ],
        );
    }

    spans
}

fn footer_right_spans(app: &App) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    push_dot_segment(
        &mut spans,
        app.footer_model_label()
            .unwrap_or_else(|| "no model".to_string()),
        Style::default().fg(ACCENT),
    );
    let effort = app.footer_thinking_effort_label();
    push_dot_segment(
        &mut spans,
        format!("● {effort}"),
        Style::default().fg(thinking_effort_color(effort)),
    );
    if let Some(branch) = app.footer_git_branch().filter(|branch| !branch.is_empty()) {
        push_dot_segment(
            &mut spans,
            format!("{GIT_BRANCH_ICON} {branch}"),
            Style::default().fg(SUCCESS),
        );
    }
    spans
}

fn push_pipe_segment(spans: &mut Vec<Span<'static>>, parts: Vec<Span<'static>>) {
    if !spans.is_empty() {
        spans.push(Span::styled(" │ ", Style::default().fg(MUTED_TEXT)));
    }
    spans.extend(parts);
}

fn push_dot_segment(spans: &mut Vec<Span<'static>>, text: String, style: Style) {
    if !spans.is_empty() {
        spans.push(Span::styled(" • ", Style::default().fg(MUTED_TEXT)));
    }
    spans.push(Span::styled(text, style));
}

struct ContextMeter {
    used: String,
    limit: String,
    style: Style,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextSeverity {
    Normal,
    Warning,
    Critical,
}

fn active_context_meter(app: &App) -> Option<ContextMeter> {
    let window = app.state.stats.context_window;
    if window == 0 {
        return None;
    }
    let used = app.state.stats.context_token_estimate;
    let tenths = ((u128::from(used) * 1_000) / u128::from(window)).min(1_000);
    let severity = context_severity(tenths);
    let whole = tenths / 10;
    let decimal = tenths % 10;
    Some(ContextMeter {
        used: format!("{whole}.{decimal}%"),
        limit: compact_tokens(window),
        style: Style::default().fg(context_severity_color(severity)),
    })
}

fn context_severity(tenths: u128) -> ContextSeverity {
    if tenths > 800 {
        return ContextSeverity::Critical;
    }
    if tenths > 500 {
        return ContextSeverity::Warning;
    }
    ContextSeverity::Normal
}

fn context_severity_color(severity: ContextSeverity) -> ratatui::style::Color {
    match severity {
        ContextSeverity::Normal => SUCCESS,
        ContextSeverity::Warning => WARNING,
        ContextSeverity::Critical => ERROR,
    }
}

fn thinking_effort_color(effort: &str) -> ratatui::style::Color {
    match effort {
        "low" => ACCENT,
        "medium" => INFO,
        "high" => INFO_HIGHLIGHT,
        "xhigh" => ERROR,
        _ => MUTED_TEXT,
    }
}

fn compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        return compact_decimal(tokens, 1_000_000, "M");
    }
    if tokens >= 1_000 {
        return compact_decimal(tokens, 1_000, "k");
    }
    tokens.to_string()
}

fn compact_decimal(tokens: u64, unit: u64, suffix: &str) -> String {
    let tenths = ((u128::from(tokens) * 10) + (u128::from(unit) / 2)) / u128::from(unit);
    let whole = tenths / 10;
    let tenth = tenths % 10;
    format!("{whole}.{tenth}{suffix}")
}

fn format_cost_value(cost_usd: f64) -> String {
    let cost = if cost_usd.is_finite() {
        cost_usd.max(0.0)
    } else {
        0.0
    };
    format!("{cost:.3}")
}

fn value_span(text: String) -> Span<'static> {
    Span::styled(text, Style::default().fg(TEXT))
}

fn truncate_spans_to_width(spans: Vec<Span<'static>>, max_width: usize) -> Vec<Span<'static>> {
    if spans_width(&spans) <= max_width {
        return spans;
    }

    let mut remaining = max_width;
    let mut truncated = Vec::new();
    for span in spans {
        if remaining == 0 {
            break;
        }
        let text = span.content.as_ref();
        let width = text_width(text);
        if width <= remaining {
            remaining -= width;
            truncated.push(span);
        } else {
            let content = text.chars().take(remaining).collect::<String>();
            truncated.push(Span::styled(content, span.style));
            break;
        }
    }
    truncated
}

fn text_width(text: &str) -> usize {
    text.chars().count()
}

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans
        .iter()
        .map(|span| text_width(span.content.as_ref()))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::connection::Connection;
    use cersei_provider::registry::{AuthStore, ProviderRegistry};

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>()
    }

    fn model_connection(model: &str) -> Connection {
        let provider = ProviderRegistry::builtin()
            .provider("openrouter")
            .expect("openrouter provider should exist")
            .clone();
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        crate::llm::connection::ConnectionDraft::new(provider, auth)
            .with_model(model)
            .expect("test connection should resolve")
    }

    fn span_containing<'a, 'b>(line: &'a Line<'b>, needle: &str) -> &'a Span<'b> {
        line.spans
            .iter()
            .find(|span| span.content.as_ref().contains(needle))
            .expect("span should render")
    }

    fn span_exact<'a, 'b>(line: &'a Line<'b>, text: &str) -> &'a Span<'b> {
        line.spans
            .iter()
            .find(|span| span.content.as_ref() == text)
            .expect("span should render")
    }

    #[tokio::test]
    async fn footer_line_renders_style_order_and_metadata() {
        let mut app = App::new();
        app.state.stats.cumulative_input_tokens = 3_200;
        app.state.stats.cumulative_output_tokens = 137;
        app.state.stats.cumulative_reasoning_tokens = 97;
        app.state.stats.cost_usd = 0.0;
        app.state.stats.context_token_estimate = 2_880;
        app.state.stats.context_input_token_estimate = 2_800;
        app.state.stats.context_output_token_estimate = 80;
        app.state.stats.context_window = 32_000;
        app.state.stats.last_tokens_per_second = Some(26);
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"), true);
        app.set_footer_git_branch_for_test(Some("main".to_string()));

        let line = footer_line(&app, 180);
        let text = line_text(&line);

        let expected_order = [
            "↑2.8k",
            "│",
            "↓80",
            "$0.000",
            "9.0%/32.0k",
            "26 t/s",
            "openrouter/anthropic/claude-sonnet-4.5",
            "•",
            "● high",
            " main",
        ];
        let mut position = 0;
        for needle in expected_order {
            let found = text[position..]
                .find(needle)
                .unwrap_or_else(|| panic!("{needle} should appear after byte {position}"));
            position += found + needle.len();
        }

        assert_eq!(span_exact(&line, "↑").style.fg, Some(SUCCESS));
        assert_eq!(span_exact(&line, "2.8k").style.fg, Some(TEXT));
        assert_eq!(span_exact(&line, "↓").style.fg, Some(ERROR));
        assert_eq!(span_exact(&line, "80").style.fg, Some(TEXT));
        assert!(!text.contains("3.2k"));
        assert!(!text.contains("137"));
        assert!(!text.contains("R97"));
        assert_eq!(span_exact(&line, "$0.000").style.fg, Some(WARNING));
        assert_eq!(span_exact(&line, "9.0%").style.fg, Some(SUCCESS));
        assert_eq!(span_exact(&line, "/32.0k").style.fg, Some(MUTED_TEXT));
        assert_eq!(span_exact(&line, "26").style.fg, Some(TEXT));
        assert_eq!(span_exact(&line, " t/s").style.fg, Some(MUTED_TEXT));
        assert_eq!(
            span_containing(&line, "● high").style.fg,
            Some(INFO_HIGHLIGHT)
        );
        assert_eq!(span_containing(&line, " main").style.fg, Some(SUCCESS));
    }

    #[tokio::test]
    async fn footer_omits_reasoning_speed_and_branch_until_available() {
        let mut app = App::new();
        app.state.stats.cumulative_input_tokens = 999;
        app.state.stats.cumulative_output_tokens = 1_200;

        let line = footer_line(&app, 120);
        let text = line_text(&line);

        assert!(text.contains("↑0 │ ↓0 │ $0.000"));
        assert!(text.contains("no model • ● off"));
        assert!(!text.contains('R'));
        assert!(!text.contains("t/s"));
        assert!(!text.contains(GIT_BRANCH_ICON));
    }

    #[tokio::test]
    async fn footer_shows_cache_segment_only_for_nonzero_cache_activity() {
        let mut app = App::new();

        let empty = line_text(&footer_line(&app, 120));
        assert!(!empty.contains("cache"));
        assert!(!empty.contains("cache 0"));

        app.state.stats.cache_read_tokens = 40;
        app.state.stats.cache_write_tokens = 42;
        app.state.stats.cache_prompt_tokens = 100;

        let line = footer_line(&app, 120);
        let text = line_text(&line);

        assert!(text.contains("cache 82"));
        assert!(text.contains("40%"));
        assert!(!text.contains("↔"));
        assert_eq!(span_exact(&line, "cache ").style.fg, Some(MUTED_TEXT));
        assert_eq!(span_exact(&line, "82").style.fg, Some(TEXT));
        assert_eq!(span_exact(&line, " 40%").style.fg, Some(MUTED_TEXT));
    }

    #[tokio::test]
    async fn footer_context_meter_uses_thresholds() {
        let mut safe_app = App::new();
        safe_app.state.stats.context_token_estimate = 500;
        safe_app.state.stats.context_window = 1_000;

        let safe_line = footer_line(&safe_app, 120);
        let safe_span = span_exact(&safe_line, "50.0%");
        let safe_window_span = span_exact(&safe_line, "/1.0k");
        assert_eq!(safe_span.style.fg, Some(SUCCESS));
        assert_eq!(safe_window_span.style.fg, Some(MUTED_TEXT));

        let mut warning_app = App::new();
        warning_app.state.stats.context_token_estimate = 501;
        warning_app.state.stats.context_window = 1_000;

        let warning_line = footer_line(&warning_app, 120);
        let warning_span = span_exact(&warning_line, "50.1%");
        assert_eq!(warning_span.style.fg, Some(WARNING));

        let mut critical_app = App::new();
        critical_app.state.stats.context_token_estimate = 801;
        critical_app.state.stats.context_window = 1_000;

        let critical_line = footer_line(&critical_app, 120);
        let critical_span = span_exact(&critical_line, "80.1%");
        assert_eq!(critical_span.style.fg, Some(ERROR));
    }

    #[tokio::test]
    async fn footer_truncates_to_rendered_width_without_panicking() {
        let mut app = App::new();
        app.state.stats.context_input_token_estimate = 1_234_567;
        app.state.stats.context_output_token_estimate = 9_876_543;
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"), true);
        app.set_footer_git_branch_for_test(Some("feature/usage-footer".to_string()));

        let line = footer_line(&app, 24);
        assert_eq!(spans_width(&line.spans), 24);
    }

    #[tokio::test]
    async fn working_status_line_uses_runes_and_interrupt_copy() {
        let mut app = App::new();
        app.state.begin_stream();

        let text = line_text(&working_line(&app));

        assert!(SPINNER_FRAMES.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Working ("));
        assert!(text.contains("esc to interrupt"));
        assert!(!text.contains("ᛗᛁᛗᛁᚱ"));
    }

    #[tokio::test]
    async fn working_status_line_shows_provider_retry() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state
            .view
            .set_provider_retry(1, 5, Duration::from_secs(10));

        let text = line_text(&working_line(&app));

        assert!(SPINNER_FRAMES.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Retrying provider in "));
        assert!(text.contains("(1/5)"));
        assert!(text.contains("esc to interrupt"));
    }

    #[tokio::test]
    async fn compacting_status_line_uses_compaction_copy() {
        let mut app = App::new();
        app.state.begin_context_compaction();

        let text = line_text(&working_line(&app));

        assert!(SPINNER_FRAMES.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Compacting context... (Esc to cancel)"));
    }

    #[test]
    fn compact_tokens_matches_style_suffixes() {
        assert_eq!(compact_tokens(999), "999");
        assert_eq!(compact_tokens(1_234), "1.2k");
        assert_eq!(compact_tokens(1_250_000), "1.3M");
    }
}
