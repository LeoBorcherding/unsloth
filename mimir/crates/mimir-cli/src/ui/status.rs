use std::time::Duration;

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use tui_shimmer::shimmer_spans_with_style_at_phase;

use crate::app::App;

use super::theme::{
    accent_color, app_bg, error_color, info_color, info_highlight_color, muted_color,
    success_color, text_color, warning_color,
};

#[derive(Debug, Clone, Copy)]
struct Set {
    full: &'static str,
    empty: &'static str,
    symbols: &'static [&'static str],
}

const CANADIAN: Set = Set {
    full: "ᦟ",
    empty: "　",
    symbols: &["ᔐ", "ᯇ", "ᔑ", "ᯇ"],
};

// Canadian glyphs are chunky; a slower cadence reads as motion instead of flicker.
const SPINNER_FPS: u128 = 8;
const SPINNER_FRAME_NANOS: u128 = 1_000_000_000 / SPINNER_FPS;
const SHIMMER_FPS: u128 = 30;
const SHIMMER_FRAME_NANOS: u128 = 1_000_000_000 / SHIMMER_FPS;
const SHIMMER_SWEEP_SECONDS: f32 = 2.0;
// Nerd Font Octicon renders tighter than the Powerline branch glyph near text.
const GIT_BRANCH_ICON: &str = "";

pub(super) fn render_status_area(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(footer_line(app, area.width))
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(area, buf);
}

pub(super) fn render_working_status_area(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(working_line(app))
        .style(Style::default().fg(text_color()).bg(app_bg()))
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
    let message = if let Some(checkpoint) = app.state.checkpoint.active() {
        match checkpoint.phase {
            cersei_agent::HistoryCheckpointPhase::Queued => {
                "Context compression queued for the next task".to_string()
            }
            cersei_agent::HistoryCheckpointPhase::Synchronizing => {
                "Synchronizing context before task... (Esc to cancel)".to_string()
            }
            cersei_agent::HistoryCheckpointPhase::Preparing => {
                "Preparing context compression... (Esc to cancel)".to_string()
            }
            cersei_agent::HistoryCheckpointPhase::Waiting => {
                "Waiting for context compression... (Esc to cancel)".to_string()
            }
            cersei_agent::HistoryCheckpointPhase::Running => {
                "Compressing context before task... (Esc to cancel)".to_string()
            }
            cersei_agent::HistoryCheckpointPhase::Applied
            | cersei_agent::HistoryCheckpointPhase::Skipped
            | cersei_agent::HistoryCheckpointPhase::Failed
            | cersei_agent::HistoryCheckpointPhase::Cancelled => {
                format!("Working ({seconds}s - esc to interrupt)")
            }
        }
    } else if let Some(retry) = &app.state.view.model_retry {
        let remaining = retry.remaining_delay(std::time::Instant::now());
        format!(
            "Retrying model request in {:.1}s ({}/{}) - esc to interrupt",
            remaining.as_secs_f64(),
            retry.attempt,
            retry.max_attempts
        )
    } else {
        format!("Working ({seconds}s - esc to interrupt)")
    };

    let mut spans = vec![
        Span::styled(spinner_frame(elapsed), Style::default().fg(accent_color())),
        Span::raw("  "),
    ];
    spans.extend(shimmer_spans_with_style_at_phase(
        &message,
        Style::default().fg(text_color()),
        shimmer_phase(elapsed),
    ));
    Line::from(spans)
}

fn spinner_frame(elapsed: Duration) -> &'static str {
    spinner_frame_from_set(&CANADIAN, elapsed)
}

fn spinner_frame_from_set(set: &Set, elapsed: Duration) -> &'static str {
    if set.symbols.is_empty() {
        return if elapsed.is_zero() {
            set.empty
        } else {
            set.full
        };
    }

    let frame_count = u128::try_from(set.symbols.len()).unwrap_or(1);
    let index =
        usize::try_from((elapsed.as_nanos() / SPINNER_FRAME_NANOS) % frame_count).unwrap_or(0);
    set.symbols[index]
}

fn shimmer_phase(elapsed: Duration) -> f32 {
    if SHIMMER_SWEEP_SECONDS <= 0.0 {
        return 0.0;
    }
    let frame = elapsed.as_nanos() / SHIMMER_FRAME_NANOS;
    let quantized = Duration::from_nanos(
        frame
            .saturating_mul(SHIMMER_FRAME_NANOS)
            .try_into()
            .unwrap_or(u64::MAX),
    );
    (quantized.as_secs_f32() / SHIMMER_SWEEP_SECONDS).rem_euclid(1.0)
}

fn footer_left_spans(app: &App) -> Vec<Span<'static>> {
    let stats = &app.state.stats;
    let mut spans = Vec::new();

    spans.extend(token_counter_spans(
        stats.cumulative_input_tokens,
        stats.cumulative_output_tokens,
    ));

    if let Some(meter) = active_context_meter(app) {
        push_pipe_segment(
            &mut spans,
            vec![
                Span::styled(meter.used, meter.style),
                Span::styled(
                    format!("/{}", meter.limit),
                    Style::default().fg(muted_color()),
                ),
            ],
        );
    }
    if stats.cache_read_tokens > 0 || stats.cache_write_tokens > 0 {
        let mut cache_segment = Vec::new();
        if stats.cache_read_tokens > 0 {
            cache_segment.push(Span::styled("R", Style::default().fg(muted_color())));
            cache_segment.push(value_span(compact_tokens(stats.cache_read_tokens)));
        }
        if stats.cache_write_tokens > 0 {
            push_cache_gap_if_needed(&mut cache_segment);
            cache_segment.push(Span::styled("W", Style::default().fg(muted_color())));
            cache_segment.push(value_span(compact_tokens(stats.cache_write_tokens)));
        }
        if let Some(hit_rate) = stats.last_cache_hit_rate_tenths() {
            push_cache_gap_if_needed(&mut cache_segment);
            cache_segment.push(Span::styled(
                format!("CH{}", format_tenths_percent(hit_rate)),
                Style::default().fg(muted_color()),
            ));
        }
        push_pipe_segment(&mut spans, cache_segment);
    }

    spans
}

fn footer_right_spans(app: &App) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    push_dot_segment(
        &mut spans,
        app.footer_model_label()
            .unwrap_or_else(|| "no model".to_string()),
        Style::default().fg(accent_color()),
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
            Style::default().fg(success_color()),
        );
    }
    spans
}

fn token_counter_spans(input_tokens: u64, output_tokens: u64) -> Vec<Span<'static>> {
    vec![
        Span::styled("↑", Style::default().fg(accent_color())),
        value_span(compact_tokens(input_tokens)),
        Span::raw(" "),
        Span::styled("↓", Style::default().fg(accent_color())),
        value_span(compact_tokens(output_tokens)),
    ]
}

fn push_pipe_segment(spans: &mut Vec<Span<'static>>, parts: Vec<Span<'static>>) {
    if !spans.is_empty() {
        spans.push(Span::styled(" │ ", Style::default().fg(muted_color())));
    }
    spans.extend(parts);
}

fn push_cache_gap_if_needed(spans: &mut Vec<Span<'static>>) {
    if !spans.is_empty() {
        spans.push(Span::raw("  "));
    }
}

fn push_dot_segment(spans: &mut Vec<Span<'static>>, text: String, style: Style) {
    if !spans.is_empty() {
        spans.push(Span::styled(" • ", Style::default().fg(muted_color())));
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
    let used = app.state.stats.context_input_token_estimate;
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
    if tenths >= 900 {
        return ContextSeverity::Critical;
    }
    if tenths >= 700 {
        return ContextSeverity::Warning;
    }
    ContextSeverity::Normal
}

fn context_severity_color(severity: ContextSeverity) -> ratatui::style::Color {
    match severity {
        ContextSeverity::Normal => success_color(),
        ContextSeverity::Warning => warning_color(),
        ContextSeverity::Critical => error_color(),
    }
}

fn thinking_effort_color(effort: &str) -> ratatui::style::Color {
    match effort {
        "low" => accent_color(),
        "medium" => info_color(),
        "high" => info_highlight_color(),
        "xhigh" => error_color(),
        "max" => warning_color(),
        _ => muted_color(),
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
    if tenth == 0 {
        format!("{whole}{suffix}")
    } else {
        format!("{whole}.{tenth}{suffix}")
    }
}

fn format_tenths_percent(tenths: u64) -> String {
    format!("{}.{:01}%", tenths / 10, tenths % 10)
}

fn value_span(text: String) -> Span<'static> {
    Span::styled(text, Style::default().fg(text_color()))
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
    use cersei_provider::registry::{AuthStore, ModelSpec, ProviderRegistry};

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
        let mut provider = provider;
        provider.default_model = model.to_string();
        provider.models = vec![ModelSpec::new(model)];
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
        app.state.stats.context_token_estimate = 2_880;
        app.state.stats.context_input_token_estimate = 2_800;
        app.state.stats.context_output_token_estimate = 80;
        app.state.stats.context_window = 32_000;
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"), true);
        app.set_footer_git_branch_for_test(Some("main".to_string()));

        let line = footer_line(&app, 180);
        let text = line_text(&line);

        let expected_order = [
            "↑3.2k ↓137",
            "8.7%/32k",
            "openrouter/claude-sonnet-4.5",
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

        assert_eq!(span_exact(&line, "↑").style.fg, Some(accent_color()));
        assert_eq!(span_exact(&line, "3.2k").style.fg, Some(text_color()));
        assert_eq!(span_exact(&line, "↓").style.fg, Some(accent_color()));
        assert_eq!(span_exact(&line, "137").style.fg, Some(text_color()));
        assert!(!text.contains("↑3.2k │ ↓137"));
        assert!(!text.contains("R97"));
        assert!(!text.contains('$'));
        assert_eq!(span_exact(&line, "8.7%").style.fg, Some(success_color()));
        assert_eq!(span_exact(&line, "/32k").style.fg, Some(muted_color()));
        assert_eq!(
            span_exact(&line, "openrouter/claude-sonnet-4.5").style.fg,
            Some(accent_color())
        );
        assert!(!text.contains("anthropic/"));
        assert!(!text.contains("t/s"));
        assert_eq!(
            span_containing(&line, "● high").style.fg,
            Some(info_highlight_color())
        );
        assert_eq!(
            span_containing(&line, " main").style.fg,
            Some(success_color())
        );
    }

    #[tokio::test]
    async fn footer_omits_reasoning_speed_and_branch_until_available() {
        let mut app = App::new();
        app.state.stats.cumulative_input_tokens = 999;
        app.state.stats.cumulative_output_tokens = 1_200;

        let line = footer_line(&app, 120);
        let text = line_text(&line);

        assert!(text.contains("↑999 ↓1.2k"));
        assert!(!text.contains("↑999 │ ↓1.2k"));
        assert!(!text.contains('$'));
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
        assert!(!empty.contains("C 0"));

        app.state.stats.cache_read_tokens = 40;
        app.state.stats.cache_write_tokens = 42;
        app.state.stats.cache_prompt_tokens = 100;
        app.state.stats.last_cache_read_tokens = 36;
        app.state.stats.last_cache_prompt_tokens = 40;

        let line = footer_line(&app, 120);
        let text = line_text(&line);

        assert!(text.contains("R40  W42"));
        assert!(text.contains("CH90.0%"));
        assert!(!text.contains("cache"));
        assert!(!text.contains("↔"));
        assert_eq!(span_exact(&line, "R").style.fg, Some(muted_color()));
        assert_eq!(span_exact(&line, "40").style.fg, Some(text_color()));
        assert_eq!(span_exact(&line, "W").style.fg, Some(muted_color()));
        assert_eq!(span_exact(&line, "42").style.fg, Some(text_color()));
        assert_eq!(span_exact(&line, "CH90.0%").style.fg, Some(muted_color()));
    }

    #[tokio::test]
    async fn footer_context_meter_uses_provider_input_and_mimir_thresholds() {
        let cases = [
            (699_u64, "69.9%", success_color()),
            (700, "70.0%", warning_color()),
            (899, "89.9%", warning_color()),
            (900, "90.0%", error_color()),
        ];
        for (input, label, color) in cases {
            let mut app = App::new();
            app.state.stats.context_token_estimate = 999;
            app.state.stats.context_input_token_estimate = input;
            app.state.stats.context_window = 1_000;
            let line = footer_line(&app, 120);
            assert_eq!(span_exact(&line, label).style.fg, Some(color));
            assert_eq!(span_exact(&line, "/1k").style.fg, Some(muted_color()));
        }

        let mut unknown = App::new();
        unknown.state.stats.context_input_token_estimate = 900;
        assert!(!line_text(&footer_line(&unknown, 120)).contains('%'));

        let mut zero = App::new();
        zero.state.stats.context_window = 1_000;
        let zero_line = footer_line(&zero, 120);
        assert_eq!(
            span_exact(&zero_line, "0.0%").style.fg,
            Some(success_color())
        );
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

        assert!(CANADIAN.symbols.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Working ("));
        assert!(text.contains("esc to interrupt"));
        assert!(!text.contains("ᛗᛁᛗᛁᚱ"));
    }

    #[tokio::test]
    async fn working_status_line_shows_model_retry() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state
            .view
            .set_model_retry(1, 5, Duration::from_secs(10));

        let text = line_text(&working_line(&app));

        assert!(CANADIAN.symbols.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Retrying model request in "));
        assert!(text.contains("(1/5)"));
        assert!(text.contains("esc to interrupt"));
    }

    #[tokio::test]
    async fn checkpoint_status_line_uses_cancellable_synchronization_copy() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state
            .apply_history_checkpoint(cersei_agent::HistoryCheckpointEvent {
                origin: cersei_memory::SessionCompactionOrigin::ManualQueued,
                phase: cersei_agent::HistoryCheckpointPhase::Synchronizing,

                ordering: cersei_agent::HistoryCheckpointOrder::live(1, 1),
                source_run_id: None,
                intent_id: Some("intent-1".to_string()),
                checkpoint_id: None,
                reason: None,
            });

        let text = line_text(&working_line(&app));

        assert!(CANADIAN.symbols.iter().any(|frame| text.starts_with(frame)));
        assert!(text.contains("Synchronizing context before task... (Esc to cancel)"));
    }
    #[test]
    fn spinner_advances_at_readable_cadence_with_canadian_symbols() {
        assert_eq!(spinner_frame(Duration::ZERO), "ᔐ");
        assert_eq!(
            spinner_frame(Duration::from_nanos(
                (SPINNER_FRAME_NANOS - 1).try_into().unwrap()
            )),
            "ᔐ"
        );
        assert_eq!(
            spinner_frame(Duration::from_nanos(
                SPINNER_FRAME_NANOS.try_into().unwrap()
            )),
            "ᯇ"
        );
        assert_eq!(
            spinner_frame(Duration::from_nanos(
                SPINNER_FRAME_NANOS.saturating_mul(2).try_into().unwrap()
            )),
            "ᔑ"
        );
    }

    #[test]
    fn shimmer_phase_is_quantized_to_thirty_fps() {
        assert!(shimmer_phase(Duration::ZERO).abs() < f32::EPSILON);
        assert!(
            shimmer_phase(Duration::from_nanos(
                (SHIMMER_FRAME_NANOS - 1).try_into().unwrap()
            ))
            .abs()
                < f32::EPSILON
        );
        assert!(
            shimmer_phase(Duration::from_nanos(
                SHIMMER_FRAME_NANOS.try_into().unwrap()
            )) > 0.0
        );
    }

    #[test]
    fn compact_tokens_matches_style_suffixes() {
        assert_eq!(compact_tokens(999), "999");
        assert_eq!(compact_tokens(1_234), "1.2k");
        assert_eq!(compact_tokens(100_000), "100k");
        assert_eq!(compact_tokens(1_000_000), "1M");
        assert_eq!(compact_tokens(1_250_000), "1.3M");
    }
}
