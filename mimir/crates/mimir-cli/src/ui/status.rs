use std::time::Duration;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Style},
    text::{Line, Span},
    widgets::{LineGauge, Paragraph, Widget},
};

use crate::app::App;

use super::{
    path::format_cwd,
    text::width::truncate_to_width_with_ellipsis,
    theme::{
        accent_color, app_bg, error_color, info_color, info_highlight_color, muted_color,
        subtle_color, success_color, text_color, warning_color,
    },
};

const SNAKE_TRACK_WIDTH: usize = 8;
const SNAKE_LENGTH: usize = 5;
const SNAKE_SYMBOL: &str = "■";

const SNAKE_FPS: u128 = 8;
const SNAKE_FRAME_NANOS: u128 = 1_000_000_000 / SNAKE_FPS;
const GIT_BRANCH_ICON: &str = "";
const CONTEXT_GAUGE_WIDTH: usize = 12;
const CONTEXT_PREFIX: &str = "ctx ";
const SEGMENT_SEPARATOR: &str = " • ";

pub(super) fn render_header(app: &App, area: Rect, buf: &mut Buffer) {
    Paragraph::new(header_line(app, area.width))
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(area, buf);
}

pub(super) fn render_composer_status(app: &App, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }
    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));

    let context = active_context_meter(app);
    let lifecycle = lifecycle_spans(app);
    let lifecycle_width = spans_width(&lifecycle);
    let context_width =
        2 + text_width(CONTEXT_PREFIX) + CONTEXT_GAUGE_WIDTH + 1 + text_width(&context.label);
    let desired_left = lifecycle_width.saturating_add(context_width);
    let right_spans = responsive_right_spans(app, usize::from(area.width), desired_left);
    let right_width = spans_width(&right_spans);
    let gap = usize::from(right_width > 0);
    let left_width = usize::from(area.width).saturating_sub(right_width.saturating_add(gap));

    render_composer_left(app, lifecycle, &context, area, left_width, buf);
    if right_width > 0 {
        let x = area
            .right()
            .saturating_sub(u16::try_from(right_width).unwrap_or(area.width));
        Paragraph::new(Line::from(right_spans))
            .render(Rect::new(x, area.y, area.right() - x, 1), buf);
    }
}

fn header_line(app: &App, width: u16) -> Line<'static> {
    let width = usize::from(width);
    if width == 0 {
        return Line::default();
    }

    let tokens = token_counter_spans(
        app.state.stats.cumulative_input_tokens,
        app.state.stats.cumulative_output_tokens,
    );
    let cache = cache_spans(app);
    let mut right = tokens.clone();
    if !cache.is_empty() {
        let mut full = cache;
        full.push(Span::styled(" │ ", Style::default().fg(muted_color())));
        full.extend(tokens);
        if spans_width(&full).saturating_add(4) <= width {
            right = full;
        }
    }
    let right_width = spans_width(&right);
    if right_width >= width {
        return Line::from(truncate_spans_to_width(right, width));
    }

    let path_width = width.saturating_sub(right_width + 1);
    let cwd = format_cwd(app.startup_splash_info().cwd());
    let cwd = truncate_to_width_with_ellipsis(&cwd, path_width);
    let cwd_width = text_width(&cwd);
    let mut spans = vec![Span::styled(cwd, Style::default().fg(muted_color()))];
    spans.push(Span::raw(
        " ".repeat(width.saturating_sub(cwd_width + right_width)),
    ));
    spans.extend(right);
    Line::from(spans)
}

fn render_composer_left(
    app: &App,
    lifecycle: Vec<Span<'static>>,
    context: &ContextMeter,
    area: Rect,
    width: usize,
    buf: &mut Buffer,
) {
    if width == 0 {
        return;
    }
    let lifecycle_width = spans_width(&lifecycle);
    let context_label_width = text_width(&context.label);
    let context_prefix_width = text_width(CONTEXT_PREFIX);
    let full_context_width =
        2 + context_prefix_width + CONTEXT_GAUGE_WIDTH + 1 + context_label_width;
    let label_context_width = 2 + context_prefix_width + context_label_width;
    let active = app.state.view.is_streaming || app.is_compressing_context();

    let (show_lifecycle, show_gauge, show_context) =
        if lifecycle_width.saturating_add(full_context_width) <= width {
            (true, true, true)
        } else if lifecycle_width.saturating_add(label_context_width) <= width {
            (true, false, true)
        } else if active {
            (true, false, false)
        } else if label_context_width <= width {
            (false, false, true)
        } else {
            (true, false, false)
        };

    let mut cursor = area.x;
    let right = area
        .x
        .saturating_add(u16::try_from(width).unwrap_or(area.width));
    if show_lifecycle {
        let available = usize::from(right.saturating_sub(cursor));
        let lifecycle = truncate_spans_to_width(lifecycle, available);
        let rendered = spans_width(&lifecycle);
        Paragraph::new(Line::from(lifecycle))
            .render(Rect::new(cursor, area.y, right - cursor, 1), buf);
        cursor = cursor.saturating_add(u16::try_from(rendered).unwrap_or(0));
    }
    if show_context {
        if cursor > area.x {
            Paragraph::new(Line::from(Span::styled(
                "  ",
                Style::default().fg(muted_color()).bg(app_bg()),
            )))
            .render(Rect::new(cursor, area.y, right - cursor, 1), buf);
            cursor = cursor.saturating_add(2);
        }
        if show_gauge {
            let line_gauge_width = u16::try_from(context_prefix_width + CONTEXT_GAUGE_WIDTH)
                .unwrap_or(u16::MAX)
                .min(right - cursor);
            LineGauge::default()
                .ratio(context.ratio)
                .label(Line::from(Span::styled(
                    CONTEXT_PREFIX.trim_end(),
                    Style::default().fg(muted_color()).bg(app_bg()),
                )))
                .filled_symbol("•")
                .unfilled_symbol("•")
                .filled_style(Style::default().fg(context.gauge_color).bg(app_bg()))
                .unfilled_style(Style::default().fg(subtle_color()).bg(app_bg()))
                .style(Style::default().bg(app_bg()))
                .render(Rect::new(cursor, area.y, line_gauge_width, 1), buf);
            cursor = cursor.saturating_add(line_gauge_width);
            if cursor < right {
                cursor = cursor.saturating_add(1);
            }
        } else if cursor < right {
            let prefix_width = u16::try_from(context_prefix_width)
                .unwrap_or(u16::MAX)
                .min(right - cursor);
            Paragraph::new(Line::from(Span::styled(
                CONTEXT_PREFIX,
                Style::default().fg(muted_color()).bg(app_bg()),
            )))
            .render(Rect::new(cursor, area.y, prefix_width, 1), buf);
            cursor = cursor.saturating_add(prefix_width);
        }
        let available = usize::from(right.saturating_sub(cursor));
        let label = truncate_to_width_with_ellipsis(&context.label, available);
        Paragraph::new(Line::from(Span::styled(
            label,
            Style::default().fg(context.color),
        )))
        .render(Rect::new(cursor, area.y, right - cursor, 1), buf);
    }
}

fn lifecycle_spans(app: &App) -> Vec<Span<'static>> {
    if app.state.view.is_streaming || app.is_compressing_context() {
        return working_spans(app);
    }
    if app.has_active_goal() {
        let band = app.goal_record().map_or_else(
            || "Goal · Working".to_string(),
            |record| crate::goal::band(&record, None),
        );
        return vec![Span::styled(
            band,
            Style::default().fg(accent_color()).bg(app_bg()),
        )];
    }
    if app.state.view.status == "Goal completed" {
        return vec![Span::styled(
            "✓ Goal completed",
            Style::default().fg(success_color()).bg(app_bg()),
        )];
    }
    if app.state.view.status == "Ready" {
        return vec![
            Span::styled("· ", Style::default().fg(success_color()).bg(app_bg())),
            Span::styled("ready", Style::default().fg(success_color()).bg(app_bg())),
        ];
    }
    vec![Span::styled(
        app.state.view.status.clone(),
        Style::default().fg(muted_color()).bg(app_bg()),
    )]
}

fn working_spans(app: &App) -> Vec<Span<'static>> {
    let elapsed = app
        .compression_elapsed()
        .or_else(|| app.state.stream_elapsed())
        .unwrap_or_default();
    let seconds = elapsed.as_secs_f64();
    let message = if app.is_compressing_context() {
        "Compressing… · send disabled".to_string()
    } else if let Some(checkpoint) = app.state.checkpoint.active() {
        match checkpoint.phase {
            mimir_agent::HistoryCheckpointPhase::Running => {
                "Compressing context before task...".to_string()
            }
            mimir_agent::HistoryCheckpointPhase::Applied
            | mimir_agent::HistoryCheckpointPhase::Skipped
            | mimir_agent::HistoryCheckpointPhase::Failed => {
                format!("Working {seconds:.1}s")
            }
        }
    } else if let Some(retry) = &app.state.view.model_retry {
        let remaining = retry.remaining_delay(std::time::Instant::now());
        format!(
            "Retrying model request in {:.1}s ({}/{})",
            remaining.as_secs_f64(),
            retry.attempt,
            retry.max_attempts
        )
    } else if app.state.view.is_cancelling_stream() {
        "Cancelling…".to_string()
    } else if app.has_active_goal() {
        app.goal_record().map_or_else(
            || "Goal · Working".to_string(),
            |record| crate::goal::band(&record, app.goal_timing()),
        )
    } else {
        format!("Working {seconds:.1}s")
    };

    let mut spans = snake_spans(elapsed);
    spans.push(Span::styled("  ", Style::default().bg(app_bg())));
    spans.push(Span::styled(
        message,
        Style::default().fg(accent_color()).bg(app_bg()),
    ));
    spans
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SnakeDirection {
    Left,
    Right,
}

fn snake_spans(elapsed: Duration) -> Vec<Span<'static>> {
    let frame = usize::try_from(elapsed.as_nanos() / SNAKE_FRAME_NANOS).unwrap_or(usize::MAX);
    let (start, direction) = snake_segment_start(frame);
    let head = match direction {
        SnakeDirection::Right => start + SNAKE_LENGTH - 1,
        SnakeDirection::Left => start,
    };
    let foreground = accent_color();
    let background = app_bg();

    (0..SNAKE_TRACK_WIDTH)
        .map(|position| {
            if !(start..start + SNAKE_LENGTH).contains(&position) {
                return Span::styled(" ", Style::default().bg(background));
            }
            let distance = head.abs_diff(position);
            let strength = [100, 82, 64, 46, 30][distance.min(SNAKE_LENGTH - 1)];
            Span::styled(
                SNAKE_SYMBOL,
                Style::default()
                    .fg(blend_color(foreground, background, strength))
                    .bg(background),
            )
        })
        .collect()
}

fn snake_segment_start(frame: usize) -> (usize, SnakeDirection) {
    let travel = SNAKE_TRACK_WIDTH.saturating_sub(SNAKE_LENGTH);
    if travel == 0 {
        return (0, SnakeDirection::Right);
    }
    let period = travel * 2 + 2;
    let phase = frame % period;
    if phase <= travel {
        (phase, SnakeDirection::Right)
    } else {
        (period - phase - 1, SnakeDirection::Left)
    }
}

fn blend_color(foreground: Color, background: Color, strength: u16) -> Color {
    let (Color::Rgb(fr, fg, fb), Color::Rgb(br, bg, bb)) = (foreground, background) else {
        return foreground;
    };
    let blend = |front: u8, back: u8| {
        let value = u16::from(front) * strength + u16::from(back) * (100 - strength);
        u8::try_from(value / 100).unwrap_or(front)
    };
    Color::Rgb(blend(fr, br), blend(fg, bg), blend(fb, bb))
}

fn responsive_right_spans(app: &App, width: usize, desired_left: usize) -> Vec<Span<'static>> {
    let model = vec![Span::styled(
        app.footer_model_name()
            .and_then(|model| model.rsplit('/').next())
            .unwrap_or("no model")
            .to_string(),
        Style::default().fg(accent_color()),
    )];
    let effort = app.footer_thinking_effort_label();
    let effort = vec![Span::styled(
        effort.to_string(),
        Style::default().fg(thinking_effort_color(effort)),
    )];
    let branch = app
        .footer_git_branch()
        .filter(|branch| !branch.is_empty())
        .map(|branch| {
            vec![Span::styled(
                format!("{GIT_BRANCH_ICON} {branch}"),
                Style::default().fg(success_color()),
            )]
        });

    let max_right = width.saturating_sub(desired_left.saturating_add(1).min(width));
    let mut segments = vec![model, effort];
    if let Some(branch) = branch {
        segments.push(branch);
    }
    while !segments.is_empty() && segmented_width(&segments) > max_right {
        segments.pop();
    }
    join_segments(segments)
}

fn segmented_width(segments: &[Vec<Span<'static>>]) -> usize {
    segments
        .iter()
        .map(|segment| spans_width(segment))
        .sum::<usize>()
        + text_width(SEGMENT_SEPARATOR).saturating_mul(segments.len().saturating_sub(1))
}

fn join_segments(segments: Vec<Vec<Span<'static>>>) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    for segment in segments {
        if !spans.is_empty() {
            spans.push(Span::styled(
                SEGMENT_SEPARATOR,
                Style::default().fg(muted_color()),
            ));
        }
        spans.extend(segment);
    }
    spans
}

fn cache_spans(app: &App) -> Vec<Span<'static>> {
    let stats = &app.state.stats;
    let mut spans = Vec::new();
    if stats.cache_read_tokens > 0 {
        spans.push(Span::styled("R", Style::default().fg(muted_color())));
        spans.push(value_span(compact_tokens(stats.cache_read_tokens)));
    }
    if stats.cache_write_tokens > 0 {
        push_cache_gap_if_needed(&mut spans);
        spans.push(Span::styled("W", Style::default().fg(muted_color())));
        spans.push(value_span(compact_tokens(stats.cache_write_tokens)));
    }
    if let Some(hit_rate) =
        super::text::cache_hit_percent(stats.last_cache_read_tokens, stats.last_cache_prompt_tokens)
    {
        push_cache_gap_if_needed(&mut spans);
        spans.push(Span::styled(
            format!("CH{hit_rate}"),
            Style::default().fg(muted_color()),
        ));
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

fn push_cache_gap_if_needed(spans: &mut Vec<Span<'static>>) {
    if !spans.is_empty() {
        spans.push(Span::raw("  "));
    }
}

struct ContextMeter {
    ratio: f64,
    label: String,
    color: ratatui::style::Color,
    gauge_color: ratatui::style::Color,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextSeverity {
    Normal,
    Warning,
    Critical,
}

fn active_context_meter(app: &App) -> ContextMeter {
    let window = app.state.stats.context_window;
    let used = app.state.stats.context_usage.used_prompt_tokens;
    let estimate_marker = if used > 0 && !app.state.stats.context_usage.provider_confirmed {
        "~"
    } else {
        ""
    };
    if window == 0 {
        return ContextMeter {
            ratio: 0.0,
            label: format!("{estimate_marker}{}/?", compact_tokens(used)),
            color: context_severity_color(ContextSeverity::Normal),
            gauge_color: context_gauge_color(ContextSeverity::Normal),
        };
    }
    let tenths = ((u128::from(used) * 1_000) / u128::from(window)).min(1_000);
    let severity = context_severity(tenths);

    let ratio = f64::from(u16::try_from(tenths).unwrap_or(1_000)) / 1_000.0;
    ContextMeter {
        ratio,
        label: format!(
            "{estimate_marker}{}/{}",
            compact_tokens(used),
            compact_tokens(window)
        ),
        color: context_severity_color(severity),
        gauge_color: context_gauge_color(severity),
    }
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

fn context_gauge_color(severity: ContextSeverity) -> ratatui::style::Color {
    match severity {
        ContextSeverity::Normal => accent_color(),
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
        _ => subtle_color(),
    }
}

pub(super) fn compact_tokens(tokens: u64) -> String {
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

fn value_span(text: String) -> Span<'static> {
    Span::styled(text, Style::default().fg(text_color()))
}

fn truncate_spans_to_width(spans: Vec<Span<'static>>, max_width: usize) -> Vec<Span<'static>> {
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
            let content = super::text::width::truncate_to_width(text, remaining);
            truncated.push(Span::styled(content, span.style));
            break;
        }
    }
    truncated
}

fn text_width(text: &str) -> usize {
    usize::from(text.cell_width())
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
    use mimir_provider::registry::{AuthStore, ModelSpec, ProviderRegistry};

    fn model_connection(model: &str) -> Connection {
        let mut provider = ProviderRegistry::builtin()
            .provider("openrouter")
            .expect("openrouter provider should exist")
            .clone();
        provider.default_model = model.to_string();
        let mut model_spec = ModelSpec::new(model);
        model_spec.context_window = Some(272_000);
        provider.models = vec![model_spec];
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        crate::llm::connection::ConnectionDraft::new(provider, auth)
            .with_model(model)
            .expect("test connection should resolve")
    }

    fn row_text(buffer: &Buffer, area: Rect) -> String {
        (area.left()..area.right())
            .map(|x| buffer[(x, area.y)].symbol())
            .collect()
    }

    #[tokio::test]
    async fn header_keeps_cwd_left_and_cumulative_tokens_right() {
        let mut app = App::new();
        app.state.stats.cumulative_input_tokens = 3_200;
        app.state.stats.cumulative_output_tokens = 137;
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);

        render_header(&app, area, &mut buffer);

        let row = row_text(&buffer, area);
        assert!(
            row.trim_start().starts_with('/') || row.trim_start().starts_with('~'),
            "{row:?}"
        );
        assert!(row.ends_with("↑3.2k ↓137"), "{row:?}");
        assert!(!row.contains("no model"));
    }

    #[tokio::test]
    async fn wide_header_retains_cache_metrics_but_narrow_header_omits_them() {
        let mut app = App::new();
        app.state.stats.cache_read_tokens = 40;
        app.state.stats.cache_write_tokens = 42;
        app.state.stats.last_cache_read_tokens = 36;
        app.state.stats.last_cache_prompt_tokens = 40;

        let wide = Rect::new(0, 0, 100, 1);
        let mut wide_buffer = Buffer::empty(wide);
        render_header(&app, wide, &mut wide_buffer);
        let wide_text = row_text(&wide_buffer, wide);
        assert!(wide_text.contains("R40  W42  CH90%"), "{wide_text:?}");

        let narrow = Rect::new(0, 0, 16, 1);
        let mut narrow_buffer = Buffer::empty(narrow);
        render_header(&app, narrow, &mut narrow_buffer);
        let narrow_text = row_text(&narrow_buffer, narrow);
        assert!(!narrow_text.contains("CH"), "{narrow_text:?}");
        assert!(narrow_text.ends_with("↑0 ↓0"), "{narrow_text:?}");
    }

    #[tokio::test]
    async fn composer_status_renders_context_gauge_and_right_metadata() {
        let mut app = App::new();
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"), true);
        app.state.stats.context_usage.used_prompt_tokens = 2_800;
        app.state.stats.context_usage.provider_confirmed = true;
        app.state.stats.context_window = 32_000;
        app.set_footer_git_branch_for_test(Some("main".to_string()));
        let area = Rect::new(0, 0, 140, 1);
        let mut buffer = Buffer::empty(area);

        render_composer_status(&app, area, &mut buffer);

        let row = row_text(&buffer, area);
        assert!(row.contains("· ready"), "{row:?}");
        assert!(row.contains("ctx "), "{row:?}");
        assert!(row.contains("2.8k/32k"), "{row:?}");
        assert!(!row.contains('%'), "{row:?}");
        assert!(row.contains("ctx •"), "{row:?}");
        let filled_x = (area.left()..area.right())
            .find(|x| buffer[(*x, area.y)].symbol() == "•")
            .expect("dotted line gauge");
        assert_eq!(buffer[(filled_x, area.y)].fg, accent_color());
        assert_eq!(buffer[(filled_x + 1, area.y)].fg, subtle_color());
        assert!(row.contains("claude-sonnet-4.5"), "{row:?}");
        assert!(!row.contains("openrouter/"), "{row:?}");
        assert!(row.contains("high"), "{row:?}");
        assert!(!row.contains("● high"), "{row:?}");
        assert!(row.contains(" main"), "{row:?}");
    }

    #[tokio::test]
    async fn composer_status_marks_only_unconfirmed_context_as_approximate() {
        let mut app = App::new();
        app.set_footer_model_for_test(model_connection("chatgpt/gpt-5.6-sol"), true);
        app.state.stats.context_usage.used_prompt_tokens = 7_800;
        app.state.stats.context_window = 272_000;
        let area = Rect::new(0, 0, 100, 1);

        let mut estimated = Buffer::empty(area);
        render_composer_status(&app, area, &mut estimated);
        let estimated = row_text(&estimated, area);
        assert!(estimated.contains("~7.8k/272k"), "{estimated:?}");

        app.state.stats.context_usage.provider_confirmed = true;
        let mut confirmed = Buffer::empty(area);
        render_composer_status(&app, area, &mut confirmed);
        let confirmed = row_text(&confirmed, area);
        assert!(confirmed.contains("7.8k/272k"), "{confirmed:?}");
        assert!(!confirmed.contains("~7.8k"), "{confirmed:?}");
    }

    #[tokio::test]
    async fn composer_status_shows_model_window_before_first_request() {
        let mut app = App::new();
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"), true);
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);

        render_composer_status(&app, area, &mut buffer);

        let row = row_text(&buffer, area);
        assert!(row.contains("ctx "), "{row:?}");
        assert!(row.contains("0/272k"), "{row:?}");
        assert!(!row.contains('%'), "{row:?}");

        assert!(row.contains("ctx •"), "{row:?}");
        let track_x = (area.left()..area.right())
            .find(|x| buffer[(*x, area.y)].symbol() == "•")
            .expect("dotted line gauge");
        assert_eq!(buffer[(track_x, area.y)].fg, subtle_color());
    }

    #[tokio::test]
    async fn composer_status_omits_whole_right_segments_using_cell_width() {
        let mut app = App::new();
        app.set_footer_git_branch_for_test(Some("特性".to_string()));
        app.state.stats.context_usage.used_prompt_tokens = 2_800;

        let wide = Rect::new(0, 0, 60, 1);
        let mut wide_buffer = Buffer::empty(wide);
        render_composer_status(&app, wide, &mut wide_buffer);
        let wide_text = row_text(&wide_buffer, wide);
        assert!(wide_text.contains("no model • off • "), "{wide_text:?}");
        assert!(
            wide_text.contains('特') && wide_text.contains('性'),
            "{wide_text:?}"
        );

        let narrow = Rect::new(0, 0, 20, 1);
        let mut narrow_buffer = Buffer::empty(narrow);
        render_composer_status(&app, narrow, &mut narrow_buffer);
        let narrow_text = row_text(&narrow_buffer, narrow);
        assert!(narrow_text.contains("ctx ~2.8k/?"), "{narrow_text:?}");
        assert!(!narrow_text.contains('%'), "{narrow_text:?}");
        assert!(!narrow_text.contains("no model"), "{narrow_text:?}");
        assert!(!narrow_text.contains(" • off"), "{narrow_text:?}");
        assert!(
            !narrow_text.contains('特') && !narrow_text.contains('性'),
            "{narrow_text:?}"
        );
    }

    #[tokio::test]
    async fn context_gauge_preserves_severity_thresholds() {
        for (input, label_color, gauge_color) in [
            (699_u64, success_color(), accent_color()),
            (700, warning_color(), warning_color()),
            (899, warning_color(), warning_color()),
            (900, error_color(), error_color()),
        ] {
            let mut app = App::new();
            app.state.stats.context_usage.used_prompt_tokens = input;
            app.state.stats.context_window = 1_000;
            let area = Rect::new(0, 0, 60, 1);
            let mut buffer = Buffer::empty(area);
            render_composer_status(&app, area, &mut buffer);
            let label_x = (area.left()..area.right())
                .find(|x| {
                    buffer[(*x, area.y)]
                        .symbol()
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_digit())
                })
                .expect("context values should render");
            assert_eq!(buffer[(label_x, area.y)].fg, label_color);

            let filled_x = (area.left()..area.right())
                .find(|x| buffer[(*x, area.y)].symbol() == "•")
                .expect("filled context gauge should render");
            assert_eq!(buffer[(filled_x, area.y)].fg, gauge_color);
        }
    }

    #[tokio::test]
    async fn working_lifecycle_is_animated_in_composer_status() {
        let mut app = App::new();
        app.state.begin_stream();
        let area = Rect::new(0, 0, 100, 1);
        let mut buffer = Buffer::empty(area);

        render_composer_status(&app, area, &mut buffer);

        let row = row_text(&buffer, area);
        assert!(row.chars().take(8).any(|symbol| symbol == '■'), "{row:?}");
        assert!(row.contains("Working "), "{row:?}");
        assert!(row.contains('s'), "{row:?}");
        assert!(!row.contains("interrupt"), "{row:?}");
    }

    #[test]
    fn snake_animation_boundary_matrix() {
        let cases = [
            ("right start", 0, (0, SnakeDirection::Right)),
            ("right edge", 3, (3, SnakeDirection::Right)),
            ("left turn", 4, (3, SnakeDirection::Left)),
            ("left edge", 7, (0, SnakeDirection::Left)),
        ];
        for (case, tick, expected) in cases {
            assert_eq!(snake_segment_start(tick), expected, "{case}");
        }
    }

    #[test]
    fn compact_token_boundary_matrix() {
        let cases = [
            ("plain upper boundary", 999, "999"),
            ("thousands rounding", 1_234, "1.2k"),
            ("millions rounding", 1_250_000, "1.3M"),
        ];
        for (case, tokens, expected) in cases {
            assert_eq!(compact_tokens(tokens), expected, "{case}");
        }
    }
}
