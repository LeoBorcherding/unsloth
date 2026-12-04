use std::time::Duration;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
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
const CONTEXT_GAUGE_WIDTH: usize = 8;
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

    let mut lifecycle = lifecycle_spans(app);
    let running = app.running_terminal_count();
    if running > 0 {
        if !lifecycle.is_empty() {
            lifecycle.push(Span::styled(" · ", Style::default().fg(subtle_color())));
        }
        let plural = if running == 1 { "" } else { "s" };
        lifecycle.push(Span::styled(
            format!("{running} background terminal{plural} running · /ps to view"),
            Style::default().fg(subtle_color()),
        ));
    }
    let right_spans = responsive_right_spans(app, usize::from(area.width), spans_width(&lifecycle));
    let right_width = spans_width(&right_spans);
    let gap = usize::from(right_width > 0);
    let left_width = usize::from(area.width).saturating_sub(right_width.saturating_add(gap));

    Paragraph::new(Line::from(truncate_spans_to_width(lifecycle, left_width))).render(
        Rect::new(
            area.x,
            area.y,
            u16::try_from(left_width).unwrap_or(area.width),
            1,
        ),
        buf,
    );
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

    let right = context_meter_spans(&active_context_meter(app), width);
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

fn context_meter_spans(context: &ContextMeter, width: usize) -> Vec<Span<'static>> {
    let label_width = text_width(&context.label);
    // Preserve the percentage before the track or path on small terminals.
    let track_width = width
        .saturating_sub(label_width + 4)
        .min(CONTEXT_GAUGE_WIDTH);
    let mut spans = Vec::new();
    if track_width >= 2 {
        let filled = (usize::from(context.tenths) * track_width + 500) / 1_000;
        for cell in 0..track_width {
            spans.push(Span::styled(
                "━",
                Style::default()
                    .fg(if cell < filled {
                        context.color
                    } else {
                        subtle_color()
                    })
                    .bg(app_bg()),
            ));
        }
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled(
        context.label.clone(),
        Style::default().fg(context.color),
    ));
    truncate_spans_to_width(spans, width)
}

fn lifecycle_spans(app: &App) -> Vec<Span<'static>> {
    if let Some(label) = app.session_navigation_label() {
        return vec![Span::styled(
            format!("Opening {label} · Esc cancel"),
            Style::default().fg(subtle_color()),
        )];
    }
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
    // Routine acknowledgements belong to their originating interaction, not
    // persistent composer chrome. Only typed active work gets a lifecycle label.
    Vec::new()
}

fn working_spans(app: &App) -> Vec<Span<'static>> {
    let elapsed = app
        .compression_elapsed()
        .or_else(|| app.state.stream_elapsed())
        .unwrap_or_default();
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
                format!("Working {}", crate::duration::format_live_duration(elapsed))
            }
        }
    } else if let Some(retry) = &app.state.view.model_retry {
        let remaining = retry.remaining_delay(std::time::Instant::now());
        format!(
            "Retrying model request in {} ({}/{})",
            crate::duration::format_live_duration(remaining),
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
        // Name a wait the transcript does not show, such as a quiet tool or background poll.
        let label = super::transcript::hidden_running_title(app).unwrap_or("Working");
        format!("{label} {}", crate::duration::format_live_duration(elapsed))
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

struct ContextMeter {
    tenths: u16,
    label: String,
    color: Color,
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
            tenths: 0,
            label: "—%".to_string(),
            color: muted_color(),
        };
    }
    let tenths = ((u128::from(used) * 1_000) / u128::from(window)).min(1_000);
    let severity = context_severity(tenths);

    ContextMeter {
        tenths: u16::try_from(tenths).unwrap_or(1_000),
        label: format!("{estimate_marker}{}.{:01}%", tenths / 10, tenths % 10),
        color: context_gauge_color(severity),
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
        provider.models = vec![model_spec].into();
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
    async fn header_keeps_cwd_left_and_context_right_without_usage_counters() {
        let mut app = App::new();
        app.state.stats.cumulative_input_tokens = 3_200;
        app.state.stats.cumulative_output_tokens = 137;
        app.state.stats.cache_read_tokens = 40;
        app.state.stats.cache_write_tokens = 42;
        app.state.stats.last_cache_read_tokens = 36;
        app.state.stats.last_cache_prompt_tokens = 40;
        app.state.stats.context_usage.used_prompt_tokens = 12_600;
        app.state.stats.context_usage.provider_confirmed = true;
        app.state.stats.context_window = 100_000;
        let area = Rect::new(0, 0, 80, 1);
        let mut buffer = Buffer::empty(area);
        render_header(&app, area, &mut buffer);
        let row = row_text(&buffer, area);
        assert!(row.starts_with('/') || row.starts_with('~'), "{row:?}");
        assert!(row.ends_with("12.6%"), "{row:?}");
        assert!(row.contains("━━━━━━━━"), "{row:?}");
        assert!(buffer.content.iter().all(|cell| cell.bg == app_bg()));
        for removed in ["↑", "↓", "R40", "W42", "CH90%", "ctx", "no model"] {
            assert!(!row.contains(removed), "{row:?}");
        }
    }

    #[tokio::test]
    async fn context_meter_usage_and_severity_matrix() {
        let mut app = App::new();
        app.state.stats.context_usage.provider_confirmed = true;
        for (used, window, label, color) in [
            (0, 1_000, "0.0%", accent_color()),
            (126, 1_000, "12.6%", accent_color()),
            (699, 1_000, "69.9%", accent_color()),
            (700, 1_000, "70.0%", warning_color()),
            (899, 1_000, "89.9%", warning_color()),
            (900, 1_000, "90.0%", error_color()),
            (1_000, 1_000, "100.0%", error_color()),
            (u64::MAX, 1_000, "100.0%", error_color()),
            (u64::MAX, u64::MAX, "100.0%", error_color()),
            (100, 0, "—%", muted_color()),
        ] {
            app.state.stats.context_usage.used_prompt_tokens = used;
            app.state.stats.context_window = window;
            let meter = active_context_meter(&app);
            assert_eq!(meter.label, label);
            assert_eq!(meter.color, color);
            let spans = context_meter_spans(&meter, 80);
            assert_eq!(spans.last().unwrap().style.fg, Some(color));
            let expected_fill = if used == 0 || window == 0 {
                subtle_color()
            } else {
                color
            };
            assert_eq!(spans[0].style.fg, Some(expected_fill));
        }
        app.state.stats.context_window = 1_000;
        app.state.stats.context_usage.used_prompt_tokens = 126;
        app.state.stats.context_usage.provider_confirmed = false;
        assert_eq!(active_context_meter(&app).label, "~12.6%");
        app.state.stats.context_usage.used_prompt_tokens = 0;
        assert_eq!(active_context_meter(&app).label, "0.0%");
    }

    #[tokio::test]
    async fn header_track_uses_centered_glyphs_and_scales_without_wrapping() {
        let mut app = App::new();
        app.state.stats.context_window = 1_000;
        app.state.stats.context_usage.used_prompt_tokens = 125;
        app.state.stats.context_usage.provider_confirmed = true;
        let meter = active_context_meter(&app);
        let spans = context_meter_spans(&meter, 80);
        assert!(
            spans[..CONTEXT_GAUGE_WIDTH]
                .iter()
                .all(|span| span.content == "━")
        );
        assert_eq!(spans[0].style.fg, Some(accent_color()));
        assert_eq!(spans[1].style.fg, Some(subtle_color()));
        assert_eq!(spans[1].style.bg, Some(app_bg()));
        app.state.stats.context_usage.used_prompt_tokens = 63;
        assert_eq!(
            context_meter_spans(&active_context_meter(&app), 80)[0]
                .style
                .fg,
            Some(accent_color())
        );
        for width in 0..=120 {
            let line = header_line(&app, width);
            assert!(
                line.width() <= usize::from(width),
                "width {width}: {line:?}"
            );
            let area = Rect::new(3, 2, width, 1);
            let mut buffer = Buffer::empty(area);
            render_header(&app, area, &mut buffer);
            if width >= 4 {
                assert!(row_text(&buffer, area).ends_with("6.3%"));
            }
        }
        let compact = context_meter_spans(&active_context_meter(&app), 7);
        assert_eq!(compact.len(), 1);
        assert_eq!(compact[0].content, "6.3%");
    }

    #[tokio::test]
    async fn idle_composer_status_keeps_metadata_without_lifecycle_or_duplicate_context() {
        let mut app = App::new();
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"));
        app.state.stats.context_usage.used_prompt_tokens = 2_800;
        app.state.stats.context_usage.provider_confirmed = true;
        app.state.stats.context_window = 32_000;
        app.set_footer_git_branch_for_test(Some("main".to_string()));
        let area = Rect::new(0, 0, 140, 1);
        let mut buffer = Buffer::empty(area);
        render_composer_status(&app, area, &mut buffer);
        let row = row_text(&buffer, area);
        assert!(row.starts_with("          "), "{row:?}");
        assert!(!row.contains("ready"), "{row:?}");
        assert!(!row.contains("ctx"), "{row:?}");
        assert!(!row.contains("2.8k/32k"), "{row:?}");
        assert!(!row.contains('%'), "{row:?}");
        assert!(row.contains("claude-sonnet-4.5"), "{row:?}");
        assert!(!row.contains("openrouter/"), "{row:?}");
        assert!(row.contains("default"), "{row:?}");
        assert!(row.contains(" main"), "{row:?}");
    }

    #[tokio::test]
    async fn header_shows_empty_track_before_first_request() {
        let mut app = App::new();
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"));
        let meter = active_context_meter(&app);
        assert_eq!(meter.label, "0.0%");
        assert_eq!(meter.tenths, 0);
        let spans = context_meter_spans(&meter, 80);
        for span in &spans[..CONTEXT_GAUGE_WIDTH] {
            assert_eq!(span.content, "━");
            assert_eq!(span.style.fg, Some(subtle_color()));
            assert_eq!(span.style.bg, Some(app_bg()));
        }
    }

    #[tokio::test]
    async fn composer_status_omits_whole_right_segments_using_cell_width() {
        let mut app = App::new();
        app.set_footer_git_branch_for_test(Some("特性".to_string()));
        let wide = Rect::new(0, 0, 60, 1);
        let mut wide_buffer = Buffer::empty(wide);
        render_composer_status(&app, wide, &mut wide_buffer);
        let wide_text = row_text(&wide_buffer, wide);
        assert!(
            wide_text.contains("no model • default • "),
            "{wide_text:?}"
        );
        assert!(
            wide_text.contains('特') && wide_text.contains('性'),
            "{wide_text:?}"
        );
        let narrow = Rect::new(0, 0, 20, 1);
        let mut narrow_buffer = Buffer::empty(narrow);
        render_composer_status(&app, narrow, &mut narrow_buffer);
        let narrow_text = row_text(&narrow_buffer, narrow);
        assert!(narrow_text.starts_with(' '), "{narrow_text:?}");
        assert!(
            narrow_text.ends_with("no model • default"),
            "{narrow_text:?}"
        );
        assert!(!narrow_text.contains("ready"), "{narrow_text:?}");
        assert!(
            !narrow_text.contains('特') && !narrow_text.contains('性'),
            "{narrow_text:?}"
        );
    }

    #[tokio::test]
    async fn independent_tool_activity_does_not_leave_working_in_composer() {
        use crate::state::{ToolStartedUpdate, finished_tool_for_test};
        use mimir_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};

        let mut app = App::new();
        let presentation = ToolPresentation::new(ToolDisplayKind::Generic, "Plugin query");
        let area = Rect::new(0, 0, 100, 1);
        for is_error in [false, true] {
            app.state.start_tool(ToolStartedUpdate::from_arguments(
                "query",
                "plugin_query",
                &serde_json::json!({}),
                presentation.clone(),
            ));
            let mut buffer = Buffer::empty(area);
            render_composer_status(&app, area, &mut buffer);
            assert!(!row_text(&buffer, area).contains("Working"));
            app.state.finish_tool(&finished_tool_for_test(
                "query",
                "plugin_query",
                "settled",
                is_error,
                ToolOutputProfile::default(),
                presentation.clone(),
                None,
            ));
            render_composer_status(&app, area, &mut buffer);
            assert!(!row_text(&buffer, area).contains("Working"));
            app.state.commit_assistant();
        }
        app.state.begin_stream();
        let mut buffer = Buffer::empty(area);
        render_composer_status(&app, area, &mut buffer);
        assert!(row_text(&buffer, area).contains("Working"));
    }

    #[tokio::test]
    async fn working_names_a_running_tool_the_transcript_hides() {
        use crate::state::ToolStartedUpdate;
        use mimir_tools::{Tool, ToolDisplayKind, ToolPresentation};

        let mut app = App::new();
        app.state.begin_stream();
        app.state.view.stream_started_at =
            std::time::Instant::now().checked_sub(Duration::from_secs(400));
        let working = |app: &App| Line::from(lifecycle_spans(app)).to_string();
        let quiet = ToolPresentation::new(ToolDisplayKind::Generic, "Wait for updates")
            .with_running_title("Waiting for updates")
            .quiet();
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "wait",
            "wait_for_updates",
            &serde_json::json!({}),
            quiet,
        ));
        assert!(
            working(&app).contains("Waiting for updates 6m "),
            "{}",
            working(&app)
        );

        let poll = serde_json::json!({"action": "inspect", "session_id": 7});
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "poll",
            mimir_tools::tool_names::SHELL,
            &poll,
            mimir_tools::shell::ShellTool.presentation(&poll),
        ));
        assert!(
            working(&app).contains("Waiting for background terminal 6m "),
            "{}",
            working(&app)
        );

        let run = serde_json::json!({"command": "cargo test"});
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "run",
            mimir_tools::tool_names::SHELL,
            &run,
            mimir_tools::shell::ShellTool.presentation(&run),
        ));
        assert!(working(&app).contains("Working 6m "), "{}", working(&app));
    }

    #[tokio::test]
    async fn working_timer_promotes_long_durations_in_composer_status() {
        let mut app = App::new();
        app.state.begin_stream();
        for (seconds, expected) in [
            (400, "Working 6m"),
            (90_061, "Working 1d"),
            (694_861, "Working 1w"),
        ] {
            app.state.view.stream_started_at =
                std::time::Instant::now().checked_sub(Duration::from_secs(seconds));
            for width in [40, 100] {
                let area = Rect::new(0, 0, width, 1);
                let mut buffer = Buffer::empty(area);
                render_composer_status(&app, area, &mut buffer);
                let row = row_text(&buffer, area);
                assert!(row.contains(expected), "width {width}: {row:?}");
                assert!(row.chars().take(8).any(|symbol| symbol == '■'), "{row:?}");
            }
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
