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

use super::theme::{ACCENT, APP_BG, GREEN, MUTED_TEXT, ORANGE, RED, TEXT};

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
    let right_spans = footer_right_spans(app);
    let right_width = spans_width(&right_spans);
    let available_left = usize::from(width)
        .saturating_sub(right_width)
        .saturating_sub(2);
    let mut spans = footer_left_spans(app, available_left);
    let left_width = spans_width(&spans);
    let gap = usize::from(width).saturating_sub(left_width.saturating_add(right_width));

    spans.push(Span::raw(" ".repeat(gap)));
    spans.extend(right_spans);
    Line::from(spans)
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

fn footer_left_spans(app: &App, max_chars: usize) -> Vec<Span<'static>> {
    if max_chars == 0 {
        return Vec::new();
    }

    let cwd = shorten_cwd(app.footer_cwd());
    let model_label = app.footer_model_label();
    let model = model_label.as_deref().map_or("no model", model_tail);
    let cwd_width = text_width(&cwd);
    let model_width = text_width(model);
    let separator_width = 2;

    if cwd_width + separator_width + model_width <= max_chars {
        return vec![
            Span::styled(cwd, Style::default().fg(ACCENT)),
            Span::styled("  ", Style::default().fg(MUTED_TEXT)),
            Span::styled(model.to_string(), Style::default().fg(MUTED_TEXT)),
        ];
    }

    if cwd_width + separator_width < max_chars {
        let model_max = max_chars.saturating_sub(cwd_width + separator_width);
        return vec![
            Span::styled(cwd, Style::default().fg(ACCENT)),
            Span::styled("  ", Style::default().fg(MUTED_TEXT)),
            Span::styled(
                truncate_end(model, model_max),
                Style::default().fg(MUTED_TEXT),
            ),
        ];
    }

    vec![Span::styled(
        truncate_start(&cwd, max_chars),
        Style::default().fg(ACCENT),
    )]
}

fn footer_right_spans(app: &App) -> Vec<Span<'static>> {
    let chip = codebase_chip(app.codebase_footer_state());
    let mut spans = Vec::new();
    if let Some(meter) = active_context_meter(app) {
        spans.push(Span::styled(meter.label, meter.style));
        spans.push(Span::styled("  ", Style::default().fg(MUTED_TEXT)));
    }
    spans.push(Span::styled(chip.text, chip.style));
    spans
}

struct ContextMeter {
    label: String,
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
    let icon = if tenths >= 500 { "⛁" } else { "⛀" };
    let whole = tenths / 10;
    let decimal = tenths % 10;
    Some(ContextMeter {
        label: format!("{icon} {whole}.{decimal}%/{} AC", compact_tokens(window)),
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
        ContextSeverity::Normal => MUTED_TEXT,
        ContextSeverity::Warning => ORANGE,
        ContextSeverity::Critical => RED,
    }
}

fn compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        return compact_decimal(tokens, 1_000_000, "m");
    }
    if tokens >= 1_000 {
        return format!("{}k", tokens / 1_000);
    }
    tokens.to_string()
}

fn compact_decimal(tokens: u64, unit: u64, suffix: &str) -> String {
    let whole = tokens / unit;
    let tenth = (tokens % unit) / (unit / 10);
    if tenth == 0 {
        format!("{whole}{suffix}")
    } else {
        format!("{whole}.{tenth}{suffix}")
    }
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

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans
        .iter()
        .map(|span| text_width(span.content.as_ref()))
        .sum()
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

fn truncate_end(text: &str, max_chars: usize) -> String {
    if text_width(text) <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let keep = max_chars.saturating_sub(3);
    let prefix = text.chars().take(keep).collect::<String>();
    format!("{prefix}...")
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

        let line = footer_line(&app, 120);
        let text = line_text(&line);

        assert!(text.contains("no model"));
        assert!(text.contains("[Codebase: Off]"));
        assert!(!text.contains("ctx 0"));
        assert!(!text.contains("session 0"));
        assert_eq!(line.spans[0].style.fg, Some(ACCENT));
    }

    #[tokio::test]
    async fn footer_line_renders_active_context_meter() {
        let mut app = App::new();
        app.state.stats.context_token_estimate = 135_456;
        app.state.stats.context_window = 272_000;

        let line = footer_line(&app, 120);
        let text = line_text(&line);

        assert!(text.contains("⛀ 49.8%/272k AC"));
        assert!(text.contains("[Codebase: Off]"));
    }

    #[tokio::test]
    async fn footer_context_meter_uses_warning_and_critical_severity() {
        let mut warning_app = App::new();
        warning_app.state.stats.context_token_estimate = 190_400;
        warning_app.state.stats.context_window = 272_000;

        let warning_line = footer_line(&warning_app, 120);
        let warning_text = line_text(&warning_line);
        let warning_span = warning_line
            .spans
            .iter()
            .find(|span| span.content.as_ref().contains("70.0%"))
            .expect("warning context meter should render");

        assert!(warning_text.contains("⛁ 70.0%/272k AC"));
        assert_eq!(warning_span.style.fg, Some(ORANGE));

        let mut critical_app = App::new();
        critical_app.state.stats.context_token_estimate = 270_000;
        critical_app.state.stats.context_window = 272_000;

        let critical_line = footer_line(&critical_app, 120);
        let critical_text = line_text(&critical_line);
        let critical_span = critical_line
            .spans
            .iter()
            .find(|span| span.content.as_ref().contains("99.2%"))
            .expect("critical context meter should render");

        assert!(critical_text.contains("⛁ 99.2%/272k AC"));
        assert_eq!(critical_span.style.fg, Some(RED));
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
        app.state.begin_context_compaction();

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
